"""Convert the Snowflake Arctic Embed M v2 ONNX export for Hailo-10H."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


MODEL_PREFIX = "/0/auto_model"
EMBEDDINGS = f"{MODEL_PREFIX}/embeddings"
WORD_EMBEDDINGS = "0.auto_model.embeddings.word_embeddings.weight"
EMBEDDING_OUTPUT = f"{EMBEDDINGS}/LayerNorm/Add_1_output_0"
SOURCE_MASK = f"{MODEL_PREFIX}/Mul_output_0"
ROPE = {
    f"{EMBEDDINGS}/Unsqueeze_2_output_0": f"{EMBEDDINGS}/rotary_emb/Constant_output_0",
    f"{EMBEDDINGS}/Unsqueeze_3_output_0": f"{EMBEDDINGS}/rotary_emb/Constant_5_output_0",
}
GELU_DIVISOR = f"{MODEL_PREFIX}/encoder/layer.0/mlp/act_fn/Constant_output_0"
HIDDEN = "hidden_states"
MASK = "attention_bias"
ENCODED = "encoded"
HOST_ONNX = "host_embeddings.onnx"
# The source uses -10000. -32 suppresses padding while keeping the attention
# logits and mask within a usable quantization range.
PADDING_BIAS = -32.0


def export_host(extractor, seq, width, path):
    import onnx
    from onnx import TensorProto, helper

    host = extractor.extract_model(["input_ids"], [EMBEDDING_OUTPUT])
    graph = host.graph
    graph.ClearField("input")
    graph.ClearField("output")
    graph.ClearField("value_info")
    graph.input.append(helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, seq]))
    graph.node.append(helper.make_node("Cast", [EMBEDDING_OUTPUT], [HIDDEN], to=TensorProto.FLOAT))
    graph.output.append(helper.make_tensor_value_info(HIDDEN, TensorProto.FLOAT, [1, seq, width]))
    onnx.save(host, path)
    onnx.checker.check_model(str(path))


def export_layer(extractor, source_input, source_output, positions, spec, path):
    import onnx
    import onnxsim
    from onnx import TensorProto, helper, numpy_helper

    seq = spec["sequence_length"]
    width = spec["hidden_size"]
    heads = spec["num_attention_heads"]
    model = extractor.extract_model([source_input, SOURCE_MASK, *positions], [source_output])
    graph = model.graph
    graph.name = path.stem
    graph.ClearField("input")
    graph.ClearField("output")
    graph.ClearField("value_info")
    graph.input.extend([
        helper.make_tensor_value_info(HIDDEN, TensorProto.FLOAT, [1, seq, width]),
        helper.make_tensor_value_info(MASK, TensorProto.FLOAT, [1, heads, seq, seq]),
    ])
    graph.output.append(helper.make_tensor_value_info(ENCODED, TensorProto.FLOAT, [1, seq, width]))
    graph.initializer.extend(positions.values())
    for tensor in graph.initializer:
        if tensor.name == GELU_DIVISOR:
            # DFC recognizes the Erf pattern with the FP32 sqrt(2) constant.
            value = np.array(np.sqrt(2), dtype=np.float32)
        elif tensor.data_type == TensorProto.FLOAT16:
            value = numpy_helper.to_array(tensor).astype(np.float32)
        else:
            continue
        tensor.CopyFrom(numpy_helper.from_array(value, tensor.name))

    input_names = {source_input: HIDDEN, SOURCE_MASK: MASK}
    for node in graph.node:
        for index, name in enumerate(node.input):
            node.input[index] = input_names.get(name, name)
        for index, name in enumerate(node.output):
            if name == source_output:
                node.output[index] = ENCODED

    model, valid = onnxsim.simplify(model, check_n=0)
    if not valid:
        raise RuntimeError(f"ONNX simplification failed for {path.stem}")
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def prepare(model_dir, bundle, seq):
    import onnx
    from onnx import numpy_helper
    from onnx.utils import Extractor

    if bundle.exists():
        raise FileExistsError(f"Choose a new bundle directory: {bundle}")
    config = json.loads((model_dir / "config.json").read_text())
    if config.get("model_type") != "gte" or config.get("position_embedding_type") != "rope":
        raise ValueError("Expected the Snowflake Arctic Embed M v2 GTE checkpoint with RoPE.")
    if not 3 <= seq <= config["max_position_embeddings"]:
        raise ValueError(f"Sequence length must be between 3 and {config['max_position_embeddings']}.")

    model = onnx.load(model_dir / "onnx/model_fp16.onnx")
    weights = {tensor.name: tensor for tensor in model.graph.initializer}
    width = config["hidden_size"]
    heads = config["num_attention_heads"]
    if tuple(weights[WORD_EMBEDDINGS].dims) != (config["vocab_size"], width):
        raise ValueError("The ONNX embedding table does not match config.json.")
    head_width = width // heads
    positions = {}
    for name, prefix in ROPE.items():
        values = numpy_helper.to_array(weights[prefix])[:seq].astype(np.float32)
        positions[name] = numpy_helper.from_array(values.reshape(1, seq, 1, head_width), name)
    nodes = {node.name: node for node in model.graph.node}
    bounds = [EMBEDDING_OUTPUT] + [
        nodes[f"{MODEL_PREFIX}/encoder/layer.{index}/mlp_ln/Add_1"].output[0]
        for index in range(config["num_hidden_layers"])
    ]
    spec = {
        "model": "Snowflake/snowflake-arctic-embed-m-v2.0",
        "sequence_length": seq,
        "hidden_size": width,
        "num_attention_heads": heads,
        "pad_token_id": config["pad_token_id"],
        "query_prefix": "query: ",
        "padding_bias": PADDING_BIAS,
        "layers": [f"arctic_s{seq}_layer{index:02d}" for index in range(len(bounds) - 1)],
    }
    extractor = Extractor(model)
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=bundle.parent) as temp:
        staging = Path(temp) / "bundle"
        staging.mkdir()
        export_host(extractor, seq, width, staging / HOST_ONNX)
        for name, start, end in zip(spec["layers"], bounds, bounds[1:]):
            export_layer(extractor, start, end, positions, spec, staging / f"{name}.onnx")
            print(f"[PREPARE] {name}.onnx", flush=True)
        shutil.copyfile(model_dir / "tokenizer.json", staging / "tokenizer.json")
        (staging / "manifest.json").write_text(json.dumps(spec, indent=2) + "\n")
        staging.rename(bundle)
    print(f"[PREPARE] {bundle}", flush=True)


def open_session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def tokenize(bundle, spec, texts):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(bundle / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=spec["sequence_length"])
    tokenizer.enable_padding(
        length=spec["sequence_length"], pad_id=spec["pad_token_id"], pad_token="<pad>"
    )
    encodings = tokenizer.encode_batch(texts)
    ids = np.asarray([encoding.ids for encoding in encodings], dtype=np.int64)
    valid = np.asarray([encoding.attention_mask for encoding in encodings], dtype=np.int64)
    return ids, valid


def host_hidden(bundle, ids):
    session = open_session(bundle / HOST_ONNX)
    return np.concatenate([
        session.run([HIDDEN], {"input_ids": row[None, :]})[0] for row in ids
    ])


def attention_bias(valid, spec):
    seq = spec["sequence_length"]
    bias = (1 - valid).astype(np.float32) * spec["padding_bias"]
    return np.broadcast_to(bias[:, None, None, :], (len(valid), spec["num_attention_heads"], seq, seq))


def hailo_inputs(hidden, bias):
    # DFC packs NGWC attention groups into the NHWC feature axis.
    return (
        np.ascontiguousarray(hidden[:, None, :, :]),
        np.ascontiguousarray(bias.transpose(0, 2, 1, 3).reshape(len(bias), 1, bias.shape[2], -1)),
    )


def cpu_layer(path, hidden, bias):
    session = open_session(path)
    return np.concatenate([
        session.run([ENCODED], {HIDDEN: row[None, :, :], MASK: mask[None, :, :, :]})[0]
        for row, mask in zip(hidden, bias)
    ])


def normalize_cls(hidden):
    cls = hidden[:, 0, :]
    norm = np.linalg.norm(cls, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("The encoder produced an invalid CLS embedding.")
    return cls / norm


def allocation_path(bundle, network):
    # LayerNorm calibration changes the width of its internal reductions. The
    # compiler validates the saved placement against each layer's actual width.
    layers = {}
    for scope, layer in network["layers"].items():
        name = scope.rsplit("/", 1)[-1]
        layout = {key: value for key, value in layer.items() if key != "original_names"}
        if name.startswith("square1_layer_normalization"):
            layout["output_shapes"] = [shape[:-1] for shape in layout["output_shapes"]]
            layout["params"] = {key: value for key, value in layout["params"].items()
                                if key != "reduce_sum_groups"}
        if name.startswith("conv_var_inv_layer_normalization"):
            layout["input_shapes"] = [shape[:-1] for shape in layout["input_shapes"]]
        layers[name] = layout
    signature = json.dumps(layers, sort_keys=True).replace(network["name"] + "/", "")
    return bundle / f".allocation-{sha256(signature.encode()).hexdigest()}.alls"


def compile_layer(bundle, name, har):
    from hailo_sdk_client import ClientRunner
    from hailo_sdk_client.sdk_backend.sdk_backend_exceptions import BackendAllocatorException

    runner = ClientRunner(har=str(har))
    placement = allocation_path(bundle, runner.get_hn_dict())
    if placement.is_file():
        script = placement.read_text()
        source = next(line.split(": ", 1)[1] for line in script.splitlines() if line.startswith("# model_name: "))
        runner.load_model_script(script.replace(source, name))
        try:
            print(f"[HEF] Replaying allocation for {name}", flush=True)
            return runner.compile()
        except BackendAllocatorException:
            print(f"[HEF] Saved allocation was incompatible with {name}", flush=True)
            runner = ClientRunner(har=str(har))

    runner.load_model_script("resources_param(max_control_utilization=0.9)")
    hef = runner.compile()
    with TemporaryDirectory(dir=bundle) as directory:
        output = Path(directory) / placement.name
        if runner.save_autogen_allocation_script(str(output)):
            output.replace(placement)
    return hef


def worker(mode, bundle, name, data_path):
    from hailo_sdk_client import ClientRunner, InferenceContext
    from hailo_sdk_client.exposed_definitions import Dims

    har = bundle / f"{name}.optimized.har"
    if mode == "compile":
        hef = compile_layer(bundle, name, har)
        with TemporaryDirectory(dir=bundle) as directory:
            output = Path(directory) / f"{name}.hef"
            output.write_bytes(hef)
            output.replace(bundle / output.name)
        print(f"[HEF] {name} ({len(hef):,} bytes)", flush=True)
        return

    with np.load(data_path) as data:
        hidden = data["hidden"]
        bias = attention_bias(data["valid"], json.loads((bundle / "manifest.json").read_text()))
    feed = dict(zip((f"{name}/input_layer1", f"{name}/input_layer2"), hailo_inputs(hidden, bias)))
    if mode == "quantize":
        runner = ClientRunner(hw_arch="hailo10h")
        runner.translate_onnx_model(
            bundle / f"{name}.onnx",
            name,
            net_input_format={
                HIDDEN: [Dims.BATCH, Dims.WIDTH, Dims.CHANNELS],
                MASK: [Dims.BATCH, Dims.GROUPS, Dims.WIDTH, Dims.CHANNELS],
            },
            disable_onnx_simplifier=True,
        )
        input_shapes = {
            key: tuple(layer["input_shapes"][0][1:])
            for key, layer in runner.get_hn_dict()["layers"].items()
            if layer["type"] == "input_layer"
        }
        if input_shapes != {key: data.shape[1:] for key, data in feed.items()}:
            raise ValueError(f"Unexpected inputs in {name}: {input_shapes}")
        runner.load_model_script(
            "model_optimization_flavor(optimization_level=0, compression_level=0)\n"
            f"model_optimization_config(calibration, calibset_size={len(hidden)})"
        )
        runner.optimize(feed)
        with TemporaryDirectory(dir=bundle) as directory:
            output = Path(directory) / har.name
            runner.save_har(str(output))
            output.replace(har)
        return

    runner = ClientRunner(har=str(har))
    with runner.infer_context(InferenceContext.SDK_QUANTIZED) as context:
        result = runner.infer(context, feed, batch_size=1)
    if isinstance(result, dict):
        result = next(iter(result.values()))
    if isinstance(result, (list, tuple)) and len(result) == 1:
        result = result[0]
    np.save(data_path.with_suffix(".npy"), np.asarray(result).reshape(hidden.shape))


def run_worker(mode, bundle, name, data_path):
    # A fresh process releases DFC/TensorFlow memory between stages.
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "_worker",
         mode, str(bundle), name, str(data_path)],
        cwd=bundle,
        check=True,
        stdout=sys.stderr if mode == "emulate" else None,
    )


def load_texts(path):
    texts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not texts:
        raise ValueError(f"Expected at least one nonempty line in {path}.")
    return texts


def build(bundle, spec, calibration):
    texts = load_texts(calibration)
    fingerprint = {
        "calibration_sha256": sha256(json.dumps(texts).encode()).hexdigest(),
        "samples": len(texts),
        "dfc_version": version("hailo-dataflow-compiler"),
    }
    build_info = bundle / "build.json"
    if build_info.exists():
        if json.loads(build_info.read_text()) != fingerprint:
            raise ValueError("Use the original calibration and compiler, or prepare a fresh bundle.")
    else:
        build_info.write_text(json.dumps(fingerprint, indent=2) + "\n")
    ids, valid = tokenize(bundle, spec, texts)
    hidden = host_hidden(bundle, ids)
    bias = attention_bias(valid, spec)
    with TemporaryDirectory(dir=bundle) as directory:
        data_path = Path(directory) / "calibration.npz"
        for index, name in enumerate(spec["layers"]):
            print(f"[{index + 1}/{len(spec['layers'])}] {name}", flush=True)
            if not (bundle / f"{name}.optimized.har").is_file():
                np.savez(data_path, hidden=hidden, valid=valid)
                run_worker("quantize", bundle, name, data_path)
            if not (bundle / f"{name}.hef").is_file():
                run_worker("compile", bundle, name, data_path)
            if index + 1 < len(spec["layers"]):
                hidden = cpu_layer(bundle / f"{name}.onnx", hidden, bias)
    print(f"[BUILD] All {len(spec['layers'])} encoder layers compiled for Hailo-10H.", flush=True)


def run_hef(device, path, hidden, bias):
    from hailo_platform import FormatType
    from hailo_platform.pyhailort.pyhailort import FormatOrder

    model = device.create_infer_model(str(path))
    model.set_batch_size(1)
    names = tuple(f"{path.stem}/input_layer{index}" for index in (1, 2))
    frames = hailo_inputs(hidden, bias)
    for name, data in zip(names, frames):
        stream = model.input(name)
        stream.set_format_type(FormatType.FLOAT32)
        stream.set_format_order(FormatOrder.NHWC)
        if tuple(stream.shape) != data.shape[1:]:
            raise ValueError(f"Unexpected HEF input shape for {name}: {stream.shape}")
    output = model.output()
    output.set_format_type(FormatType.FLOAT32)
    output.set_format_order(FormatOrder.NHWC)
    if tuple(output.shape) != frames[0].shape[1:]:
        raise ValueError(f"Unexpected HEF output shape for {path.name}: {output.shape}")
    result = np.empty_like(hidden)
    with model.configure() as configured:
        binding = configured.create_bindings()
        buffer = np.empty(output.shape, dtype=np.float32)
        binding.output().set_buffer(buffer)
        for index, inputs in enumerate(zip(*frames)):
            for name, data in zip(names, inputs):
                binding.input(name).set_buffer(data)
            configured.run([binding], 30_000)
            result[index] = buffer.reshape(hidden.shape[1:])
    return result


def encode(bundle, spec, ids, valid, backend):
    suffix = {"cpu": ".onnx", "emulator": ".optimized.har", "hailo": ".hef"}[backend]
    for name in spec["layers"]:
        path = bundle / (name + suffix)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {backend} encoder layer: {path}")
    hidden = host_hidden(bundle, ids)
    bias = attention_bias(valid, spec)
    if backend == "hailo":
        from hailo_platform import HailoSchedulingAlgorithm, VDevice

        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        with VDevice(params) as device:
            for name in spec["layers"]:
                hidden = run_hef(device, bundle / f"{name}.hef", hidden, bias)
    elif backend == "emulator":
        with TemporaryDirectory(dir=bundle) as directory:
            data_path = Path(directory) / "activations.npz"
            for name in spec["layers"]:
                np.savez(data_path, hidden=hidden, valid=valid)
                run_worker("emulate", bundle, name, data_path)
                hidden = np.load(data_path.with_suffix(".npy"))
    else:
        for name in spec["layers"]:
            hidden = cpu_layer(bundle / f"{name}.onnx", hidden, bias)
    return normalize_cls(hidden)


def compare(bundle, spec, source, texts, backend):
    ids, valid = tokenize(bundle, spec, texts)
    predicted = encode(bundle, spec, ids, valid, backend)
    session = open_session(source)
    (reference,) = session.run(["sentence_embedding"], {"input_ids": ids, "attention_mask": valid})
    reference /= np.linalg.norm(reference, axis=1, keepdims=True)
    cosine = np.sum(predicted * reference, axis=1)
    return {
        "backend": backend,
        "sequence_length": spec["sequence_length"],
        "token_counts": valid.sum(axis=1).tolist(),
        "cosine": cosine.tolist(),
        "max_absolute_error": np.max(np.abs(predicted - reference), axis=1).tolist(),
        "max_pairwise_cosine_error": float(np.max(np.abs(predicted @ predicted.T - reference @ reference.T))),
    }


def main():
    if sys.argv[1:2] == ["_worker"]:
        mode, bundle, name, data_path = sys.argv[2:]
        worker(mode, Path(bundle), name, Path(data_path))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("prepare", help="Split the original FP16 ONNX into fixed-shape encoder layers")
    export.add_argument("--model-dir", type=Path, required=True)
    export.add_argument("--output-dir", type=Path, required=True)
    export.add_argument("--sequence-length", type=int, default=128)

    compiler = commands.add_parser("build", help="Calibrate and compile all 12 layers for Hailo-10H")
    compiler.add_argument("bundle", type=Path)
    compiler.add_argument("--calibration", type=Path, required=True, help="UTF-8 text, one example per line")

    embed = commands.add_parser("embed", help="Print the normalized 768-dimensional embedding of one text")
    embed.add_argument("bundle", type=Path)
    embed.add_argument("text")
    embed.add_argument("--query", action="store_true", help="Apply Snowflake's query prefix")
    embed.add_argument("--backend", choices=("hailo", "cpu", "emulator"), default="hailo")

    check = commands.add_parser("compare", help="Measure embedding parity against the original FP16 ONNX")
    check.add_argument("bundle", type=Path)
    check.add_argument("--source", type=Path, required=True, help="Path to the original model_fp16.onnx")
    check.add_argument("--texts", type=Path, required=True, help="UTF-8 held-out examples, one per line")
    check.add_argument("--backend", choices=("hailo", "cpu", "emulator"), default="cpu")
    args = parser.parse_args()

    if args.command == "prepare":
        prepare(args.model_dir.resolve(), args.output_dir.resolve(), args.sequence_length)
        return
    bundle = args.bundle.resolve()
    spec = json.loads((bundle / "manifest.json").read_text())
    if args.command == "build":
        build(bundle, spec, args.calibration.resolve())
    elif args.command == "compare":
        metrics = compare(bundle, spec, args.source.resolve(), load_texts(args.texts), args.backend)
        print(json.dumps(metrics, indent=2))
    else:
        text = spec["query_prefix"] + args.text if args.query else args.text
        ids, valid = tokenize(bundle, spec, [text])
        vectors = encode(bundle, spec, ids, valid, args.backend)
        print(json.dumps(vectors[0].tolist()))


if __name__ == "__main__":
    main()
