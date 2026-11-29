"""Export and run a fixed-length Arctic Embed M v2.0 ONNX pipeline."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer


MODEL_ID = "Snowflake/snowflake-arctic-embed-m-v2.0"
OPSET = 17


def tokenize(tokenizer, text, sequence_length):
    inputs = tokenizer(
        text,
        max_length=sequence_length,
        padding="max_length",
        truncation=True,
        return_tensors="np",
    )
    return {name: inputs[name] for name in ("input_ids", "attention_mask")}


def open_bundle(directory):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return tuple(
        ort.InferenceSession(
            str(directory / filename), options, providers=["CPUExecutionProvider"]
        )
        for filename in ("host_embeddings.onnx", "encoder.onnx")
    )


def embed_text(text, tokenizer, sequence_length, sessions):
    host, encoder = sessions
    token_inputs = tokenize(tokenizer, text, sequence_length)
    hidden_states, attention_bias = host.run(
        ["hidden_states", "attention_bias"], token_inputs
    )
    (encoded,) = encoder.run(
        ["last_hidden_state"],
        {"hidden_states": hidden_states, "attention_bias": attention_bias},
    )
    cls = encoded[:, 0, :]
    return cls / np.maximum(np.linalg.norm(cls, axis=-1, keepdims=True), 1e-12)


def export(args):
    import onnx
    import torch
    from huggingface_hub import snapshot_download
    from torch import nn
    from transformers import AutoModel

    class HostEmbeddings(nn.Module):
        def __init__(self, embeddings):
            super().__init__()
            self.embeddings = embeddings

        def forward(self, input_ids, attention_mask):
            hidden_states = self.embeddings(input_ids=input_ids)
            bias = (1.0 - attention_mask.to(hidden_states.dtype)) * -100.0
            return hidden_states, bias[:, None, None, :]

    class Encoder(nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward(self, hidden_states, attention_bias):
            return self.encoder(
                hidden_states, attention_mask=attention_bias, return_dict=True
            ).last_hidden_state

    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if args.model_dir:
        snapshot = args.model_dir.resolve(strict=True)
        source = {"local_checkpoint": snapshot.name}
    else:
        snapshot = Path(
            snapshot_download(
                MODEL_ID,
                revision=args.revision or "main",
                allow_patterns=[
                    "config.json",
                    "config_sentence_transformers.json",
                    "model.safetensors*",
                    "model-*.safetensors",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "added_tokens.json",
                    "sentencepiece.bpe.model",
                    "vocab.txt",
                ],
            )
        )
        source = {"model_id": MODEL_ID, "revision": snapshot.name}
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    tokenizer.padding_side = "right"
    torch.set_num_threads(4)
    model, loading = AutoModel.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
        attn_implementation="eager",
        add_pooling_layer=False,
        output_loading_info=True,
    )
    if loading["missing_keys"]:
        raise ValueError(f"Checkpoint is missing weights: {loading['missing_keys']}")
    model.eval()
    config = model.config
    if config.model_type not in {"xlm-roberta", "bert"}:
        raise ValueError(f"Unsupported encoder architecture: {config.model_type}")
    max_length = config.max_position_embeddings
    if config.model_type == "xlm-roberta":
        max_length -= config.pad_token_id + 1
    sequence_length = args.sequence_length
    min_length = tokenizer.num_special_tokens_to_add() + 1
    if not min_length <= sequence_length <= max_length:
        raise ValueError(f"Sequence length must be between {min_length} and {max_length}")

    prompt_config = snapshot / "config_sentence_transformers.json"
    query_prefix = None
    if prompt_config.is_file():
        query_prefix = json.loads(prompt_config.read_text()).get("prompts", {}).get("query")
    texts = [
        "What is Snowflake?",
        "東京の地下鉄と公共交通",
        "The same document can contain several paragraphs. " * sequence_length,
    ]
    if query_prefix:
        texts.append(query_prefix + "How do I search for relevant passages?")

    host = HostEmbeddings(model.embeddings).eval()
    encoder = Encoder(model.encoder).eval()
    tokens = tokenize(tokenizer, texts[0], sequence_length)
    example = tuple(torch.from_numpy(value) for value in tokens.values())

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp, torch.no_grad():
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        exports = [
            (
                host, example, "host_embeddings.onnx",
                list(tokens), ["hidden_states", "attention_bias"],
            ),
            (
                encoder, host(*example), "encoder.onnx",
                ["hidden_states", "attention_bias"], ["last_hidden_state"],
            ),
        ]
        for module, example_inputs, filename, inputs, outputs in exports:
            path = bundle / filename
            torch.onnx.export(
                module, example_inputs, str(path), dynamo=False,
                input_names=inputs, output_names=outputs, opset_version=OPSET,
            )
            onnx.checker.check_model(str(path))

        sessions = open_bundle(bundle)
        errors = []
        for text in texts:
            tokens = tokenize(tokenizer, text, sequence_length)
            reference = model(**{k: torch.from_numpy(v) for k, v in tokens.items()})
            expected = torch.nn.functional.normalize(
                reference.last_hidden_state[:, 0, :], dim=-1
            ).numpy()
            actual = embed_text(text, tokenizer, sequence_length, sessions)
            np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=3e-4, equal_nan=False)
            errors.append(float(np.max(np.abs(actual - expected))))

        tokenizer.save_pretrained(bundle / "tokenizer")
        manifest = {
            "source": source,
            "opset": OPSET,
            "sequence_length": sequence_length,
            "hidden_size": config.hidden_size,
            "query_prefix": query_prefix,
            "cpu_parity_cases": len(errors),
            "cpu_max_abs_error": max(errors),
        }
        (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        bundle.rename(output)
    print(f"Exported {output} ({len(errors)} CPU parity cases, max abs error {max(errors):.3g})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    exporter = subparsers.add_parser("export", help="Export and check both ONNX stages")
    source = exporter.add_mutually_exclusive_group()
    source.add_argument("--model-dir", type=Path, help="Local Hugging Face safetensors snapshot")
    source.add_argument("--revision", help="Revision of the official Snowflake checkpoint")
    exporter.add_argument("--sequence-length", type=int, default=128)
    exporter.add_argument("--output-dir", type=Path, required=True)

    embed = subparsers.add_parser("embed", help="Run the exported bundle on CPU")
    embed.add_argument("bundle", type=Path)
    embed.add_argument("text")
    embed.add_argument("--query", action="store_true", help="Apply the model's saved query prefix")
    args = parser.parse_args()
    if args.command == "export":
        export(args)
        return

    manifest = json.loads((args.bundle / "manifest.json").read_text())
    text = args.text
    if args.query:
        if not manifest["query_prefix"]:
            parser.error("This snapshot has no query prompt. Pass prefixed text directly.")
        text = manifest["query_prefix"] + text
    tokenizer = AutoTokenizer.from_pretrained(
        args.bundle / "tokenizer", local_files_only=True, trust_remote_code=False
    )
    tokenizer.padding_side = "right"
    vectors = embed_text(text, tokenizer, manifest["sequence_length"], open_bundle(args.bundle))
    print(json.dumps(vectors[0].tolist()))


if __name__ == "__main__":
    main()
