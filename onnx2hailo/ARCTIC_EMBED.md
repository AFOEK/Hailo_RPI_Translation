# Snowflake Arctic Embed M v2.0 ONNX export

The exporter uses the M v2.0 checkpoint identified in `Model_ONNX.ipynb`. It uses batch size 1 and defaults to 128 tokens. Longer inputs are truncated, so choose the sequence length before export based on the input you want to support.

The host tokenizes and runs `host_embeddings.onnx` to perform word and position lookup, embedding normalization, and attention-bias preparation. `encoder.onnx` takes FP32 hidden states and an additive attention bias. The host takes the first token of the encoder output and L2-normalizes it to produce the 768-dimensional sentence vector. Use the same checkpoint, sequence length, and query prompt when comparing vectors or building an index.

## Export and check on CPU

From the checkout root, use the cloud Python environment at `/workspace/.hailo-onnx-venv`. The exporter downloads the Snowflake checkpoint's safetensors and tokenizer. The HTTPS download uses `huggingface.co` and the weight download gateway `cas-bridge.xethub.hf.co`.

```bash
cd /workspace/Hailo_RPI_Translation
source /workspace/.hailo-onnx-venv/bin/activate
HF_HUB_CACHE=/workspace/.arctic-hf-cache HF_HUB_DISABLE_XET=1 \
  python onnx2hailo/arctic_embed.py export \
  --output-dir /workspace/scratch/arctic-m-v2-s128
python onnx2hailo/arctic_embed.py embed /workspace/scratch/arctic-m-v2-s128 \
  "Where is the nearest train station?" --query
```

To export offline, add `--model-dir /path/to/checkpoint` to the export command. The local directory must contain the Hugging Face model config, safetensors weights, and tokenizer files. Keep `config_sentence_transformers.json` to include the checkpoint's query prompt. For repeatable online exports, pass `--revision` with the revision recorded in `manifest.json`. The export runs both ONNX graphs through ONNX Runtime and compares normalized vectors with the original PyTorch model before saving the bundle.

## Check Hailo-10H parsing

Use a separate virtual environment for the vendor compiler, so its dependencies can coexist with the CPU exporter. With the original x86-64 DFC 5.5.0 wheel available locally, install it and verify the SDK before attempting conversion.

```bash
python3.12 -m venv /workspace/.hailo-dfc-venv
source /workspace/.hailo-dfc-venv/bin/activate
python -m pip install /workspace/library-files/hailo_dataflow_compiler-5.5.0-py3-none-linux_x86_64.whl
python -m pip check
python -c 'from hailo_sdk_client import ClientRunner; ClientRunner(hw_arch="hailo10h")'
```

Parse only `encoder.onnx`. The host graph contains integer token IDs and vocabulary lookup. At sequence length 128, the encoder consumes FP32 tensors of shape `[1, 128, 768]` and `[1, 1, 1, 128]`. Run this in the compiler environment.

```bash
python - /workspace/scratch/arctic-m-v2-s128 <<'PY'
import json
import sys
from pathlib import Path

from hailo_sdk_client import ClientRunner

bundle = Path(sys.argv[1])
manifest = json.loads((bundle / "manifest.json").read_text())
length = manifest["sequence_length"]
width = manifest["hidden_size"]
runner = ClientRunner(hw_arch="hailo10h")
runner.translate_onnx_model(
    str(bundle / "encoder.onnx"),
    "arctic_embed_m_v2_encoder",
    net_input_shapes={
        "hidden_states": [1, length, width],
        "attention_bias": [1, 1, 1, length],
    },
)
runner.save_har(str(bundle / "encoder.har"))
PY
```

CPU parity verifies the ONNX split. Hailo compatibility still depends on DFC accepting the attention and normalization operators, quantizing and compiling the graph, and producing embeddings that match the reference on representative queries and documents. After parsing succeeds, use the host graph on representative text to collect calibration inputs for both encoder inputs. Confirm the layout reported by the SDK before passing the calibration tensors. Check retrieval quality with the quantized emulator and then with HailoRT on the device.
