# Qwen3-TTS CUDA Graph Decode

Custom CUDA-graph-accelerated decode loop for [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) on Windows. Replaces HuggingFace's `generate()` with a manual decode loop that captures GPU operations as CUDA graphs, eliminating the massive kernel launch overhead that makes Windows inference ~8x slower than Linux.

## Results

| Stage | Speed | Notes |
|-------|-------|-------|
| Original HF `generate()` | 0.13x realtime | 419K kernel launches, 85us each on Windows |
| CUDA graph decode (cold) | 0.86x realtime | First generation, includes graph capture |
| CUDA graph decode (warm) | **~1.0x realtime** | Subsequent generations, graph reuse |

Tested on RTX 3080 (10GB), Windows 11, PyTorch 2.x, `Qwen3-TTS-12Hz-0.6B-CustomVoice`.

## How It Works

### The Problem
Qwen3-TTS on Windows runs at 0.13x realtime due to CUDA kernel launch overhead (~85us per launch vs ~3-5us on Linux). The model's autoregressive loop launches ~419K kernels for 15s of audio, creating 35.6s of overhead for only 15s of actual GPU compute.

### The Solution
Three CUDA graphs capture the repetitive decode steps:

1. **Talker decode graph** (28 transformer layers) — replayed once per codec step
2. **Code predictor prefill graph** (projection + 5 layers) — replayed once per codec step
3. **Code predictor decode graph** (projection + 5 layers) — replayed 29x per codec step

Key components:
- **`StaticKVCache`** — Pre-allocated KV cache with dual mode: normal (slice assignment) for eager prefill, graph mode (`index_copy_`) for CUDA graph compatibility
- **`CUDAGraphDecoder`** — Captures and replays all three graphs, manages static I/O buffers, handles mask updates between replays
- **Monkey-patch approach** — Temporarily replaces `talker.generate()` during `model.generate()` to intercept the decode loop while preserving HF's prompt construction

## Files

| File | Description |
|------|-------------|
| `qwen3_fast_decode.py` | Core engine: `StaticKVCache`, `CUDAGraphDecoder`, sampling |
| `test_fast_decode.py` | Standalone benchmark script |

## Installation

```bash
pip install torch transformers qwen-tts soundfile numpy
```

Or from the repo:

```bash
git clone https://github.com/fonty37/qwen3-tts-cudagraph.git
cd qwen3-tts-cudagraph
pip install -r requirements.txt
```

## Usage
```python
import torch
from qwen_tts import Qwen3TTSModel
from qwen3_fast_decode import CUDAGraphDecoder

model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
                                       device_map="cuda:0", torch_dtype=torch.bfloat16)
decoder = CUDAGraphDecoder(model.model, max_seq_len=2048)

# Use via monkey-patch (preserves HF prompt construction)
input_ids = model._tokenize_texts([model._build_assistant_text("Hello world")])
gen_kwargs = model._merge_generate_kwargs()

talker_codes_list, _ = decoder.patch_and_generate(
    input_ids=input_ids,
    instruct_ids=[None],
    languages=["english"],
    speakers=["Vivian"],
    non_streaming_mode=False,
    **gen_kwargs,
)

wavs, fs = model.model.speech_tokenizer.decode(
    [{"audio_codes": c} for c in talker_codes_list])
```

### Run Benchmark
```bash
python test_fast_decode.py
```

## Requirements
- PyTorch with CUDA support
- `qwen-tts` package (provides the base model)
- NVIDIA GPU with CUDA graph support
- ~2GB VRAM (0.6B model + static caches + graph buffers)

## Architecture Notes

The Qwen3-TTS pipeline has three stages per codec step:
1. **Talker** (28 layers, 1024 hidden) — generates first codec group token autoregressively
2. **Code Predictor** (5 layers, smaller hidden) — predicts remaining 31 codec groups
3. **Speech Tokenizer** — decodes all codec groups to audio waveform

The code predictor runs 30 autoregressive steps per talker step (one per remaining codec group), using different embedding/lm_head weights for each step. The CUDA graph captures the shared transformer computation while leaving the per-step embedding lookup outside the graph.

## License

[MIT](LICENSE)
