"""Quick test: verify CUDAGraphDecoder produces audio."""
import logging
import os, sys, time
os.environ.setdefault("TRITON_CACHE_DIR", "C:\\tc")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "C:\\tc")
os.environ["HF_HOME"] = r"C:\EchoLab\models\huggingface"

logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")

import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel
from qwen3_fast_decode import CUDAGraphDecoder

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
TEXT = "Hello world, this is a test of the fast CUDA graph decode loop."
SPEAKER = "Vivian"
LANGUAGE = "english"
OUT_PATH = "test_fast_output.wav"

print(f"Loading {MODEL_ID} ...")
t0 = time.monotonic()
model = Qwen3TTSModel.from_pretrained(MODEL_ID, device_map="cuda:0", torch_dtype=torch.bfloat16)
print(f"Model loaded in {time.monotonic()-t0:.1f}s")

print("Creating CUDAGraphDecoder ...")
decoder = CUDAGraphDecoder(model.model, max_seq_len=2048)

# Run 2 generations — 2nd benefits from graph reuse
for run in range(2):
    print(f"\n--- Run {run+1} ---")
    print(f"Generating: '{TEXT}'")
    t0 = time.monotonic()

    input_ids = model._tokenize_texts([model._build_assistant_text(TEXT)])
    gen_kwargs = model._merge_generate_kwargs()

    talker_codes_list, _ = decoder.patch_and_generate(
        input_ids=input_ids,
        instruct_ids=[None],
        languages=[LANGUAGE],
        speakers=[SPEAKER],
        non_streaming_mode=False,
        **gen_kwargs,
    )

    t_gen = time.monotonic() - t0

    wavs, fs = model.model.speech_tokenizer.decode(
        [{"audio_codes": c} for c in talker_codes_list])

    elapsed = time.monotonic() - t0
    audio = wavs[0]
    duration = len(audio) / fs

    print(f"\nResults (run {run+1}):")
    print(f"  Audio duration: {duration:.2f}s")
    print(f"  Gen time:       {t_gen:.2f}s  ({duration/t_gen:.2f}x RT)")
    print(f"  Wall time:      {elapsed:.2f}s  ({duration/elapsed:.2f}x RT)")

    if run == 1:
        sf.write(OUT_PATH, audio, fs)
        print(f"  Saved to:       {OUT_PATH}")
