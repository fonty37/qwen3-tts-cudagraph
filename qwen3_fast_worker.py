"""
Echo Lab Windows — Qwen3-TTS Fast worker (CUDA graph decode).

Uses CUDAGraphDecoder for accelerated autoregressive generation.
Same sidecar protocol as qwen3_tts_worker.py.

Usage:
    python qwen3_fast_worker.py \
        --pipe \\.\pipe\echolab-qwen3fast \
        --models-dir C:\EchoLab\models \
        --device cuda:0 \
        --worker-id qf0 \
        --model-size 0.6b
"""

import argparse
import gc
import logging
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List

# Short Triton cache paths for Windows
os.environ.setdefault("TRITON_CACHE_DIR", "C:\\tc")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "C:\\tc")

import numpy as np

from server import (
    open_named_pipe,
    receive_message,
    send_message,
    setup_logging,
)

logger = logging.getLogger("echolab.qwen3_fast")


# ---------------------------------------------------------------------------
# Language mapping (same as qwen3_tts_worker)
# ---------------------------------------------------------------------------

LANG_MAP = {
    "en": "english", "zh": "chinese", "ja": "japanese", "ko": "korean",
    "de": "german", "fr": "french", "ru": "russian", "pt": "portuguese",
    "es": "spanish", "it": "italian", "auto": "Auto",
}
SUPPORTED_LANGUAGES = list(LANG_MAP.keys())


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

class Qwen3FastWorker:
    """Qwen3-TTS with CUDA-graph-accelerated decode loop."""

    SAMPLE_RATE = 24000

    MODEL_IDS = {
        "1.7b": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "0.6b": "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    }

    def __init__(self, models_dir: Path, device: str = "cuda:0",
                 model_size: str = "0.6b"):
        self.models_dir = models_dir
        self.device_str = device
        self.model_size = model_size
        self.model = None       # Qwen3TTSModel wrapper
        self.decoder = None     # CUDAGraphDecoder

        if model_size not in self.MODEL_IDS:
            raise ValueError(f"Unknown size '{model_size}'. Choose: {list(self.MODEL_IDS)}")

        hf_home = str(models_dir / "huggingface")
        os.environ["HF_HOME"] = hf_home
        logger.info("HF_HOME=%s  model_size=%s  device=%s", hf_home, model_size, device)

        self._load_model()

    def _load_model(self):
        import torch
        from qwen_tts import Qwen3TTSModel
        from qwen3_fast_decode import CUDAGraphDecoder

        model_id = self.MODEL_IDS[self.model_size]
        logger.info("Loading %s on %s ...", model_id, self.device_str)
        t0 = time.monotonic()

        self.model = Qwen3TTSModel.from_pretrained(
            model_id,
            device_map=self.device_str,
            torch_dtype=torch.bfloat16,
        )

        # Build the fast decoder on top of the loaded model
        self.decoder = CUDAGraphDecoder(self.model.model, max_seq_len=2048)

        elapsed = time.monotonic() - t0
        logger.info("Model loaded in %.1fs", elapsed)

        speakers = self.model.get_supported_speakers()
        if speakers:
            logger.info("Speakers: %s", speakers)

    def synthesize(self, params: Dict[str, Any],
                   send_progress: Callable[[dict], None]) -> dict:
        """Generate speech using the fast CUDA-graph decode path."""
        import soundfile as sf

        text = params["text"]
        voice_id = params.get("voice", "Vivian")
        voice = voice_id.split("-", 1)[1] if "-" in voice_id else voice_id
        language = LANG_MAP.get(params.get("language", "en"),
                                params.get("language", "en"))
        instruct = params.get("instruct", None)
        output_path = params.get("output_path")

        send_progress({
            "type": "progress", "progress": 0.0,
            "detail": f"Generating speech (fast) with Qwen3-TTS ({voice})...",
        })

        t0 = time.monotonic()

        # Use the model's prompt construction + our fast decode loop
        wavs, sr = self._generate_with_fast_decode(
            text, voice, language, instruct)

        audio = wavs[0] if wavs else np.zeros(self.SAMPLE_RATE, dtype=np.float32)
        duration = len(audio) / sr
        elapsed = time.monotonic() - t0

        send_progress({"type": "progress", "progress": 0.95,
                        "detail": "Encoding output..."})

        if output_path:
            sf.write(output_path, audio, sr)
            logger.info("Saved %s (%.1fs audio, %.1fs wall)", output_path, duration, elapsed)

        send_progress({"type": "progress", "progress": 1.0, "detail": "Complete"})

        return {
            "type": "result",
            "sample_rate": sr,
            "duration": round(duration, 3),
            "processing_time": round(elapsed, 2),
            "speed_multiplier": round(duration / elapsed, 1) if elapsed > 0 else 0,
            "output_path": output_path or "",
            "voice": voice,
            "language": language,
        }

    def _generate_with_fast_decode(self, text, speaker, language, instruct):
        """Build prompts via the model, decode via CUDAGraphDecoder."""
        wrapper = self.model  # Qwen3TTSModel

        # Tokenize (same as generate_custom_voice)
        texts = [text]
        languages = [language]
        speakers = [speaker]

        if wrapper.model.tts_model_size in "0b6":
            instruct = None
        instructs = [instruct] if instruct else [""]

        input_ids = wrapper._tokenize_texts(
            [wrapper._build_assistant_text(t) for t in texts])

        instruct_ids = []
        for ins in instructs:
            if ins and ins != "":
                instruct_ids.append(
                    wrapper._tokenize_texts([wrapper._build_instruct_text(ins)])[0])
            else:
                instruct_ids.append(None)

        gen_kwargs = wrapper._merge_generate_kwargs()

        # Use the fast decoder's monkey-patch approach
        talker_codes_list, _ = self.decoder.patch_and_generate(
            input_ids=input_ids,
            instruct_ids=instruct_ids,
            languages=languages,
            speakers=speakers,
            non_streaming_mode=False,
            **gen_kwargs,
        )

        wavs, fs = wrapper.model.speech_tokenizer.decode(
            [{"audio_codes": c} for c in talker_codes_list])
        return wavs, fs

    def list_voices(self) -> List[str]:
        if self.model is not None:
            speakers = self.model.get_supported_speakers()
            if speakers:
                return speakers
        return ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric",
                "Ryan", "Aiden", "Ono_Anna", "Sohee"]

    def unload(self):
        if self.model is not None:
            del self.model
            self.model = None
        if self.decoder is not None:
            del self.decoder
            self.decoder = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def get_vram_usage(self) -> dict:
        if not self.device_str.startswith("cuda"):
            return {"type": "vram", "used_mb": 0, "model": "qwen3-tts-fast"}
        try:
            import torch
            idx = int(self.device_str.split(":")[1]) if ":" in self.device_str else 0
            return {
                "type": "vram",
                "used_mb": torch.cuda.memory_allocated(idx) // (1024 * 1024),
                "reserved_mb": torch.cuda.memory_reserved(idx) // (1024 * 1024),
                "device": self.device_str,
                "model": "qwen3-tts-fast",
            }
        except Exception:
            return {"type": "vram", "used_mb": 0, "model": "qwen3-tts-fast"}


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Echo Lab — Qwen3-TTS Fast worker")
    parser.add_argument("--pipe", required=True)
    parser.add_argument("--models-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worker-id", default="qf0")
    parser.add_argument("--model-size", default="0.6b", choices=["1.7b", "0.6b"])
    args = parser.parse_args()

    setup_logging("qwen3_fast", args.worker_id)
    logger.info("Starting Qwen3-TTS Fast worker %s on %s", args.worker_id, args.device)

    try:
        worker = Qwen3FastWorker(
            models_dir=Path(args.models_dir),
            device=args.device,
            model_size=args.model_size,
        )
    except Exception as exc:
        logger.error("Failed to init: %s", exc)
        try:
            pipe = open_named_pipe(args.pipe)
            send_message(pipe, {"type": "error", "message": f"Init failed: {exc}",
                                "traceback": traceback.format_exc()})
            pipe.close()
        except Exception:
            pass
        sys.exit(1)

    pipe = open_named_pipe(args.pipe)
    send_message(pipe, {
        "type": "ready",
        "worker_id": args.worker_id,
        "device": args.device,
        "engine": f"qwen3-tts-fast-{worker.model_size}",
        "voices": worker.list_voices(),
        "languages": SUPPORTED_LANGUAGES,
    })

    while True:
        try:
            msg = receive_message(pipe)
            if not msg:
                continue

            method = msg.get("method", "")

            if method in ("synthesize", "tts"):
                try:
                    result = worker.synthesize(
                        msg.get("params", {}),
                        send_progress=lambda p: send_message(pipe, p),
                    )
                    send_message(pipe, result)
                except Exception as exc:
                    logger.exception("Synthesis failed")
                    send_message(pipe, {"type": "error", "message": str(exc),
                                        "traceback": traceback.format_exc()})

            elif method == "list_voices":
                send_message(pipe, {"type": "result", "voices": worker.list_voices()})

            elif method == "load_model":
                send_message(pipe, {"type": "model_loaded",
                                    "model": f"qwen3-tts-fast-{worker.model_size}"})

            elif method == "get_vram":
                send_message(pipe, worker.get_vram_usage())

            elif method == "ping":
                send_message(pipe, {"type": "pong", "worker_id": args.worker_id,
                                    "model": f"qwen3-tts-fast-{worker.model_size}"})

            elif method == "shutdown":
                logger.info("Shutdown requested")
                send_message(pipe, {"type": "bye", "worker_id": args.worker_id})
                break

            else:
                send_message(pipe, {"type": "error",
                                    "message": f"Unknown method: {method}"})

        except EOFError:
            logger.info("Pipe closed — shutting down")
            break
        except Exception as exc:
            logger.exception("Unhandled error")
            try:
                send_message(pipe, {"type": "error", "message": str(exc),
                                    "traceback": traceback.format_exc()})
            except Exception:
                break

    worker.unload()
    try:
        pipe.close()
    except Exception:
        pass
    logger.info("Qwen3-TTS Fast worker exited")


if __name__ == "__main__":
    main()
