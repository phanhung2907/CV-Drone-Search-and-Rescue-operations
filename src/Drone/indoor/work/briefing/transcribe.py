import os
import sys
import time

import torch  # noqa: F401  ctranslate2 needs the cuBLAS/cuDNN DLLs that ship inside torch/lib

os.add_dll_directory(os.path.join(os.path.dirname(torch.__file__), "lib"))
os.environ["PATH"] = os.path.join(os.path.dirname(torch.__file__), "lib") + os.pathsep + os.environ["PATH"]

from faster_whisper import WhisperModel  # noqa: E402

wav, out, model_name = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "large-v3"
t0 = time.time()
try:
    model = WhisperModel(model_name, device="cuda", compute_type="float16")
    dev = "cuda"
except Exception as e:  # GPU/cuDNN unavailable -> CPU
    print("cuda failed:", e, flush=True)
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    dev = "cpu"
print("device", dev, flush=True)
import wave

import numpy as np

with wave.open(wav, "rb") as w:   # 16 kHz mono int16 from ffmpeg; avoids the faster-whisper/av version clash
    audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0
CH = 16000 * 120          # 2-minute chunks: the full-length STFT does not fit in memory here
with open(out, "w", encoding="utf-8") as f:
    for c0 in range(0, len(audio), CH):
        segs, info = model.transcribe(audio[c0:c0 + CH], language="vi", beam_size=5, vad_filter=True,
                                      initial_prompt="Drone Challenge 2026, chung kết trong nhà, giếng trời, tòa nhà, tầng, hướng Đông Tây Nam Bắc, ghế lục giác, balo, bình cứu hỏa, số, giấy A4, bbox, gimbal, zoom, telemetry, laser, nộp bài, server.")
        for sg in segs:
            st = c0 / 16000 + sg.start
            f.write(f"[{int(st // 60):02d}:{int(st % 60):02d}] {sg.text.strip()}" + chr(10))
            f.flush()
print("done in", round(time.time() - t0), "s", flush=True)
