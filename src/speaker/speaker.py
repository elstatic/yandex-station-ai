"""Owner voice verification using 3D-Speaker ONNX embeddings via sherpa-onnx.

Usage:
    from src.speaker import is_owner
    ok, score = is_owner(pcm16k_bytes)  # int16 LE, 16 kHz, mono
    # ok=False -> speaker does not match enrolled owner profile
    # score=None -> utterance too short (< MIN_SEC) or no profile yet (pass-through)

Profile files in `SPEAKER_PROFILE_DIR` (default `./data/speaker`):
  - `owner.npy`: L2-normalized embedding centroid(s)
  - `owner.json`: metadata including calibrated `threshold`
"""

import json
import os
import threading

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, "data", "speaker")
DEFAULT_MODEL = os.path.join(
    REPO_ROOT, "models", "speaker", "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
)

MODEL = os.environ.get("SPEAKER_MODEL", DEFAULT_MODEL)
PROFILE_DIR = os.environ.get("SPEAKER_PROFILE_DIR", DEFAULT_DATA_DIR)
PROFILE_NPY = os.path.join(PROFILE_DIR, "owner.npy")
PROFILE_JSON = os.path.join(PROFILE_DIR, "owner.json")
SR = 16000
MIN_SEC = 0.8
DEFAULT_THRESHOLD = 0.40

_lock = threading.Lock()
_ext = None
_profile = None  # (vec, threshold, mtime)


def _extractor(model: str | None = None):
    global _ext
    import sherpa_onnx

    if model:
        return sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=model, num_threads=2)
        )
    if _ext is None:
        model_path = os.environ.get("SPEAKER_MODEL", MODEL)
        threads = int(os.environ.get("SPEAKER_THREADS", "2"))
        _ext = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=model_path, num_threads=threads)
        )
    return _ext


def _to_float(pcm) -> np.ndarray:
    if isinstance(pcm, np.ndarray):
        return pcm.astype(np.float32) / (32768.0 if pcm.dtype == np.int16 else 1.0)
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def embed(pcm, ext=None) -> np.ndarray:
    """Compute L2-normalized speaker embedding for 16 kHz mono PCM16 bytes or float array."""
    a = _to_float(pcm)
    with _lock:
        e = ext or _extractor()
        s = e.create_stream()
        s.accept_waveform(SR, a)
        s.input_finished()
        v = np.array(e.compute(s), dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def load_wav16k(path: str) -> np.ndarray:
    import soundfile as sf

    a, sr = sf.read(path, dtype="float32", always_2d=True)
    a = a.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly

        a = resample_poly(a, SR, sr).astype(np.float32)
    return a


def _load_profile():
    global _profile
    profile_dir = os.environ.get("SPEAKER_PROFILE_DIR", PROFILE_DIR)
    npy_path = os.path.join(profile_dir, "owner.npy")
    json_path = os.path.join(profile_dir, "owner.json")
    try:
        mt = os.path.getmtime(npy_path)
    except OSError:
        return None
    if _profile is None or _profile[2] != mt or _profile[3] != npy_path:
        vec = np.atleast_2d(np.load(npy_path).astype(np.float32))
        vec /= np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9
        thr = DEFAULT_THRESHOLD
        try:
            with open(json_path, encoding="utf-8") as f:
                thr = float(json.load(f)["threshold"])
        except Exception:
            pass
        _profile = (vec, thr, mt, npy_path)
    return _profile


def is_owner(pcm) -> tuple[bool, float | None]:
    """Verify whether `pcm` matches the enrolled owner profile.

    Returns `(is_match, cosine_score)`. Short utterances (< 0.8 s) or missing profile
    return `(True, None)` so normal operation is never blocked when unconfigured.
    """
    n = (len(pcm) // 2) if isinstance(pcm, (bytes, bytearray, memoryview)) else len(pcm)
    if n < MIN_SEC * SR:
        return True, None
    p = _load_profile()
    if p is None:
        return True, None
    score = float(np.max(p[0] @ embed(pcm)))
    return score >= p[1], score


if __name__ == "__main__":
    import sys
    import time

    for filepath in sys.argv[1:]:
        wav = load_wav16k(filepath)
        t0 = time.time()
        ok, sc = is_owner((wav * 32767).astype(np.int16))
        print(f"{filepath}: owner={ok} score={sc} ({(time.time() - t0) * 1000:.0f} ms)")
