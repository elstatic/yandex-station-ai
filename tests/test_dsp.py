"""Unit tests for DSP modules: FDAF, Aec, SeamFixer, tonal_fraction, and Clean."""

import unittest

import numpy as np

from src.denoise import Clean
from src.fdaf import FDAF
from src.seam import PERIOD, SeamFixer
from src.station_io import Aec, tonal_fraction


class TestFDAF(unittest.TestCase):
    def test_cancels_linear_echo(self):
        rng = np.random.default_rng(42)
        sr = 16000
        n = sr * 3  # 3 seconds
        ref = rng.standard_normal(n) * 4000.0
        # Simulate acoustic path: 80-sample delay + exponential decay impulse response
        ir = np.zeros(240, dtype=np.float64)
        ir[80] = 0.6
        ir[95] = -0.25
        ir[120] = 0.12
        mic = np.convolve(ref, ir)[:n]

        fdaf = FDAF(B=160, P=16, mu=0.35, res=1.5, floor=0.03)
        out = fdaf.run(mic, ref)

        # Compare echo energy in the last second (after convergence)
        echo_in = float(np.mean(mic[-sr:] ** 2))
        echo_out = float(np.mean(out[-sr:] ** 2))
        erle_db = 10.0 * np.log10(echo_in / max(echo_out, 1e-9))
        self.assertGreater(erle_db, 12.0, f"Expected >12 dB echo reduction, got {erle_db:.1f} dB")

    def test_aec_wrapper_10ms_frames(self):
        aec = Aec(sr=16000, engine="fdaf")
        frame_bytes = b"\x00\x00" * 160
        out = aec.process(frame_bytes, frame_bytes)
        self.assertEqual(len(out), len(frame_bytes))


class TestSeamFixer(unittest.TestCase):
    def test_smooths_click_at_period_boundary(self):
        sr = 44100
        total = PERIOD + 4096
        t = np.arange(total, dtype=np.float32) / sr
        sig = (np.sin(2 * np.pi * 220 * t) * 8000.0).astype(np.float32)
        # Inject a sharp seam discontinuity right at PERIOD
        sig[PERIOD:] = -sig[PERIOD:]
        sig_i16 = np.clip(sig, -32768, 32767).astype("<i2")

        before_jump = int(abs(int(sig_i16[PERIOD]) - int(sig_i16[PERIOD - 1])))
        self.assertGreater(before_jump, 1000)

        fixer = SeamFixer(sr=sr)
        out_chunks = []
        raw = sig_i16.tobytes()
        step = 8192
        for i in range(0, len(raw), step):
            out_chunks.append(fixer.process(raw[i : i + step]))
        out_chunks.append(fixer.flush())

        fixed = np.frombuffer(b"".join(out_chunks), "<i2")
        self.assertEqual(len(fixed), len(sig_i16))
        self.assertEqual(fixer.fixed, 1)

        after_jump = int(np.max(np.abs(np.diff(fixed[PERIOD - 40 : PERIOD + 40].astype(np.int32)))))
        self.assertLess(after_jump, before_jump // 3)


class TestTonalFraction(unittest.TestCase):
    def test_short_audio_returns_none(self):
        pcm = np.zeros(16000 // 4, dtype="<i2").tobytes()
        self.assertIsNone(tonal_fraction(pcm, sr=16000))

    def test_voiced_vs_whisper(self):
        sr = 16000
        n = sr * 2
        t = np.arange(n, dtype=np.float64) / sr

        # Voiced speech-like harmonic complex (160 Hz fundamental + harmonics)
        voiced = (
            0.5 * np.sin(2 * np.pi * 160 * t)
            + 0.3 * np.sin(2 * np.pi * 320 * t)
            + 0.2 * np.sin(2 * np.pi * 480 * t)
        )
        voiced_pcm = np.clip(voiced * 12000, -32768, 32767).astype("<i2").tobytes()
        tf_voiced = tonal_fraction(voiced_pcm, sr=sr)
        self.assertIsNotNone(tf_voiced)
        self.assertGreater(tf_voiced, 0.7)

        # Unvoiced whisper-like white noise
        rng = np.random.default_rng(7)
        noise = rng.standard_normal(n) * 3000.0
        whisper_pcm = np.clip(noise, -32768, 32767).astype("<i2").tobytes()
        tf_whisper = tonal_fraction(whisper_pcm, sr=sr)
        self.assertIsNotNone(tf_whisper)
        self.assertLess(tf_whisper, 0.15)


class TestDenoise(unittest.TestCase):
    def test_agc_only_preserves_length_and_gates_quiet(self):
        cl = Clean(agc=True, denoise=False, quiet=100, target_rms=3000.0)

        # Quiet noise below threshold should be zeroed out
        quiet_pcm = (np.ones(320, dtype="<i2") * 20).tobytes()
        out_quiet = cl.process(quiet_pcm)
        self.assertEqual(len(out_quiet), len(quiet_pcm))
        self.assertEqual(int(np.abs(np.frombuffer(out_quiet, "<i2")).max()), 0)

        # Audible speech-like tone above quiet gate should be boosted by AGC
        t = np.arange(320, dtype=np.float64) / 16000.0
        tone = (np.sin(2 * np.pi * 300 * t) * 400.0).astype("<i2").tobytes()
        for _ in range(10):
            out_tone = cl.process(tone)
        self.assertEqual(len(out_tone), len(tone))
        rms_in = float(np.sqrt(np.mean(np.frombuffer(tone, "<i2").astype(np.float64) ** 2)))
        rms_out = float(np.sqrt(np.mean(np.frombuffer(out_tone, "<i2").astype(np.float64) ** 2)))
        self.assertGreater(rms_out, rms_in * 1.3)

    def test_rnnoise_path_preserves_length(self):
        try:
            import pyrnnoise  # noqa: F401
            import soxr  # noqa: F401
        except ImportError:
            self.skipTest("pyrnnoise/soxr not installed")
        cl = Clean(agc=True, denoise=True, quiet=50)
        t = np.arange(320, dtype=np.float64) / 16000.0
        tone = (np.sin(2 * np.pi * 440 * t) * 4000.0).astype("<i2").tobytes()
        out = cl.process(tone)
        self.assertEqual(len(out), len(tone))


if __name__ == "__main__":
    unittest.main()
