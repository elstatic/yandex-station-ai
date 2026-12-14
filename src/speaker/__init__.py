"""Optional speaker verification module (CAM++ ONNX via sherpa-onnx)."""

from .speaker import embed, is_owner, load_wav16k

__all__ = ["embed", "is_owner", "load_wav16k"]
