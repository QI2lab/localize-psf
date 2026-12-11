"""Load U-FISH with the package's inference runtime and CUDA libraries."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ufish.api import UFish


def load_ufish(weights: str, device: str) -> UFish:
    """Load weights on the internally selected device and validate ONNX CUDA use."""
    # U-FISH imports torch, loading its bundled libraries before session creation.
    from ufish.api import UFish

    cuda_onnx = weights.endswith(".onnx") and device.startswith("cuda")
    if cuda_onnx:
        import onnxruntime as ort

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(
                "U-FISH cannot use the available CUDA device: the installed ONNX Runtime "
                "has no CUDA execution provider. Restore the package's inference dependencies."
            )
        # On Linux, importing torch need not load every cuDNN component required by ORT.
        # ORT searches the installed NVIDIA component wheels and PyTorch's Windows DLLs.
        ort.preload_dlls()

    detector = UFish(device=device)
    if Path(weights).is_file():
        detector.load_weights(weights_path=weights)
    else:
        detector.load_weights(weights_file=weights)
    if cuda_onnx and "CUDAExecutionProvider" not in detector.ort_session.get_providers():
        raise RuntimeError(
            "U-FISH could not initialize ONNX Runtime on the available CUDA device. "
            "The session fell back to CPU; see the preceding ONNX Runtime error for "
            "the CUDA/cuDNN library or device failure."
        )
    return detector
