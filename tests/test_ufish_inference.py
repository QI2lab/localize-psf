"""Integration tests of production U-FISH weights and real inference runtimes."""

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from localize_psf._ufish import load_ufish
from localize_psf.config import LocalizationConfig
from localize_psf.processing import Detector

pytestmark = [pytest.mark.integration, pytest.mark.example]


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    """Export the production network with reproducible weights, without downloads."""
    torch = pytest.importorskip("torch")
    from ufish.api import UFish

    directory = tmp_path_factory.mktemp("ufish-weights")
    detector = UFish(device="cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        detector.init_model()
    detector.model.eval()
    torch.save(detector.model.state_dict(), directory / "model.pth")
    # Use the upstream network itself; only the weights and image data are simulated.
    torch.onnx.export(
        detector.model,
        torch.zeros(1, 1, 32, 32),
        directory / "model.onnx",
        input_names=["input"],
        output_names=["output"],
        opset_version=11,
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        dynamo=False,
    )
    return directory


@pytest.fixture
def image():
    from localize_psf.fit_psf import gaussian3d_psf_model
    from localize_psf.localize import get_coords

    counts = gaussian3d_psf_model().model(
        get_coords((1, 32, 32), (1, 1, 1)), [5000, 16, 16, 0, 1.5, 1, 5]
    )
    return counts.astype(np.float32)


@pytest.mark.cpu
def test_onnx_cpu_matches_production_torch(weights, image):
    onnx_model = load_ufish(str(weights / "model.onnx"), "cpu")
    torch_model = load_ufish(str(weights / "model.pth"), "cpu")
    assert onnx_model.ort_session.get_providers() == ["CPUExecutionProvider"]
    prediction = onnx_model.infer(image[None])
    assert np.isfinite(prediction).all()
    np.testing.assert_allclose(prediction, torch_model.infer(image[None]), rtol=2e-5, atol=1e-5)


@pytest.mark.cpu
def test_detection_automatically_uses_cpu_without_visible_gpus(weights, image, tmp_path):
    np.save(tmp_path / "image.npy", image)
    script = """
import json
import sys
import numpy as np
import torch
from localize_psf.config import LocalizationConfig
from localize_psf.processing import Detector

assert not torch.cuda.is_available()
detector = Detector()
config = LocalizationConfig(
    fit_model="2d", ufish_weights=sys.argv[1], exclude_edge_centroids=False
)
points, enhanced = detector.detect(np.load(sys.argv[2]), config)
assert np.isfinite(enhanced).all()
assert enhanced.shape == (32, 32)
assert points.shape[1] == 3
assert detector._detector.ort_session.get_providers() == ["CPUExecutionProvider"]
print(json.dumps({"device": str(detector._detector.device)}))
detector.release()
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(weights / "model.onnx"), str(tmp_path / "image.npy")],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["device"] == "cpu"


@pytest.mark.gpu
@pytest.mark.parametrize("metadata_kind", ["legacy", "versioned", "config"])
@pytest.mark.parametrize("model_format", ["pth", "onnx"])
def test_programmatic_model_selection(
    localization, weights, image, tmp_path, metadata_kind, model_format
):
    import pyarrow.parquet as pq
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires a real CUDA device")
    config = LocalizationConfig(
        fit_model="2d",
        ufish_weights="unselected-model.onnx",
        ufish_median_filter=False,
        exclude_edge_centroids=False,
        collapse_close_priors=False,
    )
    metadata = config if metadata_kind == "config" else config.model_dump(mode="json")
    if metadata_kind == "legacy":
        metadata.pop("schema_version")
    original = metadata.model_dump(mode="json") if metadata_kind == "config" else dict(metadata)
    selected = weights / f"model.{model_format}"
    argument = selected if model_format == "onnx" else str(selected)
    result = localization.localize_ufish_prior(image, metadata, tmp_path, ufish_weights=argument)
    assert result["metadata"]["ufish_weights"] == str(selected)
    identity = json.loads(pq.read_schema(tmp_path / "centroids.parquet").metadata[b"localize_psf"])
    assert identity["ufish_weights"] == str(selected)
    assert identity["weights_sha256"] == hashlib.sha256(selected.read_bytes()).hexdigest()
    unchanged = metadata.model_dump(mode="json") if metadata_kind == "config" else metadata
    assert unchanged == original

    # Model changes through the keyword must invalidate the saved detections too.
    other_model = weights / ("model.pth" if model_format == "onnx" else "model.onnx")
    with pytest.raises(ValueError, match="different input or U-FISH settings"):
        localization.localize_ufish_prior(image, metadata, tmp_path, ufish_weights=other_model)


@pytest.mark.gpu
def test_onnx_cuda_inference_matches_cpu_on_each_device(weights, image):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires a real CUDA device")
    reference = load_ufish(str(weights / "model.onnx"), "cpu").infer(image[None])
    for index in range(torch.cuda.device_count()):
        with torch.cuda.device(index):
            model = load_ufish(str(weights / "model.onnx"), f"cuda:{index}")
            session = model.ort_session
            assert "CUDAExecutionProvider" in session.get_providers()
            assert session.get_provider_options()["CUDAExecutionProvider"]["device_id"] == str(
                index
            )
            np.testing.assert_allclose(model.infer(image[None]), reference, rtol=2e-4, atol=2e-4)


@pytest.mark.gpu
def test_onnx_cuda_initialization_failure_is_reported(weights):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires a real CUDA device")
    # Exercise ORT's real fallback with an out-of-range device, without a fake backend.
    with pytest.raises(RuntimeError, match="session fell back to CPU"):
        load_ufish(str(weights / "model.onnx"), f"cuda:{torch.cuda.device_count()}")


@pytest.mark.gpu
def test_detector_follows_current_cuda_device_and_invalidates_cache(weights, image):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires a real CUDA device")
    detector = Detector()
    config = LocalizationConfig(
        fit_model="2d", ufish_weights=str(weights / "model.onnx"), exclude_edge_centroids=False
    )
    try:
        previous = None
        for index in range(torch.cuda.device_count()):
            with torch.cuda.device(index):
                _, enhanced = detector.detect(image, config)
                model = detector._detector
                assert model is not previous
                assert model.device.index == index
                assert "CUDAExecutionProvider" in model.ort_session.get_providers()
                assert model.ort_session.get_provider_options()["CUDAExecutionProvider"][
                    "device_id"
                ] == str(index)
                _, cached = detector.detect(image, config)
                assert detector._detector is model
                np.testing.assert_array_equal(cached, enhanced)
                previous = model
    finally:
        detector.release()
