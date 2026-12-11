"""Unit and integration tests of Gaussian selection and native width recovery."""

import json

import numpy as np
import pytest

from localize_psf.config import LocalizationConfig
from localize_psf.fit_psf import (
    gaussian3d_asymmetric_pixelated,
    gaussian3d_asymmetric_rotated_pixelated,
    gaussian3d_psf_model,
)
from localize_psf.localize import get_coords
from localize_psf.processing import fit_spots, gaussian_model
from localize_psf.workflow import fit_candidates, localize_ufish_prior


@pytest.mark.cpu
@pytest.mark.unit
@pytest.mark.parametrize(
    "dimensions,psf,model_type,nparams",
    [
        ("2d", "gaussian", gaussian3d_psf_model, 7),
        ("2d", "asymmetric_gaussian", gaussian3d_asymmetric_pixelated, 8),
        ("3d", "gaussian", gaussian3d_psf_model, 7),
        ("3d", "tilted_gaussian", gaussian3d_asymmetric_rotated_pixelated, 11),
    ],
)
def test_gaussian_configuration_roundtrip(tmp_path, dimensions, psf, model_type, nparams):
    config = LocalizationConfig(fit_model=dimensions, psf_model=psf)
    config.save(tmp_path / "model.json")
    restored = LocalizationConfig.load(tmp_path / "model.json")
    assert restored == config
    model = gaussian_model(restored)
    assert isinstance(model, model_type)
    assert model.nparams == nparams


@pytest.mark.cpu
@pytest.mark.unit
@pytest.mark.parametrize(
    "dimensions,psf", [("2d", "tilted_gaussian"), ("3d", "asymmetric_gaussian")]
)
def test_incompatible_gaussian_dimensions_are_rejected(dimensions, psf):
    with pytest.raises(ValueError, match="requires [23]D data"):
        LocalizationConfig(fit_model=dimensions, psf_model=psf)


@pytest.mark.cpu
@pytest.mark.unit
@pytest.mark.example
@pytest.mark.parametrize("model", ["unknown", "2d", 7])
def test_invalid_programmatic_model_is_rejected_before_opening_input(localization, model):
    with pytest.raises(ValueError, match="model must be one of"):
        localization.run_localization("unopened-image.ome.zarr", model=model)


@pytest.fixture(params=["2d_symmetric", "2d_asymmetric", "3d", "3d_tilted"])
def gaussian_scene(request):
    selection = request.param
    plane = selection.startswith("2d_")
    psf = (
        "asymmetric_gaussian"
        if selection == "2d_asymmetric"
        else "tilted_gaussian"
        if selection == "3d_tilted"
        else "gaussian"
    )
    spacing, origin = (0.2, 0.1, 0.11), (-1.7, 2.3, -4.4)
    shape = (1 if plane else 23, 41, 45)
    pixels = np.array([0 if plane else 11.1, 20.2, 22.3])
    center = np.asarray(origin) + pixels * spacing
    config = LocalizationConfig(
        fit_model="2d" if plane else "3d",
        psf_model=psf,
        psf_tilt_yz_rad=-0.17 if selection == "3d_tilted" else None,
        voxel_size_zyx_um=spacing,
        origin_zyx_um=origin,
        fit_roi_size_um=(2.2, 1.7, 1.7),
        ufish_median_filter=False,
        exclude_edge_centroids=False,
        collapse_close_priors=False,
        blend_3d=False,
        return_covariance=True,
        tolerance=1e-7,
        max_number_iterations=500,
    )
    model = gaussian_model(config)
    truth = [3000, *center[::-1]]
    if selection == "2d_asymmetric":
        truth += [0.14, 0.24, 1, 5]
    elif selection == "3d_tilted":
        truth += [0.14, 0.17, 0.36, 5, np.pi / 2, -0.17, -np.pi / 2]
    else:
        truth += [0.16, 1 if plane else 0.34, 5]
    image = model.model(get_coords(shape, spacing, origin=origin), truth).astype(np.float32)
    return selection, image, pixels[None], config, np.asarray(truth)


@pytest.mark.gpu
@pytest.mark.integration
def test_native_gaussian_models_recover_physical_parameters(gaussian_scene):
    selection, image, points, config, truth = gaussian_scene
    result = fit_spots(image, points, config)
    assert result["success"].all()
    assert result["fit_params"].shape == (1, len(truth))
    np.testing.assert_allclose(result["fit_params"][0], truth, atol=0.003, rtol=0.002)
    assert result["covariance"].shape == (1, len(truth), len(truth))
    if selection.startswith("2d_"):
        names = result["parameter_names"]
        assert result["fit_params"][0, names.index("cz")] == pytest.approx(config.origin_zyx_um[0])
        assert result["fit_params"][0, names.index("sz")] == 1
    if selection == "2d_asymmetric":
        assert result["fit_params"][0, 5] > 1.5 * result["fit_params"][0, 4]
    empty = fit_spots(image, points[:0], config)
    assert empty["fit_params"].shape == (0, len(truth))


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.example
def test_numeric_pipeline_preserves_candidate_order_across_volumes(gaussian_scene):
    _, image, _, config, truth = gaussian_scene
    data = np.broadcast_to(image, (2, 2, *image.shape))
    result = localize_ufish_prior(data, config)
    assert result["fit_params"].shape[1] == len(truth)
    assert set(zip(result["candidate_timepoints"], result["candidate_channels"], strict=True)) == {
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    }
    order = np.arange(len(result["fit_params"]))[::-1]
    refit = fit_candidates(
        data,
        result["candidate_centroids_zyx_px"][order],
        config,
        timepoints=result["candidate_timepoints"][order],
        channels=result["candidate_channels"][order],
    )
    np.testing.assert_allclose(
        refit["fit_params"], result["fit_params"][order], atol=0.003, rtol=0.002
    )
    np.testing.assert_array_equal(refit["candidate_ids"], np.arange(len(order)))


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.example
@pytest.mark.parametrize("metadata_kind", ["versioned", "config"])
def test_programmatic_gaussian_selection_and_exports(
    localization, gaussian_scene, tmp_path, metadata_kind
):
    import pyarrow.parquet as pq

    selection, image, _, config, truth = gaussian_scene
    baseline = config.model_copy(update={"fit_model": "3d", "psf_model": "gaussian"})
    metadata = baseline if metadata_kind == "config" else baseline.model_dump(mode="json")
    original = baseline.model_dump(mode="json") if metadata_kind == "config" else dict(metadata)
    result = localization.run_localization(image, metadata, tmp_path, model=selection)
    assert result["metadata"]["fit_model"] == config.fit_model
    assert result["metadata"]["psf_model"] == config.psf_model
    unchanged = metadata.model_dump(mode="json") if metadata_kind == "config" else metadata
    assert unchanged == original
    fits = result["fit_results"]
    assert len(fits["fit_params"]) > 0
    assert fits["fit_params"].shape[1] == len(truth)
    nearest = np.argmin(np.linalg.norm(fits["fit_params"][:, 1:4] - truth[1:4], axis=1))
    assert fits["success"][nearest]
    np.testing.assert_allclose(fits["fit_params"][nearest], truth, atol=0.003, rtol=0.002)
    preview = fit_spots(image, result["candidate_centroids_zyx_px"], config)
    np.testing.assert_allclose(fits["fit_params"], preview["fit_params"], rtol=0.002, atol=0.003)

    localization.save_localizations(result, tmp_path, export_trackpy=True)
    saved = pq.read_table(tmp_path / "localizations.parquet")
    assert saved["fit_params"].type.list_size == len(truth)
    assert saved["covariance"].type.list_size == len(truth)
    assert tuple(json.loads(saved.schema.metadata[b"localize_psf"])["parameter_names"]) == tuple(
        gaussian_model(config).parameter_names
    )
    rows, geometry = localization.read_localizations(tmp_path)
    assert geometry["psf_model"] == config.psf_model
    assert np.isfinite(rows[["size_x", "size_y", "size_z"]]).all().all()
    trackpy = pq.read_table(tmp_path / "trackpy.parquet").to_pandas()
    expected = rows[rows.success]
    np.testing.assert_allclose(
        trackpy[["size_x", "size_y", "size_z"]], expected[["size_x", "size_y", "size_z"]]
    )
    if selection == "2d_asymmetric":
        xy_um = rows[["size_x", "size_y"]].to_numpy() * config.voxel_size_zyx_um[2:0:-1]
        np.testing.assert_allclose(xy_um[nearest], truth[4:6], atol=0.003, rtol=0.002)


@pytest.mark.gpu
@pytest.mark.integration
@pytest.mark.example
def test_switching_2d_symmetry_reuses_centroid_checkpoint(localization, tmp_path):
    spacing = (0.2, 0.1, 0.1)
    coordinates = get_coords((1, 41, 41), spacing)
    image = gaussian3d_asymmetric_pixelated().model(coordinates, [3000, 2, 2, 0, 0.14, 0.24, 1, 5])
    config = LocalizationConfig(
        voxel_size_zyx_um=spacing, ufish_median_filter=False, exclude_edge_centroids=False
    )
    symmetric = localization.run_localization(image, config, tmp_path, model="2d_symmetric")
    before = (tmp_path / "centroids.parquet").read_bytes()
    asymmetric = localization.run_localization(image, config, tmp_path, model="2d_asymmetric")
    assert (tmp_path / "centroids.parquet").read_bytes() == before
    assert symmetric["fit_results"]["fit_params"].shape[1] == 7
    assert asymmetric["fit_results"]["fit_params"].shape[1] == 8
    np.testing.assert_array_equal(
        symmetric["candidate_centroids_zyx_px"], asymmetric["candidate_centroids_zyx_px"]
    )
