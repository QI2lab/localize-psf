"""Integration of real CUDA U-FISH, GPUfit, localization, exports and Typer."""

import json
from io import StringIO

import numpy as np
import pytest

from localize_psf.config import LocalizationConfig, Parameter, PreviewSettings
from localize_psf.fit_psf import gaussian3d_psf_model
from localize_psf.optical_bounds import gaussian_width_bounds
from localize_psf.psf_analysis import analyze_psf

pytestmark = [pytest.mark.gpu, pytest.mark.integration, pytest.mark.example]


def test_localization_and_cli(localization, tmp_path):
    import pyarrow.parquet as pq
    from typer.testing import CliRunner
    from ufish.utils.log import logger
    from yaozarrs import DimSpec, v05
    from yaozarrs.write.v05 import write_bioformats2raw

    spacing, origin, shape = (0.2, 0.1, 0.1), (-4, 2, -3), (41, 51, 61)
    coords = localization.get_coords(shape, spacing, origin=origin)
    model = gaussian3d_psf_model()
    centers = (
        np.asarray(origin)
        + np.array([[20, 16, 16], [21, 34, 40], [18, 35, 18], [22, 15, 42], [1, 1, 1]]) * spacing
    )
    image = np.full(shape, 4.0)
    for center in centers:
        image += model.model(coords, [100, *center[::-1], 0.14, 0.25, 4]) - 4
    # Simulated bright beads; detection, fitting and diagnostics use production code.
    data = np.random.default_rng(18).poisson(np.stack([image * i for i in (100, 125, 150, 175)]))
    data = data.reshape(2, 2, *shape)
    data[1, 0] = 0
    widths = gaussian_width_bounds(
        1.3,
        0.6,
        1.4,
        spacing,
        relative_sigma_range=(0.5, 2),
        sampling_floor_pixels=0,
        use_gpu=False,
    )
    policies = dict(LocalizationConfig().fit_parameters)
    for name, axis in (("sxy", 1), ("sz", 0)):
        policies[name] = Parameter(
            lower=float(widths["lower_sigma_zyx_um"][axis]),
            upper=float(widths["upper_sigma_zyx_um"][axis]),
            initial=float(widths["nominal_sigma_zyx_um"][axis]),
        )
    settings = LocalizationConfig(
        numerical_aperture=1.3,
        wavelength_um=0.6,
        refractive_index=1.4,
        intensity_threshold=0.5,
        voxel_size_zyx_um=spacing,
        origin_zyx_um=origin,
        fit_roi_size_um=(1.4, 1, 1),
        fit_parameters=policies,
        return_covariance=True,
        preview=PreviewSettings(axes="tczyx"),
    )
    directory = tmp_path / "localizations"
    checkpoint = directory / "centroids.parquet"
    logs = StringIO()
    logger.enable("ufish")
    sink = logger.add(logs, filter="ufish")
    try:
        localization.run_localization(
            data,
            settings.model_copy(update={"batch_axes": False, "timepoint": 0, "channel": 0}),
            output_dir=directory,
        )
    finally:
        logger.remove(sink)
    assert not logs.getvalue()
    assert checkpoint.is_file()
    partial = pq.read_table(checkpoint)
    assert json.loads(partial.schema.metadata[b"localize_psf"])["completed_volumes"] == [
        [0, 0],
    ]
    result = localization.run_localization(data, settings, output_dir=directory)
    assert result["fit_results"]["covariance_backend"] == "cuda"
    np.testing.assert_array_equal(
        result["fit_results"]["candidate_ids"], np.arange(len(result["candidate_channels"]))
    )
    for key, volume in result["volume_results"].items():
        ids = volume["candidate_ids"][result["fit_results"]["success"][volume["candidate_ids"]]]
        assert not volume["focus"]["available"] and volume["average_psf"] is None
        if key == (1, 0):
            assert len(ids) == 0
            continue
        assert len(ids) >= 4
        interior = ids[~result["fit_results"]["roi_truncated"][ids]]
        assert result["fit_results"]["covariance_valid"][interior].all()
        assert np.isfinite(result["fit_results"]["chi_sqrs"][ids]).all()
        np.testing.assert_array_equal(result["candidate_timepoints"][ids], key[0])
        np.testing.assert_array_equal(result["candidate_channels"][ids], key[1])
        fitted = result["fit_results"]["fit_params"][ids][:, (3, 2, 1)]
        assert (
            np.linalg.norm(fitted[:, None] - centers[None, :-1], axis=-1).min(axis=0) < 0.05
        ).all()
        bounds = gaussian_width_bounds(
            1.3,
            settings.wavelength_um,
            1.4,
            spacing,
            relative_sigma_range=(0.5, 2),
            sampling_floor_pixels=0,
            use_gpu=False,
        )
        for actual, name in zip(result["fit_results"]["bounds"], ("lower", "upper"), strict=True):
            expected = bounds[f"{name}_sigma_zyx_um"][[1, 0]]
            np.testing.assert_allclose(actual[ids, 4:6], np.broadcast_to(expected, (len(ids), 2)))

    saved_centroids = pq.read_table(checkpoint)
    np.testing.assert_array_equal(saved_centroids["timepoint"], result["candidate_timepoints"])
    np.testing.assert_array_equal(saved_centroids["channel"], result["candidate_channels"])
    np.testing.assert_array_equal(
        np.column_stack([saved_centroids[axis + "_px"] for axis in "zyx"]),
        result["candidate_centroids_zyx_px"],
    )
    before = checkpoint.read_bytes()
    refit = localization.run_localization(
        data, settings.model_copy(update={"fit_roi_size_um": (1.8, 1.2, 1.2)}), output_dir=directory
    )
    assert checkpoint.read_bytes() == before
    np.testing.assert_array_equal(
        refit["candidate_centroids_zyx_px"], result["candidate_centroids_zyx_px"]
    )
    assert not np.array_equal(refit["roi_bounds_zyx"], result["roi_bounds_zyx"])
    permissive = localization.run_localization(
        data[0, 0],
        settings.model_copy(
            update={"intensity_threshold": 0.0, "preview": PreviewSettings(axes="zyx")}
        ),
    )
    ids = result["volume_results"][(0, 0)]["candidate_ids"]
    assert set(map(tuple, result["candidate_centroids_zyx_px"][ids])) <= set(
        map(tuple, permissive["candidate_centroids_zyx_px"])
    )
    with pytest.raises(ValueError, match="different input"):
        localization.run_localization(data[..., :-1], settings, output_dir=directory)
    with pytest.raises(ValueError, match="U-FISH settings"):
        localization.run_localization(
            data, settings.model_copy(update={"intensity_threshold": 0.0}), output_dir=directory
        )
    with pytest.raises(ValueError, match="U-FISH settings"):
        localization.run_localization(
            data,
            settings.model_copy(
                update={"batch_axes": False, "channel": 1, "timepoint": 0, "wavelength_um": 0.7}
            ),
            output_dir=directory,
        )

    localization.save_localizations(result, directory)
    saved = pq.read_table(tmp_path / "localizations/localizations.parquet")
    for name in ("fit_params", "covariance", "center_covariance_zyx"):
        np.testing.assert_allclose(
            np.asarray(saved[name].to_pylist()), result["fit_results"][name], equal_nan=True
        )
    summary = json.loads(saved.schema.metadata[b"localize_psf"])
    assert set(summary["volumes"]) == {"t0_c0", "t0_c1", "t1_c0", "t1_c1"}

    path, output, metadata = (
        tmp_path / "beads.ome.zarr",
        tmp_path / "localization",
        tmp_path / "metadata.json",
    )
    dims = [DimSpec(name="c", size=2)] + [
        DimSpec(name=n, size=s, scale=d, unit="micrometer")
        for n, s, d in zip("zyx", shape, spacing, strict=True)
    ]
    scale = v05.Multiscale.from_dims(dims)
    scale.datasets[0].coordinateTransformations.append(
        v05.TranslationTransformation(translation=[0, *origin])
    )
    write_bioformats2raw(
        path, {"0": (v05.Image(multiscales=[scale]), [data[0]])}, writer="tensorstore"
    )
    settings.model_copy(update={"batch_axes": False, "channel": 1}).save(metadata)
    arguments = [
        str(path),
        "--metadata",
        str(metadata),
        "--output-dir",
        str(output),
        "--export-trackpy",
    ]
    open_figures = localization.plt.get_fignums()
    cli = CliRunner().invoke(localization.app, arguments)
    assert cli.exit_code == 0, (cli.output, cli.exception)
    assert "U-FISH inference" in cli.output and "Converged" in cli.output
    assert localization.plt.get_fignums() == open_figures
    saved = pq.read_table(output / "localizations.parquet")
    assert "covariance" in saved.column_names
    summary = json.loads(saved.schema.metadata[b"localize_psf"])
    assert set(summary["volumes"]) == {"t0_c1"}
    assert not summary["metadata"]["batch_axes"]
    assert summary["metadata"]["fit_roi_size_um"] == [1.4, 1, 1]
    trackpy = pq.read_table(output / "trackpy.parquet").to_pandas()
    success = np.asarray(saved["success"])
    parameters = np.asarray(saved["fit_params"].to_pylist())[success]
    assert len(trackpy) == int(success.sum())
    np.testing.assert_allclose(trackpy[["xum", "yum", "zum"]], parameters[:, 1:4])
    np.testing.assert_allclose(trackpy["signal"], parameters[:, 0])
    assert {p.name for p in output.iterdir()} == {
        "centroids.parquet",
        "localizations.parquet",
        "trackpy.parquet",
    }

    selected = localization.run_localization(
        data[0, 1], settings.model_copy(update={"preview": PreviewSettings(axes="zyx")})
    )
    diagnostics = analyze_psf(
        data[0, 1], selected["fit_results"], settings, roi_size_zyx_px=(6, 10, 10)
    )
    volume = diagnostics["volume_results"][0, 0]
    assert volume["focus"]["available"]
    assert volume["average_psf"].shape == (7, 11, 11)

    empty = localization.run_localization(
        np.zeros(shape),
        settings.model_copy(update={"preview": PreviewSettings(axes="zyx")}),
    )
    assert empty["candidate_centroids_zyx_px"].shape == (0, 3)
    assert empty["fit_results"]["fit_params"].shape == (0, 7)
    assert empty["fit_results"]["covariance"].shape == (0, 7, 7)
