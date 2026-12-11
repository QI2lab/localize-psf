"""Batched U-FISH detection and Gaussian localization on numerical image data.

File reading, JSON, cropping, persistence and visualization belong to the caller.
Images have ZYX or TCZYX axes; returned positions use the supplied calibration.
"""

from __future__ import annotations

from os import PathLike, fspath
from typing import TYPE_CHECKING

import numpy as np

from localize_psf.batch_fitting import _accumulate_fit_batch
from localize_psf.config import GaussianModel, LocalizationConfig
from localize_psf.processing import Detector, FitResults, calibrate_tilt, fit_spots

if TYPE_CHECKING:
    from tensorstore import TensorStore


def _as_batch(data: np.ndarray | TensorStore) -> np.ndarray | TensorStore:
    """Add singleton T/C/Z axes without reading image values."""
    if isinstance(data, (str, PathLike)):
        raise TypeError("Pass image data; file reading belongs to the caller")
    if data.ndim in (2, 3):
        data = data[(None,) * (5 - data.ndim)]
    if data.ndim != 5:
        raise ValueError(
            "Pass YX, ZYX or TCZYX data; resolve other axis orders before localization"
        )
    return data


def _override_parameters(
    config: LocalizationConfig,
    ufish_weights: str | PathLike[str] | None,
    model: GaussianModel | None,
) -> LocalizationConfig:
    """Apply explicit model choices to a copy of the validated parameters."""
    if ufish_weights is None and model is None:
        return config
    values = config.model_dump()
    if ufish_weights is not None:
        values["ufish_weights"] = fspath(ufish_weights)
    match model:
        case None:
            pass
        case "2d_symmetric":
            values.update(fit_model="2d", psf_model="gaussian")
        case "2d_asymmetric":
            values.update(fit_model="2d", psf_model="asymmetric_gaussian")
        case "3d":
            values.update(fit_model="3d", psf_model="gaussian")
        case "3d_tilted":
            values.update(fit_model="3d", psf_model="tilted_gaussian")
        case _:
            raise ValueError("model must be one of: 2d_symmetric, 2d_asymmetric, 3d, 3d_tilted")
    return LocalizationConfig.model_validate(values)


def detect_candidates(
    data: np.ndarray | TensorStore, config: LocalizationConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ZYX pixel centroids and their integer timepoint/channel arrays.

    U-FISH reads one volume at a time, or one XY plane for a 2D model. Its
    inference batch size comes from config. The model is released before return.
    """
    from ufish.utils.log import logger

    data = _as_batch(data)
    if config.fit_model == "3d" and data.shape[2] < 2:
        raise ValueError("3D fitting requires a Z stack; select 2D for an XY image")
    logger.disable("ufish")
    detector = Detector()
    positions, timepoints, channels = [], [], []
    try:
        for t, c in np.ndindex(data.shape[:2]):
            planes = range(data.shape[2]) if config.fit_model == "2d" else (None,)
            for z in planes:
                image = data[t, c] if z is None else data[t, c, z : z + 1]
                image = np.asarray(image)
                if not np.isfinite(image).all() or (
                    config.estimator == "MLE" and np.any(image < 0)
                ):
                    raise ValueError(
                        "Localization requires finite counts; Poisson MLE requires nonnegative counts"
                    )
                points, _ = detector.detect(image, config, cache=False)
                if z is not None:
                    points[:, 0] += z
                positions.append(points)
                timepoints.append(np.full(len(points), t, dtype=int))
                channels.append(np.full(len(points), c, dtype=int))
    finally:
        detector.release()
    return np.concatenate(positions), np.concatenate(timepoints), np.concatenate(channels)


def fit_candidates(
    data: np.ndarray | TensorStore,
    positions_zyx_px: np.ndarray,
    config: LocalizationConfig,
    *,
    timepoints: np.ndarray | None = None,
    channels: np.ndarray | None = None,
) -> FitResults:
    """Fit candidates with the same production fitter used by plugin previews.

    Positions are (N,3) ZYX pixels. Optional integer (N,) T/C arrays identify
    their source volumes; omitted arrays select volume (0,0). Original candidate
    order is retained. Each 2D plane is fitted separately. Tilted 3D fits share
    one calibrated YZ angle per channel. Positions and widths in the fit result
    use micrometers; ROI bounds remain input-image pixels.
    """
    data = _as_batch(data)
    points = np.asarray(positions_zyx_px, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("Candidate coordinates must be finite (N,3) ZYX pixels")
    if np.any(points < 0) or np.any(points >= data.shape[-3:]):
        raise ValueError("Candidate coordinates must lie inside the image")
    times = np.zeros(len(points), dtype=int) if timepoints is None else np.asarray(timepoints)
    channels = np.zeros(len(points), dtype=int) if channels is None else np.asarray(channels)
    for indices, size in zip((times, channels), data.shape[:2], strict=True):
        if indices.shape != (len(points),) or indices.dtype.kind not in "iu":
            raise ValueError("Timepoint and channel indices must be integer (N,) arrays")
        if np.any(indices < 0) or np.any(indices >= size):
            raise ValueError("Candidate timepoint or channel is outside the image")

    tilts = np.full(data.shape[1], config.psf_tilt_yz_rad, dtype=float)
    if config.psf_model == "tilted_gaussian" and config.psf_tilt_yz_rad is None:
        for channel in np.unique(channels):
            for timepoint in np.unique(times[channels == channel]):
                selected = (times == timepoint) & (channels == channel)
                if selected.sum() < 3:
                    continue
                angle = calibrate_tilt(
                    np.asarray(data[timepoint, channel]), points[selected], config
                )
                if angle is not None:
                    tilts[channel] = angle
                    break
            if np.isnan(tilts[channel]):
                raise ValueError(
                    "Automatic tilt calibration needs three isolated, fully supported spots"
                )

    groups = np.column_stack((times, channels))
    if config.fit_model == "2d":
        if np.any(points[:, 0] != np.rint(points[:, 0])):
            raise ValueError("2D candidates must identify an integer Z plane")
        groups = np.column_stack((groups, points[:, 0].astype(int)))
    complete = None
    for key in np.unique(groups, axis=0):
        selected = np.flatnonzero(np.all(groups == key, axis=1))
        image = data[key[0], key[1]]
        local_points = points[selected].copy()
        origin = np.asarray(config.origin_zyx_um)
        z = int(key[2]) if config.fit_model == "2d" else 0
        if config.fit_model == "2d":
            image = image[z : z + 1]
            local_points[:, 0] -= z
            origin = origin + np.array([z, 0, 0]) * config.voxel_size_zyx_um
        parameters = config
        if config.psf_model == "tilted_gaussian":
            parameters = config.model_copy(update={"psf_tilt_yz_rad": float(tilts[key[1]])})
        batch = fit_spots(image, local_points, parameters, origin_zyx_um=tuple(origin))
        batch["roi_bounds_zyx"][:, :2] += z
        batch["psf_tilt_yz_rad"] = np.full(len(selected), batch["psf_tilt_yz_rad"], dtype=float)
        complete = _accumulate_fit_batch(complete, batch, selected, len(points))
    if complete is None:
        complete = fit_spots(data[0, 0], points, config)
        complete["psf_tilt_yz_rad"] = np.empty(0)
    complete.update(
        candidate_centroids_zyx_px=points,
        candidate_centroids_zyx_um=np.asarray(config.origin_zyx_um)
        + points * config.voxel_size_zyx_um,
        candidate_timepoints=times,
        candidate_channels=channels,
        config=config,
    )
    return complete


def localize_ufish_prior(
    data: np.ndarray | TensorStore,
    config: LocalizationConfig | None = None,
    *,
    ufish_weights: str | PathLike[str] | None = None,
    model: GaussianModel | None = None,
) -> FitResults:
    """Run batched U-FISH detection, then localize its candidates on original counts.

    Parameters
    ----------
    data : numpy.ndarray or tensorstore.TensorStore
        YX, ZYX or TCZYX counts, already selected and cropped by the caller.
    config : LocalizationConfig, optional
        Validated detection/fitting parameters and input first-voxel calibration.
        Omitted parameters use LocalizationConfig defaults. File paths and JSON
        belong to the plugin or batch adapter.
    ufish_weights : str or os.PathLike, optional
        Override the detection checkpoint without changing config. The default is
        ``finetune_models/v1.0.1-suntag_model.pth``. U-FISH also accepts its generic
        model ``v1.0-alldata-ufish_c32.onnx`` and SunTag ONNX checkpoint
        ``finetune_models/v1.0.1-suntag_model.onnx``, or a local .pth/.onnx file.
    model : {'2d_symmetric', '2d_asymmetric', '3d', '3d_tilted'}, optional
        Override the Gaussian model; default is config's model, or 3D. Symmetric
        2D shares X/Y width; asymmetric 2D fits separate widths. Both fit each XY
        plane independently. 3D shares XY width; tilted 3D fits three principal
        widths with a shared calibrated YZ angle per channel.

    Returns
    -------
    dict
        Flat production fit arrays, candidate coordinates and T/C indices, ROI
        bounds, and the resolved config. Candidate order and failed fits remain
        available; ``filter_pass`` selects accepted fits.
    """
    if config is None:
        config = LocalizationConfig()
    if not isinstance(config, LocalizationConfig):
        raise TypeError("Pass LocalizationConfig; load JSON in the caller")
    config = _override_parameters(config, ufish_weights, model)
    positions, times, channels = detect_candidates(data, config)
    return fit_candidates(data, positions, config, timepoints=times, channels=channels)
