"""Numerical PSF averaging and focus-surface analysis on localized images."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from localize_psf.config import DEFAULT_PSF_ROI_SIZE_PX, LocalizationConfig
from localize_psf.fit import fit_model
from localize_psf.fit_psf import average_exp_psfs, get_psf_coords
from localize_psf.localize import get_coords
from localize_psf.rois import get_roi_size

if TYPE_CHECKING:
    from tensorstore import TensorStore

type LocalizationResult = dict[str, Any]


def _psf_diagnostics(
    data: np.ndarray | TensorStore, result: LocalizationResult, coords: tuple[np.ndarray, ...]
) -> None:
    """Add static PSF averages and focus diagnostics to localization results.

    Parameters
    ----------
    data : numpy.ndarray or tensorstore.TensorStore
        TCZYX image containing the localized static bead volumes.
    result : LocalizationResult
        Localization results to update in place using successful fits.
    coords : tuple of numpy.ndarray
        Sparse ZYX coordinate arrays in micrometers, broadcastable to a volume.

    Returns
    -------
    None
        Updates per-volume diagnostics and the odd PSF ROI size in ``result``.
    """
    metadata, fits = result["metadata"], result["fit_results"]
    metadata["psf_roi_size_px"] = get_roi_size(metadata["psf_roi_size_px"], (1, 1, 1))
    size, spacing = (
        metadata["psf_roi_size_px"],
        metadata["voxel_size_zyx_um"],
    )
    for key, volume in result["volume_results"].items():
        ids = volume["candidate_ids"]
        ids = ids[fits["success"][ids]]
        if "filter_pass" in fits:
            ids = ids[fits["filter_pass"][ids]]
        centers = fits["fit_params"][ids][:, (3, 2, 1)]

        # Fit the focus surface and retain the image projection.
        focus = _focus_diagnostics(centers)
        image = np.asarray(data[key])
        volume.update(focus=focus, image_xy=np.max(image, axis=0))

        # Average the PSFs from successful fits.
        if len(ids):
            volume["average_psf"] = average_exp_psfs(
                image,
                coords,
                centers,
                size,
                backgrounds=fits["fit_params"][ids, 6 if fits["fit_params"].shape[1] == 7 else 7],
            )
            volume["average_psf_coords_zyx_um"] = tuple(get_psf_coords(size, spacing))


def analyze_psf(
    image: np.ndarray,
    fit_results: dict[str, Any],
    config: LocalizationConfig,
    *,
    roi_size_zyx_px: tuple[int, int, int] = DEFAULT_PSF_ROI_SIZE_PX,
    origin_zyx_um: tuple[float, float, float] | None = None,
) -> LocalizationResult:
    """Average PSFs and fit the focus surface of one already-localized 3D volume.

    ``image`` is original ZYX counts. Fit parameters use the Gaussian parameter
    order and physical µm coordinates; success and optional filter_pass masks
    select accepted beads. Cropped previews supply their first-voxel origin in
    µm. ROI sizes use voxels and the existing ROI utility makes them odd.
    No detection, localization or batch processing runs here. Returned metadata,
    fit_results and volume_results are compatible with plot_calibration; the
    sole volume has local key (0, 0). Insufficient focus evidence is reported
    separately, so a PSF average can still be returned for fewer than three beads.
    """
    if config.fit_model != "3d" or image.ndim != 3 or min(image.shape) < 2:
        raise ValueError("PSF averaging and field curvature require a 3D fit volume")
    parameters = np.asarray(fit_results["fit_params"])
    accepted = np.asarray(fit_results["success"]) & fit_results.get("filter_pass", True)
    if (
        parameters.ndim != 2
        or parameters.shape[1] not in (7, 11)
        or accepted.shape != (len(parameters),)
    ):
        raise ValueError(
            "Provide native Gaussian (N,7) or tilted (N,11) parameters and matching fit masks"
        )
    if not np.any(accepted):
        raise ValueError("No successful fits pass the current fit filters")
    if not np.isfinite(parameters[accepted]).all():
        raise ValueError("Accepted fit parameters must be finite")
    origin = config.origin_zyx_um if origin_zyx_um is None else origin_zyx_um
    result = dict(
        metadata=dict(
            config.model_dump(mode="json"), origin_zyx_um=origin, psf_roi_size_px=roi_size_zyx_px
        ),
        fit_results=fit_results,
        volume_results={(0, 0): dict(candidate_ids=np.arange(len(parameters)), average_psf=None)},
    )
    coords = get_coords(image.shape, config.voxel_size_zyx_um, origin=origin)
    _psf_diagnostics(image[None, None], result, coords)
    return result


def _focus_diagnostics(centers: np.ndarray) -> dict[str, Any]:
    """Fit a focus plane followed by curvature in the plane residual.

    Parameters
    ----------
    centers : numpy.ndarray, shape (nspots, 3)
        Accepted fitted centers in ZYX order, in micrometers.

    Returns
    -------
    dict
        Availability flag and failure reason for insufficient or collinear
        centers, otherwise plane and curvature parameters, gradient magnitude
        and angle, and per-spot residuals. Coordinates and residuals use
        micrometers, angles use radians and curvature uses inverse micrometers.
    """
    output = dict(
        available=False,
        reason="At least three noncollinear accepted centers are required",
    )
    if len(centers) < 3:
        return output

    # Fit and remove the focus gradient.
    z, y, x = centers.T
    design = np.column_stack((np.ones(len(z)), x, y))
    plane, _, rank, _ = np.linalg.lstsq(design, z, rcond=None)
    if rank < 3:
        return output
    residual = z - design @ plane

    # Fit a movable curvature center to the plane residual.
    def curvature_model_fn(p: np.ndarray) -> np.ndarray:
        """Evaluate isotropic curvature at the fitted spot coordinates.

        Parameters
        ----------
        p : array_like, shape (3,)
            X and Y center coordinates in micrometers, followed by curvature
            in inverse micrometers.

        Returns
        -------
        numpy.ndarray, shape (nspots,)
            Predicted axial displacement in micrometers.
        """
        return p[2] * ((p[0] - x) ** 2 + (p[1] - y) ** 2)

    curvature = fit_model(residual, curvature_model_fn, np.array([np.mean(x), np.mean(y), 0]))
    parameters = curvature["fit_params"]
    return dict(
        available=True,
        plane_parameters=plane,
        gradient_magnitude=float(np.hypot(*plane[1:])),
        gradient_angle_rad=float(np.arctan2(plane[2], plane[1])),
        residual_after_plane_um=residual,
        curvature_parameters=parameters,
        curvature_per_um=float(parameters[2]),
        curvature_success=bool(curvature["success"]),
        residual_after_curvature_um=residual - curvature_model_fn(parameters),
    )
