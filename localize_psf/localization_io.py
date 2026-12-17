"""File, JSON, checkpoint, export and plotting adapters for localization.

Numerical detection, fitting and PSF analysis live in workflow, processing and
psf_analysis. This module does not implement localization algorithms.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from os import PathLike, fsync
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
import typer

from localize_psf.config import (
    GaussianModel,
    LocalizationConfig,
)
from localize_psf.localize import (
    get_coords,
    plot_bead_locations,
)
from localize_psf.processing import (
    Detector,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from pandas import DataFrame
    from pyarrow import RecordBatchReader, Table
    from tensorstore import TensorStore
    from yaozarrs import ZarrGroup, v05
    from yaozarrs.v05 import Multiscale

_TRACKPY_SOURCE_COLUMNS = (
    "fit_params",
    "center_covariance_zyx",
    "success",
    "filter_pass",
    "covariance_valid",
    "roi_truncated",
    "candidate_timepoints",
    "candidate_channels",
)

_MICROMETERS_PER_UNIT = {
    "meter": 1e6,
    "m": 1e6,
    "centimeter": 1e4,
    "cm": 1e4,
    "millimeter": 1e3,
    "mm": 1e3,
    "micrometer": 1,
    "um": 1,
    "µm": 1,
    "nanometer": 1e-3,
    "nm": 1e-3,
    "picometer": 1e-6,
    "pm": 1e-6,
}


# Batch results follow the production fitter's dictionary convention.
type LocalizationResult = dict[str, Any]


def _spatial_metadata(multiscale: Multiscale, calibration: Mapping | None = None) -> dict[str, Any]:
    """Convert OME-Zarr spatial transforms to micrometers.

    Parameters
    ----------
    multiscale : yaozarrs.v05.Multiscale
        Image axes and transforms, with the highest-resolution dataset first.
    calibration : Mapping, optional
        Explicit ZYX voxel sizes and first-voxel origins in µm. Both values
        override stored calibration; they are required if source units are absent.

    Returns
    -------
    dict
        Stored axis order and ZYX voxel sizes and origins in micrometers, under
        ``axes``, ``voxel_size_zyx_um`` and ``origin_zyx_um``.

    Notes
    -----
    yaozarrs normalizes dataset/image transform composition. This adapter only
    selects spatial axes and converts their units to the fitter's micrometers.
    """
    names = [axis.name for axis in multiscale.axes]
    if calibration and all(name in calibration for name in ("voxel_size_zyx_um", "origin_zyx_um")):
        return dict(
            axes="".join(names),
            voxel_size_zyx_um=calibration["voxel_size_zyx_um"],
            origin_zyx_um=calibration["origin_zyx_um"],
        )
    indices = [names.index(name) if name in names else None for name in "zyx"]
    if any(multiscale.axes[i].unit not in _MICROMETERS_PER_UNIT for i in indices if i is not None):
        raise ValueError(
            "Source spatial units require explicit voxel sizes and origins in micrometers"
        )
    scale, origin = ome_zarr_image_transform(multiscale)
    factors = [
        _MICROMETERS_PER_UNIT[multiscale.axes[i].unit] if i is not None else 1 for i in indices
    ]
    return dict(
        axes="".join(names),
        voxel_size_zyx_um=np.array([scale[i] if i is not None else 1 for i in indices]) * factors,
        origin_zyx_um=np.array([origin[i] if i is not None else 0 for i in indices]) * factors,
    )


def ome_zarr_image_transform(multiscale: Multiscale) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the highest-resolution scale and origin in the stored axis units."""
    from yaozarrs import convert_version

    # yaozarrs folds image-level transforms into its native dataset models.
    dataset = convert_version(convert_version(multiscale, "0.6"), "0.5").datasets[0]
    translation = dataset.translation_transform
    return tuple(dataset.scale_transform.scale), (
        tuple(translation.translation) if translation is not None else (0.0,) * multiscale.ndim
    )


def ome_zarr_image_paths(source: str) -> list[str]:
    """Resolve an OME-Zarr root to image groups in stored series order.

    A standalone image returns its own path; a Bio-Formats/qi2lab collection
    returns its image-group paths, using yaozarrs metadata discovery without
    requiring OME-XML. Paths are image groups, never resolution arrays: readers
    select the first (highest-resolution) dataset declared by OME multiscales.
    Only metadata is read. Local paths and remote URIs retain their source root.
    """
    from yaozarrs import bioformats2raw_series, convert_version, open_group, v05

    group = open_group(source)
    image = group.ome_metadata()
    if image is not None:
        image = convert_version(image, "0.5")
        if isinstance(image, v05.Bf2Raw):
            return [
                f"{source.rstrip('/')}/{path}" if "://" in source else str(Path(source) / path)
                for path in bioformats2raw_series(group)
            ]
        if isinstance(image, v05.Image) and len(image.multiscales) == 1:
            return [source]
    raise ValueError("Input must identify an OME-Zarr image or bioformats2raw collection")


def open_ome_zarr_group(source: str) -> tuple[ZarrGroup, v05.Image]:
    """Open one image group with yaozarrs and normalize its OME metadata to v0.5."""
    from yaozarrs import convert_version, open_group, v05

    group = open_group(source)
    image = convert_version(group.ome_metadata(), "0.5")
    if not isinstance(image, v05.Image) or len(image.multiscales) != 1:
        raise ValueError("Input must identify a single OME-Zarr image group")
    return group, image


@dataclass(frozen=True)
class ImagePosition:
    """One source image, optionally selected by TIFF series and leading P/R index."""

    uri: str
    series: int | None = None
    position: int | None = None


class _LazyTiffArray:
    """Apply basic NumPy indexing and transpose lazily to a Zarr-backed TIFF."""

    def __init__(
        self,
        array: Any,
        base_indices: tuple[int | slice, ...] | None = None,
        view_axes: tuple[int | None, ...] | None = None,
    ) -> None:
        self.array = array
        self.base_indices = base_indices or (slice(None),) * array.ndim
        self.view_axes = view_axes or tuple(range(array.ndim))
        shape = []
        for axis in self.view_axes:
            if axis is None:
                shape.append(1)
            else:
                selection = self.base_indices[axis]
                if isinstance(selection, slice):
                    shape.append(len(range(*selection.indices(array.shape[axis]))))
        self.shape = tuple(shape)
        self.ndim = len(shape)
        self.size = int(np.prod(shape))
        self.dtype = array.dtype

    def __getitem__(self, key: Any) -> _LazyTiffArray:
        keys = key if isinstance(key, tuple) else (key,)
        ellipses = [index for index, value in enumerate(keys) if value is Ellipsis]
        if len(ellipses) > 1:
            raise IndexError("An index can only have a single ellipsis")
        consumed = sum(value is not None and value is not Ellipsis for value in keys)
        if ellipses:
            index = ellipses[0]
            keys = keys[:index] + (slice(None),) * (self.ndim - consumed) + keys[index + 1 :]
        else:
            keys += (slice(None),) * (self.ndim - consumed)
        if sum(value is not None for value in keys) != self.ndim:
            raise IndexError("Too many indices for TIFF array")

        base_indices = list(self.base_indices)
        view_axes = []
        view_index = 0
        for value in keys:
            if isinstance(value, np.integer):
                value = int(value)
            if value is None:
                view_axes.append(None)
                continue
            axis = self.view_axes[view_index]
            view_index += 1
            if axis is None:
                if isinstance(value, int):
                    if value not in (0, -1):
                        raise IndexError("Index out of bounds for inserted axis")
                elif isinstance(value, slice) and len(range(*value.indices(1))) == 1:
                    view_axes.append(None)
                else:
                    raise IndexError("Unsupported selection for inserted axis")
                continue

            parent = base_indices[axis]
            if isinstance(value, int):
                start, stop, step = parent.indices(self.array.shape[axis])
                size = len(range(start, stop, step))
                selected = value + size if value < 0 else value
                if not 0 <= selected < size:
                    raise IndexError("TIFF array index out of bounds")
                base_indices[axis] = start + selected * step
                continue
            if not isinstance(value, slice) or not isinstance(parent, slice):
                raise IndexError("Only basic integer and slice indexing is supported")
            start, stop, step = parent.indices(self.array.shape[axis])
            child_start, child_stop, child_step = value.indices(len(range(start, stop, step)))
            base_indices[axis] = slice(
                start + child_start * step,
                start + child_stop * step,
                step * child_step,
            )
            view_axes.append(axis)
        return _LazyTiffArray(self.array, tuple(base_indices), tuple(view_axes))

    def transpose(self, axes: tuple[int, ...] | None = None) -> _LazyTiffArray:
        if axes is None:
            axes = tuple(reversed(range(self.ndim)))
        axes = tuple(axis % self.ndim for axis in axes)
        if sorted(axes) != list(range(self.ndim)):
            raise ValueError("Transpose axes must be a permutation")
        return _LazyTiffArray(
            self.array,
            self.base_indices,
            tuple(self.view_axes[index] for index in axes),
        )

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        result = np.asarray(self.array[self.base_indices], dtype=dtype)
        source_axes = [
            index for index, selection in enumerate(self.base_indices) if not isinstance(selection, int)
        ]
        permutation = [source_axes.index(axis) for axis in self.view_axes if axis is not None]
        if permutation != list(range(len(permutation))):
            result = result.transpose(permutation)
        for index, axis in enumerate(self.view_axes):
            if axis is None:
                result = np.expand_dims(result, axis=index)
        return result.copy() if copy else result


def ome_image_positions(source: str) -> list[ImagePosition]:
    """Enumerate Bio-Formats image groups or TIFF positions without reading pixels."""
    if not source.lower().endswith((".tif", ".tiff")):
        return [ImagePosition(uri) for uri in ome_zarr_image_paths(source)]

    import tifffile

    with tifffile.TiffFile(source) as stored:
        if not stored.is_ome:
            raise ValueError("Input must be OME-TIFF")
        positions = []
        for index, series in enumerate(stored.series):
            if series.axes.startswith(("P", "R")):
                positions.extend(ImagePosition(source, index, p) for p in range(series.shape[0]))
            else:
                positions.append(ImagePosition(source, index))
    return positions


def position_output_dir(root: Path, index: int) -> Path:
    """Name a batch subfolder by the zero-based position in stored order."""
    return root / f"position_{index:03d}"


def open_image(
    source: str,
    calibration: Mapping | None = None,
    *,
    series: int | None = None,
    position: int | None = None,
) -> tuple[np.ndarray | TensorStore, dict[str, Any]]:
    """Open the highest-resolution image while preserving its stored axis order.

    Parameters
    ----------
    source : str
        OME-Zarr store root/image group path or URI, or local OME-TIFF filename.
        Single-image collections are resolved automatically; resolution paths
        are selected from OME multiscales metadata.
    calibration : Mapping, optional
        Explicit ``voxel_size_zyx_um`` and ``origin_zyx_um`` in micrometers.
    series : int, optional
        Zero-based OME-TIFF image/position. Required for multi-image TIFFs.
    position : int, optional
        Zero-based index within an OME-TIFF series with a leading P or R dimension.

    Returns
    -------
    data : tensorstore.TensorStore, zarr.Array, or numpy.ndarray
        OME-Zarr remains a lazy yaozarrs/TensorStore view with no pixel reads.
        OME-TIFF remains a lazy tifffile/Zarr view; only requested slices decode.
    metadata : dict
        Axes, ZYX calibration in µm, source metadata and stored channel names.

    Raises
    ------
    ValueError
        If the input is ambiguous, not an OME image, or its calibration cannot
        be represented by the fitter's axis-aligned coordinate system.
    """
    if not source.lower().endswith((".tif", ".tiff")):
        if series is not None or position is not None:
            raise ValueError("Select OME-Zarr positions by image group path")
        paths = ome_zarr_image_paths(source)
        if len(paths) != 1:
            raise ValueError(f"Collection has {len(paths)} images; pass an image group path")
        group, image = open_ome_zarr_group(paths[0])
        multiscale = image.multiscales[0]
        metadata = _spatial_metadata(multiscale, calibration)
        metadata["source_metadata"] = image.model_dump(mode="json", by_alias=True)
        metadata["channel_names"] = [c.label for c in image.omero.channels] if image.omero else []
        for name in ("numerical_aperture", "wavelength_um"):
            if name in group.attrs:
                metadata[name] = group.attrs[name]
        return group[multiscale.datasets[0].path].to_tensorstore(), metadata

    levels, metadata = open_ome_tiff(source, series=series, position=position)
    return levels[0], metadata


def open_ome_tiff(
    source: str, *, series: int | None = None, position: int | None = None, pyramid: bool = False
) -> tuple[list[Any], dict[str, Any]]:
    """Read one OME-TIFF position and its stored calibration with tifffile.

    Return lazy Zarr arrays from highest resolution to lowest. Read only the
    highest resolution by default. Position selection remains lazy, and axes
    contain the selected image dimensions after removing any leading P/R index.
    Present physical size tags identify the spatial axes with stored calibration.
    """
    import tifffile

    # tifffile owns OME XML parsing, series axes, pyramid levels and decoding.
    with tifffile.TiffFile(source) as stored:
        if not stored.is_ome:
            raise ValueError("Input must be OME-TIFF")
        if series is None and len(stored.series) != 1:
            raise ValueError(f"OME-TIFF has {len(stored.series)} images; select series=position")
        index = 0 if series is None else series
        if type(index) is not int or not 0 <= index < len(stored.series):
            raise ValueError("Selected OME-TIFF series is outside the file")
        levels = stored.series[index].levels
        selected = levels[0]
        axes = selected.axes.lower()
        position_axis = axes.startswith(("p", "r"))
        r_axis = axes.startswith("r")
        if position_axis:
            if position is None and selected.shape[0] == 1:
                position = 0
            if type(position) is not int or not 0 <= position < selected.shape[0]:
                raise ValueError("Select a valid position in the leading OME-TIFF position axis")
            axes = axes[1:]
        elif position is not None:
            raise ValueError("Position selection requires a leading OME-TIFF position axis")
        from xml.etree import ElementTree

        ome_element = ElementTree.fromstring(stored.ome_metadata)
        image_elements = [child for child in ome_element if child.tag.endswith("Image")]
        image_index = position if r_axis and len(image_elements) == selected.shape[0] else index
        image_element = image_elements[image_index]
        pixels_element = next(
            child for child in image_element if child.tag.endswith("Pixels")
        )
        pixels = dict(pixels_element.attrib)
        channel_metadata = [
            dict(child.attrib) for child in pixels_element if child.tag.endswith("Channel")
        ]
        planes = [
            dict(child.attrib) for child in pixels_element if child.tag.endswith("Plane")
        ]
        spacing = np.array(
            [
                float(pixels.get("PhysicalSize" + a, 1))
                * _MICROMETERS_PER_UNIT[pixels.get("PhysicalSize" + a + "Unit", "µm")]
                for a in "ZYX"
            ]
        )
        origin = np.zeros(3)
        if position is not None and planes and not r_axis:
            # The OME T/C/Z indices precede tifffile's modulo-axis expansion.
            # Each leading P index occupies a contiguous block of image planes.
            order = pixels["DimensionOrder"][2:][::-1]
            sizes = [int(pixels["Size" + axis]) for axis in order]
            planes_per_position = int(np.prod(sizes)) // selected.shape[0]
            planes = [
                plane
                for plane in planes
                if np.ravel_multi_index([int(plane["The" + a]) for a in order], sizes)
                // planes_per_position
                == position
            ]
        for i, axis in enumerate("ZYX"):
            translations = [
                float(p["Position" + axis])
                * _MICROMETERS_PER_UNIT[p.get("Position" + axis + "Unit", "µm")]
                - (int(p.get("TheZ", 0)) * spacing[0] if axis == "Z" and "z" in axes else 0)
                for p in planes
                if "Position" + axis in p
            ]
            if translations:
                if not np.allclose(translations, translations[0]):
                    raise ValueError("Changing OME-TIFF plane translations require resampling")
                origin[i] = translations[0]
        metadata = dict(
            axes=axes,
            series=index,
            voxel_size_zyx_um=spacing,
            origin_zyx_um=origin,
            calibrated_axes="".join(a for a in "zyx" if "PhysicalSize" + a.upper() in pixels),
            source_metadata={
                "OME": {
                    "Image": {
                        **image_element.attrib,
                        "Pixels": {**pixels, "Channel": channel_metadata},
                    }
                }
            },
            channel_names=[c.get("Name", c.get("ID")) for c in channel_metadata],
        )
        if "TimeIncrement" in pixels:
            metadata["time_scale"] = float(pixels["TimeIncrement"])
            metadata["time_unit"] = pixels.get("TimeIncrementUnit", "s")
        import zarr

        store = zarr.open(stored.series[index].aszarr(), mode="r")
        if isinstance(store, zarr.Group):
            arrays = [store[key] for key in store.array_keys()]
            data = [next(array for array in arrays if array.shape == level.shape) for level in levels]
        else:
            data = [store]
        if not pyramid:
            data = data[:1]
        data = [_LazyTiffArray(level) for level in data]
        if position is not None:
            metadata["position"] = position
            data = [level[position] for level in data]
        return data, metadata


def prepare_volume(
    data: np.ndarray | TensorStore, config: LocalizationConfig
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Read the configured preview crop as original float32 ZYX counts.

    ``data`` is a NumPy array or lazy TensorStore in ``config.preview.axes``
    order. Preview settings select T/C, crop and, for 2D, one XY plane.
    Only that selection is materialized; no projection is performed.

    Return the image and its crop-first-voxel ZYX origin in µm, applying the
    crop offset once. Spacing remains in config. Incompatible selections,
    geometry or counts raise ValueError; Poisson MLE requires nonnegative counts.
    """
    settings = config.preview
    if len(settings.axes) != data.ndim:
        raise ValueError("Select an image with an explicit, matching axis order")
    crop = np.asarray(settings.crop_zyx_px).reshape(3, 2).copy()
    if config.fit_model == "2d":
        crop[0] = (settings.z_plane, settings.z_plane + 1) if "z" in settings.axes else (0, 1)
    elif "z" not in settings.axes or data.shape[settings.axes.index("z")] < 2:
        raise ValueError("3D fitting requires a Z stack; select 2D for an XY image")
    indices: list[int | slice] = []
    for axis, size in zip(settings.axes, data.shape, strict=True):
        if axis in "tc":
            index = settings.timepoint if axis == "t" else settings.channel
            if index >= size:
                raise ValueError(f"Selected {axis} index is outside the image")
            indices.append(index)
        else:
            start, stop = crop["zyx".index(axis)]
            if stop > size:
                raise ValueError(f"Preview crop exceeds the {axis} dimension ({size})")
            indices.append(slice(int(start), int(stop)))
    selected = data[tuple(indices)]
    spatial_axes = "".join(a for a in settings.axes if a not in "tc")
    selected = selected.transpose(tuple(spatial_axes.index(a) for a in "zyx" if a in spatial_axes))
    image = np.asarray(selected, dtype=np.float32)
    if "z" not in spatial_axes:
        image = image[None]
    if not np.isfinite(image).all():
        raise ValueError("Preview data must contain only finite counts")
    if config.estimator == "MLE" and np.any(image < 0):
        raise ValueError("Poisson MLE requires nonnegative photon/electron counts")
    if min(image.shape[1:]) < 3:
        raise ValueError("Preview must contain at least three pixels along X and Y")
    origin = np.asarray(config.origin_zyx_um) + crop[:, 0] * config.voxel_size_zyx_um
    return image, tuple(origin)


def _prepare_data(
    data: np.ndarray | TensorStore, metadata: dict[str, Any]
) -> tuple[np.ndarray | TensorStore, tuple[tuple[int, int], ...]]:
    """Create a cropped, zero-origin TCZYX view and select volume indices.

    Parameters
    ----------
    data : numpy.ndarray or tensorstore.TensorStore
        Image with ZYX spatial axes and optional time and channel axes.
    metadata : dict
        Axis order, batching and PSF diagnostic flags, and optional timepoint
        and channel selectors, plus optional half-open source ZYX crop bounds.
        Updated in place with the resolved input axes. Physical source geometry
        is retained; the caller must account for the crop's pixel offset.

    Returns
    -------
    data : numpy.ndarray or tensorstore.TensorStore
        TCZYX view without reading image values.
    keys : tuple of tuple of int
        Selected ``(timepoint, channel)`` indices in processing order.

    Raises
    ------
    ValueError
        If axes or selectors are incompatible, or PSF diagnostics are requested
        for time-lapse input.
    """
    axes = metadata.get("axes") or {2: "yx", 3: "zyx", 5: "tczyx"}.get(data.ndim)
    if axes is None:
        raise ValueError("4D array input requires axes='tzyx' or 'czyx'")
    axes = axes.lower()
    if (
        len(axes) != data.ndim
        or len(set(axes)) != len(axes)
        or not set("yx") <= set(axes)
        or not set(axes) <= set("tczyx")
    ):
        raise ValueError("axes must describe unique t/c/z/y/x dimensions including ZYX")
    metadata["axes"] = axes

    # Select the timepoints and channels to process.
    selections = []
    for axis, label in zip("tc", ("timepoint", "channel"), strict=True):
        selected = metadata.get(label)
        size = data.shape[axes.index(axis)] if axis in axes else 1
        if axis == "t" and size > 1 and metadata["psf_diagnostics"]:
            raise ValueError("PSF calibration is not supported for time-lapse data")
        if axis not in axes:
            if selected not in (None, 0):
                raise ValueError(f"A nonzero {label} requires that axis in the input")
            selections.append((0,))
        elif metadata["batch_axes"]:
            if selected is not None and metadata.get("schema_version") != 1:
                raise ValueError(f"Set batch_axes=False to select a {label}")
            selections.append(range(size))
        else:
            if selected is None:
                raise ValueError(f"batch_axes=False requires an explicit {label}")
            if not isinstance(selected, int) or selected < 0 or selected >= size:
                raise ValueError(f"Selected {label} is outside the input")
            selections.append((selected,))

    # Create a lazy TCZYX view.
    for axis in "zct":
        if axis not in axes:
            data, axes = data[None], axis + axes
    data = data.transpose(tuple(axes.index(axis) for axis in "tczyx"))
    if metadata.get("crop_zyx_px") is not None:
        bounds = LocalizationConfig.model_validate_json(
            json.dumps({"crop_zyx_px": metadata["crop_zyx_px"]})
        ).crop_zyx_px
        assert bounds is not None
        crop = np.asarray(bounds).reshape(3, 2)
        if np.any(crop[:, 1] > data.shape[-3:]):
            raise ValueError("Batch crop exceeds the input ZYX dimensions")
        data = data[:, :, *(slice(start, stop) for start, stop in crop)]
        import tensorstore as ts

        if isinstance(data, ts.TensorStore):
            data = data[ts.d[:].translate_to[0]]
    return data, tuple(product(*selections))


def _write_parquet(reader: RecordBatchReader, path: Path) -> None:
    """Write a complete Parquet file before atomically replacing the target.

    Parameters
    ----------
    reader : pyarrow.RecordBatchReader
        Record batches and schema to write. Batches are consumed in order.
    path : pathlib.Path
        Destination file, replaced after the temporary file is flushed.

    Returns
    -------
    None
        Writes the Parquet file at ``path``.
    """
    import pyarrow.parquet as pq

    temporary = path.with_name("." + path.name + ".tmp")
    with temporary.open("wb") as stream:
        with pq.ParquetWriter(stream, reader.schema) as writer:
            for batch in reader:
                writer.write_batch(batch)
        stream.flush()
        fsync(stream.fileno())

    # Publish the completed file atomically.
    temporary.replace(path)


def run_localization(
    data: np.ndarray | TensorStore | str | PathLike,
    config: LocalizationConfig | Mapping | None = None,
    output_dir: str | PathLike | None = None,
    *,
    ufish_weights: str | PathLike[str] | None = None,
    model: GaussianModel | None = None,
    series: int | None = None,
    position: int | None = None,
) -> LocalizationResult:
    """Load/select data and run core localization, optionally saving centroid checkpoints.

    Config accepts LocalizationConfig or its versioned JSON mapping. Old
    unversioned metadata is unsupported. The numerical entry point is
    workflow.localize_ufish_prior; this adapter adds readers, crop/axis selection,
    checkpoint reuse and the metadata needed by file exports.
    ``series`` and ``position`` select an OME-TIFF series and leading P index.
    """
    from localize_psf.workflow import _override_parameters, fit_candidates

    supplied = config.model_dump() if isinstance(config, LocalizationConfig) else dict(config or {})
    if not isinstance(config, LocalizationConfig):
        if config is not None and "schema_version" not in supplied:
            raise ValueError("Use LocalizationConfig or exported JSON with schema_version=1")
        config = LocalizationConfig.model_validate_json(json.dumps(supplied))
    config = _override_parameters(config, ufish_weights, model)
    metadata = dict(config.model_dump(mode="json"), axes=config.preview.axes, psf_diagnostics=False)
    source = None
    if isinstance(data, (str, PathLike)):
        source = str(data) if "://" in str(data) else str(Path(data).resolve())
        data, stored = open_image(source, supplied, series=series, position=position)
        metadata.update(
            {
                name: value
                for name, value in stored.items()
                if name == "axes" or name not in supplied
            }
        )
        geometry = {name: tuple(metadata[name]) for name in ("voxel_size_zyx_um", "origin_zyx_um")}
        config = LocalizationConfig.model_validate(config.model_dump() | geometry)
        metadata["input_uri"] = source
    elif series is not None or position is not None:
        raise ValueError("Series or position selection requires an OME-TIFF filename")
    data, keys = _prepare_data(data, metadata)
    spacing = np.asarray(config.voxel_size_zyx_um)
    origin = np.asarray(config.origin_zyx_um)
    metadata.update(voxel_size_zyx_um=spacing, origin_zyx_um=origin)
    crop_offset = np.zeros(3, dtype=int)
    if config.crop_zyx_px is not None:
        crop_offset = np.asarray(config.crop_zyx_px[::2])
    inference_keys = keys
    if config.fit_model == "2d":
        inference_keys = tuple((t, c, z) for t, c in keys for z in range(data.shape[2]))
    elif data.shape[2] < 2:
        raise ValueError("3D fitting requires a Z stack; select 2D for an XY image")
    candidates, offsets = _detect_centroids(
        data,
        inference_keys,
        config,
        metadata=metadata,
        source=source,
        crop_offset=crop_offset,
        output_dir=output_dir,
    )
    times, channels = np.repeat(np.asarray(inference_keys)[:, :2].T, np.diff(offsets), axis=1)
    parameters = config.model_copy(update={"origin_zyx_um": tuple(origin + crop_offset * spacing)})
    fits = fit_candidates(data, candidates, parameters, timepoints=times, channels=channels)
    fits.pop("config")
    centers = fits.pop("candidate_centroids_zyx_um")
    fits.pop("candidate_centroids_zyx_px")
    fits.pop("candidate_timepoints")
    fits.pop("candidate_channels")
    rois = fits.pop("roi_bounds_zyx")
    if config.psf_model == "tilted_gaussian":
        tilts = {}
        for channel in {c for _, c in keys}:
            angles = fits["psf_tilt_yz_rad"][channels == channel]
            tilts[str(channel)] = float(angles[0]) if len(angles) else config.psf_tilt_yz_rad
        metadata["psf_tilt_yz_by_channel_rad"] = tilts
        if len(tilts) == 1:
            metadata["psf_tilt_yz_rad"] = next(iter(tilts.values()))
    return dict(
        metadata=metadata,
        parameter_names=fits["parameter_names"],
        candidate_centroids_zyx_px=candidates + crop_offset,
        candidate_centroids_zyx_um=centers,
        candidate_timepoints=times,
        candidate_channels=channels,
        roi_bounds_zyx=rois + np.repeat(crop_offset, 2),
        fit_results=fits,
        volume_results={
            (t, c): dict(
                candidate_ids=np.flatnonzero((times == t) & (channels == c)),
                focus=dict(available=False),
                average_psf=None,
            )
            for t, c in keys
        },
    )


def _detect_centroids(
    data: np.ndarray | TensorStore,
    keys: tuple[tuple[int, ...], ...],
    config: LocalizationConfig,
    *,
    metadata: dict[str, Any],
    source: str | None,
    crop_offset: np.ndarray,
    output_dir: str | PathLike | None,
) -> tuple[np.ndarray, list[int]]:
    """Detect crop-local ZYX pixels, resuming completed volumes when requested.

    Keys identify (time, channel) volumes or (time, channel, z) planes. Checkpoints
    store source-image pixels; returned pixels are relative to the batch crop.
    The detector is released before fitting starts. Checkpoint identity includes
    geometry and detection settings, allowing fitting-only changes to reuse priors.
    """
    from tqdm.auto import tqdm
    from ufish.utils.log import logger as ufish_logger

    ufish_logger.disable("ufish")
    mode = config.fit_model
    spacing = metadata["voxel_size_zyx_um"]
    origin = metadata["origin_zyx_um"]
    checkpoint, completed = None, set()
    if output_dir is not None:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        weights = Path(config.ufish_weights)
        weights_hash = None
        if weights.is_file():
            with weights.open("rb") as stream:
                weights_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        identity = dict(
            source=source,
            series=metadata.get("series"),
            shape=list(data.shape),
            dtype=str(data.dtype),
            axes=metadata["axes"],
            voxel_size_zyx_um=spacing.tolist(),
            origin_zyx_um=origin.tolist(),
            crop_zyx_px=list(metadata["crop_zyx_px"]) if metadata.get("crop_zyx_px") else None,
            ufish_weights=config.ufish_weights,
            weights_sha256=weights_hash,
            fit_model=mode,
            blend_3d=config.blend_3d,
            intensity_threshold=config.intensity_threshold,
            collapse_close_priors=config.collapse_close_priors,
            prior_merge_optics=[
                config.numerical_aperture,
                config.wavelength_um,
                config.refractive_index,
            ]
            if config.collapse_close_priors
            else None,
            exclude_edge_centroids=config.exclude_edge_centroids,
            edge_margin_px=config.edge_margin_px if config.exclude_edge_centroids else 0,
            inference_batch_size=config.inference_batch_size,
            preprocessing_policy="ufish.predict-default-v1;fit-original-counts"
            + (";median-gpu-size3-reflect-v1" if config.ufish_median_filter else "")
            + (";collapse-optical-fwhm-radial-v2" if config.collapse_close_priors else "")
            + (";edge-projected-footprint-v1" if config.exclude_edge_centroids else ""),
        )

        if "position" in metadata:
            identity["position"] = metadata["position"]
        checkpoint = Path(output_dir) / "centroids.parquet"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        schema = pa.schema(
            [("timepoint", pa.int64()), ("channel", pa.int64())]
            + [(axis + "_px", pa.float64()) for axis in "zyx"]
        )
        saved = schema.empty_table()
        if checkpoint.exists():
            saved = pq.read_table(checkpoint)
            previous = json.loads((saved.schema.metadata or {}).get(b"localize_psf", b"{}"))
            completed = {tuple(key) for key in previous.pop("completed_volumes", [])}
            previous.setdefault(
                "series", 0 if source and source.lower().endswith((".tif", ".tiff")) else None
            )
            if previous != identity:
                raise ValueError(
                    "Centroid checkpoint has different input or U-FISH settings; use a different output directory"
                )

    detector = Detector()
    candidates, offsets = [], [0]
    try:
        for key in tqdm(keys, desc="U-FISH inference", unit="volume"):
            t, c = key[:2]
            if key in completed:
                mask = (pc.field("timepoint") == t) & (pc.field("channel") == c)
                if mode == "2d":
                    mask = mask & (pc.field("z_px") == key[2] + int(crop_offset[0]))
                table = saved.filter(mask)
                points = (
                    np.column_stack([table[axis + "_px"].to_numpy() for axis in "zyx"])
                    - crop_offset
                )
            else:
                image = data[t, c]
                if mode == "2d":
                    image = image[key[2] : key[2] + 1]
                image = np.asarray(image)
                if not np.isfinite(image).all() or (
                    config.estimator == "MLE" and np.any(image < 0)
                ):
                    raise ValueError(
                        "Localization requires finite counts; Poisson MLE requires nonnegative counts"
                    )
                points = detector.detect(image, config, cache=False)[0]
                del image
                if mode == "2d":
                    points[:, 0] += key[2]
                if checkpoint is not None:
                    columns = dict(
                        timepoint=np.full(len(points), t, int),
                        channel=np.full(len(points), c, int),
                        **{
                            axis + "_px": points[:, i] + crop_offset[i]
                            for i, axis in enumerate("zyx")
                        },
                    )
                    saved = pa.concat_tables([saved, pa.table(columns, schema=schema)])
                    completed.add(key)
                    status = json.dumps(dict(identity, completed_volumes=sorted(completed))).encode(
                        "utf-8"
                    )
                    saved = saved.replace_schema_metadata({b"localize_psf": status})
                    _write_parquet(saved.to_reader(), checkpoint)
            candidates.append(points)
            offsets.append(offsets[-1] + len(points))
    finally:
        detector.release()
    return np.concatenate(candidates), offsets


def plot_calibration(result: LocalizationResult) -> dict[str, Figure]:
    """Plot focus positions, plane residuals and curvature residuals.

    Parameters
    ----------
    result : LocalizationResult
        Localization results containing static PSF diagnostic data.

    Returns
    -------
    dict of str to matplotlib.figure.Figure
        Diagnostic figures keyed by export name, with a channel prefix when
        needed. Empty if no focus fit is available.
    """
    figures = {}
    for (_, channel), volume in result["volume_results"].items():
        if not volume["focus"]["available"]:
            continue
        ids = volume["candidate_ids"][result["fit_results"]["success"][volume["candidate_ids"]]]
        if "filter_pass" in result["fit_results"]:
            ids = ids[result["fit_results"]["filter_pass"][ids]]
        centers = result["fit_results"]["fit_params"][ids][:, (3, 2, 1)]
        focus = volume["focus"]
        prefix = "" if len(result["volume_results"]) == 1 else f"c{channel}_"

        # Set up the focus and residual panels with their colorbars.
        width_ratios = [1, 0.05, 0.05] * 3
        figure, axes = plt.subplots(
            1,
            len(width_ratios),
            figsize=(30, 10),
            gridspec_kw={
                "width_ratios": width_ratios,
                "wspace": 0.2 / np.mean(width_ratios),
            },
        )
        figure.suptitle("Focus gradient and field curvature")

        # Prepare physical coordinates and labels for each surface.
        coords = get_coords(
            volume["image_xy"].shape,
            result["metadata"]["voxel_size_zyx_um"][1:],
            origin=result["metadata"]["origin_zyx_um"][1:],
        )
        curve = focus["curvature_parameters"]
        values = [
            centers[:, 0],
            focus["residual_after_plane_um"],
            focus["residual_after_curvature_um"],
        ]
        titles = [
            f"grad={focus['gradient_magnitude'] * 1e2:.3g}um/100um, "
            f"angle={np.rad2deg(focus['gradient_angle_rad']):.1f}deg",
            f"field curvature after gradient removal: {curve[2]:.3g} 1/um, "
            f"center=({curve[0]:.1f}, {curve[1]:.1f}) um",
            "residual shift after removing gradient and curvature",
        ]

        # Plot the fitted focus surface and the two residuals.
        for i, (weights, title) in enumerate(zip(values, titles, strict=True)):
            limits = [[np.percentile(weights, 1), np.percentile(weights, 99)]] if i < 2 else None
            plot_bead_locations(
                volume["image_xy"],
                centers,
                coords=coords,
                title=title,
                color_lists=["hsv"],
                weights=weights,
                cbar_labels=[r"$c_z$ (um)"],
                color_limits=limits,
                gamma=0.5,
                axes=axes[3 * i : 3 * (i + 1)],
            )
        figures[prefix + "focus_gradient_and_field_curvature"] = figure

    return figures


def to_trackpy_dataframe(table: Table, *, converged_only: bool = True) -> DataFrame:
    """Convert Gaussian fits to a Trackpy-compatible dataframe.

    Parameters
    ----------
    table : pyarrow.Table
        Localization table containing fit parameters, optional center covariance,
        success and covariance flags, timepoint/channel indices, and the
        ``localize_psf`` schema metadata with image geometry.
    converged_only : bool, optional
        Keep converged fits by default. False retains accepted nonconverged
        records for inspection and includes their ``success`` flags.

    Returns
    -------
    pandas.DataFrame
        Converged fits accepted by any ``filter_pass`` mask, with ``frame``,
        ``channel``, Gaussian amplitude as
        ``signal`` and ``covariance_valid``. Positions ``x/y/z``, widths
        ``size_*`` and errors ``ep_*`` use pixels; ``xum/yum/zum`` use world
        coordinates in micrometers. Invalid covariance retains NaN errors.
    """
    import pandas as pd

    table = table.select([name for name in _TRACKPY_SOURCE_COLUMNS if name in table.column_names])
    if converged_only:
        table = table.filter(table["success"])
    if "filter_pass" in table.column_names:
        table = table.filter(table["filter_pass"])
    metadata = json.loads(table.schema.metadata[b"localize_psf"])["metadata"]
    spacing = np.asarray(metadata["voxel_size_zyx_um"])[::-1]
    origin = np.asarray(metadata["origin_zyx_um"])[::-1]

    # Extract fitted parameters and position errors from the Arrow lists.
    summary = json.loads(table.schema.metadata[b"localize_psf"])
    names = summary.get("parameter_names", ("amp", "cx", "cy", "cz", "sxy", "sz", "bg"))
    parameters = table["fit_params"].combine_chunks().flatten().to_numpy().reshape(-1, len(names))
    if "sxy" in names:
        widths = parameters[:, [4, 4, 5]]
    elif "phi" in names:
        from localize_psf.rotation import euler_mat

        rotation = euler_mat(*parameters[:, 8:].T)
        widths = np.sqrt(np.einsum("ijn,nj->ni", rotation**2, parameters[:, 4:7] ** 2))
    else:
        widths = parameters[:, [names.index(name) for name in ("sx", "sy", "sz")]]
    if "center_covariance_zyx" in table.column_names:
        covariance = table["center_covariance_zyx"].combine_chunks().flatten().flatten().to_numpy()
        covariance = covariance.reshape(-1, 3, 3)
        errors = np.sqrt(np.diagonal(covariance, axis1=1, axis2=2)[:, ::-1]) / spacing
    else:
        errors = np.full((len(parameters), 3), np.nan)

    # Build Trackpy positions, signals, widths and position errors.
    columns = dict(
        frame=np.asarray(table["candidate_timepoints"]),
        channel=np.asarray(table["candidate_channels"]),
        signal=parameters[:, 0],
        covariance_valid=np.asarray(table["covariance_valid"])
        if "covariance_valid" in table.column_names
        else np.zeros(len(parameters), bool),
    )
    if "roi_truncated" in table.column_names:
        columns["roi_truncated"] = np.asarray(table["roi_truncated"])
    if not converged_only:
        columns["success"] = np.asarray(table["success"])
    for index, axis in enumerate("xyz"):
        columns[axis] = (parameters[:, index + 1] - origin[index]) / spacing[index]
        columns[axis + "um"] = parameters[:, index + 1]
        columns["size_" + axis] = widths[:, index] / spacing[index]
        columns["ep_" + axis] = errors[:, index]

    return pd.DataFrame(columns)


def read_localizations(
    path: str | PathLike,
    *,
    timepoint: int | None = None,
    channel: int | None = None,
) -> tuple[DataFrame, dict[str, Any]]:
    """Read saved batch fits and geometry without loading images or running CUDA.

    ``path`` is a batch output directory or localization Parquet file. Optional
    zero-based T/C selectors filter freshly decoded Parquet batches before
    conversion. Return all accepted records, including nonconverged fits, and
    their saved metadata.
    The dataframe uses the existing Trackpy convention: ``frame``/``channel``
    indices, ``x/y/z`` in full-image pixels, ``xum/yum/zum`` in micrometers,
    amplitude ``signal`` in original counts, widths/errors in pixels, and
    ``success``/``covariance_valid`` flags. Empty selections retain the columns.
    """
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    source = Path(path).expanduser()
    if source.is_dir():
        source = source / "localizations.parquet"
    schema = pq.read_schema(source)
    required = {"fit_params", "success", "candidate_timepoints", "candidate_channels"}
    if not required <= set(schema.names) or b"localize_psf" not in (schema.metadata or {}):
        raise ValueError("Select a localize-psf localizations.parquet file")
    metadata = json.loads(schema.metadata[b"localize_psf"])["metadata"]
    # Reuse the production geometry validation before converting stored centers.
    LocalizationConfig.model_validate_json(
        json.dumps(
            {
                "voxel_size_zyx_um": metadata["voxel_size_zyx_um"],
                "origin_zyx_um": metadata["origin_zyx_um"],
            }
        )
    )
    selectors = [
        (name, value)
        for name, value in (("candidate_timepoints", timepoint), ("candidate_channels", channel))
        if value is not None
    ]
    frames = []
    # Dataset reads can slice nested fixed-size lists at nonzero offsets, which
    # crashes Arrow's filtering kernels. Decode independent bounded batches so
    # T/C selectors and saved acceptance masks operate on offset-zero arrays.
    with pq.ParquetFile(source) as stored:
        for batch in stored.iter_batches(
            batch_size=65_536,
            columns=[name for name in _TRACKPY_SOURCE_COLUMNS if name in schema.names],
        ):
            table = pa.Table.from_batches([batch])
            for name, value in selectors:
                table = table.filter(pc.equal(table[name], value))
            frames.append(to_trackpy_dataframe(table, converged_only=False))
    features = (
        pd.concat(frames, ignore_index=True)
        if frames
        else to_trackpy_dataframe(schema.empty_table(), converged_only=False)
    )
    return features, metadata


def save_trackpy(localizations_path: str | PathLike) -> Path:
    """Stream saved Gaussian localizations to an additional Trackpy Parquet file.

    Parameters
    ----------
    localizations_path : str or os.PathLike
        Localization Parquet file written by ``save_localizations``.

    Returns
    -------
    pathlib.Path
        Path to the atomically written ``trackpy.parquet`` beside the input
        file, containing all converged fits.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    output = Path(localizations_path).with_name("trackpy.parquet")
    with pq.ParquetFile(localizations_path) as source:
        empty = to_trackpy_dataframe(source.schema_arrow.empty_table())
        schema = pa.Schema.from_pandas(empty, preserve_index=False)

        # Convert and write one Parquet batch at a time.
        batches = (
            pa.RecordBatch.from_pandas(
                to_trackpy_dataframe(pa.Table.from_batches([batch])),
                schema=schema,
                preserve_index=False,
            )
            for batch in source.iter_batches(
                columns=[
                    name for name in _TRACKPY_SOURCE_COLUMNS if name in source.schema_arrow.names
                ]
            )
        )
        _write_parquet(pa.RecordBatchReader.from_batches(schema, batches), output)

    return output


def save_localizations(
    result: LocalizationResult, output_dir: str | PathLike, export_trackpy: bool = False
) -> None:
    """Save localizations and optional Trackpy and static PSF exports.

    Parameters
    ----------
    result : LocalizationResult
        Candidate and fit arrays, metadata and any static PSF diagnostics.
    output_dir : str or os.PathLike
        Destination directory, created if needed. Writes
        ``localizations.parquet`` with the fits accepted by ``fit_filters``, and
        available PSF TIFFs and diagnostic PNGs. All candidate evidence remains
        in the input result; original candidate IDs are preserved in the export.
    export_trackpy : bool, optional
        Also write ``trackpy.parquet`` containing accepted converged fits.

    Returns
    -------
    None
        Writes the requested files and closes the exported diagnostic figures.
    """
    import pyarrow as pa
    import tifffile

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # Collect candidate arrays, fit values and covariance flags.
    arrays = {
        name: value
        for name, value in result["fit_results"].items()
        if isinstance(value, np.ndarray)
    }
    arrays.update(
        candidate_centroids_zyx_px=result["candidate_centroids_zyx_px"],
        candidate_centroids_zyx_um=result["candidate_centroids_zyx_um"],
        candidate_timepoints=result["candidate_timepoints"],
        candidate_channels=result["candidate_channels"],
        roi_bounds_zyx=result["roi_bounds_zyx"],
        bounds_lower=result["fit_results"]["bounds"][0],
        bounds_upper=result["fit_results"]["bounds"][1],
    )
    for name, flags in result["fit_results"].get("covariance_flags", {}).items():
        arrays[f"covariance_flag_{name}"] = flags

    # Preserve vector and matrix columns as Arrow lists.
    columns = {}
    for name, values in arrays.items():
        column = pa.array(values.reshape(-1))
        for size in reversed(values.shape[1:]):
            column = pa.FixedSizeListArray.from_arrays(column, int(size))
        columns[name] = column

    # Save the fit table with its geometry and diagnostic metadata.
    summary = dict(
        metadata=result["metadata"],
        parameter_names=result["parameter_names"],
        fit_states_key=result["fit_results"]["fit_states_key"],
        volumes={
            f"t{t}_c{c}": dict(focus=v["focus"]) for (t, c), v in result["volume_results"].items()
        },
    )
    encoded = json.dumps(
        summary, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else v.item()
    )
    table = pa.table(columns).replace_schema_metadata({b"localize_psf": encoded.encode("utf-8")})
    if "filter_pass" in table.column_names:
        table = table.filter(table["filter_pass"])
    _write_parquet(table.to_reader(), output / "localizations.parquet")
    if export_trackpy:
        save_trackpy(output / "localizations.parquet")

    # Export the averaged PSFs in the original ImageJ TIFF format.
    dz, dy, dx = result["metadata"]["voxel_size_zyx_um"]
    for (_, channel), volume in result["volume_results"].items():
        if volume["average_psf"] is None:
            continue
        prefix = "" if len(result["volume_results"]) == 1 else f"c{channel}_"
        wavelength = result["metadata"]["wavelength_um"]
        if isinstance(wavelength, Mapping):
            wavelength = wavelength.get(channel, wavelength.get(str(channel)))
        tifffile.imwrite(
            output / f"{prefix}psf.tif",
            tifffile.transpose_axes(
                volume["average_psf"].astype(np.float32), "ZYX", asaxes="TZCYXS"
            ),
            imagej=True,
            resolution=(1 / dx, 1 / dy),
            metadata={
                "Info": f"PSF, wavelength={wavelength:.03f} um",
                "unit": "um",
                "min": 0,
                "max": 1,
                "spacing": dz,
            },
        )

    # Save the focus-gradient and field-curvature plots.
    for name, figure in plot_calibration(result).items():
        figure.savefig(output / f"{name}.png")
        plt.close(figure)


app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def cli(
    data: str = typer.Argument(..., help="OME-Zarr image or Bio-Formats collection, or OME-TIFF"),
    output_dir: Path = typer.Option(..., "--output-dir"),
    metadata_path: Path = typer.Option(..., "--metadata", exists=True, dir_okay=False),
    export_trackpy: bool = typer.Option(
        False, "--export-trackpy", help="Also write converged fits to trackpy.parquet"
    ),
    all_positions: bool = typer.Option(
        False, "--all-positions", help="Use stored calibration and save each position separately"
    ),
) -> None:
    """Localize an OME-Zarr or OME-TIFF image with optional static PSF calibration.

    Parameters
    ----------
    data : str
        OME-Zarr store path or URL.
    output_dir : pathlib.Path
        Directory for centroid checkpoints, localizations and diagnostic files.
    metadata_path : pathlib.Path
        JSON file containing optical parameters and localization settings.
    export_trackpy : bool, optional
        Also export converged fits to ``trackpy.parquet``.
    all_positions : bool, optional
        Process every position with the same settings and its own stored calibration.

    Returns
    -------
    None
        Saves the results and prints the number of converged fits.

    Raises
    ------
    typer.BadParameter
        If localization rejects the metadata or checkpoint settings.
    """
    # Read the settings and run localization.
    try:
        metadata = json.loads(metadata_path.read_text("utf-8"))
        sources = ome_image_positions(data) if all_positions else [ImagePosition(data)]
        if all_positions:
            metadata.pop("voxel_size_zyx_um", None)
            metadata.pop("origin_zyx_um", None)
        for index, source in enumerate(sources):
            output = position_output_dir(output_dir, index) if all_positions else output_dir
            result = run_localization(
                source.uri,
                metadata,
                output_dir=output,
                series=source.series,
                position=source.position,
            )
            save_localizations(result, output, export_trackpy=export_trackpy)
            typer.echo(
                f"Converged {result['fit_results']['success'].sum()} / "
                f"{len(result['candidate_centroids_zyx_px'])} candidates. Saved {output}"
            )
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error


if __name__ == "__main__":
    app()
