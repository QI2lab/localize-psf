# Programmatic localization

## Configuration

**Config requirements:** OME-Zarr or OME-TIFF counts. This example selects
one ZYX volume from TCZYX data; for a single ZYX image, use `image = np.asarray(data)`.
Use the stored spacing/origin and set your ROI and optical parameters. Lengths use µm.

**Options:** `intensity_threshold`, `inference_batch_size` (default 32),
`roi_batch_size` (32), `estimator="MLE"` or `"LSE"`, `return_covariance` (False).

```python
import numpy as np
from localize_psf.config import LocalizationConfig
from localize_psf.localization_io import open_image

data, calibration = open_image("spots.ome.zarr")  # or "spots.ome.tif"
image = np.asarray(data[0, 0])  # TCZYX: timepoint 0, channel 0
config = LocalizationConfig(
    voxel_size_zyx_um=tuple(calibration["voxel_size_zyx_um"]),
    origin_zyx_um=tuple(calibration["origin_zyx_um"]),
    fit_roi_size_um=(3.0, 1.5, 1.5),
    numerical_aperture=1.35,
    wavelength_um=0.515,
    refractive_index=1.4,
    intensity_threshold=0.1,
    inference_batch_size=32,
    roi_batch_size=32,
    return_covariance=True,
)
```

## Detect and localize: `localize_ufish_prior`

**Config requirements:** `image` and `config` above; 3D fitting needs a Z stack.

**Options:** `model="3d"` (default), `"2d_symmetric"`, `"2d_asymmetric"`,
`"3d_tilted"`; `ufish_weights` selects detection weights.

```python
from localize_psf.workflow import localize_ufish_prior

result = localize_ufish_prior(image, config, model="3d")
accepted = result["success"] & result["filter_pass"]
parameters = result["fit_params"][accepted]
centers_zyx_um = parameters[:, (3, 2, 1)]
parameter_names = result["parameter_names"]
```

## Gaussian model options

**Config requirements:** 2D models fit each XY plane independently. Tilted 3D
needs `psf_tilt_yz_rad` in radians, or at least three isolated spots to calibrate it.

**Options:** symmetric 2D shares X/Y width; asymmetric 2D fits separate widths;
3D shares XY width; tilted 3D fits three principal widths.

```python
symmetric = localize_ufish_prior(image, config, model="2d_symmetric")
asymmetric = localize_ufish_prior(image, config, model="2d_asymmetric")
gaussian = localize_ufish_prior(image, config, model="3d")
tilt_config = config.model_copy(update={"psf_tilt_yz_rad": None})
tilted = localize_ufish_prior(image, tilt_config, model="3d_tilted")
```

## U-FISH weight options

**Config requirements:** The same `image` and `config`; detection weights are
independent of the Gaussian model.

**Options:** `finetune_models/v1.0.1-suntag_model.pth` (default),
`finetune_models/v1.0.1-suntag_model.onnx`, `v1.0-alldata-ufish_c32.onnx`
(U-FISH generic), or a local `.pth`/`.onnx` path.

```python
result = localize_ufish_prior(
    image,
    config,
    model="3d",
    ufish_weights="finetune_models/v1.0.1-suntag_model.onnx",
)
```

## Detection only: `detect_candidates`

**Config requirements:** Set `config.fit_model` to `"2d"` or `"3d"` for detection.

**Options:** Threshold, weights and inference batch size come from `config`.

```python
from localize_psf.workflow import detect_candidates

points_zyx_px, timepoints, channels = detect_candidates(image, config)
```

## Localization only: `fit_candidates`

**Config requirements:** Candidate positions shaped `(N, 3)` in input-image ZYX
pixels, plus the same calibration and fitting parameters.

**Options:** `timepoints` and `channels` are integer `(N,)` arrays; both default
to volume `(0, 0)` when omitted.

```python
from localize_psf.workflow import fit_candidates

fits = fit_candidates(
    image, points_zyx_px, config,
    timepoints=timepoints, channels=channels,
)
```

## Fit bounds and starting values

**Config requirements:** Keep all existing `fit_parameters` entries. Widths and
center offsets use µm; amplitude/background use image counts.

**Options:** `Parameter(lower=..., upper=..., initial=..., fixed=False)`.
The `sxy` policy applies to both lateral widths for asymmetric/tilted models.

```python
from localize_psf.config import Parameter

fit_parameters = dict(config.fit_parameters)
fit_parameters["sxy"] = Parameter(lower=0.10, upper=0.30, initial=0.16)
fit_parameters["sz"] = Parameter(lower=0.20, upper=0.60, initial=0.35)
bounded = config.model_copy(update={"fit_parameters": fit_parameters})
fits = localize_ufish_prior(image, bounded, model="3d")
```

## Save/load configuration

**Config requirements:** A `LocalizationConfig` or version 1 JSON exported by the plugin.

**Options:** JSON file path.

```python
config.save("localization.json")
loaded = LocalizationConfig.load("localization.json")
```

## Localize files: `run_localization`

**Config requirements:** OME-Zarr/OME-TIFF input and calibrated configuration.
`batch_axes=True` selects all times/channels; False uses `timepoint` and `channel`.

**Options:** `model` and `ufish_weights`, as above; `series` selects a TIFF position.
Optional `crop_zyx_px` in config
uses `(z_start, z_stop, y_start, y_stop, x_start, x_stop)` with exclusive stops.

```python
from localize_psf.localization_io import run_localization

file_result = run_localization("spots.ome.zarr", loaded, model="3d")
file_parameters = file_result["fit_results"]["fit_params"]
```


## Batch all timepoints

**Config requirements:** One OME-Zarr/OME-TIFF image with a time axis.

**Options:** `batch_axes=True` processes every timepoint and channel.

```python
from localize_psf.localization_io import run_localization, save_localizations

batch_config = loaded.model_copy(update={"batch_axes": True})
result = run_localization("spots.ome.zarr", batch_config, model="3d")
save_localizations(result, "results/all-timepoints", export_trackpy=True)
```

## Batch selected timepoints

**Config requirements:** Calibrated configuration and the timepoints/channel to process.

**Options:** `batch_axes=False`, zero-based `timepoint` and `channel`.

```python
for timepoint in (0, 1):
    selected = loaded.model_copy(update={
        "batch_axes": False, "timepoint": timepoint, "channel": 0,
    })
    result = run_localization("spots.ome.zarr", selected, model="3d")
    save_localizations(result, f"results/timepoint-{timepoint:04d}")
```

## Batch OME-Zarr positions

**Config requirements:** An OME-Zarr collection with one image group per position.
Keep common fitting parameters; read spacing/origin separately for each position.

**Options:** `ome_zarr_image_paths` lists positions; `batch_axes=True` includes
all timepoints/channels in each position.

```python
from localize_psf.localization_io import ome_zarr_image_paths

settings = loaded.model_dump(
    mode="json", exclude={"voxel_size_zyx_um", "origin_zyx_um"},
)
settings["batch_axes"] = True
for position, source in enumerate(ome_zarr_image_paths("positions.ome.zarr")):
    result = run_localization(source, settings, model="3d")
    save_localizations(result, f"results/zarr-position-{position:04d}")
```

## Batch OME-TIFF positions

**Config requirements:** An OME-TIFF containing one image series per position.
Keep common fitting parameters; read spacing/origin separately for each series.

**Options:** `series` is the zero-based position index; `batch_axes=True`
includes all timepoints/channels in that position.

```python
import tifffile

source = "positions.ome.tif"
with tifffile.TiffFile(source) as stored:
    position_count = len(stored.series)
settings = loaded.model_dump(
    mode="json", exclude={"voxel_size_zyx_um", "origin_zyx_um"},
)
settings["batch_axes"] = True
for position in range(position_count):
    result = run_localization(source, settings, series=position, model="3d")
    save_localizations(result, f"results/tiff-position-{position:04d}")
```

## Save results: `save_localizations`

**Config requirements:** A result from `run_localization`.

**Options:** Output directory; `export_trackpy=True` also saves Trackpy results.

```python
from localize_psf.localization_io import save_localizations

save_localizations(file_result, "results", export_trackpy=True)
```

## Read results: `read_localizations`

**Config requirements:** A saved results directory or `localizations.parquet` file.

**Options:** `timepoint` and `channel` optionally select records.

```python
from localize_psf.localization_io import read_localizations

rows, metadata = read_localizations("results", timepoint=0, channel=0)
centers_xyz_um = rows[["xum", "yum", "zum"]].to_numpy()
```

## PSF analysis: `analyze_psf`

**Config requirements:** One ZYX bead volume and accepted 3D fits; use that volume's calibration.

**Options:** `roi_size_zyx_px` (default `(11, 21, 21)`), `origin_zyx_um` (defaults to config).

```python
from localize_psf.psf_analysis import analyze_psf

bead_fits = localize_ufish_prior(image, config, model="3d")  # image is one ZYX volume
analysis = analyze_psf(image, bead_fits, config, roi_size_zyx_px=(11, 21, 21))
```
