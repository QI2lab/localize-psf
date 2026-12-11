# U-FISH detection and Gaussian localization

The numerical pipeline is `data + LocalizationConfig → U-FISH candidates → Gaussian fits`.
The plugin prepares image selections and displays results. All detection, model
selection, tilt calibration, fitting and uncertainty calculations run in
`localize_psf`.

## Python

Pass a NumPy array or TensorStore with YX, ZYX or TCZYX axes. Select/crop the
image before calling the core, and set the calibration to that selection's
first voxel. Original finite image counts are fitted; Poisson MLE requires
nonnegative counts.

```python
from localize_psf.config import LocalizationConfig
from localize_psf.workflow import localize_ufish_prior

config = LocalizationConfig(
    voxel_size_zyx_um=(0.2, 0.1, 0.1),
    origin_zyx_um=(-2.0, 3.0, -4.0),
    fit_roi_size_um=(3.0, 1.5, 1.5),
    return_covariance=True,
)
result = localize_ufish_prior(image, config, model="3d")
accepted = result["success"] & result["filter_pass"]
parameters = result["fit_params"][accepted]
centers_zyx_um = parameters[:, (3, 2, 1)]
```

Results are a flat dictionary of fit arrays, candidate coordinates and
T/C indices. Every candidate retains its row, including failed fits. Positions
and Gaussian widths use micrometers; `roi_bounds_zyx` uses input-image pixels.
The core does not read files, interpret JSON, apply preview/batch selections,
write checkpoints or create plots.

The two stages are also available separately:

```python
from localize_psf.workflow import detect_candidates, fit_candidates

points, times, channels = detect_candidates(image, config)
result = fit_candidates(image, points, config, timepoints=times, channels=channels)
```

The plugin calls the same core `Detector` and `fit_spots` functions for preview
interaction. Its worker hands data and parameters to core; it contains no fitter.

## Model choices

`model=` overrides the Gaussian selection for one call without changing config.

| `model` | Gaussian fit |
| --- | --- |
| `"2d_symmetric"` | Shared X/Y width; each XY plane fitted independently |
| `"2d_asymmetric"` | Separate X/Y widths; each XY plane fitted independently |
| `"3d"` | Shared X/Y width and separate Z width; default |
| `"3d_tilted"` | Three principal widths and one shared YZ tilt per channel |

2D fixes the native model's Z center at its plane and Z width at 1 µm; these
are adapter values, not measured axial localization. The asymmetric model's
`sx` and `sy` use the shared `fit_parameters["sxy"]` policy. Tilted fitting uses
`psf_tilt_yz_rad` when supplied, or calibrates it from at least three isolated,
fully supported spots. Parameter order is returned in `parameter_names`.

Use `ufish_weights=` to select detection weights independently of the fit:

| Model | U-FISH checkpoint name |
| --- | --- |
| SunTag, default | `finetune_models/v1.0.1-suntag_model.pth` |
| SunTag, ONNX | `finetune_models/v1.0.1-suntag_model.onnx` |
| U-FISH generic | `v1.0-alldata-ufish_c32.onnx` |

Named checkpoints are downloaded and cached by U-FISH. An existing local
`.pth` or `.onnx` path also works. Inference automatically uses the available
CUDA device or CPU.

## Files and exported JSON

`localize_psf.localization_io.run_localization` is the batch adapter. It loads
OME-Zarr/OME-TIFF, resolves axes and source calibration, applies exported T/C
and spatial selections, and optionally saves reusable centroid checkpoints.
It accepts `LocalizationConfig` or its version 1 exported JSON mapping.
Unversioned metadata dictionaries are no longer supported.

```python
from localize_psf.localization_io import run_localization, save_localizations

config = LocalizationConfig.load("localization.json")
result = run_localization("spots.ome.zarr", config, output_dir="localizations")
save_localizations(result, "localizations", export_trackpy=True)
```

The adapter retains file metadata and per-volume export information around the
core's arrays. Its fit arrays are under `result["fit_results"]`. Checkpoints
are checked against image geometry and detection settings; fitting-only changes
can reuse centroids. Use a fresh output directory for incompatible checkpoints.
One config applies to the selected channels; use separate configurations for
channels requiring different wavelengths or parameter policies.

The plugin exports this same JSON and a copyable command:

```bash
python -m localize_psf.batch spots.ome.zarr --metadata localization.json --output-dir localizations --export-trackpy
```

Exports contain accepted localizations in `localizations.parquet` and optionally
`trackpy.parquet`. The caller controls plotting and saving. For static bead
analysis, pass image counts and completed core fit results to
`localize_psf.psf_analysis.analyze_psf`; the plugin displays its returned analysis.
