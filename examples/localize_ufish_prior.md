# 3D localization with U-FISH priors

[localize_ufish_prior.py](localize_ufish_prior.py) detects candidate coordinates
with U-FISH and a selectable model (SunTag by default), then fits the original
counts using `gaussian3d_psf_model` and GPUfit Poisson MLE. Static bead data can also produce
an average PSF, focus gradient and field curvature.

Input is a NumPy array or OME-Zarr path/URL. Values must already be finite,
nonnegative photon/electron counts. OME-Zarr input uses yaozarrs' `open_group`,
`ome_metadata` and `to_tensorstore` directly, always selecting the highest
resolution. TensorStore slices remain lazy until a ZYX volume is needed.

# Installation

This script is a compatibility caller of `localize_psf.workflow`. The same
workflow is installed as `python -m localize_psf.batch`. Both accept legacy
metadata below and strict version 1 configurations exported by an interactive
caller. Version 1 settings, including explicit fitting policies, are documented
in [batch settings](../docs/development.md#batch-settings).

From the checkout:

```bash
uv sync --locked --extra gpu --extra example
```

# Python usage

The function accepts data and one metadata mapping. Supply your experiment's
objective NA, emission wavelength, immersion refractive index and relative
lower/upper sigma factors. These numbers illustrate the required inputs:

```python
from examples.localize_ufish_prior import localize_ufish_prior

metadata = {
    "numerical_aperture": 1.3,
    "wavelength_um": 0.515,
    "refractive_index": 1.51,
    "relative_sigma_range": (0.5, 2.0),
    "fit_roi_size_um": (3.0, 1.5, 1.5),
}
result = localize_ufish_prior(
    "spots.ome.zarr",
    metadata,
    output_dir="localizations",
    ufish_weights="finetune_models/v1.0.1-suntag_model.pth",
    model="3d",
)

accepted = result["fit_results"]["success"]
parameters = result["fit_results"]["fit_params"][accepted]
centers_zyx_um = parameters[:, (3, 2, 1)]
```

For the default 3D model, parameter order is `(amp, cx, cy, cz, sxy, sz, bg)`.
Other models report their order in `result["parameter_names"]`. Positions and widths are in
micrometres; center covariance uses ZYX order and squared micrometres. Optical
width bounds use the production `gaussian_width_bounds` helper with no sampling
floor. Amplitude/background are nonnegative and centers stay within their ROI.
All candidates keep their result rows. Convergence, active bounds, truncation
and Poisson covariance are reported by production `fit_rois`.

For tilted 3D fitting, pass `model="3d_tilted"` or set
`psf_model="tilted_gaussian"` in metadata. A null
`psf_tilt_yz_rad` automatically calibrates isolated, fully supported spots;
batch calibrates once per channel from the first eligible volume. Previews
return the calibrated angle for JSON export and batch reuse. Fits use
the existing rotated Gaussian with that angle fixed, retaining all eleven native
parameters. The shared `sxy` policy bounds both principal lateral widths.

`roi_truncated` reports partial ROI coverage independently of numerical covariance
validity. Fits and uncertainty use only supported samples; padding zeros are
excluded and genuine zero counts inside the footprint are retained.

`fit_filters` applies the same post-fit acceptance in the interactive preview and
batch export. Its optional `amplitude_min` and `amplitude_max` are inclusive,
in original image counts. `convergence` and `covariance` each accept `"all"`,
`"pass"`, or `"fail"`; covariance filtering requires `return_covariance=true`.
All conditions are combined. The result retains every candidate and a boolean
`fit_results["filter_pass"]` mask; `localizations.parquet` contains accepted rows
with their original candidate IDs. Trackpy and static PSF exports also honor the
mask. Defaults accept every fit, and older JSON settings remain valid.

Interactive callers use the same settings and fit policy. Given a source array
`data` and a `LocalizationConfig` named `config`, preview preparation returns
the image and its physical crop origin directly:

```python
from localize_psf.processing import Detector, fit_spots, prepare_volume

image, origin = prepare_volume(data, config)
detector = Detector()
points, enhanced = detector.detect(image, config)
detector.release()
fits = fit_spots(image, points, config, origin_zyx_um=origin)
```

Keep the detector alive while tuning thresholds to reuse enhancement, then
release it before fitting. Spacing comes from `config`; a crop's returned origin
is passed explicitly. Batch and preview results are ordinary dictionaries.

`collapse_close_priors=true` (default) collapses U-FISH priors within **one
nominal optical Gaussian FWHM axially and radially in XY**. This reuses
`filter_nearby_peaks` with its existing `min_z_dist`, `min_xy_dist` and
`mode="keep-one"` behavior. Both separation conditions must hold to suppress
a prior; diagonal XY separations use Euclidean distance. FWHM is
`2*sqrt(2*ln(2))*sigma`, using the existing optical sigma calculation from NA,
emission wavelength and refractive index. Stored voxel spacing converts priors
to physical distances. After edge exclusion, the strongest enhancement peak is
prioritized; equal strengths keep the first prior. 2D compares radial XY
distance within each plane, and volumes from
different timepoints or channels are processed separately. Changing this policy
or its optical inputs invalidates centroid checkpoints; threshold/optics tuning
in previews reuses the cached enhancement.

The separation is an internal policy with no user-facing multiplier. Centroid
checkpoints from the former wider separation require a new output directory.

The same physical-distance check also applies to **final fitted centers** after
all ROI batches for a volume or 2D plane. Separate priors can otherwise converge
on one emitter. Amplitude/status filters run first; overlapping eligible fits
prefer convergence, then valid covariance, then higher amplitude. Original fit
rows and candidate IDs remain available, while `filter_pass` selects accepted
fits for previews and exports. Timepoints, channels and 2D planes stay independent.

# Choosing the Gaussian fitting model

Pass `model=` to `localize_ufish_prior` to select the fit independently of the
U-FISH detection weights:

| `model` | Fit | Equivalent configuration |
| --- | --- | --- |
| `"2d_symmetric"` | One shared X/Y Gaussian width | `fit_model="2d", psf_model="gaussian"` |
| `"2d_asymmetric"` | Independent X and Y Gaussian widths, aligned to the image axes | `fit_model="2d", psf_model="asymmetric_gaussian"` |
| `"3d"` | Shared X/Y width and separate Z width (default) | `fit_model="3d", psf_model="gaussian"` |
| `"3d_tilted"` | Three principal widths with a shared YZ tilt | `fit_model="3d", psf_model="tilted_gaussian"` |

```python
result = localize_ufish_prior(
    "spots.ome.zarr",
    metadata,
    output_dir="asymmetric-2d-localizations",
    ufish_weights="v1.0-alldata-ufish_c32.onnx",
    model="2d_asymmetric",
)
```

The keyword overrides `fit_model` and `psf_model` in the supplied metadata
mapping or `LocalizationConfig` for this call without modifying that object.
Omit it (or pass `None`) to use the supplied settings or the default 3D model.
The equivalent configuration fields in the table also work in JSON.

Both 2D models fit each XY plane independently, retaining that plane's physical
Z coordinate. The reported `cz` and `sz=1 µm` are fixed adapter values;
they are not measured axial positions or widths. Symmetric 2D retains the
seven-parameter order used by 3D. Asymmetric 2D reports
`(A, cx, cy, cz, sx, sy, sz, bg)`, with separate X/Y widths in Parquet and
Trackpy exports. Both widths follow the `fit_parameters["sxy"]` bounds and
initial-value policy while being fitted independently. Tilted 3D reports
`(A, cx, cy, cz, sx, sy, sz, bg, phi, theta, psi)`.

For tilted 3D, set `metadata["psf_tilt_yz_rad"]` to a calibrated angle in
radians, or leave it null to calibrate automatically from at least three
isolated, fully supported spots. The shared lateral `sxy` policy applies to
both principal lateral widths. Switching between symmetric and asymmetric 2D
can reuse centroid checkpoints; changing between 2D and 3D requires fresh
detection in a new output directory.

# Choosing the U-FISH model

Pass `ufish_weights=` directly to `localize_ufish_prior` in Python, or set
`ufish_weights` in the metadata mapping or the JSON passed to `--metadata`.
This selects the detection model; `model=` separately selects the Gaussian
model used to fit the detected spots, as described above.

| Model | `ufish_weights` |
| --- | --- |
| SunTag (default) | `finetune_models/v1.0.1-suntag_model.pth` |
| SunTag, ONNX weights | `finetune_models/v1.0.1-suntag_model.onnx` |
| Generic U-FISH | `v1.0-alldata-ufish_c32.onnx` |
| Your own trained model | Path to an existing `.pth` or `.onnx` file |

For example, choose the generic model in Python:

```python
result = localize_ufish_prior(
    "spots.ome.zarr",
    metadata,
    output_dir="generic-localizations",
    ufish_weights="v1.0-alldata-ufish_c32.onnx",
)
```

The keyword accepts a checkpoint name, a local filename or a `pathlib.Path`.
It overrides `metadata["ufish_weights"]` or `LocalizationConfig.ufish_weights`
for this call without changing the supplied metadata or configuration. Omit
the keyword (or pass `None`) to use the metadata setting or the SunTag default.

For command-line runs, set the same key in
[localize_ufish_prior.json](localize_ufish_prior.json):

```json
"ufish_weights": "v1.0-alldata-ufish_c32.onnx"
```

U-FISH downloads named checkpoints automatically and caches them under
`~/.ufish/`. Existing local file paths are loaded directly; relative paths are
resolved from the working directory where you run the command. For example,
use `"ufish_weights": "/data/models/my-model.onnx"` for a local ONNX model.
U-FISH inference selects the available hardware automatically.

Changing the model requires a new output directory or removal of
`centroids.parquet` so detection runs again with the selected weights.

# Metadata and batching

OME-Zarr supplies axes, spatial units and scale/translation metadata. Origins
and fitted positions may be negative. Stored image geometry is used directly;
pass the path to an image group or a bioformats2raw collection containing one
image. For collections with multiple images, pass the image-group path.
NA and wavelength are read from
image-group attributes named `numerical_aperture` and `wavelength_um` when not
provided in metadata. A channel-to-wavelength mapping is supported, including
string channel keys in JSON.

For arrays, provide `voxel_size_zyx_um`; the origin defaults to zero. Axis order
defaults to ZYX for 3D and TCZYX for 5D. Set `axes="tzyx"` or `axes="czyx"` for
4D arrays. Other axis permutations can be specified explicitly.

`batch_axes=True` processes every time and channel index. With `batch_axes=False`,
provide a `timepoint` and/or `channel` for every corresponding input axis,
including singleton axes.

Set top-level `crop_zyx_px` to `[z_start, z_stop, y_start, y_stop, x_start, x_stop]`
to restrict all selected volumes before detection and fitting. Stops are exclusive
source-pixel indices. Null uses the full spatial image. Saved pixel coordinates,
physical positions and ROI bounds retain the full-source reference frame.
The crop participates in checkpoint identity, so changing it requires a new
output directory. The nested `preview` selection remains interactive state.

U-FISH infers all selected volumes before fitting starts, using its own inference
defaults. The detector and unused PyTorch CUDA cache are released before fitting.
ROIs from multiple timepoints and channels are packed into each fitting batch
using production `prepare_rois` and fitted through `fit_rois`. Per-channel optical
bounds and candidate order are preserved. Batch size is estimated from half the
free GPU memory, allowing for float64 covariance derivatives and matrix workspaces.
The same size is passed to the production covariance routine. Unused CuPy memory
is released between batches so GPUfit can use it. Only the current batch's packed
samples and compact accumulated fit results are retained; GPUfit handles its
native workspace batching.
`tqdm` counts volumes for U-FISH inference and ROI batches for Gaussian fitting.
Routine U-FISH logging is suppressed.

`ufish_median_filter=true` applies a 3×3×3 GPU median filter before
U-FISH, with reflected borders. Timepoints and channels are processed independently;
2D mode uses a 3×3 YX neighborhood. It defaults to true. Fits and edge-footprint
checks continue to use the original counts. Changing the option requires a fresh
centroid checkpoint directory.

`intensity_threshold` controls U-FISH's local-maxima spot caller and defaults to
`0.1`. Use `0.0` to keep every positive local maximum of its Laplacian response.
Set the same key in JSON or Python metadata to change the cutoff. `predict` forwards this
argument to the spot caller as `intensity_threshold`.

`exclude_edge_centroids=true` discards centroids near image and data boundaries
before fitting and is enabled by default. `edge_margin_px` sets the distance in
voxel-grid units and defaults to one. The filter follows nonzero data footprints in the
ZY, ZX and YX projections, including sloping zero-padded deskew boundaries.
Enclosed zero-valued holes remain valid data; 2D uses only the YX footprint.
This policy assumes exterior padding is zero. It is disabled by default.
Interactive callers can change the margin without recomputing enhancement or
footprint distances. Changing an enabled filter requires a new centroid
checkpoint; the margin is ignored when exclusion is disabled. Checkpoints
created by the older rectangular-boundary filter must also be regenerated.

# Centroid checkpoint

The CLI updates one `centroids.parquet` file in the output directory after each
completed volume. Columns are `timepoint`, `channel`, `z_px`, `y_px` and `x_px`.
File metadata records the input URI, shape, axes, U-FISH weights, intensity
cutoff and completed volumes, including volumes with no detections. Each update
replaces the file atomically, preserving the previous checkpoint if an update
is interrupted.

Rerun the same command to infer the remaining volumes, then fit all selected
centroids. Once inference is complete, reruns skip U-FISH. Change the fitting
parameters in the JSON to refit the saved centroids. The Python function enables
the same behavior with `output_dir`; leaving it unset keeps results in memory.

Keep one output directory per unchanged input dataset. Input URI, shape and axes
must match the checkpoint; array inputs have no URI, so reuse their directory
only with the same data. Remove `centroids.parquet` to repeat detection.
Changing `intensity_threshold` requires a new centroid checkpoint; fitting
settings can change while reusing the same centroids.

# Optional PSF diagnostics

Set `psf_diagnostics=True` for static z-stacks of isolated beads. This enables
PSF averaging and microscope calibration together; the default is `False`.
Time-lapse input is rejected for calibration, including when one timepoint is
selected. Static channels are calibrated independently.

```python
metadata.update(psf_diagnostics=True, psf_roi_size_px=(11, 21, 21))
result = localize_ufish_prior("beads.ome.zarr", metadata)
volume = result["volume_results"][(0, 0)]
average_psf = volume["average_psf"]
focus = volume["focus"]
```

The original algorithm fits a plane, then fits movable-center isotropic curvature
to the plane residual with `fit_model`. PSF extraction uses `average_exp_psfs`.
`fit_roi_size_um` is the physical ZYX fitting size; `psf_roi_size_px` is the
ZYX pixel size for averaging. Their defaults are `(3.0, 1.5, 1.5)` and
`(11, 21, 21)` respectively. Both use production `get_roi_size` to round up to
odd pixel dimensions, keeping the center on a voxel. The averaging dimensions
actually used are returned in metadata.

# Command line usage

The CLI takes the data path, metadata JSON and output directory. JSON uses the
same keys as the Python mapping, including optical settings, ROIs, batching,
T/C selection and `psf_diagnostics`.

[localize_ufish_prior.json](localize_ufish_prior.json) sets NA to 1.35 and
immersion refractive index to 1.4, with emission wavelength 0.515 um, the example
sigma factors `[0.5, 2.0]` and default batching, diagnostics and ROI settings.
It explicitly selects the SunTag checkpoint through `ufish_weights`; change
that key to use another detection model. Image geometry is read from OME-Zarr.

```powershell
uv run --locked --extra gpu --extra example python examples/localize_ufish_prior.py spots.ome.zarr --metadata examples/localize_ufish_prior.json --output-dir localizations --export-trackpy
uv run --locked --extra gpu --extra example python examples/localize_ufish_prior.py --help
```

# Trackpy export

`--export-trackpy` writes an additional `trackpy.parquet` containing all converged
fits. It retains `covariance_valid`; unavailable position uncertainties remain
NaN. Positions, widths and amplitude come from the Gaussian fit.

| Columns | Values |
| --- | --- |
| `x`, `y`, `z` | Fitted pixel coordinates, relative to the image origin |
| `xum`, `yum`, `zum` | Fitted positions in micrometres, including the image origin |
| `frame`, `channel` | Original integer timepoint and channel indices |
| `signal` | Gaussian amplitude |
| `size_x`, `size_y`, `size_z` | Gaussian sigma in pixels along each axis |
| `ep_x`, `ep_y`, `ep_z` | Position standard errors in pixels along each axis |
| `covariance_valid` | Whether position covariance passed the production checks |

Mass and raw-intensity columns are omitted. For 3D linking, use
`pos_columns=['xum', 'yum', 'zum']` as in the
[Trackpy tutorial](https://soft-matter.github.io/trackpy/dev/tutorial/tracking-3d.html),
and process channels independently. Trackpy itself is only needed for linking.

Existing fit files can be exported without refitting:

```python
from examples.localize_ufish_prior import save_trackpy

save_trackpy("localizations/localizations.parquet")
```

`save_trackpy` streams the required columns and writes the additional file
atomically. `to_trackpy_dataframe` converts an Arrow table to a pandas DataFrame.
For programmatic exports, set `export_trackpy=True` in `save_localizations`.

# Results and tests

The returned dictionary (`LocalizationResult` is a type alias) contains metadata,
parameter names, candidate coordinates
in pixels/micrometres, source time/channel indices, ROI bounds and the production
`fit_rois` result. Poisson deviance is `fit_results["chi_sqrs"]`; truncation is
`fit_results["covariance_flags"]["truncated"]`.
`volume_results[(timepoint, channel)]` holds candidate IDs and any enabled PSF
diagnostics, including entries for empty volumes.

The function returns fit data and updates the centroid checkpoint when
`output_dir` is supplied. The CLI and `save_localizations` write
`localizations.parquet`, including vector/matrix columns and embedded metadata.
Enabled calibration also writes the original ImageJ `psf.tif` and
`focus_gradient_and_field_curvature.png` exports, prefixed by channel when needed.

Tests use production readers, fitting and exports with simulated counts.
CPU and GPU tests remain separate; GitHub Actions runs the CPU tests on Windows
and Ubuntu for pushes and pull requests:

```powershell
uv run --locked --group test-cpu pytest -m "not gpu"
uv run --locked --extra gpu --extra example pytest -m gpu
```
