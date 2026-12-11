# Locked development environments

`pyproject.toml` owns distribution metadata (`localize_psf`, import `localize_psf`),
runtime dependencies, optional features and build requirements. The tested CPU
environment uses Python 3.12.10, uv 0.11.30 and Hatchling 1.27.0. Python >=3.12
is required. GPL-3.0-only licensing is preserved.

```powershell
uv lock
uv sync --locked --group test-cpu
uv run --locked --group test-cpu pytest -m "not gpu"
uv build
```

The default profile uses no CUDA toolkit or GPUfit. It installs the package
editable into `.venv`; wheels and sdists go into ignored `dist`. The development
lock includes optional resolutions but does not install them unless selected.
Build isolation pins Hatchling independently of the development lock.

GPU localization requires the QI2lab `opm-ptv` native fork, `pyGpufit==1.2.0`,
with the public constrained API, cuBLAS and float32 capability ABI 3. The
[upstream merge](https://github.com/QI2lab/Gpufit/commit/30185b039346ab5ae43b08d2bc6032abaa9741a9)
preserves upstream model IDs 0--14 and moves the microscopy models to 15--18:
`GAUSS_3D_ARB`, `GAUSS_LOR_3D_ARB`, `GAUSS_3D_ROT_ARB` and `GAUSS_3D_ASYM_ARB`.
Localization uses these named constants; GPUfit validates its native manifest
when fitting. ABI 2 installations must be rebuilt and reinstalled.

The `gpu` extra installs `cupy-cuda12x[ctk]` and the CI-built GPUfit 1.2.0
wheel selected for Linux x86-64 or Windows x64. Both wheel URLs are pinned to
their release-asset SHA256 digests. The wheels bundle the native GPUfit and
cuBLAS libraries, while CuPy's `ctk` extra supplies its CUDA runtime libraries.
No cuCIM dependency is included.

On either supported platform, run the following directly from this checkout:

```powershell
uv sync --locked --extra gpu
```

Add `--extra example` to install CUDA PyTorch and the U-FISH workflow. Consumer
installations need no compiler, system CUDA toolkit, Conda installation or
manual toolchain activation. The NVIDIA driver remains the only host
prerequisite for GPU execution. Other operating systems and architectures are
not supported by the declared GPU extra.

The example dependencies explicitly include ONNX Runtime: U-FISH declares the
`onnx` model-format package but leaves inference runtimes to its consumers.
Linux and Windows use `onnxruntime-gpu[cuda,cudnn]>=1.21,<1.26`, aligned with
CUDA 12 and cuDNN 9; other platforms use the CPU runtime. The GPU runtime also
provides CPU execution when no CUDA device is available. PyTorch is pinned to
2.9.0 on Linux and Windows in distribution metadata as well as the lock, so
installers that do not use the project sources cannot select a CUDA 13 build.
`uv sync` uses the configured CUDA 12.9 PyTorch index.

Before loading ONNX weights, the detector preloads the installed runtime
libraries using ONNX Runtime's loader. It follows the current PyTorch CUDA
device and verifies the session's active providers, raising if CUDA setup
failed and ONNX Runtime fell back to CPU. Detection uses CPU automatically
when CUDA is unavailable. The existing batch fitting workflow still requires
CUDA. The library-loading details are handled internally.

The pinned U-FISH ONNX loader also calls `_device.startswith("cuda")` before
resolving the default device, so a standalone `UFish().load_weights()` raises
`AttributeError` before session creation. Our loader passes a resolved device
string. The upstream correction is to inspect `self.device.type` instead of
the unresolved `_device` value; resolving the public `device` property before
loading weights also avoids this upstream bug.

Native wheel builds use `build_support` to create release wheels from the
pinned QI2lab/Gpufit revision. Its isolated Linux and Windows toolchains never
fall back to a system CUDA installation.

Linux native builds use the declared CUDA 12.9/GCC 13 toolchain with a glibc
2.28 sysroot. The build audits the compiled wheel with the pinned `auditwheel`
and labels it `py3-none-manylinux_2_28_x86_64` only after checking its ELF
dependencies. CI loads the resulting library and runs the native ABI unit
tests on Ubuntu 22.04 (glibc 2.35), the base of Linux Mint 21.3. The compiled
architecture set includes native `sm_86` code for RTX 3090 and RTX A6000 GPUs; those GPUs
therefore do not need newer-toolkit PTX compilation on a CUDA 12 driver.

The same Linux wheel covers both deployment targets without separate builds:

| Operating system | GPU | Driver | CUDA build target |
| --- | --- | --- | --- |
| Linux Mint 21.3 | GeForce RTX 3090 | 535.309.01 | CUDA 12.9, native `sm_86` |
| Ubuntu 22.04.5 LTS | RTX A6000 | 580.178.04 | CUDA 12.9, native `sm_86` |

Driver 535 uses CUDA 12 minor-version compatibility for the native code; newer
drivers such as 580 run CUDA 12 binaries through backward compatibility. The
driver's maximum reported CUDA version does not select the build SDK.
Both builds use the CUDA SDK pinned in `build_support/pyproject.toml`.

The hosted Ubuntu 22.04 job verifies its glibc 2.35 baseline, builds and audits
the portable wheel, runs compiled-library ABI unit tests including the `sm_86`
target, and uploads the wheel with its SHA256 digest for pull requests, pushes
to `main`, and release tags. The optional self-hosted GPU job downloads that
same run's artifact, verifies its digest and ABI, and runs real CUDA unit and
integration tests.
It never substitutes an older release wheel for the just-built artifact.

The existing `gpufit-wheels-v1.2.0-r1` Linux artifact requires `GLIBC_2.38`
and cannot load on Mint 21.3 or Ubuntu 22.04. The portable replacement is
configured as `gpufit-wheels-v1.2.0-r2` in
`[tool.localize-psf.gpufit-wheels]` in `pyproject.toml`. It replaces the Linux
dependency for all supported Linux x86-64 systems; separate Mint and Ubuntu
wheels are unnecessary. The existing release assets and digests stay immutable.

Use the same root project for local GPU integration:

```powershell
uv sync --locked --extra gpu --extra example --group test-cpu
uv run --locked --no-sync python -c "import pygpufit.gpufit as gf; print(gf.get_capabilities())"
```

The root lock selects the appropriate immutable platform wheel. To replace an
old native binary, use
`uv sync --locked --extra gpu --reinstall-package pygpufit`.
GPUfit's build defaults select cuBLAS and
float32. Linux source builds, 64 core GPU unit and integration tests (including
Monte Carlo simulations), and the U-FISH integration test have been validated
on Ubuntu 26.04 x86_64 with a TITAN RTX, CUDA 12.9 and GCC 13.4.

The [U-FISH localization example](../examples/localize_ufish_prior.md) covers
3D localization, optional PSF averaging and microscope calibration, time/channel
batching and command line usage. Install its dependencies with the `example`
extra. The optional uv environments select CUDA PyTorch. Unit and integration
tests are separate for CPU and GPU. The `test-cpu` group supplies TensorStore
and Typer for hosted CPU tests.

Tests are unit tests or integration tests and execute production code directly.
Simulations supply input images, noise and physical parameters. Package modules,
functions and models are never replaced by mocks, spies or duplicated algorithms.
The compiled ABI remains a required unit test in the CUDA build jobs.

GitHub Actions runs the existing CPU/distribution checks on Windows and Linux.
The [CUDA build workflow](../.github/workflows/gpu.yml) also runs on every
push to `main` and pull request with Ubuntu 22.04 and Windows Server 2022,
Python 3.12.10 and uv 0.12.3. Both jobs start with an empty uv cache, run
`uv sync --locked --extra gpu`, and run production build-support and compiled ABI
unit tests. The ABI unit tests check the pinned native source, precision,
toolchain and required cuBLAS runtime artifacts. They use the `pyproject.toml`
toolchains without a system CUDA SDK or GPU. Windows uses MSVC 14.38 with the
pinned CUDA 12.8 SDK; the workflow installs the MSVC component if the runner
image no longer includes it. Linux uses CUDA 12.9 and GCC 13. Both jobs verify
their native library and both cuBLAS runtime libraries (`.dll` on Windows, `.so`
on Linux). These hosted jobs test the `gpu` extra. CPU example checks remain part of the existing CPU
workflow.

The CUDA build job also builds the locked GPUfit source as one `py3-none`
wheel for each supported platform: Windows x64 and Linux x86-64. It installs
that wheel into the locked project environment and runs the production native
ABI unit tests before uploading the wheel and its SHA256 digest as workflow
artifacts. Pushing the release tag declared in `pyproject.toml` publishes both
platform wheels and digests as versioned GitHub Release assets. Alternatively,
dispatch the workflow from the release branch with **publish_release** enabled;
it creates the declared tag at the source commit when publishing. Each new
release must use a new tag; published assets are never replaced.

The release job checks both wheel files against the build jobs' recorded
checksums before preparing their dependency URLs. After publishing the assets,
it regenerates `uv.lock`, validates the lock and distribution build, and commits
both platform dependency pins to the source branch. This uses the actual
published wheel hashes rather than predicting the bytes of a future build.
Until that job succeeds, dependencies continue to use the previous release.
The repository must allow its Actions token to push dependency updates to the
release branch. Tag builds select the branch whose head matches the tag (the
default branch wins if it also matches); ambiguous branches require a workflow
dispatch from the intended branch.

Downstream packages with an immutable Git dependency, including
`napari-localize-psf`, must then pin the resulting dependency-update commit and
regenerate their lockfile so they install the portable wheel too.

To automate numerical CUDA tests, register a Linux x86_64 self-hosted runner
with the `gpu` label and a working NVIDIA driver. In Actions, select **CUDA
builds**, choose **Run workflow**, and enable **run_gpu_tests**. That
optional job requires a visible CUDA device and runs the core GPU tests;
it excludes the U-FISH example and Monte Carlo suite. Pushes and pull requests
do not schedule jobs on that runner.

The modified fitting path uses existing SciPy/model fits serially on CPU and the
public QI2lab native APIs on GPU. Dask and zarr-python are optional only for the
retained legacy PSF calibration plotting/results feature (`legacy-calibration`).
They are absent from default and local GPU localization installations.

`localize.fit_rois` accepts numeric `bounds=(lower,upper)`, independently broadcast
from `(nparams,)` or given per fit. Explicit bounds bypass guesses; guessed bounds
exclude padding. Initial/fixed values must be feasible before and after float32
conversion. Parameters retain optimizer conventions, preserving fixed values and
constraints rather than normalizing widths/angles after optimization. `weights`
are nonnegative LSE objective multipliers; Poisson MLE is explicit and GPU-only.
MLE batches are grouped by valid ROI length as well as constraint pattern and
trimmed before dispatch: zero-valued padding is invalid in GPUfit's Poisson
gradient and Hessian. Results retain their original candidate order.
The high-level `localize_beads_generic` forwards these controls and accepts a
physical ZYX `origin`, applied once when building coordinates. Its image-shaped
weights use the same ROI packing as the data. Empty outputs retain array shapes
and candidate IDs. Optimizer failures and acceptance-filter decisions are distinct.
# GPU model and uncertainty execution

## Batch settings

`localize_psf.config.LocalizationConfig` owns the version 1 JSON contract in
[localization.schema.json](localization.schema.json). The supplied
[configuration](../examples/localization.json) uses the same detector and
parameter-policy adapters as an interactive caller. Version 1 rejects unknown
settings, unsupported versions, nonfinite numbers and implicit type coercion.
Legacy optical metadata remains supported by the example and packaged runner.

```bash
python -m localize_psf.batch INPUT --metadata CONFIG.json --output-dir OUTPUT
```

Use the existing uv environment with the `gpu` and `example` extras installed.
The runner requires a real CUDA GPU and uses the package-managed GPUfit toolchain.
It reads OME-Zarr through yaozarrs/TensorStore and OME-TIFF through tifffile,
preserves stored axes and transforms, and honors explicitly exported calibration.
yaozarrs owns OME-Zarr metadata conversion and transform composition. Opening
and selecting an image keeps a lazy TensorStore view. Inference reads only the
current volume or XY plane; fitting gathers ROI samples without rereading a
whole volume. Batch detection reuses its loaded model without retaining input
or enhancement images, and fitting reuses CUDA allocations between batches.
`preview` describes interactive reproduction scope. The optional top-level
`crop_zyx_px` restricts every selected volume to half-open source-pixel bounds
`[z_start, z_stop, y_start, y_stop, x_start, x_stop]`. A null crop uses the full
spatial image. Detection, tilt calibration and fitting ROI reads use the crop;
candidate pixels, ROI bounds and fitted positions retain full-source geometry.
Changing a crop invalidates centroid checkpoints, including an equal-sized crop
at another location. `batch_axes=true` processes all times and channels; otherwise
the explicit `timepoint` and `channel` select them. In 2D, each XY plane is
processed separately with fixed physical Z and `sz=1 µm`. The
`psf_model="gaussian"` setting fits one shared XY width;
`psf_model="asymmetric_gaussian"` fits independent X/Y widths using the native
asymmetric Gaussian. Both widths use the shared `sxy` bounds/initial-value
policy. Asymmetric Gaussian configuration requires `fit_model="2d"`.

Python callers can pass `model="2d_symmetric"`, `"2d_asymmetric"`, `"3d"`,
or `"3d_tilted"` to `localize_ufish_prior` to override the two configuration
fields for one call. The override is validated and returned as `result["config"]`;
the supplied configuration is not modified. Each result includes its
native `parameter_names`: 7 values for symmetric 2D/3D, 8 for asymmetric 2D,
and 11 for tilted 3D. Parquet and Trackpy preserve the separate X/Y widths.

Centers use µm offsets from each prior. Explicit bounds intersect the ROI;
null starts retain production estimates, and infeasible starts are rejected
without clipping. All candidate rows and fitting/uncertainty evidence are kept.
Centroid checkpoints include source geometry, weights, dimensional mode, blend,
threshold, edge exclusion, inference batch size and preprocessing policy.
Changing detection settings requires another output directory; fit-only changes
reuse centroids.

Interactive callers save current JSON with `LocalizationConfig.save` and
copy a quoted terminal command using their own installed interpreter. They do
not launch or manage a batch process. The example script retains its CLI and
exports through the packaged workflow. Upstream tests call the production
adapters directly; plugin UI tests stay in the plugin repository.

## Core and adapter boundary

`workflow.localize_ufish_prior(data, config)` is a numerical pipeline: batched
U-FISH detection followed by localization of its candidates. It accepts arrays
or TensorStore with YX/ZYX/TCZYX axes and one `LocalizationConfig`, and returns
flat fit arrays. `detect_candidates` and `fit_candidates` expose the two stages.
The pipeline delegates to the same `processing.Detector` and `fit_spots` used
by previews. Fit policies, Gaussian models, tilt calibration and uncertainty
calculations are implemented only in core.

The plugin selects data, collects parameters, calls core, and visualizes the
returned arrays. It contains no fitting implementation. File readers, exported
JSON, source selection/cropping, checkpointing, tables and plotting live in
`localization_io`; the terminal entry point is `batch`. PSF averaging and focus
analysis are numerical functions in `psf_analysis`.

`localization_io.run_localization` accepts a `LocalizationConfig` or its version
1 exported JSON. Unversioned metadata dictionaries are unsupported. A batch
configuration uses one wavelength and fit policy for its selected channels;
run separate configurations for different optical parameters.

## Model execution

With `use_gpu_filter=True`, the high-level path keeps images, detected peaks,
duplicate filtering, coordinate conversion, ROI gathering, variance/weight maps,
and initial Gaussian parameter estimates on CUDA. `prepare_rois` selects its
backend from the input image and preserves the existing C-order/NaN-padding
contract. Only packed arrays are transferred when the public native GPUfit API
needs its host buffers. Returned filtered images remain CuPy arrays.

The four microscopy models reuse their existing model and derivative code with
CuPy arrays, including rotated models and batched ROI coordinates. Device arrays
stay on CUDA through model evaluation; CPU calculations remain available as test
references. Package startup uses NVIDIA's `cuda.pathfinder` to preload CUDA
component libraries before importing CuPy. On Windows, CUDA 12 component wheels
have no single CUDA root; the corresponding CuPy path warning is filtered only
after the runtime and NVRTC load and NVRTC is located in that wheel layout.
Other warnings remain visible. CPU installations import without CUDA components.

The local test runner uses the package CUDA components and keeps its kernel
cache inside the ignored build directory:

```powershell
./scripts/run_gpu.ps1 -CommandArguments @('pytest', '-q', 'tests/test_gpu_psf_derivatives.py')
```

The runner clears inherited CUDA path variables for the command and restores
them afterward. It uses the root project's locked environment and never
modifies persistent environment variables or installs packages.
# Localization uncertainty

All four native microscopy models are tested with noisy LSE and Poisson MLE
simulations. LSE fits are compared with the production CPU fitter; Poisson MLE
fits are checked against simulated centers and the production model's numerical
Jacobian.
Eight held-out Gaussian/Poisson coverage cases use 240 noisy CUDA-generated images
each, two brightnesses, two depths, and anisotropic ZYX sampling. Their predeclared
binomial coverage and whitened-residual/bias checks passed. Per-case reports are
written under ignored `build/covariance-validation`; experimental controls remain
pending because none were supplied.

```powershell
./scripts/run_gpu.ps1 -CommandArguments @('pytest', '-q', 'tests/test_gpu_uncertainty_validation.py')
```

`fit_rois(..., use_gpu=True, return_covariance=True)` evaluates the existing PSF
derivatives and undamped free-parameter information on CUDA in bounded batches
(default 32 ROIs), using float64 CuPy linear algebra. The full nuisance-parameter
covariance is solved before extracting `center_covariance_zyx`; off-diagonal terms
are retained. The native fitting ABI still takes host float32 NumPy buffers;
the uncertainty postpass has explicit transfers and does not imply zero-copy fitting.

Choose the noise convention explicitly:

- `estimated_gaussian`: weighted residual variance scales inverse information.
  Weights specify relative independent variances under this model.
- `calibrated_gaussian`: supply positive `variances` separately from LSE objective
  `weights`. Inverse-variance weights give inverse information; other weights,
  including unweighted heteroscedastic fitting, give the estimator's sandwich
  covariance. Known variance is never scaled by the observed residual.
- `poisson`: requires native `estimator='MLE'` and positive fitted means. It uses
  Poisson Fisher information. This convention does not describe camera read noise
  or correlated statistics after deskewing/deconvolution.

The result includes full `covariance`, `center_covariance_zyx`, method/backend,
information condition number, active bounds, validity, and named quality flags.
Failed fits, ill-conditioned information, fixed centers, active bounds, saturation,
truncation, unresolved overlap, or model mismatch invalidate center covariance.
Callers supply observed quality flags; their absence is not a calibration claim.
Invalid center covariance is NaN and must be excluded from covariance-based linking.
No numerical repair or arbitrary fallback covariance is supplied. Fixing nuisance
parameters makes uncertainty conditional on those values and excludes uncertainty
in their independent calibration.

`localize_beads_generic` packs an image-shaped `variances` map through the existing
ROI preparation and forwards covariance controls. CPU fitting is retained for
independent references: its already-computed covariance is propagated without a
second fit, and `absolute_sigma=True` disables residual scaling in the lower fitter.
Production PTV uses CUDA; CPU fitting is a test reference only.

Artifact acceptance also runs in fresh, locked uv projects outside the source
checkout. It validates the portable wheel, reconstructs a wheel from the sdist,
checks package/license contents, and runs production unit and integration tests,
including GPUfit ABI 3 validation. GPU artifact checks install the fork through
the `gpu` extra with the same package-managed build toolchain.

```powershell
./scripts/run_gpu.ps1 -CommandArguments @('python', 'scripts/check_artifacts.py')
```

```powershell
./scripts/run_gpu.ps1 -CommandArguments @('pytest', '-q', 'tests/test_localization_covariance.py')
```
