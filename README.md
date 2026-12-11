# localize-psf
This repository contains code for localizing diffraction limited fluorescent objects, fitting spots to various
different point-spread function (PSF) models, and other related image analysis tasks. The tools
contained here are general purpose, and they have been split into a separate package
so that both the [mcSIM code](https://github.com/QI2lab/mcSIM) and the
[OPM code](https://github.com/QI2lab/OPM) can use them.

## Installation

Clone the repository and install its locked environment:

```bash
git clone https://github.com/QI2lab/localize-psf.git
cd localize-psf
uv sync --locked --extra gpu --extra example
```

## Usage

Run batch localization on an OME-Zarr store or OME-TIFF using a JSON
configuration. The highest resolution is selected automatically:

```bash
uv run --locked --no-sync python -m localize_psf.batch image.ome.zarr --metadata localization.json --output-dir results
```

Start with [localization.json](examples/localization.json), or configure settings
interactively with [napari-localize-psf](https://github.com/QI2lab/napari-localize-psf).
Localizations are saved as Parquet files in the output directory.

For numerical data, pass an array and parameters directly to core:

```python
from localize_psf.config import LocalizationConfig
from localize_psf.workflow import localize_ufish_prior

result = localize_ufish_prior(image, LocalizationConfig(), model="3d")
parameters = result["fit_params"]
```

The plugin handles image selection, controls and visualization. U-FISH,
candidate batching, Gaussian fitting and uncertainty calculations run here.
See the [U-FISH example](examples/localize_ufish_prior.md) for model names,
calibration and the separate file/JSON adapter.

# Examples
Scripts illustrating example usage of localize-psf are available in [examples](examples).
Associated data necessary to run some of these examples can be downloaded from [Zenodo](https://doi.org/10.5281/zenodo.10022862).
These scripts assume this data has been placed in a directory called `examples/data`

## [psf_calibration.py](examples/psf_calibration.py)
Estimate the 3D PSF of a microscope from an image of many diffraction limited beads on a coverslip


# Contents

## [localize.py](localize_psf/localize.py)
Tools for localizing diffraction limited spots from image data. This is primarily intended as
support for FISH spot finding and PSF fitting. This code is also the basis of
FISH spotfinding on the OPM, although the tilted/skewed geometry functions are contained in
[OPM repository](https://github.com/QI2lab/OPM). The localization routines can be run in parallel, either
on the CPU using multiprocessing with [dask](https://www.dask.org/) or on the GPU using a modified version of
[GPUfit](https://github.com/QI2lab/Gpufit)

The module contains a high-level function for localizing diffraction limited objects in a 3D image,
`localize_beads_generic()`. This function is designed to work with extensible fit `model` and `filter` objects.

It also contains a high-level function for determining an experimental point-spread function and fitting
an image containing many 3D diffraction limited spots to a PSF model, `autofit_psfs()`.

## [fit_psf.py](localize_psf/fit_psf.py)
Tools for working with point-spread functions (PSF's), optical transfer functions (OTF's) and etc.
The most realistic functions rely on the
[psfmodels](https://pypi.org/project/psfmodels/) package.

## [affine.py](localize_psf/affine.py)
Tools for working with affine transformations. These include manipulating transformation matrices
and fitting affine transformations from coordinate data or raw image data). The fitting
options include a simple implementation of the RANSAC algorithm

## [fit.py](localize_psf/fit.py)
Tools for non-linear least squares fitting. The most important function is `fit_least_squares()`
which is a wrapper aroung `scipy.optimize.least_squares()` with extra support for fixing
parameters. The most commonly used function is `fit_model()` which is used for fitting nD data
arrays  to various models.

## [camera.py](localize_psf/camera.py)
Tools for simulating the action of a camera and imaging models more generally. This includes binning, simulating
shot noise and readout noise, etc.

## [rois.py](localize_psf/rois.py)
Tools for dealing with regions of interest (ROI's)

# Docs
Documentation is generated from function docstrings and built with Sphinx. e.g. navigate to `docs` and run
```
make html
```
Then open `docs/_build/html/index.html` in your browser
