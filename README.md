[![DOI](https://zenodo.org/badge/817801240.svg)](https://zenodo.org/doi/10.5281/zenodo.13301868)

# ice_deformation_analysis
Utilities to analyse sea ice deformation from RGPS, Sentinel, neXtSIM, etc

## Installation

```bash
pip install git+https://github.com/nansencenter/ice_deformation_analysis
```

or from a local clone:

```bash
pip install .        # regular install
pip install -e .     # editable install for development
pip install ".[nextsim]"  # with neXtSIM mesh support (pynextsim)
```

`cartopy` can be easier to install with conda: `conda install -c conda-forge cartopy`.

## Usage

The processing steps live in `pysida.scripts` and can be run as modules, e.g.:

```bash
python -m pysida.scripts.d_compute_deformation <pairs.npz>
```
