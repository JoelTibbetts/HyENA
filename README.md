# HyENA: An Observing System Simulation Experiment for Hypothetical ENA Imagers

[![DOI](https://zenodo.org/badge/1195658951.svg)](https://doi.org/10.5281/zenodo.19324193)

In this `README`: 
- Overview of important files and subroutines used for producing synthetic ENA imagery from a MAGE run
- Instructions for running the *HyENA* OSSE pipeline and producing some figures

## Data files & directories

### Directories
- gam_data --> GAMERA `*.gam.h5` files
- chop_xml_files --> `xml` script files for configuring runs of `chopio.F90` from [Kaiju](https://github.com/JHUAPL/kaiju) to construct OSSE viewing grid `eb3.h5` files from GAMERA `HDF5` input.
- tracking_data --> `.npy` files containing a single Nx2 array representing a series of coordinates to plot atop certain tracking maps. N should match # of steps in a time series from either a `gam.h5`, `eb3.h5`, or `osse.h5` file.

### Data files
- `294-1_msphere_0008_0008_0001_####_####_####.gam.h5`
    - Case Study #1: 2013-03-17 07:16:00 - 07:30:00 UT
- `1447-1_msphere_0008_0008_0001_####_####_####.gam.h5`
    - Case Study #2: 2013-03-17 16:55:00 - 17:05:00 UT
- `654-1_msphere_0008_0008_0001_####_####_####.gam.h5`
    - Case Study #3: 2013-03-17 10:15:00 - 10:35:00 UT

### Processed OSSE file names expected by figure-making `.ipynb`s
Note: All virtual imagers for these runs assume a cartesian SM vantage point of (0,0,7) $R_E$, oriented toward nadir unless specified otherwise.
- `chopRTP_cone_test_125.osse.h5` --> Case Study #1 (aimed 30° tailward from nadir)
- `chopRTP_cone_test_99.osse.h5` --> Case Study #1 (aimed toward nadir)
- `chopRTP_cone_test_87.osse.h5` --> Case Study #2
- `chopRTP_cone_test_92.osse.h5` --> Case Study #3


## Setup notes
- User should specify paths to data files using `globals_osse.py` before first-time use.


## Example HyENA pipeline steps
Producing a `chopRTP_cone_test_125.osse.h5` file for use with ENA visualization routines

Assumes: 
- Path defined to input MAGE files of naming convention `294-1_msphere_0008_0008_0001_0000_0000_0000.gam.h5`

Pipeline overview:
1. Run `chopio.F90`/`chop.x` using configuration defined in `chopRTP_cone_test_125.xml` to construct imaging FOV grid with interpolated MHD moments from GAMERA
2. Call `runOSSE.py` from command line to calculate LOS-integrated ENA fluxes from MHD moments
    - Generates `chopRTP_cone_test_125.osse.h5`
3. Call `fluxPlotParallel.py` or `ratioPlot.py` to generate ENA flux maps or ENA flux ratio maps (see paper for description)


## Code files of note
`.py` files
- globals_osse.py
- runOSSE.py
- osse_funcs.py
- osse_ephemeris_utils.py
- osse_plot_utils.py
- fluxPlotParallel.py
- ratioPlot.py
- mhd_plot_utils.py
- mlt_plot_utils.py
- tracking_plot_utils.py
- timeline_plotters.py
- dipole_projection.py
- Lt_roots.py
- h5TimeUtils.py
- istarmap.py

Jupyter notebooks (primarily for making figures for <u>*HyENA: An Observing System Simulation Experiment for Hypothetical ENA Imagers*</u>)

- Figs_Planar_Ratio_Maps.ipynb --> Figs related to planar projections
- Figs_Tracking_Timelines.ipynb --> Figs of $(r, MLT)$ from tracking sequences
- Figs_Slice_and_LOS.ipynb --> Figs for plotting quantities along meridional slices and lines of sight (LOS) of an imaging FOV grid
- Figure_02_NB.ipynb --> Does what it says on the box.
- Figure_03_NB.ipynb
- Figure_04_NB.ipynb
- Figure_13_NB.ipynb