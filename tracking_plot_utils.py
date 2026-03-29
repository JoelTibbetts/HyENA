'''Functions for handling saved tracking data (usually in .npy format)

Author
------
Joel Tibbetts (joel.tibbetts@unh.edu)

Notes
- These routines mostly handle the processing of .npy (x, y) tracking data 
and conversion into pandas dataframe objects.
'''

# Import standard modules
import numpy as np
import pandas as pd

# Import project-specific modules.
from osse_funcs import *
from globals_osse import *

# Kaipy imports
import kaipy.kaiH5 as kh5
import kaipy.kaiTools as kt

# Program constants
# 


'''Build pandas dataframe'''
def build_pandas_df(osse_fin, ena_fin=None, mhd_fin=None, dip_fin=None):
    '''
    Read in 1-3 .npy feature tracking files and add their components to a pandas DataFrame.
    Also calculates radial distances of tracked points.

    Args:
        osse_fin (str): Path to an osse.h5 file, used to obtain date/time information for the plot.
        ena_fin (str): Path to .npy file containing tracking info for direct LOS-projected ENA tracking.
        mhd_fin (str): Path to .npy file containing tracking info for MHD ground-truth tracking.
        dip_fin (str): Path to .npy file containing tracking info for dipole-projected ENA tracking.
    
    Returns:
        df (DataFrame): Dataframe containing tracking information.

    Notes:
        - ena/mhd/dip_fin are all optional, but at least one must be defined.
    '''
    import spacepy.toolbox

    # Make sure at least one input file is defined.
    if all(f is None for f in [ena_fin, mhd_fin, dip_fin]):
        print('At least one input file (ena_fin/mhd_fin/dip_fin) must be defined. Returning.')
        return
    
    # Initialize an empty dictionary.
    data_dict = {}

    # Use osse_fin (global) to read in date/time information.
    print(f'{osse_fin=}')
    # print(f'{mage_fin=}')
    n_steps, steps_arr = kh5.cntSteps(osse_fin)

    # Build MJD and datetime arrays.
    mjds = [kh5.tStep(osse_fin, stp, aID='MJD') for stp in steps_arr]
    secs = [kh5.tStep(osse_fin, stp, aID='time') for stp in steps_arr]
    dts = [kt.MJD2UT(mjd) for mjd in mjds]
    
    # Add time info to dictionary.
    data_dict['ut'] = dts

    # Load files and add data to dictionary.
    # Notes for all files:
    # - When loading, transpose (Npts,2)->(2,Npts) for plotting purposes. Would rather have (2,Npts) than (Npts,2)-shaped arrays.

    if ena_fin is not None:
        ena_data = np.load(ena_fin).T

        # Calculate radial distance of points.
        ena_rad = calc_r(*ena_data, z=0)

        # Calculate MLT of points.
        # First, calculate azimuthal positions (in radians).
        ena_azi = cart2pol(*ena_data)[1]
        ena_mlt = spacepy.toolbox.rad2mlt(ena_azi)
        
        # Add ENA tracking data to dict.
        data_dict['ena_x'] = ena_data[0]
        data_dict['ena_y'] = ena_data[1]
        data_dict['ena_r'] = ena_rad
        data_dict['ena_mlt'] = ena_mlt

    if mhd_fin is not None:
        mhd_data = np.load(mhd_fin).T

        # Calculate radial distance of points.
        mhd_rad = calc_r(*mhd_data, z=0)

        # Calculate MLT of points.
        # First, calculate azimuthal positions (in radians).
        mhd_azi = cart2pol(*mhd_data)[1]
        mhd_mlt = spacepy.toolbox.rad2mlt(mhd_azi)

        # Add MHD tracking data to dict. 
        data_dict['mhd_x'] = mhd_data[0]
        data_dict['mhd_y'] = mhd_data[1]
        data_dict['mhd_r'] = mhd_rad
        data_dict['mhd_mlt'] = mhd_mlt

    if dip_fin is not None:
        dip_data = np.load(dip_fin).T

        # Calculate radial distance of points.
        dip_rad = calc_r(*dip_data, z=0)

        # Calculate MLT of points.
        # First, calculate azimuthal positions (in radians).
        dip_azi = cart2pol(*dip_data)[1]
        dip_mlt = spacepy.toolbox.rad2mlt(dip_azi)

        # Add dipole-projected ENA tracking data to dict. 
        data_dict['dip_x'] = dip_data[0]
        data_dict['dip_y'] = dip_data[1]
        data_dict['dip_r'] = dip_rad
        data_dict['dip_mlt'] = dip_mlt

    # Convert data_dict to dataframe.
    df = pd.DataFrame(data_dict)
    df.set_index('ut', inplace=True)    # Make "ut" into the index of the dataframe.

    return df


def add_trackpt_to_map(track_fin, ax, step, radLine=True, mc='red', lc='red', fs=5, marker='+'):
    '''
    Given a .npy file with (x, y) tracking data, a set of axes, and a step #, 
    add a marker to ax for the tracked (x, y) point from track_fin at step.
    
    Optional args
    - radLine (bool) --> Whether to show a radial line from Earth to the tracked point.
    - mc --> Marker colorColor of the marker
    - lc --> Line color
    - fs --> Font size for radial line label
    - marker --> Symbol for MPL to use for the tracking point
    '''
    from matplotlib.transforms import Affine2D
    from matplotlib.markers import MarkerStyle
    # Read in the tracking data.
    x, y = np.load(track_fin)[step]

    # Calculate radial distance of point.
    rad = calc_r(x, y, z=0)

    # Calculate rotation for marker and radLine text.
    marker_angle = np.rad2deg(np.arctan2(y, x))+180
    # Add a marker where clicked.
    t = Affine2D().rotate_deg(marker_angle)
    
    # Add a marker to the plot.
    ax.plot(x, y, marker=MarkerStyle(marker=marker, transform=t), c=mc, zorder=3)
    
    # Add radial line.
    if radLine:
        # Add a dashed line from origin to marker location.
        rline, = ax.plot([0,0], [0,0], linestyle='--', color=lc, linewidth=0.5)
        rline.set_data([0,x], [0,y])
        # Caption the radial line with its length.
        ax.text(x/2., y/2., f'{rad:.2f}', ha='center', va='top', fontsize=fs, c='w',
                transform_rotates_text=True, rotation=marker_angle, rotation_mode='anchor')
    return
