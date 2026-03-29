'''Functions for plotting timeline data from tracking results.

Author
------
Joel Tibbetts (joel.tibbetts@unh.edu)
'''

# Import standard modules
import matplotlib.pyplot as plt
import pandas as pd

# Import project-specific modules.
from osse_funcs import *
from globals_osse import *

# Program constants
# 


def df_radius_timeline_plot(df: pd.DataFrame, start_dt=None, end_dt=None, 
                            rminmax=None, ax=None, dpi=100, 
                            title=None, subcaption=None, ms=None, t_interval=30, **kwargs):
    '''
    Plot features' radial distances from Earth over time for all series in df.
    
    Args:
        df (DataFrame): Dataframe containing tracking information.
        start_dt (datetime.datetime): LHS limit for timeline axis.
        end_dt (datetime.datetime): RHS limit for timeline axis.
        t_interval (int): timeline tick interval in seconds (default: 30s).

    Notes:
        - By default, if start_dt and end_dt == None, automatically set 
        timeline bounds to one step before/after the first/last non-NaN 
        value from all available tracks.
        - Assumes that any user-specified start_dt and end_dt are within 
        the timeline of df.
    '''
    # Set bounds for plot timeline if left unspecified.
    # NOTE: Assuming start_dt and end_dt are both valid timesteps.
    # NOTE: Defaults to one step before/after the first/last non-NaN values.
    if start_dt is None:
        start_dt = df.first_valid_index()
        # Make sure that start_i isn't before the first step in the sequence.
        start_i = max(df.index.get_loc(start_dt), 0)
        start_dt = df.index[start_i-1].round('1s')
        print(f'{start_dt=}')
    if end_dt is None:
        end_dt = df.last_valid_index()
        # Make sure that end_i isn't after the final step in the sequence.
        end_i = min(df.index.get_loc(end_dt), (len(df.index) - 2))
        end_dt = df.index[end_i+1].round('1s')
        print(f'  {end_dt=}')

    # Build the basic figure.
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 4), dpi=dpi)

    # Get labels for legend from kwargs.
    ena_label = kwargs.get('ena_r_label') if 'ena_r_label' in kwargs else 'Direct LOS-projected ENA OSSE'
    mhd_label = kwargs.get('mhd_r_label') if 'mhd_r_label' in kwargs else 'MHD equatorial Maxwellian ratio'
    dip_label = kwargs.get('dip_r_label') if 'dip_r_label' in kwargs else 'Dipole-reprojected ENA OSSE'

    # Check for ena_r/mhd_r/dip_r columns in df and add to plot.
    if 'ena_r' in df.columns:
        df['ena_r'].plot(ax=ax, style='x-', c='deepskyblue', label=ena_label, ms=ms)
    if 'mhd_r' in df.columns:
        df['mhd_r'].plot(ax=ax, style='.-', c='orange', label=mhd_label, ms=ms)
    if 'dip_r' in df.columns:
        df['dip_r'].plot(ax=ax, style='^-', c='r', label=dip_label, ms=ms)

    # Set up fig axes.
    ax.set_title('Earthward distance of feature edge [$R_E$]' if title is None else title)
    ax.set_ylabel('Radial distance [$R_E$]')
    ax.set_xlabel('Time [HH:MM:SS]')
    ax.grid(which='major', linestyle=':')
    ax.minorticks_off() # Hide unwanted minor ticks

    # Set xticks frequency and format as times.
    import matplotlib.dates as mdates
    # HACK: SecondLocator() offsets things by 30s if t_interval==60, but using a MinuteLocator() fixes this.
    if (t_interval == 60):
        ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=1))
    else:
        ax.xaxis.set_major_locator(mdates.SecondLocator(interval=t_interval))
    ax.set_xlim(start_dt, end_dt)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))

    if rminmax is not None:
        ax.set_ylim(*rminmax)

    # Make legend for each series in df.
    ax.legend(loc=4)

    # Add a custom caption to the figure.
    if subcaption is not None:
        # Bottom left corner
        ax.text(0.0,-0.21, subcaption, ha='left', va='bottom', fontsize=6, c='red', transform=ax.transAxes)

    return


def df_mlt_timeline_plot(df: pd.DataFrame, start_dt=None, end_dt=None, 
                         ylim=None, ax=None, dpi=100, 
                         title=None, subcaption=None, ms=None, t_interval=30, **kwargs):
    '''
    Plot features' magnetic local time (MLT) over time for all series in df.
    
    Args:
        df (DataFrame): Dataframe containing tracking information.
        start_dt (datetime.datetime): LHS limit for timeline axis.
        end_dt (datetime.datetime): RHS limit for timeline axis.

    Returns:
        ax (Axes object)

    Notes:
        - By default, if start_dt and end_dt == None, automatically set 
        timeline bounds to one step before/after the first/last non-NaN 
        value from all available tracks.
        - Assumes that any user-specified start_dt and end_dt are within 
        the timeline of df.
    '''
    # Set bounds for plot timeline if left unspecified.
    # NOTE: Assuming start_dt and end_dt are both valid timesteps.
    # NOTE: Defaults to one step before/after the first/last non-NaN values.
    if start_dt is None:
        start_dt = df.first_valid_index()
        # Make sure that start_i isn't before the first step in the sequence.
        start_i = max(df.index.get_loc(start_dt), 0)
        start_dt = df.index[start_i-1].round('1s')
        print(f'{start_dt=}')
    if end_dt is None:
        end_dt = df.last_valid_index()
        # Make sure that end_i isn't after the final step in the sequence.
        end_i = min(df.index.get_loc(end_dt), (len(df.index) - 2))
        end_dt = df.index[end_i+1].round('1s')
        print(f'  {end_dt=}')

    # Build the basic figure.
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 4), dpi=dpi)

    # Get labels for legend from kwargs.
    ena_label = kwargs.get('ena_mlt_label') if 'ena_mlt_label' in kwargs else 'Direct LOS-projected ENA OSSE'
    mhd_label = kwargs.get('mhd_mlt_label') if 'mhd_mlt_label' in kwargs else 'MHD equatorial Maxwellian ratio'
    dip_label = kwargs.get('dip_mlt_label') if 'dip_mlt_label' in kwargs else 'Dipole-reprojected ENA OSSE'

    # Check for ena_mlt/mhd_mlt/dip_mlt columns in df and add to plot.
    if 'ena_mlt' in df.columns:
        df['ena_mlt'].plot(ax=ax, style='x-', c='deepskyblue', label=ena_label, ms=ms)
    if 'mhd_mlt' in df.columns:
        df['mhd_mlt'].plot(ax=ax, style='.-', c='orange', label=mhd_label, ms=ms)
    if 'dip_mlt' in df.columns:
        df['dip_mlt'].plot(ax=ax, style='^-', c='r', label=dip_label, ms=ms)

    # Set up fig axes.
    ax.set_title('MLT of tracked feature' if title is None else title)
    ax.set_ylabel('MLT [hours]')
    ax.set_xlabel('Time [HH:MM:SS]')
    ax.grid(which='major', linestyle=':')
    ax.minorticks_off() # Hide unwanted minor ticks

    # Set xticks frequency and format as times.
    import matplotlib.dates as mdates
    # HACK: SecondLocator() offsets things by 30s if t_interval==60, but using a MinuteLocator() fixes this.
    if (t_interval == 60):
        ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=1))
    else:
        ax.xaxis.set_major_locator(mdates.SecondLocator(interval=t_interval))
    ax.set_xlim(start_dt, end_dt)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))

    if ylim is not None:
        ax.set_ylim(ylim)

    # Make legend for each series in df.
    ax.legend(loc=4)

    # Add a custom caption to the figure.
    if subcaption is not None:
        # Bottom left corner
        ax.text(0.0,-0.21, subcaption, ha='left', va='bottom', fontsize=6, c='red', transform=ax.transAxes)

    return #ax


def df_stack_timeline_plot(df: pd.DataFrame, start_dt=None, end_dt=None, ylim=None, rminmax=None, 
                           dpi=300, figSz=(10,8), suptitle=None, mlt_title=None, rad_title=None, 
                           subcaption=None, ms=None, t_interval=30, **kwargs):
    '''
    Combine r & MLT timeline plots into a single figure with a shared time axis.
    
    Unique combo fig-focused args of note:
        dpi, suptitle, subcaption
    '''
    fig, axs = plt.subplots(2, 1, layout='constrained', sharex='col', figsize=figSz, dpi=dpi)

    df_mlt_timeline_plot(df, ax=axs[0], start_dt=start_dt, end_dt=end_dt, ylim=ylim, title=mlt_title, ms=ms, t_interval=t_interval, **kwargs)
    df_radius_timeline_plot(df, ax=axs[1], start_dt=start_dt, end_dt=end_dt, rminmax=rminmax, title=rad_title, ms=ms, t_interval=t_interval, **kwargs)

    if suptitle is not None:
        fig.suptitle(suptitle)
    
    # Add a custom caption to the figure.
    if subcaption is not None:
        # Bottom left corner
        axs[1].text(0.0,-0.21, subcaption, ha='left', va='bottom', fontsize=6, c='red', transform=axs[1].transAxes)

    return
