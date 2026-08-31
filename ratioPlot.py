'''
Routines for plotting the ratio of ENA fluxes above and below a specific energy.
When called as a script, make and save plots using the specified projection (skymap or planar) 
for all available steps in a specified OSSE run. Uses osse.h5 output of runOSSE.py as input.

Author
------
Joel Tibbetts (joel.tibbetts@unh.edu)

Notes:
- Example call: python ratioPlot.py -type planar -fin ./osse_files/chopRTP_cone_test_X.osse.h5 -fout X -pos [0,0,7] -att [0,0,-1] -pm [-1,0,0] -ss -cr
    - CLI version saves skymaps and planar maps to the same directory under IMG_DIR/ratio/ by default.
    - Calling CLI version with "-type both" and "-do_dipole" will place planar maps in a unique "_dipole" dir, while skymaps will retain their original directory.
- For cases where the user-specified ratio energy "ratE" exactly matches an energy channel in the input .h5 file, 
arbitrarily choosing to treat such values as being "above" ratE for ratio calculation purposes.
'''


# Import standard modules.
import argparse
import os

# Import supplemental modules.
# 

# Import project-specific modules.
from osse_funcs import *
from osse_plot_utils import *
from globals_osse import *


# Program description.
description = '''Make an ENA flux "ratio" image of the specified type (skymap or SM-equatorial-projected) for all timesteps in an OSSE run.'''

# Default top-level images directory for saving figs.
default_dir_out = os.path.join(IMG_DIR, 'ratio/')


def create_command_line_parser():
    '''Create the command-line argument parser.

    Create the parser for command-line arguments.

    Parameters
    ----------
    None

    Returns
    -------
    parser : argparse.ArgumentParser
        Command-line argument parser for this script.
    '''
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '-type', choices=('planar', 'skymap', 'both'), required=True,
        help='Which type of plot(s) to make.'
    )
    parser.add_argument(
        '-ratio_e', '-ratE', type=float, default=40,
        help='Energy (in keV) to integrate ENA fluxes above/below before taking their ratio (default: %(default)s).'
    )
    parser.add_argument(
        '-cap_ratio', '-cr', action='store_true', default=False,
        help='Lock colorbar max to fixed value across multiple timesteps in a series of plots (default: %(default)s).'
    )
    parser.add_argument(
        '-c_max', '-cmax', type=float, default=None,
        help='Ratio value to cap colorbar at (default: %(default)s). \
            If -cap_ratio==True but -cmax==None, this cap is calculated automatically \
                based on the max value calculated from all steps in the input file.'
    )
    parser.add_argument(
        '-cmp', '-cmap', type=str, metavar='cmp', default='mako',
        help='Name of a colormap in the cmap library (e.g., "mako" or "emerald") to pass to pcolor()/pcolormesh() \
            (default: %(default)s).'
    )
    parser.add_argument(
        '-fin', type=str, metavar='f_in',
        help='Name of input HDF5 file (processed OSSE output).'
    )
    parser.add_argument(
        '-fout', type=str, metavar='f_out',
        help='Top-level name of images to be saved.'
    )
    parser.add_argument(
        '-d', '-outdir', type=str, metavar='imgdir', default=default_dir_out,
        help='Directory (top-level) to save images to (default: %(default)s).'
    )
    parser.add_argument(
        '-do_dipole', '-doDip', '-dip', '-reproj', action='store_true', default=False,
        help='Reproject planar plots according to LOS-dipole tangency (default: %(default)s).'
    )
    parser.add_argument(
        '-sat', type=int, metavar='sat_no', default=None,
        help='Satellite number (1 or 2) if using CDAWeb to get ephemeris for TWINS (default: %(default)s).'
    )
    parser.add_argument(
        '-pos', type=str, metavar='sat_pos', default='[0,0,7]',
        help='Satellite position in SM coordinates (default: %(default)s).'
    )
    parser.add_argument(
        '-att', type=str, metavar='sat_att', default='[0,0,-1]',
        help='Satellite polar pointing vector in SM coordinates (default: %(default)s).'
    )
    parser.add_argument(
        '-pm', type=str, metavar='sat_pm', default='[-1,0,0]',
        help='Satellite azimuthal pointing vector in SM coordinates (default: %(default)s).'
    )
    parser.add_argument(
        '-overlay', '-ol', action='store_true', default=False,
        help='Add L-shell and Earth limb overlays to a skymap (default: %(default)s).'
    )
    parser.add_argument(
        '-tail_ruler', '-tr', action='store_true', default=False,
        help='Add downtail -x axis ruler to a skymap (default: %(default)s).'
    )
    parser.add_argument(
        '-eq_grid', '-eg', action='store_true', default=False,
        help='Add equatorial SM grid elements to a skymap (default: %(default)s).'
    )
    parser.add_argument(
        '-merid_grid', '-xzg', '-meg', action='store_true', default=False,
        help='Add meridional (X-Z) SM grid lines to a skymap (default: %(default)s).'
    )
    parser.add_argument(
        '-inst_grid', '-ig', action='store_true', default=False,
        help='Add imaging coordinates overlay to a skymap (default: %(default)s).'
    )
    parser.add_argument(
        '-los_grid', '-lg', action='store_true', default=False,
        help='Add grid of projected imager pixel boundaries to a planar map (default: %(default)s).'
    )
    parser.add_argument(
        '-map_grid', '-mg', action='store_true', default=False,
        help='Add Cartesian X-Y grid to a planar map (default: %(default)s).'
    )
    parser.add_argument(
        '-showsat', '-ss', action='store_true', default=False,
        help='Show satellite position and X-Y components of look vector on a planar map (default: %(default)s).'
    )
    parser.add_argument(
        '-dpi', type=int, default=300,
        help='Figure DPI (default: %(default)s).'
    )
    parser.add_argument(
        '-bgstyle', '-mpl_style', type=str, choices=('dark', 'light'), default='dark',
        help='Use dark or light backgrounds for plots (default: %(default)s).'
    )
    parser.add_argument(
        '-bgcolor', '-bgc', type=str, default=None,
        help='MPL-compatible string to use for shading plot area outside of projected data on a planar map (default: %(default)s). \
        Good colors: 0.25, 0.5.'
    )
    parser.add_argument(
        '-xlim', type=str, default='(-20,20)',
        help='Planar map image x-bounds in RE (default: %(default)s).'
    )
    parser.add_argument(
        '-ylim', type=str, default='(-20,20)',
        help='Planar map image y-bounds in RE (default: %(default)s).'
    )
    parser.add_argument(
        '-doMask', '-dm', '-mask', action='store_true', default=False,
        help='Add a mask out to L=4 RE on planar maps (default: %(default)s).'
    )
    parser.add_argument(
        '-noText', '-nt', action='store_true', default=False,
        help='Hide diagnostic text annotations normally shown on figure (e.g., input filename, sat coordinates, sat #, geocorona type, clock) \
            (default: %(default)s).'
    )
    parser.add_argument(
        '-niceClock', '-nclk', action='store_true', default=False,
        help='Show nice clock on planar map axes (default: %(default)s).'
    )
    parser.add_argument(
        '-clockLoc', '-cl', type=str, choices=('tr', 'tl', 'br', 'bl'), default='tr',
        help='Location (top/bottom right/left) for nice clock location (default: %(default)s).'
    )
    return parser


def read_and_plot_ratio_skymap(f_in, ratio_energy=40, step=0, 
                               sat_no=None, sat_pos=None, sat_att=None, sat_pm=None, 
                               overlay=False, tail_ruler=False, eq_grid=False, merid_grid=False, inst_grid=False, 
                               savefig=False, f_out=None, imgdir=None, longname=False, efirst=False, 
                               dpi=300, mpl_style='dark', 
                               c_max=None, cmp=None, doText=True, debug=False):
    '''
    Make a "ratio" skymap for a single step.
    For this plot, fluxes are integrated over all energy channels below and above a certain energy,
    and then the per-pixel ratio of these integrals is plotted in a skymap view.
    
    ratio_energy dictates which energy (in keV) to integrate fluxes below and above before taking the ratio of above / below.

    If debug, print some basic info (sat ephemeris) and debug output from get_rotated()
    '''
    # Handle defaults
    energies = np.squeeze(kh5.PullVar(f_in, vID='energies'))
    cap_cbar = True if c_max is not None else False    # Used to modify colorbar label if colorbar is to be capped.
    
    # Toggle an additional annotation on plots if hybrid geocorona was used to generate the OSSE output we're reading in.
    hybrid_nH_flag = kh5.PullAtt(f_in, 'hybrid_nH_flag')
    
    ### Do all calculations for things that are uniform across a single step ###

    # Get MJD from file (for plot annotations)
    mjd = getMJD(f_in, step=step)
    
    # Convert MJD to datetime
    import datetime
    from astropy.time import Time
    dt = Time(mjd, format='mjd').datetime
    if debug: 
        print('step #', step, '| dt =', dt)

    # Retrieve J_ENA fluxes from OSSE .h5 file
    # NOTE: Applying ().T because PullVar() applies a ().T, so we need to un-transpose it.
    # In .h5 file, j_ena has shape (Nth, Nph, N_energies), 
    # but PullVar() reads it in as (N_energies, Nph, Nth).
    j_ena_arr = kh5.PullVar(f_in, vID='j_ena', s0=step).T
    if debug: print(f'{np.shape(j_ena_arr)=}')

    '''vvv RATIO CALCULATIONS vvv'''
    # Sort indices by energy (>=/< 40 keV)
    # NOTE: Floor at >= 4 keV to reduce influence of magnetosheath on final result.
    below = np.squeeze(np.where((energies >= 4) & (energies < ratio_energy)))
    above = np.squeeze(np.where(energies >= ratio_energy))

    # Index jena_arr by energies
    j_ena_below = j_ena_arr[:,:,below]
    j_ena_above = j_ena_arr[:,:,above]

    # Integrate along last index (energies).
    import scipy.integrate
    energies_below = energies[below]
    energies_above = energies[above]
    j_ena_intd_below = scipy.integrate.simpson(j_ena_below, energies_below)
    j_ena_intd_above = scipy.integrate.simpson(j_ena_above, energies_above)

    # Take ratio of above ÷ below
    ratio_arr = j_ena_intd_above / j_ena_intd_below
    '''^^^ RATIO CALCULATIONS ^^^'''

    # Plot setup (annotations prep)
    if ((sat_no is not None) and (sat_pos is None) and (sat_att is None) and (sat_pm is None)):
        tw_pos_sm = fetch_TWINS_SM_position(sat_n=sat_no, when=dt)
        tw_att_sm = fetch_TWINS_SM_attitude(sat_n=sat_no, when=dt)
        tw_pm_sm = fetch_TWINS_SM_azimuth(sat_n=sat_no, when=dt)
    else:
        tw_pos_sm = sat_pos
        tw_att_sm = sat_att
        tw_pm_sm = sat_pm

    # Print some debug info (ephemeris) if the debug flag is set
    if debug:
        print('Sat no.:', sat_no)
        print('Sat pos:', tw_pos_sm)
        print('Sat att:', tw_att_sm)
        print('Sat azi:', tw_pm_sm)
    
    # Set colormap for plots
    from cmap import Colormap
    if cmp is None:
        cmp = 'seaborn:mako'
    cmap = Colormap(cmp).to_mpl()
    # Set color for NaNs (to mask inner MHD boundary)
    cmap.set_bad('0.3')

    # Set matplotlib style to dark- or light-mode plotting
    if (mpl_style == 'dark'):
        plt.style.use('dark_background')
    elif (mpl_style == 'light'):
        plt.style.use('default')
    else:
        print('mpl_style must be either "light" or "dark." Defaulting to dark-mode plotting.')
        plt.style.use('dark_background')

    # Get amount by which to rotate the fluxes about the central viewing axis on the plot
    osse_rot_offset = get_rotated(tw_att_sm, tw_pm_sm, debug=debug)
    
    # Set up plot grids
    Nr, Nth, Nph = get_grid_dims(f_in)
    plttheta = np.linspace(0, 2*np.pi, Nph+1)  # --> CORRESPONDS TO LOOK PHI (k)
    pltr = np.linspace(0, 70, Nth+1)           # --> CORRESPONDS TO LOOK THETA (j)
    radius_matrix, theta_matrix = np.meshgrid(pltr, plttheta)

    # Autoscale colorbar max/min if no c_max is specified.
    # However, if c_max is specified, then cap colorbar and edit its label to indicate capping.
    if c_max is None:
        c_max = np.nanmax(ratio_arr)
    if debug:
        print(f'{ratio_energy=}')
        print(f'{c_max=}')

    # Set up axes
    figSz = (6.4, 4.8)  # (6.4, 4.8) = matplotlib default
    fig, ax = plt.subplots(dpi=dpi, figsize=figSz, subplot_kw=dict(projection='polar'))
    fig.subplots_adjust(left=-0.04, top=0.925, bottom=0.145)
    
    ax.set_ylim([0,70]) # set in degrees
    if inst_grid:
        lines, labels = plt.rgrids([10,30,50,70],color='gray')  # Fairly visible labels on white and black backgrounds
        ax.grid(True, color='darkgrey') # Forces grid color to match the default one used with white background
    else:
        ax.set_yticklabels([])
        ax.grid(False)
    # Uncomment this to hide the standard degrees labels around the polar axes (makes skymaps slightly bigger).
    # NOTE: If degrees labels are shown, they will bump the plot title off the edge of the figure (but won't affect axes placement).
    ax.set_xticklabels([])
    # Remove border around outside of polar plot (which overlaps border pixels).
    # (Note: only do for light-mode plots; edge of skymap is hard to see in dark mode.)
    if mpl_style == 'light':
        ax.spines['polar'].set_visible(False)
    
    # Plot data
    # Use shading='flat' since plttheta, pltr have Nph+1, Nth+1 points (pixel corners)
    im = ax.pcolormesh(theta_matrix+osse_rot_offset, radius_matrix, np.rot90(ratio_arr), shading='flat', cmap=cmap, vmin=0, vmax=c_max)
    cap_label = ' (capped at {:.1e})'.format(c_max) if cap_cbar else ''
    fig.colorbar(im, label='Ratio'+cap_label)#, format='%.1e')  # Uncomment for scientific notation
    
    # Plot text annotations
    ax.set_title('Ratio of ENA fluxes above/below ' + str(ratio_energy) + ' keV')
    if doText:
        ax.text(1.0,-0.05, MJD2StrSec(mjd)[:-5], ha='right', va='bottom', fontsize=6, transform=ax.transAxes)
        # Split full path str at last instance of '/' delimiter, then keep only the last piece (the file name)
        ax.text(0.0,-0.05, f_in.rsplit('/', 1)[-1], ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
        ax.text(0.0,-0.01, str(np.round(tw_pos_sm, decimals=3))+' (SM)', ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
        if sat_no is not None: ax.text(1.0,-0.01, 'TWINS '+str(sat_no), ha='right', va='bottom', fontsize=6, transform=ax.transAxes)
        if hybrid_nH_flag:
            # If both Ostgaard'03 and Rairden'86 nH models were used, add this info to annotations.
            ax.text(1.05,-0.05, 'hybrid geocorona', ha='left', va='bottom', fontsize=6, transform=ax.transAxes)

    # Retrieve Earth->Sun vector in SM coordinates
    sun_vec = kh5.PullVar(f_in, 'sun_vec_sm', step)

    # Add SM equatorial MLT and L grids if requested
    if eq_grid:
        # Add equatorial SM grid elements to plot (every 2 MLT, every 2 Re, out to 20 Re)
        show_equatorial_mlt(tw_pos_sm, tw_att_sm, tw_pm_sm, ax=ax, labels=True)
        show_equatorial_Lshell(tw_pos_sm, tw_att_sm, tw_pm_sm, ax=ax, labels=True)
    
    # Calculate and add plot overlay elements if requested
    if overlay:
        add_skymap_overlay(tw_pos_sm, tw_att_sm, tw_pm_sm, sun_vec, ax=ax, debug=debug)
    
    # Add meridional (X-Z plane) grid lines to skymap if requested
    if merid_grid:
        add_xz_grid_to_skymap(ax, tw_pos_sm, tw_att_sm, tw_pm_sm)
    
    # Add a "ruler" with ticks representing the -x axis downtail
    if tail_ruler:
        add_tail_ruler_to_skymap(ax, tw_pos_sm, tw_att_sm, tw_pm_sm)

    # Save plots
    if savefig:
        # Subdirectory of /imgdir/ that gets created (if it doesn't already exist) to hold plots from a specific run.
        fig_dir = os.path.join(imgdir, str(f_out)+'/')
        if not os.path.isdir(fig_dir):
            os.makedirs(fig_dir)
        lnm = '_stp'+str(step).zfill(3) if longname else ''   # Include step # in file name
        if efirst:
            img_name = str(f_out)+'_'+str(ratio_energy).zfill(3)+'keV'+lnm
        else:
            img_name = str(f_out)+lnm+'_'+str(ratio_energy).zfill(3)+'keV'
        plt.savefig(fig_dir+'ratio_'+img_name+'.png')
        plt.close()
    return ax, ratio_arr


def read_and_plot_ratio_skymaps_capped(f_in, ratio_energy=40, n_steps=None, 
                                       sat_no=None, sat_pos=None, sat_att=None, sat_pm=None, 
                                       overlay=False, tail_ruler=False, eq_grid=False, merid_grid=False, inst_grid=False, 
                                       savefig=False, f_out=None, imgdir=None, longname=False, efirst=False, 
                                       dpi=300, mpl_style='dark', 
                                       cap_ratio=False, c_max=None, cmp=None, doText=True, debug=False):
    '''
    Run read_and_plot_ratio_skymap() across multiple timesteps.
    Same as read_and_plot_ratio_skymap(), but locks colorbar max for ratio plots to the max value across specified timesteps.
    Also (more importantly), plots more than just one timestep.
    '''
    # If n_steps unspecified, make plots for all steps in file.
    if n_steps == None:
        n_steps, steps_arr = kh5.cntSteps(f_in)
    
    # Determine the maximum value (ratio) to lock colorbar max at across all timesteps.
    # If cap_ratio==True and c_max==None --> If n_steps > 1 --> Find max ratio across steps and set c_max to this automatically.
    # If cap_ratio==True and c_max!=None --> Lock c_max to user-specified value for all plots (skip finding c_max automatically).
    # In the case of a single-timestep file, if c_max is unspecified, setting the colorbar max is handled by read_and_plot_ratio_skymaps()
    if cap_ratio:
        if ((c_max == None) and (n_steps > 1)):
            # Find max value across timesteps (only if there's more than one step)
            c_max_temp = 0
            energies = np.squeeze(kh5.PullVar(f_in, vID='energies'))    # Need to know energies to do ratio calculations.
            for step in range(n_steps):
                j_ena_arr = kh5.PullVar(f_in, vID='j_ena', s0=step).T
                '''vvv RATIO CALCULATIONS vvv'''
                # Sort indices by energy (>=/< 40 keV)
                # NOTE: Floor at >= 4 keV to reduce influence of magnetosheath on final result.
                below = np.squeeze(np.where((energies >= 4) & (energies < ratio_energy)))
                above = np.squeeze(np.where(energies >= ratio_energy))

                # Index jena_arr by energies
                j_ena_below = j_ena_arr[:,:,below]
                j_ena_above = j_ena_arr[:,:,above]

                # Integrate along last index (energies).
                import scipy.integrate
                energies_below = energies[below]
                energies_above = energies[above]
                j_ena_intd_below = scipy.integrate.simpson(j_ena_below, energies_below)
                j_ena_intd_above = scipy.integrate.simpson(j_ena_above, energies_above)

                # Take ratio of above ÷ below
                ratio_arr = j_ena_intd_above / j_ena_intd_below
                '''^^^ RATIO CALCULATIONS ^^^'''
                # Get running max to use in plotting.
                c_max_temp = np.fmax(c_max_temp, np.nanmax(ratio_arr))
            c_max = c_max_temp
    else:
        # cap_ratio (bool) ultimately dictates whether any capping is applied. If False, ignore any c_max given.
        c_max = None

    # Progress bars are nice.
    # Check where we're running this from (Jupyter vs. as a script).
    import sys
    if 'ipykernel_launcher.py' in sys.argv[0]:
        from tqdm.notebook import tqdm
    else:
        from tqdm import tqdm

    # Make plots
    for step in tqdm(range(n_steps), desc=f'{f_out=}: Making ratio plots >=/< {ratio_energy} keV for each step'):
        read_and_plot_ratio_skymap(f_in=f_in, ratio_energy=ratio_energy, step=step, 
                                   sat_no=sat_no, sat_pos=sat_pos, sat_att=sat_att, sat_pm=sat_pm, 
                                   overlay=overlay, tail_ruler=tail_ruler, eq_grid=eq_grid, merid_grid=merid_grid, inst_grid=inst_grid, 
                                   savefig=savefig, f_out=f_out, imgdir=imgdir, longname=longname, efirst=efirst, 
                                   dpi=dpi, mpl_style=mpl_style, 
                                   c_max=c_max, cmp=cmp, doText=doText, debug=debug)
    return


def read_and_plot_planar_ratio_map(f_in, ax=None, cax=None, ratio_energy=40, step=0, do_dipole=False, 
                                   sat_no=None, sat_pos=None, sat_att=None, sat_pm=None, 
                                   los_grid=False, map_grid=False, eq_grid=False, show_sat=False, 
                                   savefig=False, f_out=None, imgdir=None, longname=False, efirst=False, 
                                   dpi=300, mpl_style='dark', bgcolor=None, xlim=(-40,20), ylim=(-30,30), doMask=False, 
                                   c_max=None, doCB=True, horizCB=False, cmp=None, doText=True, niceClock=False, clockLoc='tr', debug=False):
    '''
    Read in OSSE output from an HDF5 file and plot a planar-projected ratio map.
    Make a "ratio" map projected to the SM x-y plane for a single step.
    For this plot, fluxes are integrated over all energy channels below and above a certain energy,
    and then the per-pixel ratio of these integrals is plotted in the equatorial plane.
    
    ratio_energy dictates which energy (in keV) to integrate fluxes below and above before taking the ratio of above / below.

    If debug, print some basic info (sat ephemeris) and debug output from get_rotated()

    Notes on colorbar logic:
    - doCB toggles whether colorbars are used by this routine.
    - horizCB toggles horizontal colorbar orientation. Default is vertical.
    - If ax==None, assume a so-called "standard" plot is being produced.
        - "Standard" plots have pre-defined figure dimensions and placement of axes and colorbar.
        - Standard plots will override any user-specified cax, horizCB.
    - If ax!=None and doCB=True, then the following behavior will be used depending on the value of cax:
        - cax!=None --> Make colorbar on user-defined cax object. Assumes horizCB is set appropriately.
        - cax==None --> Use default Matplotlib logic to append a new colorbar to ax. May nudge ax around.
    '''
    # Handle defaults
    energies = np.squeeze(kh5.PullVar(f_in, vID='energies'))
    cap_cbar = True if c_max is not None else False    # Used to modify colorbar label if colorbar is to be capped.
    
    # Toggle an additional annotation on plots if hybrid geocorona was used to generate the OSSE output we're reading in.
    hybrid_nH_flag = kh5.PullAtt(f_in, 'hybrid_nH_flag')
    
    ### Do all calculations for things that are uniform across a single step ###

    # Get MJD from file (for plot annotations)
    mjd = getMJD(f_in, step=step)
    
    # Convert MJD to datetime
    import datetime
    from astropy.time import Time
    dt = Time(mjd, format='mjd').datetime
    if debug: 
        print('step #', step, '| dt =', dt)
    
    # Retrieve J_ENA fluxes from OSSE .h5 file
    # NOTE: Applying ().T because PullVar() applies a ().T, so we need to un-transpose it.
    # In .h5 file, j_ena has shape (Nth, Nph, N_energies), 
    # but PullVar() reads it in as (N_energies, Nph, Nth).
    j_ena_arr = kh5.PullVar(f_in, vID='j_ena', s0=step).T
    if debug: print(f'{np.shape(j_ena_arr)=}')
    
    '''vvv RATIO CALCULATIONS vvv'''
    # Sort indices by energy (>=/< 40 keV)
    # NOTE: Floor at >= 4 keV to reduce influence of magnetosheath on final result.
    below = np.squeeze(np.where((energies >= 4) & (energies < ratio_energy)))
    above = np.squeeze(np.where(energies >= ratio_energy))

    # Index jena_arr by energies
    j_ena_below = j_ena_arr[:,:,below]
    j_ena_above = j_ena_arr[:,:,above]

    # Integrate along last index (energies).
    import scipy.integrate
    energies_below = energies[below]
    energies_above = energies[above]
    j_ena_intd_below = scipy.integrate.simpson(j_ena_below, energies_below)
    j_ena_intd_above = scipy.integrate.simpson(j_ena_above, energies_above)
    
    # Take ratio of above ÷ below
    ratio_arr = j_ena_intd_above / j_ena_intd_below
    '''^^^ RATIO CALCULATIONS ^^^'''

    # Plot setup (annotations prep)
    if ((sat_no is not None) and (sat_pos is None) and (sat_att is None) and (sat_pm is None)):
        tw_pos_sm = fetch_TWINS_SM_position(sat_n=sat_no, when=dt)
        tw_att_sm = fetch_TWINS_SM_attitude(sat_n=sat_no, when=dt)
        tw_pm_sm = fetch_TWINS_SM_azimuth(sat_n=sat_no, when=dt)
    else:
        tw_pos_sm = sat_pos
        tw_att_sm = sat_att
        tw_pm_sm = sat_pm

    # Print some debug info (ephemeris) if the debug flag is set
    if debug:
        print('Sat no.:', sat_no)
        print('Sat pos:', tw_pos_sm)
        print('Sat att:', tw_att_sm)
        print('Sat azi:', tw_pm_sm)
     
    # Set colormap for plots
    from cmap import Colormap
    if cmp is None:
        cmp = 'seaborn:mako'
    cmap = Colormap(cmp).to_mpl()
    # Set color for NaNs (to mask inner MHD boundary)
    cmap.set_bad('0.3')  # NOTE: No effect on pcolor() (just works on pcolormesh())

    # Set matplotlib style to dark- or light-mode plotting
    if (mpl_style == 'dark'):
        plt.style.use('dark_background')
        earth_ec = 'w'
    elif (mpl_style == 'light'):
        plt.style.use('default')
        earth_ec = 'k'
    else:
        print('mpl_style must be either "light" or "dark." Defaulting to dark-mode plotting.')
        plt.style.use('dark_background')
        earth_ec = 'w'

    # Calculate LOS projection grid
    if do_dipole:
        # Recalculate X-Y LOS-projected grid coordinates based on satellite location and dipole field lines.
        # Effectively, reproject each LOS according to where the L-shell line it runs tangent to 
        # intersects the equatorial plane.
        import dipole_projection as dipl
        corner_vecs, center_vecs = calc_all_los_u_vecs(f_in)
        corn_ts, corn_Ls, corn_rts, corn_tbads = dipl.tLr_tan_grid(corner_vecs, tw_pos_sm, clamp_t=True)
        cent_ts, cent_Ls, cent_rts, cent_tbads = dipl.tLr_tan_grid(center_vecs, tw_pos_sm, clamp_t=True)
        xy_int_grid = dipl.project_pts_from_tan_pts(corn_Ls, corn_rts)
        xy_cent_int_grid = dipl.project_pts_from_tan_pts(cent_Ls, cent_rts)
    else:
        # Direct (straight) LOS projection to equatorial plane
        xy_int_grid, los_len_array, xy_cent_int_grid = calc_all_xy_los_intersections(f_in=f_in, sat_pos=tw_pos_sm)
    
    # Autoscale colorbar max/min if no c_max is specified.
    # However, if c_max is specified, then cap colorbar and edit its label to indicate capping.
    if c_max is None:
        c_max = np.nanmax(ratio_arr)
    if debug:
        print(f'{ratio_energy=}')
        print(f'{c_max=}')

    # Set colorbar orientation
    cbOr = 'vertical'
    if horizCB:
        cbOr = 'horizontal'

    # Set up axes
    # If "ax" is not passed in, assume that we're constructing a standalone "standard" fig, and define plot layout parameters.
    if ax is None:
        figSz = (6.4, 4.8)  # (6.4, 4.8) = matplotlib default
        # Using colorbar placement logic borrowed from https://joseph-long.com/writing/colorbars/
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        fig, ax = plt.subplots(num=step, ncols=1, figsize=figSz, dpi=dpi)
        fig.subplots_adjust(left=0, top=0.925, bottom=0.145)
        divider = make_axes_locatable(ax)
        if doCB:
            # If doing a "standard" plot layout with a colorbar, build axes for the colorbar at the typical location.
            # Note: Since this assumes a standardized plot style, we ignore any "cax" passed in.
            cax = divider.append_axes('right', size='5%', pad=0.2)
            # For "standard" plots, since the custom axes placement is intended for use with vertical colorbars,
            # ensure that the colorbar placed on cax is vertical, regardless of horizCB's setting.
            cbOr = 'vertical'
    else:
        fig = plt.gcf()
    
    # ax.set_facecolor('black')   # Ensure that pixels outside of pcolor() area are set to black regardless of light/dark-mode plotting style.
    # Note: Un-comment ax.set_facecolor() to force unoccupied axes space to be black on dark-mode plots.
    setup_planar_view(xlabel='$X_{SM}$ [$R_E$]',ylabel='$Y_{SM}$ [$R_E$]',ax=ax,xlim=xlim,ylim=ylim,doMask=doMask,earth_ec=earth_ec)
    if map_grid:
        ax.grid(True, color='darkgrey') # Forces grid color to match the default one used with white background

    # Show projected instrument pixel edges if requested.
    inst_grid_edge = 'w' if los_grid else 'none'
    
    # Plot data
    im = ax.pcolor(xy_int_grid[0], xy_int_grid[1], ratio_arr, shading='flat', cmap=cmap, vmin=0, vmax=c_max, edgecolor=inst_grid_edge)
    # NOTE: pcolor returns a deprecation warning when calling plt.colorbar().
    # Build a colorbar on cax.
    # NOTE: If cax==None, then MPL will automatically create one, which can look messy in some instances.
    cap_label = ' (capped at {:.1e})'.format(c_max) if cap_cbar else ''
    if doCB:
        fig.colorbar(im, cax=cax, orientation=cbOr, label='Ratio'+cap_label)#, format='%.1e')  # Uncomment for scientific notation

    # Add additional markers to plot if requested (showing sat location, sat look direction)
    if show_sat:
        ax.scatter(tw_pos_sm[0], tw_pos_sm[1], marker='*', color='red', zorder=6)
        if (tw_att_sm[0] or tw_att_sm[1]) != 0:
            ax.quiver(tw_pos_sm[0], tw_pos_sm[1], tw_att_sm[0], tw_att_sm[1], color='dodgerblue', zorder=5)

    # Plot text annotations
    if do_dipole:
        ax.set_title('Dipole-reprojected ratio of ENA fluxes above/below ' + str(ratio_energy) + ' keV')
    else:
        ax.set_title('Ratio of ENA fluxes above/below ' + str(ratio_energy) + ' keV')
    if doText:
        ax.text(1.0,-0.15, MJD2StrSec(mjd)[:-5], ha='right', va='bottom', fontsize=6, transform=ax.transAxes)
        # Split full path str at last instance of '/' delimiter, then keep only the last piece (the file name)
        ax.text(0.0,-0.15, f_in.rsplit('/', 1)[-1], ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
        ax.text(0.0,-0.11, str(np.round(tw_pos_sm, decimals=3))+' (SM)', ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
        if sat_no is not None: ax.text(1.0,-0.11, 'TWINS '+str(sat_no), ha='right', va='bottom', fontsize=6, transform=ax.transAxes)
        if hybrid_nH_flag:
            # If both Ostgaard'03 and Rairden'86 nH models were used, add this info to annotations.
            ax.text(1.05, -0.07, 'hybrid geocorona', ha='left', va='bottom', fontsize=6, transform=ax.transAxes)

    # Add SM equatorial MLT and L grids if requested
    if eq_grid:
        # Add equatorial SM grid elements to plot (every 2 MLT, every 4 Re, out to 20 Re)
        show_equatorial_mlt_xyz(ax=ax, labels=True)
        show_equatorial_Lshell_xyz(ax=ax, labels=True)

    # Change background color if requested (e.g., '0.5' or '0.25' for a nice grey or dark grey)
    if bgcolor is not None:
        ax.set_facecolor(str(bgcolor))

    # Add nice clock if requested (note: ignores doText)
    if niceClock:
        add_nice_clock(ax, dt, clockLoc)
    
    # Save plots
    if savefig:
        # Subdirectory of /imgdir/ that gets created (if it doesn't already exist) to hold plots from a specific run.
        fig_dir = os.path.join(imgdir, str(f_out)+('_dipole' if do_dipole else '')+'/')
        if not os.path.isdir(fig_dir):
            os.makedirs(fig_dir)
        lnm = '_stp'+str(step).zfill(3) if longname else ''   # Include step # in file name
        if efirst:
            img_name = str(f_out)+'_smproj_'+str(ratio_energy).zfill(3)+'keV'+lnm
        else:
            img_name = str(f_out)+'_smproj'+lnm+'_'+str(ratio_energy).zfill(3)+'keV'
        plt.savefig(fig_dir+'ratio_'+img_name+'.png')
        plt.close()
    return ax, xy_cent_int_grid, ratio_arr


def read_and_plot_planar_ratio_maps_capped(f_in, ratio_energy=40, n_steps=None, do_dipole=False, 
                                           sat_no=None, sat_pos=None, sat_att=None, sat_pm=None, 
                                           los_grid=False, map_grid=False, eq_grid=False, show_sat=False, 
                                           savefig=False, f_out=None, imgdir=None, longname=False, efirst=False, 
                                           dpi=300, mpl_style='dark', bgcolor=None, xlim=(-40,20), ylim=(-30,30), doMask=False, 
                                           cap_ratio=False, c_max=None, doCB=True, cmp=None, doText=True, niceClock=False, clockLoc='tr', debug=False):
    '''
    Same as read_and_plot_planar_ratio_map(), but locks colorbar max for ratio plots to the max value across specified timesteps.
    Also (more importantly), plots more than just one timestep.
    '''
    # If n_steps unspecified, make plots for all steps in file.
    if n_steps == None:
        n_steps, steps_arr = kh5.cntSteps(f_in)
    
    # Determine the maximum value (ratio) to lock colorbar max at across all timesteps.
    # If cap_ratio==True and c_max==None --> If n_steps > 1 --> Find max ratio across steps and set c_max to this automatically.
    # If cap_ratio==True and c_max!=None --> Lock c_max to user-specified value for all plots (skip finding c_max automatically).
    # In the case of a single-timestep file, if c_max is unspecified, setting the colorbar max is handled by read_and_plot_ratio_skymaps()
    if cap_ratio:
        if ((c_max == None) and (n_steps > 1)):
            # Find max value across timesteps (only if there's more than one step)
            c_max_temp = 0
            energies = np.squeeze(kh5.PullVar(f_in, vID='energies'))    # Need to know energies to do ratio calculations.
            for step in range(n_steps):
                j_ena_arr = kh5.PullVar(f_in, vID='j_ena', s0=step).T
                '''vvv RATIO CALCULATIONS vvv'''
                # Sort indices by energy (>=/< 40 keV)
                # NOTE: Floor at >= 4 keV to reduce influence of magnetosheath on final result.
                below = np.squeeze(np.where((energies >= 4) & (energies < ratio_energy)))
                above = np.squeeze(np.where(energies >= ratio_energy))

                # Index jena_arr by energies
                j_ena_below = j_ena_arr[:,:,below]
                j_ena_above = j_ena_arr[:,:,above]

                # Integrate along last index (energies).
                import scipy.integrate
                energies_below = energies[below]
                energies_above = energies[above]
                j_ena_intd_below = scipy.integrate.simpson(j_ena_below, energies_below)
                j_ena_intd_above = scipy.integrate.simpson(j_ena_above, energies_above)

                # Take ratio of above ÷ below
                ratio_arr = j_ena_intd_above / j_ena_intd_below
                '''^^^ RATIO CALCULATIONS ^^^'''
                # Get running max to use in plotting.
                c_max_temp = np.fmax(c_max_temp, np.nanmax(ratio_arr))
            c_max = c_max_temp
    else:
        # cap_ratio (bool) ultimately dictates whether any capping is applied. If False, ignore any c_max given.
        c_max = None

    # Progress bars are nice.
    # Check where we're running this from (Jupyter vs. as a script).
    import sys
    if 'ipykernel_launcher.py' in sys.argv[0]:
        from tqdm.notebook import tqdm
    else:
        from tqdm import tqdm
    
    # Make plots
    for step in tqdm(range(n_steps), desc=f'{f_out=}: Making ratio plots >=/< {ratio_energy} keV for each step'):
        read_and_plot_planar_ratio_map(f_in=f_in, ratio_energy=ratio_energy, step=step, do_dipole=do_dipole, 
                                       sat_no=sat_no, sat_pos=sat_pos, sat_att=sat_att, sat_pm=sat_pm, 
                                       los_grid=los_grid, map_grid=map_grid, eq_grid=eq_grid, show_sat=show_sat,
                                       savefig=savefig, f_out=f_out, imgdir=imgdir, longname=longname, efirst=efirst, 
                                       dpi=dpi, mpl_style=mpl_style, bgcolor=bgcolor, xlim=xlim, ylim=ylim, doMask=doMask,
                                       c_max=c_max, doCB=doCB, cmp=cmp, doText=doText, niceClock=niceClock, clockLoc=clockLoc, debug=debug)
    return


def get_max_rat(f_in, ratio_energy=40):
    '''
    One-off func: Find the maximum ratio value across all steps in an osse.h5 file.
    (can use for setting a locked colorbar maximum)
    '''
    n_steps, steps_arr = kh5.cntSteps(f_in)
    # Find max value across timesteps (only if there's more than one step)
    c_max_temp = 0
    energies = np.squeeze(kh5.PullVar(f_in, vID='energies'))    # Need to know energies to do ratio calculations.
    for step in range(n_steps):
        j_ena_arr = kh5.PullVar(f_in, vID='j_ena', s0=step).T
        '''vvv RATIO CALCULATIONS vvv'''
        # Sort indices by energy (>=/< 40 keV)
        # NOTE: Floor at >= 4 keV to reduce influence of magnetosheath on final result.
        below = np.squeeze(np.where((energies >= 4) & (energies < ratio_energy)))
        above = np.squeeze(np.where(energies >= ratio_energy))

        # Index jena_arr by energies
        j_ena_below = j_ena_arr[:,:,below]
        j_ena_above = j_ena_arr[:,:,above]

        # Integrate along last index (energies).
        import scipy.integrate
        energies_below = energies[below]
        energies_above = energies[above]
        j_ena_intd_below = scipy.integrate.simpson(j_ena_below, energies_below)
        j_ena_intd_above = scipy.integrate.simpson(j_ena_above, energies_above)

        # Take ratio of above ÷ below
        ratio_arr = j_ena_intd_above / j_ena_intd_below
        '''^^^ RATIO CALCULATIONS ^^^'''
        # Get running max to use in plotting.
        c_max_temp = np.fmax(c_max_temp, np.nanmax(ratio_arr))
    c_max_temp
    return c_max_temp


def add_contours_to_ENA_map(ax, grid, map_data, c_max=None, contour_type='pct', clevels=None,
                            con_cmap='plasma_r', doLegend=True, inline_contour_labels=True, contour_fs=5):
    '''
    Hacky utility for adding contours to ENA ratio maps.
    Note: This is somewhat map-agnostic (could theoretically use for contours of *any* mapped data), 
    but legend titles are hardcoded.
    contour_fs: Font size for inline contour labels.
    '''
    from cmap import Colormap
    # If c_max is None, then autoscale maximum contour value.
    # (At this point, if it hasn't been defined manually or via cap_ratio, then set automatically for this plot.)
    if c_max is None:
        cont_max = np.nanmax(map_data)
    else:
        cont_max = c_max

    # Time for contours.
    # Decide what kind of contours and associated legend we want.
    if clevels is None:
        # Set contours to be percentages of cont_max.
        cont_percs = np.linspace(0.2, 1.0, 5)   # Percentages of c_max to use for contours (20%-100%, every 10%)
        perc_labels = [f'{int(perc * 100)}%' for perc in cont_percs]     # Integer percentage (N%). Replace with f'{perc:.2%}' for decimal percentage.
        cls = cont_percs * cont_max
        if (contour_type=='pct'):
            clabels = dict(zip(cls, perc_labels))
            ctitle = f'Hi:Lo ENA flux ratio \n(% of max={cont_max:2.3f})'
        elif (contour_type=='exact'):
            # Exact values on a *fixed number* of contour levels.
            clabels = None
            ctitle = 'Hi:Lo ENA flux ratio'
        else:
            raise ValueError('contour_type must be either "pct" or "exact"')
    else:
        # Use user-defined clevels.
        # NOTE: If manually setting contour levels, force "exact" contour style.
        contour_type='exact'
        clabels = None
        cls = clevels
        ctitle = 'Hi:Lo ENA flux ratio'

    # Triangulate grid for drawing contours.
    import matplotlib.tri as mtri
    # Standard 1°x1° imaging grid has dimensions (2, 70, 360) (the 2 comes from x & y rows)
    # Filter out any grid indices that have either a NaN x or y component (to make grid valid for Delaunay triangulation).
    gridFilt = ~np.isnan(grid).any(axis=0)
    grid_x = (grid[0])[gridFilt]
    grid_y = (grid[1])[gridFilt]
    cartesian_triang = mtri.Triangulation(np.ravel(grid_x), np.ravel(grid_y))

    # Filter ratData to only include indices of non-NaN x or y coordinates (same filtering as for the grid).
    # Note: Also apply np.nan_to_num() to ratData because ax.tricontour() won't accept a z-array containing NaNs.
    CS = ax.tricontour(cartesian_triang, np.nan_to_num(np.ravel(map_data[gridFilt])), levels=cls, linewidths=0.5, cmap=Colormap(con_cmap).to_mpl())

    # Label contours on plot (inline with contours).
    if inline_contour_labels:
        ax.clabel(CS, inline=False, fontsize=contour_fs, colors='w', fmt=clabels)   # Add labels to contours

    # Add legend for contours.
    if doLegend:
        artists, labels = CS.legend_elements(variable_name='', str_format='{:2.3f}'.format)
        # If we want to do "exact"-type legend, need to redefine clabels here.
        if clabels is None:
            clabels = labels
        leg_labels = (perc_labels if contour_type=='pct' else clabels)  # Use "pct"-style legend labels if specified; otherwise, "exact".
        leg = ax.legend(artists, leg_labels, title=ctitle, title_fontsize=7, framealpha=0.7, facecolor='darkslategrey', loc='upper right', fontsize='x-small', labelspacing=0.25)
        for line in leg.get_lines():
            line.set_linewidth(4.0)
        for text in leg.get_texts():
            text.set_color('w')
        plt.setp(leg.get_title(), color='white')
    return


if __name__ == "__main__":
    '''Produce plots of ENA flux ratios for an OSSE run.'''

    # Set up the command-line parser.
    parser = create_command_line_parser()

    # Parse the command-line arguments.
    args = parser.parse_args()

    plot_type = args.type
    ratio_e = args.ratio_e
    do_dipole = args.do_dipole
    cap_ratio = args.cap_ratio
    c_max = args.c_max
    cmp = args.cmp
    f_in = args.fin
    f_out = args.fout
    img_dir = args.d
    sat = args.sat
    pos = args.pos
    att = args.att
    pm = args.pm
    do_overlay = args.overlay
    do_tail_ruler = args.tail_ruler
    do_eq_grid = args.eq_grid
    do_merid_grid = args.merid_grid
    do_inst_grid = args.inst_grid
    do_los_grid = args.los_grid
    do_map_grid = args.map_grid
    show_sat = args.showsat
    dpi = args.dpi
    mpl_style = args.bgstyle
    bgcolor = args.bgcolor
    xlim = args.xlim
    ylim = args.ylim
    doMask = args.doMask
    doText = not args.noText
    niceClock = args.niceClock
    clockLoc = args.clockLoc

    # Convert some parsed arguments to lists of floats (from strings).
    # This is a hacky way of allowing us to pass lists/arrays/tuples as command-line arguments.
    # NOTE: Stopgap solution to fix behavior caused by having *default* CLI pos = (0,0,7), etc. (as opposed to "None"). 
    # These CLI defaults override intended behavior, which should be to have a non-None "sat" override any pos/att/pm.
    if sat != None:
        pos = None
        att = None
        pm = None
    if ((sat is None) or ((pos is not None) and (att is not None) and (pm is not None))):
        # NOTE: This if-statement is a stopgap, and not a catch-all. 
        # Two things to note:
        # - Doesn't account for the case where sat != None BUT pos/att/pm are also specified.
        # - If sat != None, as of now, this (unintentionally) pulls TWINS ephemeris from CDAWeb for *each* timestep, 
        #   causing the FOV to "drift" from the (currently fixed) grid position.
        pos = [float(item) for item in pos.strip('[]()').split(',')]
        att = [float(item) for item in att.strip('[]()').split(',')]
        pm = [float(item) for item in pm.strip('[]()').split(',')]
    xlim = [float(item) for item in xlim.strip('[]()').split(',')]
    ylim = [float(item) for item in ylim.strip('[]()').split(',')]


    if ((plot_type == 'skymap') or (plot_type == 'both')):
        print('Making skymap ratio plots')
        read_and_plot_ratio_skymaps_capped(f_in, ratio_energy=ratio_e, 
                                           sat_no=sat, sat_pos=pos, sat_att=att, sat_pm=pm, 
                                           overlay=do_overlay, tail_ruler=do_tail_ruler, 
                                           eq_grid=do_eq_grid, merid_grid=do_merid_grid, inst_grid=do_inst_grid, 
                                           savefig=True, f_out=f_out, imgdir=img_dir, longname=True, efirst=True, 
                                           dpi=dpi, mpl_style=mpl_style, 
                                           cap_ratio=cap_ratio, c_max=c_max, cmp=cmp, doText=doText)
    
    if ((plot_type == 'planar') or (plot_type == 'both')):
        print('Making planar ratio plots')
        read_and_plot_planar_ratio_maps_capped(f_in, ratio_energy=ratio_e, do_dipole=do_dipole, 
                                               sat_no=sat, sat_pos=pos, sat_att=att, sat_pm=pm, 
                                               los_grid=do_los_grid, map_grid=do_map_grid, eq_grid=do_eq_grid, show_sat=show_sat, 
                                               savefig=True, f_out=f_out, imgdir=img_dir, longname=True, efirst=True, 
                                               dpi=dpi, mpl_style=mpl_style, bgcolor=bgcolor, xlim=xlim, ylim=ylim, doMask=doMask, 
                                               cap_ratio=cap_ratio, c_max=c_max, cmp=cmp, doText=doText, niceClock=niceClock, clockLoc=clockLoc)
    
    print(f'Made a bunch of ratio plots for {f_in} in directory {img_dir}')
