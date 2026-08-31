'''
Routines for creating ENA flux images from the osse.h5 output of runOSSE.py.

Author
------
Joel Tibbetts (joel.tibbetts@unh.edu)

Routines in this file:
- read_and_plot_skymaps()
- read_and_plot_skymaps_capped_flux()
- read_and_plot_ena_planar_map()
- read_and_plot_planar_maps()
- read_and_plot_planar_maps_capped_flux()

Notes:
- Behavior for most of these routines is to make plots for *all* energy channels in the input .h5 file.
- Caveats:
    - Defaults for maxff, minff are only set in the CLI parser. 
    - These args are only used in "capped_flux" variants, so are typically only called from CLI anyway, but this is technically an edge case.
- read_and_plot_ena_planar_map() plots a single planar ENA flux map along with some additional customizability.
    - Note: Not called from CLI.
'''


# Import standard modules.
import argparse
import os

# Import supplemental modules.
from multiprocessing import Pool
from psutil import cpu_count

# Import project-specific modules.
from osse_funcs import *
from osse_ephemeris_utils import *
from osse_plot_utils import *
from globals_osse import *


# Program description.
description = '''Make an ENA flux image of the specified type (skymap or SM-equatorial-projected) for all times and energies in an OSSE run.
Note: Plotted energies are those specified by the input HDF5 file.
Assumes input HDF5 file is structured according to the typical output of runOSSE.py.
'''

# Default top-level images directory for saving figs.
default_dir_out = IMG_DIR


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
        '-tfirst', '-tf', action='store_true', default=False,
        help='Whether to put step # before energy in image file names \
        (useful for flipping through different energies for a single t when sorted by name) (default: %(default)s).'
    )
    parser.add_argument(
        '-n', type=int, metavar='n_steps', default=None,
        help='Number of steps to make plots for, starting from the first step (default: All steps).'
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
        '-doLog', '-dl', action='store_true', default=False,
        help='Whether to use a log color scale (default: %(default)s).'
    )
    parser.add_argument(
        '-ilc', action='store_true', default=False,
        help='"Improved log contrast:" Adjust the max and min fluxes of the logarithmic color scale to specified order-of-magnitude factors of \
            the maximum flux (default: %(default)s).'
    )
    parser.add_argument(
        '-maxff', type=float, metavar='flux_max_factor', default=1.0,
        help='How many orders of magnitude to adjust the logarithmic colorbar max by, expressed as "1e+/-#" (default: %(default)s).'
    )
    parser.add_argument(
        '-minff', type=float, metavar='flux_min_factor', default=1.0e-4,
        help='How many orders of magnitude BELOW THE MAX FLUX to set the logarithmic colorbar MIN to, expressed as "1e+/-#" (default: %(default)s).'
    )
    parser.add_argument(
        '-fp', '-fluxPct', type=float, default=1,
        help='Percentage (expressed as a decimal) of maximum flux to cap the colorbar at when using a linear scale (default: %(default)s).'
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
        '-cmp', '-cmap', type=str, default='inferno',
        help='Name of a colormap in the cmap library (e.g., "inferno" or "ghostlight") to use (default: %(default)s).'
    )
    parser.add_argument(
        '-noText', '-nt', action='store_true', default=False,
        help='Hide diagnostic text annotations normally shown on figure (e.g., input filename, sat coordinates, sat #, geocorona type, clock) \
            (default: %(default)s).'
    )
    parser.add_argument(
        '--ncpus', type=int, metavar="ncpus", default=1,
        help='Number of threads to use when making plots for multiple timesteps (default: %(default)s).'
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


def read_and_plot_skymaps(f_in, energies=None, step=0, 
                          sat_no=None, sat_pos=None, sat_att=None, sat_pm=None, 
                          overlay=False, tail_ruler=False, eq_grid=False, merid_grid=False, inst_grid=False, 
                          savefig=False, f_out=None, imgdir=None, longname=False, efirst=False, 
                          dpi=300, mpl_style='dark', 
                          max_flux=None, min_flux=None, flux_pct=1, 
                          cmp=None, doLog=False, doText=True, debug=False):
    '''
    Read in OSSE output from an HDF5 file and plot skymap(s).
    Plot a polar J_ENA skymap for MULTIPLE energy channels (but a single step).
    Given a chop osse.h5 file, a step # (optional--defaults to 0), 
    and several optional inputs, like a sat_no, sat_pos, sat_att, sat_pm.
    If savefig, then save the fig (Note: f_out must be specified)
    If debug, print some basic info (sat ephemeris) and debug output from get_rotated()
    '''
    # Handle defaults
    if energies is None:
        energies = np.squeeze(kh5.PullVar(f_in, vID='energies'))
    else: 
        # NOTE: Currently as written, when "energies" is set manually, this only affects the plot title, NOT the fluxes shown.
        # This is used by loop-based plotting wrappers, but should not be set manually.
        energies = np.atleast_1d(energies)  # Ensure energies is an array even when only one energy is passed in
    
    # Toggle an additional annotation on plots if hybrid geocorona was used to generate the OSSE output we're reading in.
    hybrid_nH_flag = kh5.PullAtt(f_in, 'hybrid_nH_flag')
    
    ### Do all calculations for things that are uniform across a single step ###

    # Get MJD from file (for plot annotations)
    mjd = getMJD(f_in, step=step)
    
    # Convert MJD to datetime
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
        cmp = 'matplotlib:inferno'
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

    ### Loop to make plots for each energy channel ###
    for i in range(len(energies)):
        # Per-energy-channel variables and arrays
        energy = energies[i]
        j_ena_i = j_ena_arr[:,:,i]
        
        # Autoscale flux max/min if no max/min_flux arrays are specified.
        if max_flux is None:
            fmax = np.nanmax(j_ena_i)
        else: 
            try: fmax = np.atleast_1d(max_flux)[i]
            except IndexError: fmax = max_flux
        if min_flux is None:
            if doLog:
                # If log color scale, flux min cannot start at 0. Choosing an arbitrary floor.
                fmin = fmax * 1.0e-04   # NOTE: Setting the floor of the log colorbar to be 4 orders of magnitude below whatever the max is.
            else:
                # Default to fmin = 0.
                fmin = 0.
        else: 
            try: fmin = np.atleast_1d(min_flux)[i]
            except IndexError: fmin = min_flux
        if debug:
            print(f'{energy=}')
            print(f'{fmax=}')
            print(f'{fmin=}')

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

        # Generate a norm object for use with colorbar and map.
        vNorm = kv.genNorm(fmin, fmax*flux_pct, doLog=doLog)
        
        # Plot data
        # Use shading='flat' since plttheta, pltr have Nph+1, Nth+1 points (pixel corners)
        im = ax.pcolormesh(theta_matrix+osse_rot_offset, radius_matrix, np.rot90(j_ena_i), shading='flat', 
                           cmap=cmap, norm=vNorm)
        fig.colorbar(im, label='$J_{ENA}$ [1/(cm^2 s sr keV)]')#, format='%.1e')  # Uncomment for scientific notation
        
        # Plot text annotations
        ax.set_title(str(energy) + ' keV')
        if doText:
            ax.text(1.0,-0.05, MJD2StrSec(mjd)[:-5], ha='right', va='bottom', fontsize=6, transform=ax.transAxes)
            # Split full path str at last instance of '/' delimiter, then keep only the last piece (the file name)
            ax.text(0.0,-0.05, f_in.rsplit('/', 1)[-1], ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
            ax.text(0.0,-0.01, str(np.round(tw_pos_sm, decimals=3))+' (SM)', ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
            if sat_no is not None: ax.text(1.0,-0.01, 'TWINS '+str(sat_no), ha='right', va='bottom', fontsize=6, transform=ax.transAxes)
            if flux_pct != 1: 
                # If scaling max flux to some percentage of itself, add this info to annotations.
                ax.text(1.05, 1.06, f'{flux_pct=}', ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
                ax.text(1.05, 1.02, 'fmax={:.2e}'.format(fmax), ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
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
            # Check for existence of /skymap/ subdirectory (and /log/ if doLog); create if nonexistent.
            skymap_dir = os.path.join(imgdir, ('skymap/log' if doLog else 'skymap'))
            if not os.path.isdir(skymap_dir):
                os.makedirs(skymap_dir, exist_ok=True)
            # NOTE: f_out MUST be specified (or else we'll get a "/None/" directory)
            fig_dir = os.path.join(skymap_dir, f_out)
            if not os.path.isdir(fig_dir):
                os.makedirs(fig_dir, exist_ok=True)
            
            # Now that the directory the images will be saved to has been set, handle file naming logic.
            lnm = '_'+str(step).zfill(3) if longname else ''   # Include step # in file name
            if efirst:
                img_name = str(f_out)+'_'+str(energy).zfill(4)+lnm
            else:
                img_name = str(f_out)+lnm+'_'+str(energy).zfill(4)
            plt.savefig(fig_dir+'/'+img_name+'.png')
            plt.close()
    return


def read_and_plot_skymaps_capped_flux(f_in, energies=None, n_steps=None,
                                      sat_no=None, sat_pos=None, sat_att=None, sat_pm=None, 
                                      overlay=False, tail_ruler=False, eq_grid=False, merid_grid=False, inst_grid=False, 
                                      savefig=False, f_out=None, imgdir=None, longname=False, efirst=False, 
                                      dpi=300, mpl_style='dark', 
                                      flux_pct=1, cmp=None, doLog=False, doText=True, debug=False, 
                                      ilc=False, maxff=None, minff=None, ncpus=1):
    '''
    Same as read_and_plot_skymaps(), but locks colorbar for each energy channel to the max value across specified timesteps.
    NOTE: Neither min_flux nor max_flux are in this function's signature.
    '''
    # Handle defaults
    if energies is None:
        energies = np.squeeze(kh5.PullVar(f_in, vID='energies'))
    else: 
        # NOTE: Currently as written, when "energies" is set manually, this only affects the plot title, NOT the fluxes shown.
        # This is used by loop-based plotting wrappers, but should not be set manually.
        print('Warning: Setting energies manually is currently undefined. Title and actual energy channel plotted may not match.')
        energies = np.atleast_1d(energies)  # Ensure energies is an array even when only one energy is passed in
    N_energies = np.atleast_1d(energies).size

    # If n_steps unspecified, make plots for all steps in file.
    if n_steps == None:
        n_steps, steps_arr = kh5.cntSteps(f_in)
    # Get the total number of steps in the file (not just the quantity we want to plot) and use *that* one for setting max/min fluxes.
    n_steps_total, steps_arr_total = kh5.cntSteps(f_in)
    
    # Determine the maximum flux for each energy channel across all timesteps.
    max_fluxes_array = np.zeros_like(energies)
    for step in range(n_steps_total):
        j_ena_step = kh5.PullVar(f_in, 'j_ena', step).T     # See note in read_and_plot_skymaps() explaining ().T applied here.
        j_ena_step = np.atleast_3d(j_ena_step)  # Account for possibility that j_ena_step is (Nth, Nph) --> make (Nth, Nph, 1) at least.
        maxFluxTempArr = np.nanmax(j_ena_step, axis=(0,1))  # Take maximum along (Nth, Nph) axes (should return an array with dim (N_energies,))
        max_fluxes_array = np.fmax(max_fluxes_array, maxFluxTempArr)    # Take element-wise max
        del(j_ena_step)
    
    # If doing a log plot and we want improved log scale contrast, apply maxff and minff.
    if ((ilc == True) and (doLog == True)):
        # First, set min_fluxes_array based on max_fluxes_array.
        min_fluxes_array = max_fluxes_array * minff
        # Now, can freely modify max_fluxes_array.
        max_fluxes_array = max_fluxes_array * maxff
    else:
        # Need to pass something for min_flux.
        min_fluxes_array = None

    # Progress bars are nice.
    # Check where we're running this from (Jupyter vs. as a script).
    import sys
    if 'ipykernel_launcher.py' in sys.argv[0]:
        from tqdm.notebook import tqdm
    else:
        from tqdm import tqdm

    # Make plots
    if ncpus == 1:
        for step in tqdm(range(n_steps), desc=f'{f_out=}: Making {N_energies=} skymap plots for each step'):
            read_and_plot_skymaps(f_in=f_in, energies=energies, step=step,
                                  sat_no=sat_no, sat_pos=sat_pos, sat_att=sat_att, sat_pm=sat_pm, 
                                  overlay=overlay, tail_ruler=tail_ruler, eq_grid=eq_grid, merid_grid=merid_grid, inst_grid=inst_grid, 
                                  savefig=savefig, f_out=f_out, imgdir=imgdir, longname=longname, efirst=efirst, 
                                  dpi=dpi, mpl_style=mpl_style, 
                                  max_flux=max_fluxes_array, min_flux=min_fluxes_array, flux_pct=flux_pct, 
                                  cmp=cmp, doLog=doLog, doText=doText, debug=debug)
    else:
        # Use multiprocessing to plot in parallel, iterating over steps.
        sIds = np.array(range(0,n_steps))
        # Make list of parallel arguments.
        ag = ((f_in,energies,stp,sat_no,sat_pos,sat_att,sat_pm,
               overlay,tail_ruler,eq_grid,merid_grid,inst_grid,
               savefig,f_out,imgdir,longname,efirst,
               dpi,mpl_style,max_fluxes_array,min_fluxes_array,flux_pct,
               cmp,doLog,doText,debug) for stp in sIds)
        # Ensure we don't exceed cpu_count for whatever machine we're running on.
        n_cpus = min(int(ncpus),cpu_count(logical=False))
        print('Doing multithreading on', n_cpus, 'threads')
        # Do a parallelism
        # istarmap allows multithreaded updating of a tqdm progress bar.
        import istarmap
        with Pool(processes=n_cpus) as pl:
            for _ in tqdm(pl.istarmap(read_and_plot_skymaps, ag),
                          total=len(sIds)):
                pass
        print(f'Made {n_steps * N_energies} flux skymaps')
    return


def read_and_plot_ena_planar_map(f_in, ax=None, cax=None, energy=None, step=0,
                                 sat_no=None, sat_pos=None, sat_att=None, sat_pm=None, 
                                 los_grid=False, map_grid=False, eq_grid=False, show_sat=False, 
                                 savefig=False, f_out=None, imgdir=None, longname=False, efirst=False, 
                                 dpi=300, mpl_style='dark', bgcolor=None, xlim=(-40,20), ylim=(-30,30), doMask=False,
                                 max_flux=None, min_flux=None, flux_pct=1, 
                                 doCB=True, horizCB=False, cmp=None, 
                                 doLog=False, doText=True, niceClock=False, clockLoc='tr', debug=False):
    '''
    Plot an ENA flux map (planar) for a single energy and step.

    Basically a single-plot version of read_and_plot_planar_maps(). 
    Mostly identical, but with some changes around the use of energy_picker().
    Allows for an 'ax' and 'cax' to be passed in, and colorbar to be toggled.
    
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
    # If energy is specified, check that it exists in f_in. If it does, get its index.
    ei = energy_picker(f_in, e2find=energy)
    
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
        cmp = 'matplotlib:inferno'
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
    xy_int_grid, los_len_array, xy_cent_int_grid = calc_all_xy_los_intersections(f_in=f_in, sat_pos=tw_pos_sm)

    # Get map data
    j_ena_i = j_ena_arr[:,:,ei]
    
    # Autoscale flux max/min if no max/min_flux arrays are specified.
    if max_flux is None:
        fmax = np.nanmax(j_ena_i)
    else: 
        try: fmax = np.atleast_1d(max_flux)[ei]
        except IndexError: fmax = max_flux
    if min_flux is None:
        if doLog:
            # If log color scale, flux min cannot start at 0. Choosing an arbitrary floor.
            fmin = fmax * 1.0e-04   # NOTE: Setting the floor of the log colorbar to be 4 orders of magnitude below whatever the max is.
        else:
            # Default to fmin = 0.
            fmin = 0.
    else: 
        try: fmin = np.atleast_1d(min_flux)[ei]
        except IndexError: fmin = min_flux
    if debug:
        print(f'{energy=}')
        print(f'{fmax=}')
        print(f'{fmin=}')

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
    setup_planar_view(xlabel='$X_{SM}$ [$R_E$]',ylabel='$Y_{SM}$ [$R_E$]',xlim=xlim,ylim=ylim,doMask=doMask,ax=ax,earth_ec=earth_ec)
    if map_grid:
        ax.grid(True, color='darkgrey') # Forces grid color to match the default one used with white background
    
    # Show projected instrument pixel edges if requested.
    inst_grid_edge = 'w' if los_grid else 'none'

    # Generate a norm object for use with colorbar and map. 
    # NOTE: This norm is embedded in the output object from pcolor(), so don't need to explicitly pass vNorm to fig.colorbar(im).
    vNorm = kv.genNorm(fmin, fmax*flux_pct, doLog=doLog)
    
    # Plot data
    im = ax.pcolor(xy_int_grid[0], xy_int_grid[1], j_ena_i, shading='flat', cmap=cmap, edgecolor=inst_grid_edge, norm=vNorm)
    # Build a colorbar on cax.
    # NOTE: If cax==None, then MPL will automatically create one, which can look messy in some instances.
    if doCB:
        fig.colorbar(im, cax=cax, orientation=cbOr, label='$J_{ENA}$ [1/(cm^2 s sr keV)]')#, format='%.1e')  # Uncomment for scientific notation

    # Add additional markers to plot if requested (showing sat location, sat look direction)
    if show_sat:
        ax.scatter(tw_pos_sm[0], tw_pos_sm[1], marker='*', color='red', zorder=6)
        if (tw_att_sm[0] or tw_att_sm[1]) != 0:
            ax.quiver(tw_pos_sm[0], tw_pos_sm[1], tw_att_sm[0], tw_att_sm[1], color='slategrey', zorder=5)

    # Plot text annotations
    ax.set_title(str(energy) + ' keV')
    if doText:
        ax.text(1.0,-0.15, MJD2StrSec(mjd)[:-5], ha='right', va='bottom', fontsize=6, transform=ax.transAxes)
        # Split full path str at last instance of '/' delimiter, then keep only the last piece (the file name)
        ax.text(0.0,-0.15, f_in.rsplit('/', 1)[-1], ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
        ax.text(0.0,-0.11, str(np.round(tw_pos_sm, decimals=3))+' (SM)', ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
        if sat_no is not None: ax.text(1.0,-0.11, 'TWINS '+str(sat_no), ha='right', va='bottom', fontsize=6, transform=ax.transAxes)
        if flux_pct != 1: 
            # If scaling max flux to some percentage of itself, add this info to annotations.
            ax.text(1.05, -0.15, f'{flux_pct=}', ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
            ax.text(1.05, -0.11, 'fmax={:.2e}'.format(fmax), ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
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
        # Check for existence of /planar_singles/ subdirectory (and /log/ if doLog); create if nonexistent.
        # NOTE: Save to a separate "singles" directory instead of /planar/ to avoid accidentally overwriting output of read_and_plot_planar_maps().
        planar_dir = os.path.join(imgdir, ('planar_singles/log' if doLog else 'planar_singles'))
        if not os.path.isdir(planar_dir):
            os.makedirs(planar_dir, exist_ok=True)
        # NOTE: f_out MUST be specified (or else we'll get a "/None/" directory)
        fig_dir = os.path.join(planar_dir, f_out)
        if not os.path.isdir(fig_dir):
            os.makedirs(fig_dir, exist_ok=True)
        
        # Now that the directory the images will be saved to has been set, handle file naming logic.
        lnm = '_'+str(step).zfill(3) if longname else ''   # Include step # in file name
        if efirst:
            img_name = str(f_out)+'_smproj_'+str(energy).zfill(4)+lnm
        else:
            img_name = str(f_out)+'_smproj'+lnm+'_'+str(energy).zfill(4)
        plt.savefig(fig_dir+'/'+img_name+'.png')
        plt.close()
    return ax, xy_cent_int_grid, j_ena_i


def read_and_plot_planar_maps(f_in, energies=None, step=0,
                              sat_no=None, sat_pos=None, sat_att=None, sat_pm=None, 
                              los_grid=False, map_grid=False, eq_grid=False, show_sat=False, 
                              savefig=False, f_out=None, imgdir=None, longname=False, efirst=False, 
                              dpi=300, mpl_style='dark', bgcolor=None, xlim=(-40,20), ylim=(-30,30), doMask=False,
                              max_flux=None, min_flux=None, flux_pct=1, 
                              cmp=None, doLog=False, doText=True, niceClock=False, clockLoc='tr', debug=False):
    '''
    Read in OSSE output from an HDF5 file and plot a planar-projected flux map.
    Plot a planar J_ENA equatorial map for MULTIPLE energy channels (but a single step).
    Given a chop osse.h5 file, a step # (optional--defaults to 0), 
    and several optional inputs, like a sat_no, sat_pos, sat_att, sat_pm.
    If savefig, then save the fig (Note: f_out must be specified)
    If debug, print some basic info (sat ephemeris)
    '''
    # Handle defaults
    if energies is None:
        energies = np.squeeze(kh5.PullVar(f_in, vID='energies'))
    else: 
        # NOTE: Currently as written, when "energies" is set manually, this only affects the plot title, NOT the fluxes shown.
        # This is used by loop-based plotting wrappers, but should not be set manually.
        energies = np.atleast_1d(energies)  # Ensure energies is an array even when only one energy is passed in
    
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
        cmp = 'matplotlib:inferno'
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
    xy_int_grid, los_len_array, xy_cent_int_grid = calc_all_xy_los_intersections(f_in=f_in, sat_pos=tw_pos_sm)

    ### Loop to make plots for each energy channel ###
    for i in range(len(energies)):
        # Per-energy-channel variables and arrays
        energy = energies[i]
        j_ena_i = j_ena_arr[:,:,i]
        
        # Autoscale flux max/min if no max/min_flux arrays are specified.
        if max_flux is None:
            fmax = np.nanmax(j_ena_i)
        else: 
            try: fmax = np.atleast_1d(max_flux)[i]
            except IndexError: fmax = max_flux
        if min_flux is None:
            if doLog:
                # If log color scale, flux min cannot start at 0. Choosing an arbitrary floor.
                fmin = fmax * 1.0e-04   # NOTE: Setting the floor of the log colorbar to be 4 orders of magnitude below whatever the max is.
            else:
                # Default to fmin = 0.
                fmin = 0.
        else: 
            try: fmin = np.atleast_1d(min_flux)[i]
            except IndexError: fmin = min_flux
        if debug:
            print(f'{energy=}')
            print(f'{fmax=}')
            print(f'{fmin=}')

        # Set up axes
        figSz = (6.4, 4.8)  # (6.4, 4.8) = matplotlib default
        # Using colorbar placement logic borrowed from https://joseph-long.com/writing/colorbars/
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        fig, ax = plt.subplots(ncols=1, figsize=figSz, dpi=dpi)
        fig.subplots_adjust(left=0, top=0.925, bottom=0.145)
        divider = make_axes_locatable(ax)
        cax = divider.append_axes('right', size='5%', pad=0.2)

        # ax.set_facecolor('black')   # Ensure that pixels outside of pcolor() area are set to black regardless of light/dark-mode plotting style.
        # Note: Un-comment ax.set_facecolor() to force unoccupied axes space to be black on dark-mode plots.
        setup_planar_view(xlabel='$X_{SM}$ [$R_E$]',ylabel='$Y_{SM}$ [$R_E$]',xlim=xlim,ylim=ylim,doMask=doMask,ax=ax,earth_ec=earth_ec)
        if map_grid:
            ax.grid(True, color='darkgrey') # Forces grid color to match the default one used with white background
        
        # Show projected instrument pixel edges if requested.
        inst_grid_edge = 'w' if los_grid else 'none'

        # Generate a norm object for use with colorbar and map.
        vNorm = kv.genNorm(fmin, fmax*flux_pct, doLog=doLog)
        
        # Plot data
        im = ax.pcolor(xy_int_grid[0], xy_int_grid[1], j_ena_i, shading='flat', cmap=cmap, edgecolor=inst_grid_edge, norm=vNorm)
        # NOTE: pcolor returns a deprecation warning when calling plt.colorbar().
        fig.colorbar(im, cax=cax, label='$J_{ENA}$ [1/(cm^2 s sr keV)]')#, format='%.1e')  # Uncomment for scientific notation
        
        # Add additional markers to plot if requested (showing sat location, sat look direction)
        if show_sat:
            ax.scatter(tw_pos_sm[0], tw_pos_sm[1], marker='*', color='red', zorder=6)
            if (tw_att_sm[0] or tw_att_sm[1]) != 0:
                ax.quiver(tw_pos_sm[0], tw_pos_sm[1], tw_att_sm[0], tw_att_sm[1], color='slategrey', zorder=5)

        # Plot text annotations
        ax.set_title(str(energy) + ' keV')
        if doText:
            ax.text(1.0,-0.15, MJD2StrSec(mjd)[:-5], ha='right', va='bottom', fontsize=6, transform=ax.transAxes)
            # Split full path str at last instance of '/' delimiter, then keep only the last piece (the file name)
            ax.text(0.0,-0.15, f_in.rsplit('/', 1)[-1], ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
            ax.text(0.0,-0.11, str(np.round(tw_pos_sm, decimals=3))+' (SM)', ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
            if sat_no is not None: ax.text(1.0,-0.11, 'TWINS '+str(sat_no), ha='right', va='bottom', fontsize=6, transform=ax.transAxes)
            if flux_pct != 1: 
                # If scaling max flux to some percentage of itself, add this info to annotations.
                ax.text(1.05, -0.15, f'{flux_pct=}', ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
                ax.text(1.05, -0.11, 'fmax={:.2e}'.format(fmax), ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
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
            # Check for existence of /planar/ subdirectory (and /log/ if doLog); create if nonexistent.
            planar_dir = os.path.join(imgdir, ('planar/log' if doLog else 'planar'))
            if not os.path.isdir(planar_dir):
                os.makedirs(planar_dir, exist_ok=True)
            # NOTE: f_out MUST be specified (or else we'll get a "/None/" directory)
            fig_dir = os.path.join(planar_dir, f_out)
            if not os.path.isdir(fig_dir):
                os.makedirs(fig_dir, exist_ok=True)
            
            # Now that the directory the images will be saved to has been set, handle file naming logic.
            lnm = '_'+str(step).zfill(3) if longname else ''   # Include step # in file name
            if efirst:
                img_name = str(f_out)+'_smproj_'+str(energy).zfill(4)+lnm
            else:
                img_name = str(f_out)+'_smproj'+lnm+'_'+str(energy).zfill(4)
            plt.savefig(fig_dir+'/'+img_name+'.png')
            plt.close()
    return


def read_and_plot_planar_maps_capped_flux(f_in, energies=None, n_steps=None, 
                                          sat_no=None, sat_pos=None, sat_att=None, sat_pm=None, 
                                          los_grid=False, map_grid=False, eq_grid=False, show_sat=False, 
                                          savefig=False, f_out=None, imgdir=None, longname=False, efirst=False, 
                                          dpi=300, mpl_style='dark', bgcolor=None, xlim=(-40,20), ylim=(-30,30), doMask=False,
                                          flux_pct=1, cmp=None, doLog=False, doText=True, debug=False, 
                                          ilc=False, maxff=None, minff=None, niceClock=False, clockLoc='tr', ncpus=1):
    '''
    Same as read_and_plot_planar_maps(), but locks colorbar for each energy channel to the max value across specified timesteps.
    NOTE: Neither min_flux nor max_flux are in this function's signature.
    '''
    # Handle defaults
    if energies is None:
        energies = np.squeeze(kh5.PullVar(f_in, vID='energies'))
    else: 
        # NOTE: Currently as written, when "energies" is set manually, this only affects the plot title, NOT the fluxes shown.
        # This is used by loop-based plotting wrappers, but should not be set manually.
        print('Warning: Setting energies manually is currently undefined. Title and actual energy channel plotted may not match.')
        energies = np.atleast_1d(energies)  # Ensure energies is an array even when only one energy is passed in
    N_energies = np.atleast_1d(energies).size

    # If n_steps unspecified, make plots for all steps in file.
    if n_steps == None:
        n_steps, steps_arr = kh5.cntSteps(f_in)
    # Get the total number of steps in the file (not just the quantity we want to plot) and use *that* one for setting max/min fluxes.
    n_steps_total, steps_arr_total = kh5.cntSteps(f_in)
    
    # Determine the maximum flux for each energy channel across all timesteps.
    max_fluxes_array = np.zeros_like(energies)
    for step in range(n_steps_total):
        j_ena_step = kh5.PullVar(f_in, 'j_ena', step).T     # See note in read_and_plot_planar_maps() explaining ().T applied here.
        j_ena_step = np.atleast_3d(j_ena_step)  # Account for possibility that j_ena_step is (Nth, Nph) --> make (Nth, Nph, 1) at least.
        maxFluxTempArr = np.nanmax(j_ena_step, axis=(0,1))  # Take maximum along (Nth, Nph) axes (should return an array with dim (N_energies,))
        max_fluxes_array = np.fmax(max_fluxes_array, maxFluxTempArr)    # Take element-wise max
        del(j_ena_step)

    # If doing a log plot and we want improved log scale contrast, apply maxff and minff.
    if ((ilc == True) and (doLog == True)):
        # First, set min_fluxes_array based on max_fluxes_array.
        min_fluxes_array = max_fluxes_array * minff
        # Now, can freely modify max_fluxes_array.
        max_fluxes_array = max_fluxes_array * maxff
    else:
        # Need to pass something for min_flux.
        min_fluxes_array = None
    
    # Progress bars are nice.
    # Check where we're running this from (Jupyter vs. as a script).
    import sys
    if 'ipykernel_launcher.py' in sys.argv[0]:
        from tqdm.notebook import tqdm
    else:
        from tqdm import tqdm
    
    # Make plots
    if ncpus == 1:
        for step in tqdm(range(n_steps), desc=f'{f_out=}: Making {N_energies=} planar plots for each step'):
            read_and_plot_planar_maps(f_in=f_in, energies=energies, step=step, 
                                      sat_no=sat_no, sat_pos=sat_pos, sat_att=sat_att, sat_pm=sat_pm, 
                                      los_grid=los_grid, map_grid=map_grid, eq_grid=eq_grid, show_sat=show_sat, 
                                      savefig=savefig, f_out=f_out, imgdir=imgdir, longname=longname, efirst=efirst, 
                                      dpi=dpi, mpl_style=mpl_style, bgcolor=bgcolor, xlim=xlim, ylim=ylim, doMask=doMask,
                                      max_flux=max_fluxes_array, min_flux=min_fluxes_array, flux_pct=flux_pct, 
                                      cmp=cmp, doLog=doLog, doText=doText, niceClock=niceClock, clockLoc=clockLoc, debug=debug)
    else:
        # Use multiprocessing to plot in parallel, iterating over steps.
        sIds = np.array(range(0,n_steps))
        # Make list of parallel arguments.
        ag = ((f_in,energies,stp,sat_no,sat_pos,sat_att,sat_pm,
               los_grid,map_grid,eq_grid,show_sat,savefig,f_out,imgdir,longname,efirst,
               dpi,mpl_style,bgcolor,xlim,ylim,doMask,max_fluxes_array,min_fluxes_array,flux_pct,
               cmp,doLog,doText,niceClock,clockLoc,debug) for stp in sIds)
        # Ensure we don't exceed cpu_count for whatever machine we're running on.
        n_cpus = min(int(ncpus),cpu_count(logical=False))
        print('Doing multithreading on', n_cpus, 'threads')
        # Do a parallelism
        # istarmap allows multithreaded updating of a tqdm progress bar.
        import istarmap
        with Pool(processes=n_cpus) as pl:
            for _ in tqdm(pl.istarmap(read_and_plot_planar_maps, ag),
                          total=len(sIds)):
                pass
        print(f'Made {n_steps * N_energies} planar flux maps')
    return


if __name__ == "__main__":
    '''Produce plots of ENA fluxes for an OSSE run.

    NOTE: min_flux and max_flux are not directly accessible from the CLI call (not in the parser) as currently written.
    This shouldn't matter unless we want to do a (full time-series) batch of plots all with the same bounds 
    (regardless of energy).
    '''

    # Set up the command-line parser.
    parser = create_command_line_parser()

    # Parse the command-line arguments.
    args = parser.parse_args()

    plot_type = args.type
    f_in = args.fin
    f_out = args.fout
    img_dir = args.d
    n_steps = args.n
    efirst = not args.tfirst
    sat = args.sat
    pos = args.pos
    att = args.att
    pm = args.pm
    
    doLog = args.doLog
    improve_log_contrast = args.ilc
    flux_max_factor = args.maxff
    flux_min_factor = args.minff
    flux_pct = args.fp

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
    cmp = args.cmp
    doText = not args.noText
    niceClock = args.niceClock
    clockLoc = args.clockLoc
    ncpus = args.ncpus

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
        print('Skymap time!')
        read_and_plot_skymaps_capped_flux(f_in, energies=None, n_steps=n_steps, 
                                          sat_pos=pos, sat_no=sat, sat_att=att, sat_pm=pm, 
                                          overlay=do_overlay, tail_ruler=do_tail_ruler, 
                                          eq_grid=do_eq_grid, merid_grid=do_merid_grid, inst_grid=do_inst_grid, 
                                          savefig=True, f_out=f_out, imgdir=img_dir, longname=True, efirst=efirst, 
                                          dpi=dpi, mpl_style=mpl_style, 
                                          flux_pct=flux_pct, cmp=cmp, doLog=doLog, doText=doText, 
                                          ilc=improve_log_contrast, maxff=flux_max_factor, minff=flux_min_factor, ncpus=ncpus)

    if ((plot_type == 'planar') or (plot_type == 'both')):
        print('Planar map time!')
        read_and_plot_planar_maps_capped_flux(f_in, energies=None, n_steps=n_steps, 
                                              sat_no=sat, sat_pos=pos, sat_att=att, sat_pm=pm,
                                              los_grid=do_los_grid, map_grid=do_map_grid, eq_grid=do_eq_grid, show_sat=show_sat,
                                              savefig=True, f_out=f_out, imgdir=img_dir, longname=True, efirst=efirst,
                                              dpi=dpi, mpl_style=mpl_style, bgcolor=bgcolor, xlim=xlim, ylim=ylim, doMask=doMask, 
                                              flux_pct=flux_pct, cmp=cmp, doLog=doLog, doText=doText, 
                                              ilc=improve_log_contrast, maxff=flux_max_factor, minff=flux_min_factor, 
                                              niceClock=niceClock, clockLoc=clockLoc, ncpus=ncpus)
    
    print(f'Made a bunch of ENA flux plots for {f_in} in directory {img_dir}')
