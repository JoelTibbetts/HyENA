'''Functions used for creating specific MHD plots.

Author
------
Joel Tibbetts (joel.tibbetts@unh.edu)

Notes
- 
'''

# Import standard modules
import numpy as np
import matplotlib.pyplot as plt
import os

# Import project-specific modules.
from osse_funcs import *
from globals_osse import *
from osse_plot_utils import *
import h5TimeUtils as h5t

# Kaipy imports
import kaipy.kaiH5 as kh5
import kaipy.kaiViz as kv
import kaipy.gamera.magsphere as msph

# Program constants
# 


def getEqSlice(gsph: msph.GamsphPipe, step, vID, **kwargs):
    '''
    Return SM equatorial slice of data from the current GamsphPipe object a la mviz.plotXY() 
    and gsph.EggSlice(), but extended to be more general, and to allow us to request specific 
    calculated variables (e.g., dBz, Vr, kT, MaxRat) from the same interface.
    
    Args:
        gsph (object): The gsph object containing the data.
        step (int): Step number to use for the slice.
        vID (str): The variable to retrieve or calculate
    
    Returns:
        data: The 2D slice of data from the GAMERA slice grid.

    Notes:
    - **kwargs allows energies, ratE as optional args (for computing "MaxRat" maps).
    '''
    # Get data for a specified vID
    match vID:
        # General (EggSlice-retrievable) vIDs:
        case 'Bx' | 'By' | 'Bz' | 'Cs' | 'D' | 'Jx' | 'Jy' | 'Jz' | 'P' | 'Pb' | 'Vx' | 'Vy' | 'Vz':
            data = gsph.EggSlice(vID, step, doEq=True, doVerb=False)
        # Calculated vIDs:
        case 'dBz':
            # We need to call DelBz() separately to get the dBz data we actually want.
            data = gsph.DelBz(step)
        case 'Vr':
            # Obtain Vx and Vy slices.
            Vx = gsph.EggSlice('Vx', step, doEq=True, doVerb=False)
            Vy = gsph.EggSlice('Vy', step, doEq=True, doVerb=False)
            # Calculate radial velocity for every grid cell.
            data = Vr = (gsph.xxc * Vx + gsph.yyc * Vy) / np.sqrt(gsph.xxc**2 + gsph.yyc**2)
        case 'kT':
            # Obtain P and D slices.
            P = gsph.EggSlice('P', step, doEq=True, doVerb=False)
            D = gsph.EggSlice('D', step, doEq=True, doVerb=False)
            # Calculate approximate temperature in keV using kT = 6.25 x P/D for every grid cell (assuming P in [nPa] and D in [cm^-3]).
            data = kT = 6.25*P/D
        case 'MaxRat':
            # Obtain P and D slices.
            P = gsph.EggSlice('P', step, doEq=True, doVerb=False)
            D = gsph.EggSlice('D', step, doEq=True, doVerb=False)
            if (('energies' in kwargs) and ('ratE' in kwargs)):
                energies=kwargs.get('energies')
                ratE=kwargs.get('ratE')
                maxwellian_data = calc_maxwellian_w(m=mp, P=P, D=D, W=energies)
                
                # Determine which channels are below and above ratE
                # Sort indices by energy (>/< ratE keV)
                below = np.squeeze(np.where((energies >= 4) & (energies < ratE)))
                above = np.squeeze(np.where(energies > ratE))
                
                # Integrate maxwellian_data below and above ratE
                from scipy import integrate
                int_below = integrate.simpson(y=maxwellian_data[:,:,below], x=energies[below], axis=-1)
                int_above = integrate.simpson(y=maxwellian_data[:,:,above], x=energies[above], axis=-1)

                # Take ratio of integrated quantities [above/below]
                data = int_above / int_below
                data = np.nan_to_num(data, nan=0, posinf=0)
            else:
                print('Must specify "energies" and "ratE" for vID=MaxRat.')
                return
        case _:
            print(f'Invalid vID. vID must be either a default GAMERA var or one of the following: dBz, Vr, kT, MaxRat.')
            return
    return data


def read_and_plot_MHD_ratio_map(osse_fin, mage_fin, gsph_in: msph.GamsphPipe=None, 
                                ax=None, cax=None, ratio_energy=40, step=0, 
                                map_grid=False, eq_grid=False, 
                                savefig=False, f_out=None, imgdir=None, longname=False, efirst=False, 
                                dpi=300, mpl_style='dark', xlim=(-40,20), ylim=(-30,30), doMask=False, 
                                cap_ratio=True, c_max=1.0, doCB=True, horizCB=False, cmp='cmasher:amber', 
                                doText=True, doClock=True):
    '''
    Make an MHD ratio map for a single step in a sequence.
    --------
    NOTE: 
    - "step" is the step # from the *OSSE* file sequence. 
    - This is important because the numbering of the MAGE steps list from mage_fin typically differs, 
    and older runs are sometimes missing steps (which h5t.osse2MageStep_list() accounts for).

    Args:
        osse_fin (str): Path to an OSSE .h5 file, used for setting (1) energy array for ratio calculations and 
        (2) timestamps for setting the temporal bounds of a tracking sequence.
        mage_fin (str): Path to a GAMERA output .h5 file, just used for getting MAGE timestamps that line up with the run steps from osse_fin.
        gsph_in (msph.GamsphPipe): The GAMERA pipe object which actually contains the data to be plotted.
        f_out (str): String used for defining output file paths (for images and tracking_file).
        step (int): Step # from osse_fin to make a plot for.
        cap_ratio (bool): Default True. If False, override c_max and autoscale each map's colorbar.
        c_max (float): Maximum level for map colorbar. Default=1.0.

    Returns:
        ax: The axes object used for plotting
        xy_cent_int_grid: (x, y) coordinates of slice cell centers.
        maxRatData: The calculated ratio values at each slice cell center (equivalent to ratio_arr).
    '''
    # Some hardcoded constants
    vmin = 0        # Colorbar min for map
    vmax = c_max    # Colorbar max for map; Default=1.0

    # Get MAGE steps to iterate over.
    _, mStp_index, mageStepsList = h5t.osse2MageStep_list(o_fin=osse_fin, m_fin=mage_fin, oStp=step)
    mStp = mageStepsList[mStp_index]

    # Get GAMERA grid information.
    xxi, yyi = gsph_in.xxi, gsph_in.yyi   # 'i' = Vertex
    xxc, yyc = gsph_in.xxc, gsph_in.yyc   # 'c' = Cell

    # Get data via getEqSlice()
    maxRatData = getEqSlice(gsph=gsph_in, step=mStp, vID='MaxRat', 
                            energies=np.squeeze(kh5.PullVar(osse_fin, vID='energies')), 
                            ratE=ratio_energy)

    # Find maximum value for this timestep.
    maxMaxRat = np.nanmax(maxRatData)

    # Set colormap for plots
    from cmap import Colormap
    map_cmap = Colormap(cmp).to_mpl()
    # Set color for NaNs (to mask inner MHD boundary)
    # NOTE: This should never get used, unless a GAMERA cell value resolves to NaN or inf.
    map_cmap.set_bad('0.3')  # NOTE: No effect on pcolor() (just works on pcolormesh())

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

    # Set colorbar orientation
    cbOr = 'vertical'
    if horizCB:
        cbOr = 'horizontal'

    # Set up axes
    # If "ax" is not passed in, assume that we're constructing a standalone "standard" fig, and define plot layout parameters.
    if ax is None:
        figSz = (6.4, 4.8)  # (6.4, 4.8) = matplotlib default
        # Using colorbar placement code borrowed from https://joseph-long.com/writing/colorbars/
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

    # Axes setup (cont.)
    setup_planar_view(xlabel='$X_{SM}$ [$R_E$]',ylabel='$Y_{SM}$ [$R_E$]',ax=ax,xlim=xlim,ylim=ylim,doMask=doMask,earth_ec=earth_ec)
    if map_grid:
        ax.grid(True, color='darkgrey') # Forces grid color to match the default one used with white background

    # Generate norm
    if not cap_ratio:
        # If cap_ratio==False, override any manual c_max and instead autoscale the map's colorbar.
        vmax = maxMaxRat
    vN = kv.genNorm(vMin=vmin,vMax=vmax)
    
    # Plot the MaxRatDat(a):
    im = ax.pcolormesh(xxi, yyi, maxRatData, cmap=map_cmap, norm=vN)
    
    # Build a colorbar on cax.
    if doCB:
        cbT = 'Maxwellian source ratio'
        fig.colorbar(im, cax=cax, orientation=cbOr, label=cbT)

    # Plot text annotations
    ax.set_title('Maxwellian source ratio above/below ' + str(ratio_energy) + ' keV')

    # Annotate the peak MaxRat value observed during this interval.
    if doText:
        # Bottom left corner (where filename typically goes on ENA plots)
        ax.text(0.0,-0.11, f'Maximum ratio={maxMaxRat:2.3f}', ha='left', va='bottom', fontsize=6, transform=ax.transAxes)

    # Add time to plot.
    if doClock:
        gsph_in.AddTime(mStp, ax, xy=[0.815, -0.14], fs=8, doBox=True)

    # Add MLT, L-shell overlays (from osse_plot_utils.py)
    if eq_grid:
        from osse_plot_utils import show_equatorial_Lshell_xyz, show_equatorial_mlt_xyz
        show_equatorial_mlt_xyz(ax, labels=True)
        show_equatorial_Lshell_xyz(ax, labels=True)

    # Save plots
    if savefig:
        # Subdirectory of /imgdir/ that gets created (if it doesn't already exist) to hold plots from a specific run.
        fig_dir = os.path.join(imgdir, str(f_out)+'/')
        if not os.path.isdir(fig_dir):
            os.makedirs(fig_dir)
        lnm = '_stp'+str(step).zfill(3) if longname else ''   # Include step # (NOTE: the OSSE step #) in file name
        if efirst:
            img_name = str(f_out)+'_mhdSlice_'+str(ratio_energy).zfill(3)+'keV'+lnm
        else:
            img_name = str(f_out)+'_mhdSlice'+lnm+'_'+str(ratio_energy).zfill(3)+'keV'
        plt.savefig(fig_dir+'ratio_'+img_name+'.png')
        plt.close()
    xy_cent_int_grid = np.array((xxc, yyc))
    return ax, xy_cent_int_grid, maxRatData


def add_contours_to_MHD_map(ax, grid, map_data, c_max=None, contour_type='pct', clevels=None, 
                            con_cmap='cmasher:cosmic_r', doLegend=True, inline_contour_labels=True, contour_fs=5):
    '''
    Hacky utility for adding contours to MHD ratio maps.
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
            ctitle = f'Hi:Lo MHD source ratio\n(% of max={cont_max:2.3f})'
            legform = '{:2.3f}'
        elif (contour_type=='exact'):
            # Exact values on a *fixed number* of contour levels.
            clabels = None
            ctitle = 'Hi:Lo MHD\nsource ratio'
            legform = '{:2.1f}'
        else:
            raise ValueError('contour_type must be either "pct" or "exact"')
    else:
        # Use user-defined clevels.
        # NOTE: If manually setting contour levels, force "exact" contour style.
        contour_type='exact'
        clabels = None
        cls = clevels
        ctitle = 'Hi:Lo MHD\nsource ratio'
        legform = '{:2.1f}'
    if clevels is None:
        clevels = np.linspace(0.2, 1.0, 5)  # [0.2, 1] with steps of 0.2 
        # (NOTE: no contour drawn for 0-level, but starting at 0.2 makes sure that our starting color is 0.2, and gets shown.)

    # Triangulate grid for drawing contours.
    import matplotlib.tri as mtri
    grid_x = grid[0]
    grid_y = grid[1]
    cartesian_triang = mtri.Triangulation(np.ravel(grid_x), np.ravel(grid_y))

    # Filter map_data to only include indices of non-NaN x or y coordinates (same filtering as for the grid).
    # Note: Also apply np.nan_to_num() to map_data because ax.tricontour() won't accept a z-array containing NaNs.
    CS = ax.tricontour(cartesian_triang, np.nan_to_num(np.ravel(map_data)), 
                       levels=cls, linewidths=0.5, cmap=Colormap(con_cmap).to_mpl())

    # Label contours on plot (inline with contours).
    if inline_contour_labels:
        ax.clabel(CS, inline=False, fontsize=contour_fs, colors='w', fmt=clabels)   # Add labels to contours

    # Add legend for contours.
    if doLegend:
        artists, labels = CS.legend_elements(variable_name='', str_format=legform.format)
        # If we want to do "exact"-type legend, need to redefine clabels here.
        if clabels is None:
            clabels = labels
        leg_labels = (perc_labels if contour_type=='pct' else clabels)  # Use "pct"-style legend labels if specified; otherwise, "exact".
        leg = ax.legend(artists, leg_labels, title=ctitle, title_fontsize=7, framealpha=0.7, 
                        facecolor='darkslategrey', loc='upper right', fontsize='x-small', labelspacing=0.25)
        for line in leg.get_lines():
            line.set_linewidth(4.0)
        for text in leg.get_texts():
            text.set_color('w')
        plt.setp(leg.get_title(), color='white')
    return
