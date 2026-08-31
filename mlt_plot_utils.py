'''Functions for handling plots of data from meridional slices.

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
import pandas as pd
import warnings

# Import project-specific modules.
from osse_funcs import *
from globals_osse import *
from osse_plot_utils import *

# Program constants
# 


# For adding L-shells
def L_x(L, x):
    '''
    Calculate the (z > 0 domain) formula for an L-shell line, given some input x-var.
    '''
    L = np.sqrt((L**(2/3)) * (x**(4/3)) - (x**2))
    return L


def get_ph_i_from_mlt(mlt):
    '''
    Get the index of the 1° azimuthal bin containing a pixel with a given MLT (in decimal hours).
    Assumes a nadir-pointing 1°x1° imaging grid captured from a position of (0, 0, 7) RE.
    '''
    phi_i = int(-np.floor((90/6)*mlt))
    return(phi_i)


def get_th_i_from_r(r):
    '''
    Get the index of the 1° polar bin containing a pixel whose LOS crosses the SM XY plane 
    at a radial distance of r (in RE).
    Assumes a nadir-pointing 1°x1° imaging grid captured from a position of (0, 0, 7) RE.
    '''
    theta_i = int(np.floor(np.rad2deg(np.arctan2(r, 7))))
    return(theta_i)


# Functions for defining the slice grid
def cart2pol(x, y):
    rho = np.sqrt(x**2 + y**2)
    phi = np.arctan2(y, x)
    return (rho, phi)


def get_cyl_xz(f_in):
    # Get cell-centered grid
    xxc = kh5.PullVar(f_in, 'x_cent')
    yyc = kh5.PullVar(f_in, 'y_cent')
    zzc = kh5.PullVar(f_in, 'z_cent')

    # Get cylindrical (rho, z) components (don't care about phi)
    # Note: Assuming a cylinder with central axis along z.
    rho = cart2pol(xxc, yyc)[0]
    return (rho, zzc)


def calc_xy_mlt(x, y):
    '''
    For a point with some (x, y) (SM coords), calculate its MLT in HH, MM.
    '''
    # Calculate angle (NOTE: measure CCW from -x axis (where MLT begins))
    # Mod by 360 to keep in range; add 180 since our clock starts at (-1,0)
    angle = (np.rad2deg(np.arctan2(y, x)) + 180) % 360

    hours = int(angle / 360 * 24)
    minutes = int((angle % 15) / 15 * 60)
    return (hours, minutes, angle)


def calc_phi_mlt(f_in, ph_i):
    '''
    Given an azimuthal (phi) index for a slice of the FOV volume 
    (assuming a nadir-pointing FOV), 
    calculate that slice's MLT and return it as a string.
    '''
    # Get cell-centered grid (each has shape (Nph, Nth, Nr))
    xxc = kh5.PullVar(f_in, 'x_cent')
    yyc = kh5.PullVar(f_in, 'y_cent')

    # Get (x,y) of a point at edge of FOV to use as clock hand vector.
    xpt = xxc[ph_i,-1,-1]
    ypt = yyc[ph_i,-1,-1]
    
    hours, minutes, angle = calc_xy_mlt(xpt, ypt)
    return '{:02d}:{:02d}'.format(hours, minutes), angle


def get_contrib_and_ratio_along_los(file_in, step, th_i, ph_i, ratE=40, sat_pos=[0,0,7]):
    '''
    Does what it says on the box. 
    Obtains:
    - Energy-integrated ENA source intensity at each point along the LOS
    - Pre-LOS-integration ENA flux ratio at each point along the LOS
    - Distances dl along the LOS
    '''
    # Get distance at each step along LOS
    xx, yy, zz = calc_cellgrid(file_in) # Cell-centered grid
    dl_vals = dist(*sat_pos, xx[:,th_i,ph_i], yy[:,th_i,ph_i], zz[:,th_i,ph_i])   # DISTANCE FROM SAT TO EVERY CELL, (NOT EARTH)

    # Get the ENA data for a single LOS
    energies = kh5.PullVar(file_in, 'energies').flatten()
    ena_data = kh5.PullVar(file_in, vID='j_ena_contrib', s0=step)[:,ph_i,th_i]
    # Make sure we're using our established floor of 4 keV)
    good_E_indices = np.argwhere(energies >= 4)
    good_ena_data = ena_data[good_E_indices].squeeze()  # Eliminate redundant (Nenergies, 1, Nr) dim --> (Nenergies, Nr)
    good_energies = energies[good_E_indices].flatten()
    # Integrate ENA flux over energies
    from scipy import integrate
    integrated_flux = integrate.simpson(y=good_ena_data, x=good_energies, axis=0).squeeze()

    # Calculate the ratio (along the LOS) above/below ratE keV
    above = np.squeeze(np.where(good_energies > ratE))
    below = np.squeeze(np.where((good_energies >= 4) & (good_energies < ratE)))

    j_ena_contrib_int_above = integrate.simpson(good_ena_data[above], good_energies[above], axis=0)
    j_ena_contrib_int_below = integrate.simpson(good_ena_data[below], good_energies[below], axis=0)

    ratio_along_los = j_ena_contrib_int_above / j_ena_contrib_int_below
    
    return dl_vals, ratio_along_los, integrated_flux


def plot_mlt_slice(f_in, step, ph_i, th_i=None, vID='ratio', energy=None, diag_plot=None,
                   mpl_style='light', cmp=None, vMin=None, vMax=None, flux_pct=1, doLog=False,
                   xlim=(-30,30), ylim=(-30,30), dpi=300, 
                   show_Lshell=False, customL=None, customLcolor='w', los_outline_color='w',
                   savefig=False, f_out=None, imgdir=IMG_DIR, order='ies', 
                   show_grid=False, show_weathervane=False, show_compass=False, show_index_captions=True,
                   figsize=(8,8), doCB=True, ax=None, cax=None, shortClock=False):
    '''
    Plot a cross-section of a quantity within the FOV volume at a specific azimuthal slice index (φi) 
    in instrument coordinates.
    
    User specifies (ph_i, step, energy, vID). Valid vIDs: j_ena_contrib (default), P, D, ratio.
    ----------------------
    Notes:
    - th_i --> If specified, will outline voxels along the corresponding LOS.
        - Note: th_i=0 points along the central LOS, and positive th_i goes up to the "left" on these plots.
        - Negative th_i will go up to the "right" on these plots.
        - th_i must be between [-Nth, Nth-1] by the pixel-counting Nth convention (e.g., [-70, 69] for a typical 1°x1° imager config).
    ----------------------
        
    Can show a compass indicator in the upper-right to indicate the MLT of the slice being plotted 
    (assumes polar+nadir perspective).

    Caveats:
    - Assumes a nadir-pointing vantage point located on the SM z-axis.
    '''
    # Get 3D FOV grid geometry and set constants.
    Nr, Nth, Nph = get_grid_dims(f_in)
    # Only need Nph/2 slices.
    n_slices = int(Nph/2)

    # If vID=='ratio', then use the energy argument as "ratE" (the energy to take the ratio above:below).
    if vID == 'ratio':
        if energy is None:
            energy = 40
            print('Plotting ratio. No energy specified, so defaulting to ratE = 40 keV.')
        ratE = energy
        energies = np.squeeze(kh5.PullVar(f_in, vID='energies'))    # Need to know energies to do ratio calculations.
        j_ena_contrib_arr = kh5.PullVar(f_in, vID='j_ena_contrib', s0=step)

        # Get the data slices in jA, jB format (like we do for typical vIDs, but keep in mind that these arrays have an added energy dimension).
        # Typical j_ena_contrib_arr dimensions: (N_energies, Nph, Nth, Nr).
        jA = j_ena_contrib_arr[:,ph_i]
        jB = j_ena_contrib_arr[:,ph_i-n_slices]
        del(j_ena_contrib_arr)

        # Want jA and jB slices to each have shape (Nth, Nr) after they've undergone energy integration.
        # Perform ratio calculations for jA and jB, which at this point each have shape (Ne, Nth, Nr).
        # Sort indices by energy (>/< ratE)
        below = np.squeeze(np.where((energies >= 4) & (energies < ratE)))
        above = np.squeeze(np.where(energies > ratE))

        # Index jA and jB by energies
        j_ena_contrib_below_A = jA[below]
        j_ena_contrib_above_A = jA[above]
        j_ena_contrib_below_B = jB[below]
        j_ena_contrib_above_B = jB[above]

        # Integrate maxwellian_data below and above ratE
        from scipy import integrate
        energies_below = energies[below]
        energies_above = energies[above]
        j_ena_contrib_int_below_A = integrate.simpson(j_ena_contrib_below_A, energies_below, axis=0)
        j_ena_contrib_int_above_A = integrate.simpson(j_ena_contrib_above_A, energies_above, axis=0)
        j_ena_contrib_int_below_B = integrate.simpson(j_ena_contrib_below_B, energies_below, axis=0)
        j_ena_contrib_int_above_B = integrate.simpson(j_ena_contrib_above_B, energies_above, axis=0)

        # If "diag_plot" is one of the following options, show just the energy-integrated flux above or below ratE.
        if diag_plot == 'above':
            jA = j_ena_contrib_int_above_A
            jB = j_ena_contrib_int_above_B
        elif diag_plot == 'below':
            jA = j_ena_contrib_int_below_A
            jB = j_ena_contrib_int_below_B
        else:
            # Take ratio of above ÷ below
            ratio_arr_A = j_ena_contrib_int_above_A / j_ena_contrib_int_below_A
            ratio_arr_B = j_ena_contrib_int_above_B / j_ena_contrib_int_below_B
            
            # Set these post-integration arrays to jA and jB so they can be concatenated below.
            jA = ratio_arr_A
            jB = ratio_arr_B

    # Check that energy channel is valid if plotting j_ena_contrib
    if (vID == 'j_ena_contrib'):
        ie = energy_picker(f_in, energy)
        if (ie == -1):
            print('Invalid energy. Returning.')
            return
        Etstr = f', energy={energy} keV'  # Used for figure titles
    elif (vID == 'ratio'):
        if diag_plot == 'above':
            Etstr = f', diag: energy-integrated flux above {energy} keV'
        elif diag_plot == 'below':
            Etstr = f', diag: energy-integrated flux below {energy} keV'
        else:
            Etstr = f', ratio energy={energy} keV'
    elif (vID == 'contrib'):
        Etstr = ', energy-integrated ENA source'
    else:
        Etstr = ''

    # Get the data for: 
    # A. Slice at (ph_i, step, energy).
    # B. Slice at (ph_i+n_slices)
    # Each slice will have shape (Nth, Nr).
    if (vID != 'ratio'):    # Check to make sure we're not redoing things if we've already gotten jA and jB (when vID=='ratio').
        if (vID == 'j_ena_contrib'):
            # If plotting j_ena_contrib, index at specified energy.
            jA = kh5.PullVar(f_in, vID=vID, s0=step)[ie,ph_i]
            jB = kh5.PullVar(f_in, vID=vID, s0=step)[ie,ph_i-n_slices]
        elif (vID == 'contrib'):
            # Calculate full energy-integrated ENA source in each slice cell.
            energies = np.squeeze(kh5.PullVar(f_in, vID='energies'))    # Need to know energies to do integration.
            j_ena_contrib_arr = kh5.PullVar(f_in, vID='j_ena_contrib', s0=step)
            # Get the data slices in jA, jB format (like we do for typical vIDs, but keep in mind that these arrays have an added energy dimension).
            # Typical j_ena_contrib_arr dimensions: (N_energies, Nph, Nth, Nr).
            jA = j_ena_contrib_arr[:,ph_i]
            jB = j_ena_contrib_arr[:,ph_i-n_slices]
            del(j_ena_contrib_arr)
            # Integrate over energy starting at our standard floor of 4 keV.
            good_e_indices = np.squeeze(np.where(energies >= 4))
            good_energies = energies[good_e_indices]
            j_ena_contrib_goodEs_A = jA[good_e_indices]
            j_ena_contrib_goodEs_B = jB[good_e_indices]
            from scipy import integrate
            contrib_int_A = integrate.simpson(j_ena_contrib_goodEs_A, good_energies, axis=0)
            contrib_int_B = integrate.simpson(j_ena_contrib_goodEs_B, good_energies, axis=0)
            jA = contrib_int_A
            jB = contrib_int_B
        else:
            # If plotting P or D, HACK: Need to transpose (stored in (r,th,ph) order).
            jA = (kh5.PullVar(f_in, vID=vID, s0=step).T)[ph_i]
            jB = (kh5.PullVar(f_in, vID=vID, s0=step).T)[ph_i-n_slices]
    
    # Get slice geometry for plotting.
    # NOTE: As written, assumes a polar vantage point with a nadir (-z) pointing vector. 
    # Note: get_cyl_xz() gets a single "half-wedge," so we need to mirror its x pts.
    xSlc, zSlc = get_cyl_xz(f_in)
    # Index both at ph_i --> Shape becomes (Nth, Nr)
    xSlc = xSlc[ph_i]
    zSlc = zSlc[ph_i]
    
    # Append this array to a copy of itself along the "theta" axis.
    # Negate one copy of xSlc because it's in "cylindrical" coordinates
    xSlc = np.concatenate((-np.flipud(xSlc), xSlc), axis=0)
    zSlc = np.concatenate(( np.flipud(zSlc), zSlc), axis=0)

    # Staple jA and jB to each other in the same way to make a single grid.
    j_full = np.concatenate((np.flipud(jA), jB), axis=0)    # shape: (Nth(x2), Nr)

    ### Plotting ###
    # Autoscale max/min if no max/min are specified.
    # However, if max and/or min ARE specified, then accept each argument as either a list (of the same length as energies)
    # or as a single value.
    if vMax is None:
        vMax = np.nanmax(j_full)
    else: 
        try: vMax = np.atleast_1d(vMax)
        except IndexError: vMax = vMax
    if vMin is None:
        if doLog:
            # If log color scale, min cannot start at 0. Choosing an arbitrary floor.
            vMin = vMax * 1.0e-05   # Setting the floor of the log colorbar to be 5 orders of magnitude below whatever the max is.
        else:
            vMin = 0. #np.nanmin(j_ena_i)
    else: 
        try: vMin = np.atleast_1d(vMin)
        except IndexError: vMin = vMin
    
    # Set matplotlib style to dark- or light-mode plotting
    if (mpl_style == 'dark'):
        plt.style.use('dark_background')
    elif (mpl_style == 'light'):
        plt.style.use('default')

    # Generate a norm object for use with log colorbar.
    vNorm = kv.genNorm(vMin, vMax*flux_pct, doLog=doLog)

    # Set colormap for plots
    from cmap import Colormap
    if cmp is None:
        cmap = Colormap('viridis').to_mpl()
    else:
        cmap = Colormap(cmp).to_mpl()
    # Set color for NaNs (to mask inner MHD boundary) and vals below the colorbar.
    cmap.set_extremes(bad='0.3', under='0.1', over='w')

    # Set up plot
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    else:
        fig = plt.gcf()
    
    ax.set_facecolor('k')
    setup_planar_view(xlabel='$\\rho$ [$R_E$]',ylabel='$Z_{SM}$ [$R_E$]',
                      xlim=xlim,ylim=ylim,ax=ax)
    
    # Cartesian grid
    if show_grid:
        ax.grid(which='major', linestyle=':')
    
    # Plot the slice
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        im = ax.pcolormesh(xSlc, zSlc, j_full, shading='nearest', cmap=cmap, norm=vNorm)
    
    # Diagnostic outline for a specific LOS
    if th_i is not None:
        # Get the underlying QuadMesh object's x and y coordinates.
        xycoords = im.get_coordinates().T   # NOTE: Post-transpose, xycoords will have shape (2, Nr+1, Nth*2+1).

        # Get corner indices. NOTE: Will be a "wedge", so we only need to draw 4 corners to close the polygon.
        # Corrected version of th_i (accounting for sliced grid's left-to-right theta indexing) (-1 accounts for vertex grid's +1 dimension)
        thi_c = Nth-th_i-1
        los_corners = np.array([xycoords[:, 0, thi_c], 
                                xycoords[:, -1, thi_c],
                                xycoords[:, -1, thi_c+1],
                                xycoords[:, 0, thi_c]])
        
        # Plot the outline of the pixel FOV.
        if los_outline_color is not None:
            oc = los_outline_color  # Outline color
            ax.plot(los_corners[:,0], los_corners[:,1], c=oc, lw=1.5, ls='--', zorder=5)
        
        # Add a caption for the theta index.
        if show_index_captions:
            ax.text(x=0.98, y=0.02, s=fr'$\theta_i=${th_i}', va='bottom', ha='right',  fontsize='small', c=oc, transform=ax.transAxes)
    
    # Add a colorbar axis
    if doCB:
        if cax is None:
            # Using a dummy axis because colorbar text likes to make plots inconsistent widths
            ax_height = ax.get_position().height
            dummy_width = 0.2  # 20% of figure width
            dummy_x = ax.get_position().x1 + 0.01  # To the right of the main plot
            dummy_y = ax.get_position().y0
            dummy_ax = fig.add_axes([dummy_x, dummy_y, dummy_width, ax_height])
            dummy_ax.set_axis_off()
            cax = dummy_ax.inset_axes([0,0,0.15,1])  # bottom-left-corner, width (% of fig), height (%).
    
    # Add timestep and the sliced MLT to upper-left in axes for visual reference.
    mjd = getMJD(f_in, step=step)
    mltstr, slice_mlt_angle = calc_phi_mlt(f_in, ph_i)
    if shortClock:
        # Show clock as "Time: HH:MM:SS"
        ax.text(0.02, 0.98, 'Time: '+MJD2StrSec(mjd)[13:-7], c='w', ha='left', va='top', transform=ax.transAxes)
    else:
        # Show clock as "YYYY-MM-DD | HH:MM:SS"
        ax.text(0.02, 0.98, MJD2StrSec(mjd)[:-7], c='w', ha='left', va='top', transform=ax.transAxes)
    ax.text(0.02, 0.92, f'MLT: {mltstr}', c='w', ha='left', va='top', transform=ax.transAxes)
    # Allow user to toggle "weathervane" arrow in upper-left:
    if show_weathervane:
        ax.text(0.04, 0.92, f'MLT: {mltstr}', bbox=dict(boxstyle='larrow'), ha='left', va='top', 
                transform=ax.transAxes)

    # Decorate fig, add colorbars and the like.
    # If doing an "above" or "below" diagnostic plot, make sure the colorbar label reflects this. Otherwise, use vID for the label.
    cbt = vID
    if vID == 'ratio':
        if diag_plot == 'above':
            cbt = f'Energy-integrated ENA flux above {energy} keV'
        elif diag_plot == 'below':
            cbt = f'Energy-integrated ENA flux below {energy} keV'
        else:
            cbt = f'ENA source ratio\nabove/below {energy} keV'
    if doCB:
        fig.colorbar(im, ax=ax, cax=cax, extend='both', label=cbt)
    ax.axvline(0,ls=':',color='xkcd:light periwinkle')
    ax.axhline(0,ls=':',color='xkcd:light periwinkle')
    # Toggle title styles: If show_index_captions, use the version of the title with "phi-slice." Else, title based on the slice's MLT.
    if show_index_captions:
        ax.set_title(f'{vID}, $\phi$-slice={ph_i}'+Etstr)
    else:
        ax.set_title(f'MLT: {mltstr} | {vID}'+Etstr)

    # Add a little "compass" inset axes which will show the MLT angle from an above-the-XY-plane perspective.
    if show_compass:
        rcompass = 2
        axins = ax.inset_axes([0.75, 0.75, 0.2, 0.2], projection='polar')
        axins.set_theta_zero_location('W')  # West
        axins.set_theta_direction(1)    # Counterclockwise
        axins.set_facecolor('black')   # Ensure that compass insert background is always black
        axins.set_yticks([])
        axins.set_ylim([0,rcompass])
        ax.text(0.985,0.985,'MLT',color='black',fontsize='medium',ha='right',va='top',transform=ax.transAxes,
                family='monospace',bbox=dict(boxstyle='round',fc='lightgrey'))

        # Add Earth day/night to compass axes.
        from matplotlib.patches import Wedge, Circle
        circle = Circle((0,0), radius=1, transform=axins.transData._b, fc='w', ec='w', zorder=2)
        wday = Wedge((0,0), r=1, theta1=270, theta2=90, fc='w', transform=axins.transData._b, zorder=2)
        wnit = Wedge((0,0), r=1, theta1=90, theta2=270, fc='k', transform=axins.transData._b, zorder=2)
        for wedge in [circle, wday, wnit]:
            axins.add_artist(wedge)

        # Plot grid lines for specific MLTs.
        mlt_angles = np.linspace(0, 360, 12, endpoint=False)    # Every 30°, every 2 hr, so 12.
        mlt_labels = [int(time) for time in (mlt_angles / 360 * 24)]
        lines, labels = axins.set_thetagrids(mlt_angles, mlt_labels)

        # Plot arrow at angle of current MLT along with a line running through the plot for clarity.
        if ((slice_mlt_angle > 270) or (slice_mlt_angle <= 90)):
            axins.text(0, 0, mltstr, ha='center', va='center', rotation=slice_mlt_angle, zorder=4, 
                    bbox=dict(boxstyle='larrow'))
        else:
            axins.text(0, 0, mltstr, ha='center', va='center', rotation=slice_mlt_angle+180., zorder=4, 
                    bbox=dict(boxstyle='rarrow'))
        # NOTE: vlines() won't allow (ymin < 0) on polar axes, so need to make two calls here.
        axins.vlines(x=np.deg2rad(slice_mlt_angle), ymin=0, ymax=rcompass, ls=':', color='xkcd:light periwinkle', zorder=3)
        axins.vlines(x=np.deg2rad(slice_mlt_angle+180.), ymin=0, ymax=rcompass, ls=':', color='xkcd:light periwinkle', zorder=3)

    # Add L-shell overlay for L=2-12 if requested.
    if show_Lshell:
        for i, L in enumerate(np.arange(6)*2+2):
            xt = np.linspace(0, L+20, 10000)  # Adding 20 to L so line goes beyond end of L-shell
            ax.plot(xt,   L_x(L, xt), label=f'L={L}', c='w', lw=0.5, ls='--')
            ax.plot(xt,  -L_x(L, xt), label=f'L={L}', c='w', lw=0.5, ls='--')
            ax.plot(-xt,  L_x(L, xt), label=f'L={L}', c='w', lw=0.5, ls='--')
            ax.plot(-xt, -L_x(L, xt), label=f'L={L}', c='w', lw=0.5, ls='--')

    # Add an L-shell overlay for a specific L-value.
    if customL is not None:
        xt = np.linspace(0, customL+20, 10000)
        cL_curve = L_x(customL, xt)
        peak_cL_y = np.nanmax(cL_curve)
        cL_color = customLcolor
        cL_ls = (0, (5, 5))    # Dash linestyle
        ax.plot(xt,   cL_curve, c=cL_color, lw=1.5, ls=cL_ls)
        ax.plot(xt,  -cL_curve, c=cL_color, lw=1.5, ls=cL_ls)
        ax.plot(-xt,  cL_curve, c=cL_color, lw=1.5, ls=cL_ls)
        ax.plot(-xt, -cL_curve, c=cL_color, lw=1.5, ls=cL_ls)
        ax.text(customL/2,  peak_cL_y-0.45, f'L={customL:.2f}', ha='center', va='top', fontsize=10, color=cL_color)
        ax.text(-customL/2, peak_cL_y-0.45, f'L={customL:.2f}', ha='center', va='top', fontsize=10, color=cL_color)

    # Save plots
    '''
    File naming overview
    - f_out is mandatory
    - imgdir is top-level images directory (using global IMG_DIR by default)
    - Saved dir: imgdir/mlt_slices/f_out+['_log'|'']/mltslice_[f_out]_[vID]_[i###]_[s###]_[e###keV].png
    - Alt logic: imgdir/mlt_slices/f_out+['_log'|'']/vID/mltslice_[f_out]_[i###]_[s###]_[e###keV if vID==j_ena_contrib].png
    - Alt conventions:
        - vID makes another subdirectory instead of being in same dir as figs for other vIDs
        - order of "eis"/"ise"/etc. determines the name of a subdirectory that refers to how the plots were ordered
            - (e.g., files in /eis/ would be named by [energy]_[phi_index]_[step])
        - Same "eis"/"ise"/etc. ordering from above, but putting in file name instead of as a subdirectory.
    '''
    if savefig:
        # Full file naming convention:
        # imgdir/mlt_slices/f_out+['_log'|'']/vID/mltslice_[f_out]_[i###]_[s###]_[e###keV if vID==j_ena_contrib].png
        # Note: Order of [energy, phi_i, step] is determined by the "order" argument.
        
        # Define components of directory hierarchy.
        top_dir = os.path.join(imgdir, 'mlt_slices')
        run_dir = str(f_out)+('_log' if doLog else '')
        vID_dir = vID       # 'j_ena_contrib'/'P'/'D'
        ord_dir = order     # 'ies'/'eis'/'sie'/'sei'/etc.
        
        # Build strings for file names.
        estr = f'e{energy:06.2f}keV' if (vID == 'j_ena_contrib') else ''    # Total length of 6 (incl. "."), with 2 decimal places, padded with zeros. 
        istr = 'i'+str(ph_i).zfill(3)
        sstr = 's'+str(step).zfill(3)

        # Handle energy/index/step ordering.
        mapping = {'E': 0, 'I': 1, 'S': 2}
        eis_items = [estr, istr, sstr]
        eis_ordered = [None, None, None]
        if len(order) != 3:
            raise ValueError('order must be 3 characters long.')
        for i, char in enumerate(order.upper()):
            if char not in mapping:
                raise ValueError('order must contain only E, I, or S.')
            index = mapping[char]
            eis_ordered[i] = eis_items[index]
        # Convert the ordered list of substrings into a single "_"-delimited string. 
        ordered_EISstr = '_'.join(map(str, eis_ordered))
        # Strip any leading and trailing underscores from the ends of the string.
        ordered_EISstr = ordered_EISstr.strip('_')
        # Substitute any double underscores with single underscores (doubles can happen when vID!='j_ena_contrib').
        import re
        ordered_EISstr = re.sub(r'_{2,}', '_', ordered_EISstr)
        
        # Now that we have all the elements for our directories and file name, put it all together.
        # Make dirs.
        fig_dir = os.path.join(top_dir, run_dir, vID_dir, ord_dir)
        os.makedirs(fig_dir, exist_ok=True)

        # Make file name.
        img_name = 'mltslice_'+str(f_out)+'_'+vID+'_'+ordered_EISstr+'.png'
        
        # Save the fig.
        plt.savefig(fig_dir+'/'+img_name, bbox_inches='tight')
        plt.close()
    
    # Return plotted data from along the specified LOS at th_i.
    los_data = j_full[th_i]
    return ax, los_data


def plot_slices_from_tracking_df(df: pd.DataFrame, osse_fin, debug=False,
                                 mark_radii=True, mlt_margin_deg=0, tangent_L=True,
                                 vID='ratio', energy=40, diag_plot=None,
                                 mpl_style='light', cmp=None, vMin=None, vMax=None, flux_pct=1, doLog=False,
                                 xlim=(-20,5), ylim=(-10,15), dpi=300, 
                                 show_Lshell=False, customL=None, customLcolor='w', los_outline_color='w',
                                 savefig=False, f_out=None, imgdir=IMG_DIR, order='esi', 
                                 show_grid=False, show_weathervane=False, show_index_captions=False, 
                                 step=None, c_los='deepskyblue', c_dip='red', c_mhd='orange',
                                 ms=6, figsize=(8,8), doLegend=True, doCB=True, ax=None, cax=None, 
                                 shortClock=False):
    '''
    Make a meridional slice plot for the tracked LOS point in a tracking file at a specific step.

    Each plot shows:
    - Meridional slice of the FOV volume (for some quantity, J_ena_contrib, ratio, P, D, etc.)
    - Markers along the -x axis for the tracked radii of:
        - LOS
        - MHD
        - DIP
    - Dotted outline overlay of the LOS FOV
    - If DIP or MHD tracking info exist for the step (AND these tracked points reside within 1° of the LOS-derived point azimuthally), then plot markers for these radial distances.
    - For the DIP point, also draw an L-shell overlay.
    mlt_margin_deg determines (assuming 1° azimuthal slices) how many bins away from the plotted slice a tracking point can be in order to be included on the plot.

    NOTE: Figure saving logic borrowed exactly from plot_mlt_slice(). Hardcoding savefig=False in call to plot_mlt_slice() to avoid redundancy.
    This is hacky, but ensures that any annotations added by this function get saved in the resulting PNGs.
    '''
    print(f'\n================\nMaking tracking slice plot for {f_out=}\n================\n')

    dt = df.index[step]
    mlt_ena = df.iloc[step].loc['ena_mlt']
    try:
        mlt_dip = df.iloc[step].loc['dip_mlt']
    except KeyError:
        mlt_dip = np.nan
    mlt_mhd = df.iloc[step].loc['mhd_mlt']
    r_ena = df.iloc[step].loc['ena_r']
    try:
        r_dip = df.iloc[step].loc['dip_r']
    except KeyError:
        r_dip = np.nan
    r_mhd = df.iloc[step].loc['mhd_r']

    # These indices will determine the slice and LOS overlay we use for this plot.
    ph_i = get_ph_i_from_mlt(mlt_ena)
    th_i = get_th_i_from_r(r_ena)
    if debug:
        print(f'{step=}, {dt=}, (r, mlt) = ({r_ena}, {mlt_ena}), {ph_i=}, {th_i=}')

    # If tangent_L flag is toggled, override any customL setting and use r_dip.
    if tangent_L:
        customL = r_dip
        if debug:
            print(f'{customL=}')

    # Make the main slice plot
    ax, los_data = plot_mlt_slice(f_in=osse_fin, step=step, ph_i=ph_i, th_i=th_i, 
                                  vID=vID, energy=energy, diag_plot=diag_plot, 
                                  mpl_style=mpl_style, cmp=cmp, vMin=vMin, vMax=vMax, flux_pct=flux_pct, doLog=doLog,
                                  xlim=xlim, ylim=ylim, dpi=dpi, 
                                  show_Lshell=show_Lshell, customL=customL, customLcolor=customLcolor, los_outline_color=los_outline_color,
                                  savefig=False, f_out=f_out, imgdir=imgdir, order=order,
                                  show_grid=show_grid, show_weathervane=show_weathervane, show_index_captions=show_index_captions,
                                  figsize=figsize, doCB=doCB, ax=ax, cax=cax, shortClock=shortClock)
    
    # If tracked MHD & DIP points exist for this timestep, determine whether we can plot them.
    # Use mlt_margin_deg to determine (assuming 1° azimuthal slices) how many bins away from the plotted slice a tracking point can be.
    if mark_radii:
        # LOS
        ax.scatter(-r_ena, -0.25, c=c_los, ec='k', lw=0.5, s=ms, marker='^', label='$r_{LOS}=$'+f'{r_ena:.2f} $R_E$', zorder=6)

        # DIP
        # Check that this point even exists first.
        if np.isfinite(mlt_dip):
            # Find its azimuthal index and check whether it's within the acceptable margin.
            ph_i_dip = get_ph_i_from_mlt(mlt_dip)
            if (abs(ph_i_dip - ph_i) <= mlt_margin_deg):
                ax.scatter(-r_dip, -0.25, c=c_dip, ec='k', lw=0.5, s=ms, marker='^', label='$r_{DIP}=$'+f'{r_dip:.2f} $R_E$', zorder=6)
        
        # MHD
        # Check that this point even exists first.
        if np.isfinite(mlt_mhd):
            # Find its azimuthal index and check whether it's within the acceptable margin.
            ph_i_mhd = get_ph_i_from_mlt(mlt_mhd)
            if (abs(ph_i_mhd - ph_i) <= mlt_margin_deg):
                ax.scatter(-r_mhd, -0.25, c=c_mhd, ec='k', lw=0.5, s=ms, marker='^', label='$r_{MHD}=$'+f'{r_mhd:.2f} $R_E$', zorder=6)
    
    if doLegend:
        ax.legend(loc=4, facecolor='lightgrey', labelcolor='k')

    # Save plots (NOTE: COPIED WHOLESALE FROM plot_mlt_slice(). Putting here so that the annotations I'm adding to plots get saved with them.)
    if savefig:
        # Full file naming convention:
        # imgdir/mlt_slices/f_out+['_log'|'']/vID/mltslice_[f_out]_[i###]_[s###]_[e###keV if vID==j_ena_contrib].png
        # Note: Order of [energy, phi_i, step] is determined by the "order" argument.
        
        # Define components of directory hierarchy.
        top_dir = os.path.join(imgdir, 'mlt_slices')
        run_dir = str(f_out)+('_log' if doLog else '')
        vID_dir = vID       # 'j_ena_contrib'/'P'/'D'
        ord_dir = order     # 'ies'/'eis'/'sie'/'sei'/etc.
        
        # Build strings for file names.
        estr = f'e{energy:06.2f}keV' if (vID == 'j_ena_contrib') else ''    # Total length of 6 (incl. "."), with 2 decimal places, padded with zeros. 
        istr = 'i'+str(ph_i).zfill(3)
        sstr = 's'+str(step).zfill(3)

        # Handle energy/index/step ordering.
        mapping = {'E': 0, 'I': 1, 'S': 2}
        eis_items = [estr, istr, sstr]
        eis_ordered = [None, None, None]
        if len(order) != 3:
            raise ValueError('order must be 3 characters long.')
        for i, char in enumerate(order.upper()):
            if char not in mapping:
                raise ValueError('order must contain only E, I, or S.')
            index = mapping[char]
            eis_ordered[i] = eis_items[index]
        # Convert the ordered list of substrings into a single "_"-delimited string. 
        ordered_EISstr = '_'.join(map(str, eis_ordered))
        # Strip any leading and trailing underscores from the ends of the string.
        ordered_EISstr = ordered_EISstr.strip('_')
        # Substitute any double underscores with single underscores (doubles can happen when vID!='j_ena_contrib').
        import re
        ordered_EISstr = re.sub(r'_{2,}', '_', ordered_EISstr)
        
        # Now that we have all the elements for our directories and file name, put it all together.
        # Make dirs.
        fig_dir = os.path.join(top_dir, run_dir, vID_dir, ord_dir)
        os.makedirs(fig_dir, exist_ok=True)

        # Make file name.
        img_name = 'mltslice_'+str(f_out)+'_'+vID+'_'+ordered_EISstr+'.png'
        
        # Save the fig.
        plt.savefig(fig_dir+'/'+img_name, bbox_inches='tight')
        if debug:
            print("Fig saved as:", fig_dir+'/'+img_name)
        plt.close()
    return ax, los_data # NOTE: Return data plotted along the specified LOS (and the ax).


def contrib_along_los_plot(f_in, step=0, th_i=None, ph_i=None, var='contrib', x_type='dl', ratio_energy=40,
                           ax=None, cax=None, xlim=(0, 40), ylim=None, doLogy=False, doLegend=True, 
                           doVlines=True, cmp='viridis', dpi=300, custom_tanL=None):
    '''
    Plot a quantity from along a specified LOS. Options are either "contrib" or "ratio."
    x_type specifies whether data are plotted vs. the L-value at each point along the LOS or the incremental distance dl.

    Parameters:
        var: either "contrib" or "ratio"
        - contrib: Energy-integrated ENA source.
        - ratio: ratio of energy-integrated ENA source flux above/below <ratio_energy>.
        x_type: either "l" or "dl"
    Notes:
        The L-shell that's calculated here, L_tan, which is used for plotting a vertical line 
        for the L or dl of tangency, is technically based on the *central look vector* of the pixel.
        This is important to remember when comparing one of these line plots to the corresponding 
        meridional slice plot from plot_slices_from_tracking_df() (with r_LOS/MHD/DIP overlaid), 
        because the tracked point can fall anywhere within the bounds of the projected pixel, 
        and thus will often differ slightly from this function's central-LOS-derived L_tan.
        To avoid an apparent discrepancy when plotting these figs side-by-side with meridional slice plots, 
        use custom_tanL.
            custom_tanL != None has the following effects:
            - On "l"-type plots, replaces the central-LOS-derived L-value used for doVlines with custom_tanL.
            - On "dl"-type plots, replaces the tangent L mentioned in the legend with custom_tanL 
              (but leaves the vertical line unmodified).
                - NOTE: This is an acceptable approximation (but may break down for coarser angular resolutions 
                  and/or non-polar vantage points), because for this study (1°x1° pixels from a s/c @ (0,0,7)), 
                  this typically falls within the bounds of the projected pixel. 
                  However, this relies on the user knowing what they are doing.
    '''
    # Handle selections
    # Do for y-labels and such
    if (var == 'contrib'):
        # ylabel = 'Energy-integrated ENA source flux [1/(cm^2 s sr)]'
        ylabel = 'ENA source flux [1/(cm^2 s sr)]'
    elif (var == 'ratio'):
        ylabel = f'ENA source ratio above/below {ratio_energy} keV'
    else:
        raise ValueError(f'var must be either "contrib" or "ratio."')
    # Do the same for x-labels and such
    if (x_type.upper() == 'L'):
        x_type = 'L'
        xlabel = 'L-shell [$R_E$]'
        doCB = True
    elif (x_type.lower() == 'dl'):
        x_type = 'dl'
        xlabel = 'Distance along LOS [$R_E$]'
        doCB = False
    # Set title string
    title_str = fr'{var} as a function of {x_type} for $\theta_i=${th_i}, $\phi_i=${ph_i}, {step=}'

    # Get L-values along the LOS
    Lvals = kh5.PullVar(f_in, 'L')[ph_i,th_i]

    # Select data to plot from along the LOS
    dl_vals, ratio_along_los, integrated_flux = get_contrib_and_ratio_along_los(f_in, step, th_i, ph_i, ratio_energy)
    if (var == 'contrib'):
        data2plot = integrated_flux
    else:
        # Assume 'ratio'; Exception would've been raised before this point if var was an invalid value.
        data2plot = ratio_along_los
    
    # Choose x-data array to plot against
    if (x_type == 'L'):
        xdata = Lvals
    elif (x_type == 'dl'):
        xdata = dl_vals

    # Find the L that runs tangent to the LOS (if one exists). 
    # (NOTE: Expect this to be similar, if not identical to, the min_L)
    from dipole_projection import find_tLr_tan
    # Get LOS endpoints to feed to los_u_vec()
    near_x, far_x = kh5.PullVar(f_in, 'x_cent')[ph_i,th_i,(0,-1)]
    near_y, far_y = kh5.PullVar(f_in, 'y_cent')[ph_i,th_i,(0,-1)]
    near_z, far_z = kh5.PullVar(f_in, 'z_cent')[ph_i,th_i,(0,-1)]
    los_u = los_u_vec((near_x, near_y, near_z), (far_x, far_y, far_z))
    # Just treating the "near" points as the sat location. (NOTE: This is technically off by half a cell-to-cell distance (dl).)
    sat_pos=(near_x, near_y, near_z)
    _, L_tan, xyz_tan = find_tLr_tan(los_u, sat_pos=sat_pos, clamp_t=True)
    dl_tan = dist(*sat_pos, *xyz_tan)   # NOTE Get the distance along LOS to the point of tangency.

    ### Make/handle fig and axes ###
    # Set up axes
    if ax is None:
        figSz = (10, 5)
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        fig, ax = plt.subplots(num=step, ncols=1, figsize=figSz, dpi=dpi)
        fig.subplots_adjust(left=0, top=0.925, bottom=0.145)
        divider = make_axes_locatable(ax)
        if doCB:
            # Ignore any "cax" passed in and build axes for the colorbar at the typical location.
            cax = divider.append_axes('right', size='5%', pad=0.2)
    else:
        fig = plt.gcf()

    # Set colormap for showing dl along LOS on "vs. L" plots.
    from cmap import Colormap
    if cmp is None:
        cmp = 'viridis'
    cmp = Colormap(cmp).to_mpl()
    
    # Plot data
    ax.plot(xdata, data2plot, c='purple')
    if (x_type == 'L'):
        # Add an additional set of points, shaded by distance along LOS.
        ax.scatter(xdata, data2plot, c=np.arange(data2plot.size), marker='.', zorder=2, cmap=cmp)

    # Alter axes based on doLogy
    if doLogy:
        ax.set_yscale('log')
    # Set plot bounds
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    # Add a colorbar if requested (typically when doing a "vs. L" plot)
    if doCB:
        # Build a norm for dl-value colorbars
        import matplotlib as mpl
        cbNorm = kv.genNorm(vMin=dl_vals.min(), vMax=dl_vals.max())
        fig.colorbar(mpl.cm.ScalarMappable(cbNorm, cmap=cmp), ax=ax, cax=cax, orientation='vertical', 
                     label='Distance along LOS [$R_E$]')

    # Plot annotations and decorations
    ax.grid(ls=':')
    ax.set_title(title_str)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    # Get array of z-coordinates of cell centers along the LOS. Will use to identify index of equatorial crossing.
    los_z_cents = kh5.PullVar(f_in, 'z_cent')[ph_i,th_i,:]

    # Add annotations for important values
    min_L = np.nanmin(Lvals)
    fmax_L = Lvals[np.nanargmax(integrated_flux)]
    min_z_index = np.abs(los_z_cents).argmin()
    eq_L = Lvals[min_z_index]
    eq_dl = dl_vals[min_z_index]

    # Add vertical lines for important quantities
    # If using custom_tanL, replace L_tan and warn the user that they should be careful.
    if custom_tanL is not None:
        print(f'Warning: Central LOS tangent L is {L_tan}, but replacing with {custom_tanL}. \nEnsure this falls within the bounds of a projected pixel.')
        L_tan = custom_tanL
    if doVlines:
        if (x_type == 'L'):
            # If L-type plot, do important L-shells. 
            ax.axvline(x=L_tan,  c='blue',  ls='--', label=f'{L_tan:.2f} = L of LOS tangency')
            ax.axvline(x=eq_L,   c='red',   ls='-.', label=f'{eq_L:.2f} = Equatorial L')
        elif (x_type == 'dl'):
            # If plotting vs. dl, mark distances along LOS where equator and L-tangency are encountered.
            # Also, annotate the L of tangency (since it's not discernible from the x-axis in this mode).
            ax.axvline(x=dl_tan,  c='blue',  ls='--', label=f'Point of tangency\nto dipole field line\nof L={L_tan:.2f} $R_E$')
            ax.axvline(x=eq_dl,   c='red',   ls='-.', label=f'Equatorial crossing')

    # Add a legend here
    if doLegend and doVlines:
        ax.legend()
    return ax, data2plot, xdata
