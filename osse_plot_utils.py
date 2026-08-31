'''Frequently (re)used OSSE plotting routines and planar projection logic.

Author
------
Joel Tibbetts (joel.tibbetts@unh.edu)
'''

# Import supplemental modules
from osse_funcs import *
from osse_ephemeris_utils import *

# Program constants
# 


'''Skymap decoration routines
Used for adding equatorial lines (MLT, L) on skymaps'''
def add_points_to_skymap(pts, sat_pos, sat_att, sat_pm, ax=None, degrees=False, color=None):
    '''
    Given (1) an array of (r,t,p) points in SM coordinates and (2) satellite ephemeris (location, pointing vector, azimuthal zero angle vector)
    Calculate imaging coordinates (polar, azimuthal angles) of these points as they would appear in a 140° hemispherical skymap viewed from
    the given sat location.
    Then, plot those points on the given axes and add a label.
    Based heavily on field_line() from osse_ephemeris_utils.py.

    Used for: 
    - Equatorial lines of constant L, MLT
    - Plotting location of a particular s/c from another OSSE view

    General usage idea:
    - Calculate the spherical (r, lat, lon) coordinates for some desired line *outside* this function. 
    - This function then takes those points and plots them on the given axes from the s/c perspective.

    Assumes:
    - pts is given in (r, MLAT, MLON) coordinates (NOTE: 3D spherical, but 0° = equator (latitude, not co-latitude))
        (Also, assuming 0° = noon, OPPOSITE of MLT (which puts 00:00 @ midnight))
    - sat_pos is given in (x, y, z) (SM) coordinates.
    '''
    # Get plot axes
    if ax is None:
        ax = plt.gca()

    # Ensure pts is an array (for slicing)
    pts = np.array(pts)

    # Define some constants that will be used in computations
    sm_z_axis = np.array([0,0,1])

    # Keep only points beyond 1 Re
    re_indices = np.squeeze(np.where(pts[0] >= 1.))
    pts = pts[:, re_indices]
        
    # Get pts into s/c spherical, then xyz coordinates.
    pts_sc_rtp = sphere2sphere(pts, sm_z_axis, [sat_att, sat_pm], degrees=True)
    pts_sc_xyz = sphere2xyz(pts_sc_rtp, degrees=True)

    # Convert s/c position from SM->instrument (s/c) coordinates.
    sc_pos_sm_rtp = xyz2sphere(sat_pos, degrees=True)
    sc_pos_sc_rtp = sphere2sphere(sc_pos_sm_rtp, 0, [sat_att, sat_pm], degrees=True)
    sc_pos_sc_xyz = sphere2xyz(sc_pos_sc_rtp, degrees=True)

    # Translate pts to s/c center (new origin)
    for i in range(0, 3):
        pts_sc_xyz[i,:] = pts_sc_xyz[i,:] - sc_pos_sc_xyz[i]

    # Calculate vectors and scalars for Earth limb occlusion
    pts_r_dist_sc = np.sqrt(np.sum(pts_sc_xyz**2, axis=0))          # Radial distance of all points from s/c
    sc_r = np.sqrt(np.sum(sc_pos_sc_xyz**2))                        # Distance from Earth to the s/c
    sc_pos_sc_xyz_unit = np.squeeze(-sc_pos_sc_xyz/sc_r)            # Unit vector from s/c -> Earth in s/c xyz coords
    r_limb = np.sqrt(sc_r**2 - 1.**2)                               # Use Pythagoras to get r from s/c to limb
    cos_limb = r_limb/sc_r                                          # cos of angle to limb measured from s/c->Earth line
    cos_pts = np.matmul(np.transpose(sc_pos_sc_xyz_unit), pts_sc_xyz)/pts_r_dist_sc # cos of angle to all x-axis points from the s/c->Earth line

    # Keep only visible indices, and return in instrument lat, lon coordinates
    visible_indices = np.squeeze(np.where((cos_pts <= cos_limb) | (pts_r_dist_sc <= r_limb)))
    pts_img_rtp = xyz2sphere(pts_sc_xyz[:,visible_indices], degrees=True)

    # Correct for matplotlib polar plotting convention
    pts_img_rtp[1,:] = 90. - pts_img_rtp[1,:]
    pts_img_rtp[2,:] = 180. - pts_img_rtp[2,:]

    # Plot final lines on axes
    if color is None:
        color = 'xkcd:light periwinkle'
    img_th = pts_img_rtp[1]
    img_ph = pts_img_rtp[2]
    ax.plot(np.deg2rad(img_ph), img_th, ls='--', lw=0.5, color=color)
    return img_th, img_ph


def xyzsm2skymap(pts, sat_pos, sat_att, sat_pm):
    '''
    Borrowing coord transform things from add_points_to_skymap() but omitting plotting logic.
    '''
    # Ensure pts is an array (for slicing)
    pts = np.array(pts)

    # Define some constants that will be used in computations
    sm_z_axis = np.array([0,0,1])

    # Keep only points beyond 1 Re
    re_indices = np.squeeze(np.where(pts[0] >= 1.))
    pts = pts[:, re_indices]
        
    # Get pts into s/c spherical, then xyz coordinates.
    pts_sc_rtp = sphere2sphere(pts, sm_z_axis, [sat_att, sat_pm], degrees=True)
    pts_sc_xyz = sphere2xyz(pts_sc_rtp, degrees=True)

    # Convert s/c position from SM->instrument (s/c) coordinates.
    sc_pos_sm_rtp = xyz2sphere(sat_pos, degrees=True)
    sc_pos_sc_rtp = sphere2sphere(sc_pos_sm_rtp, 0, [sat_att, sat_pm], degrees=True)
    sc_pos_sc_xyz = sphere2xyz(sc_pos_sc_rtp, degrees=True)

    # Translate pts to s/c center (new origin)
    for i in range(0, 3):
        pts_sc_xyz[i,:] = pts_sc_xyz[i,:] - sc_pos_sc_xyz[i]

    # Calculate vectors and scalars for Earth limb occlusion
    pts_r_dist_sc = np.sqrt(np.sum(pts_sc_xyz**2, axis=0))          # Radial distance of all points from s/c
    sc_r = np.sqrt(np.sum(sc_pos_sc_xyz**2))                        # Distance from Earth to the s/c
    sc_pos_sc_xyz_unit = np.squeeze(-sc_pos_sc_xyz/sc_r)            # Unit vector from s/c -> Earth in s/c xyz coords
    r_limb = np.sqrt(sc_r**2 - 1.**2)                               # Use Pythagoras to get r from s/c to limb
    cos_limb = r_limb/sc_r                                          # cos of angle to limb measured from s/c->Earth line
    cos_pts = np.matmul(np.transpose(sc_pos_sc_xyz_unit), pts_sc_xyz)/pts_r_dist_sc # cos of angle to all x-axis points from the s/c->Earth line

    # Keep only visible indices, and return in instrument lat, lon coordinates
    visible_indices = np.squeeze(np.where((cos_pts <= cos_limb) | (pts_r_dist_sc <= r_limb)))
    pts_img_rtp = xyz2sphere(pts_sc_xyz[:,visible_indices], degrees=True)

    # Correct for matplotlib polar plotting convention
    pts_img_rtp[1,:] = 90. - pts_img_rtp[1,:]
    pts_img_rtp[2,:] = 180. - pts_img_rtp[2,:]

    img_th = pts_img_rtp[1]
    img_ph = pts_img_rtp[2]
    return img_th, img_ph


def add_tail_ruler_to_skymap(ax, sat_pos, sat_att, sat_pm, ruler_start=0, ruler_end=-20, ruler_delta=5, 
                             y_off=0, z_off=5, alt_ticks=False):
    '''
    Draw a line on a skymap that's representative of how a (-x)-axis-aligned ruler 
    with tick marks would look in a given skymap view.

    Parameters
    ----------
    ax : object
        The matplotlib axis object to plot on.
    sat_pos : array_like, float
        Spacecraft position in SM Cartesian coordinates. A 3 element vector in units of Re.
    sat_att : array_like, float
        Spacecraft look direction in SM Cartesian coordinates.
    sat_pm : array_like, float
        A 3 element vector representing the "prime meridian" (+x) of the instrument coordinate 
        system (again, in SM coordinates).
    ruler_start, ruler_end : float
        x-coordinates of ruler start and end in [Re].
    ruler_delta : float
        Distance between ruler ticks in [Re].
        Note: Typically want as an int, but also works for floats IFF ruler_len % ruler_delta == 0.
        Note: Some cleanly divisible (float) deltas can still break things since the automatic test 
        is based on the % operator (e.g., delta=0.2 when ruler_len=20), but leaving as-is 
        to avoid further overcomplicating this function. A stricter test would be float.is_integer().
    y_off, z_off : float
        Offset along y and z [Re].
    alt_ticks : bool
        Whether to alternate tick label placement above/below the ruler.

    Returns
    -------
    img_th, img_ph : ndarray
        Ruler line points in skymap image coordinates.
    '''
    # Compute line points
    ruler_len = np.abs(ruler_end - ruler_start)         # Absolute length of ruler
    if ruler_len % ruler_delta != 0:
        print(f'{ruler_len, ruler_delta=}')
        print(f'{ruler_len % ruler_delta=}')
        raise ValueError('Ruler length must be cleanly divisible by ruler_delta')
    pts_per_re = 10                                     # Resolution of line [# pts per RE of ruler length]
    npts = int(ruler_len * pts_per_re + 1)              # Number of points used to draw the ruler
    ntks = int(ruler_len / ruler_delta + 1)             # Number of tick markers to place (add +1 to account for endpoint)
    tickpts = np.linspace(ruler_start, ruler_end, ntks) # Place ticks at these distances (every ruler_delta RE)
    xline_data = np.linspace(ruler_start, ruler_end, npts)  # Ruler line coordinates along x-axis

    # Turn into a 3D array (first xyz, then rtp (not true rtp, but lat-lon based))
    xline = np.array([xline_data, np.repeat(y_off, npts), np.repeat(z_off, npts)])
    xlinesph = xyz2sphere(xline, degrees=True)
    
    # Convert line points to our skymap coords
    img_th, img_ph = xyzsm2skymap(xlinesph, sat_pos, sat_att, sat_pm)

    # Plot morphed lines on axes
    color = 'xkcd:light periwinkle'
    ax.plot(np.deg2rad(img_ph), img_th, ls='--', lw=0.5, color=color)

    ### Add ticks and labels to this ruler ###
    for tickval in tickpts:
        tick_coords_index = np.squeeze(np.where(xline_data == tickval))
        tickxyz = xline.T[tick_coords_index]
        ticksph = xyz2sphere(tickxyz, degrees=True)
        # NOTE: xyzsm2skymap() only keeps/returns visible points (not occluded by the Earth).
        tick_img_th, tick_img_ph = xyzsm2skymap(ticksph, sat_pos, sat_att, sat_pm)
        ax.scatter(np.deg2rad(tick_img_ph), tick_img_th, marker='|', color=color, linewidth=1, zorder=4)
        
        # Add text
        # NOTE: Since xyz2sphere() handles Earth occlusion, can use len(tick_img_ph/th) to check 
        # whether there's a valid point to place a tick label at.
        if (len(tick_img_ph) and len(tick_img_th) and (tick_img_th < 70)):
            # Chop off decimal points if tickval is int.
            tick_str = str(int(tickval)) if float.is_integer(tickval) else str(tickval)
            # Alternate tick label placement above/below ruler
            if (alt_ticks and ((tick_coords_index % (ruler_delta * (pts_per_re * 2))) == 0)):
                rtext = '\n\n'+tick_str     # Below
            else:
                rtext = tick_str+'\n\n'     # Above
            ax.text(np.deg2rad(tick_img_ph), tick_img_th, rtext, 
                    ha='center', va='center', fontsize=6, color=color)
    return img_th, img_ph


def add_xz_grid_to_skymap(ax, sat_pos, sat_att, sat_pm):
    '''
    Add a 20x20 RE grid for the X-Z plane and accompanying lines for every 5 RE in x and z.
    '''
    npts = 200  # How many points to build each line from
    lmin, lmax = -20, 20

    # Make grid lines every 5 RE in X and Z
    grid_spacing = 5
    n_gridlines = int((lmax - lmin) / grid_spacing + 1)      # +1 so that we include a line at origin

    yoff = 0    # Where along y-axis to put the plane
    for xz in np.linspace(lmin, lmax, n_gridlines):
        xline = np.array([np.linspace(lmin, lmax, npts), np.repeat(yoff, npts), np.repeat(xz, npts)])
        zline = np.array([np.repeat(xz, npts), np.repeat(yoff, npts), np.linspace(lmin, lmax, npts)])
        # Convert to "~spherical" coordinates
        xlinesph = xyz2sphere(xline, degrees=True)
        zlinesph = xyz2sphere(zline, degrees=True)
        # Add lines to polar axes
        add_points_to_skymap(xlinesph, sat_pos=sat_pos, sat_att=sat_att, sat_pm=sat_pm, ax=ax)
        add_points_to_skymap(zlinesph, sat_pos=sat_pos, sat_att=sat_att, sat_pm=sat_pm, ax=ax)
    return


def show_equatorial_mlt(sat_pos, sat_att, sat_pm, ax=None, labels=False, fs=6, npts=200, max_r=20):
    '''
    Plot lines of constant MLT in the SM equatorial plane on the s/c skymap view for every 2 hours of MLT.
    max_r defaults to 20 [Re], but can be adjusted.
    '''
    if ax is None:
        ax = plt.gca()
    # Multiply by some MLT (in hours) to get SM azimuthal angle around Earth [deg].
    mlt2deg = 360/24
    for hour in np.linspace(0, 24, 12, endpoint=False, dtype='int'):
        mltphi = hour*mlt2deg
        mltstr = str((hour + 12) % 24)   # Account for zero plot angle differing from zero MLT by 12 hours
        color = 'red' if mltphi == 0 else 'gold' if mltphi == 90 else 'white' if mltphi == 180 else 'turquoise' if mltphi == 270 else 'xkcd:light periwinkle'
        pts_to_plot = np.array([np.linspace(1, max_r, npts), np.repeat(0, npts), np.repeat(mltphi, npts)])
        skymap_th, skymap_ph = add_points_to_skymap(pts_to_plot, sat_pos, sat_att, sat_pm, ax=ax, color=color)
        if labels:
            try:
                if skymap_th[npts//4] < 70:
                    text_angle = mltphi+180
                    ax.text(np.deg2rad(skymap_ph[npts//4]), skymap_th[npts//4], mltstr+' MLT', ha='center', va='bottom', fontsize=fs, color=color,
                    rotation=text_angle, rotation_mode='anchor', clip_on=True)
                    # NOTE: clip_on=True ensures that text will not protrude outside ax.
            except IndexError: continue
    return


def show_equatorial_Lshell(sat_pos, sat_att, sat_pm, ax=None, labels=False, fs=6, npts=200, max_l=20):
    '''
    Plot lines (rings) of constant L-shell in the SM equatorial plane for every 2 Re.
    max_l defaults to 20 [Re], but must be an integer if otherwise specified.
    '''
    if ax is None:
        ax = plt.gca()
    for l in range(4, max_l+1, 4):
        pts_to_plot = np.array([np.repeat(l, npts), np.repeat(0, npts), np.linspace(0, 360, npts)])
        skymap_th, skymap_ph = add_points_to_skymap(pts_to_plot, sat_pos, sat_att, sat_pm, ax=ax)
        if labels:
            try:
                if skymap_th[(npts//8)*5] < 70:
                    text_angle=-45
                    ax.text(np.deg2rad(skymap_ph[(npts//8)*5]), skymap_th[(npts//8)*5], 'L='+str(l), ha='center', va='bottom', fontsize=fs, color='xkcd:light periwinkle',
                            rotation=text_angle, rotation_mode='anchor', clip_on=True)
                    # NOTE: clip_on=True ensures that text will not protrude outside ax.
            except IndexError: continue
    return


def add_skymap_overlay(sat_pos, sat_att, sat_pm, sun_vec, ax=None, debug=False):
    '''
    Add The following elements to a TWINS-style skymap image:
    - Earth limb
    - Day/Night terminator
    - L-shell lines at MLT = (0, 6, 12, 18) for L=(4, 8)
    '''
    if ax is None:
        ax = plt.gca()

    # Calculate Earth boundary from this view
    earth_r, earth_theta, earth_phi = earth_boundary(v=sat_pos, north_vec=sat_att, prime_meridian=sat_pm, degrees=True, npts=100, debug=False)
    # Add Earth limb to plot
    ax.plot(np.deg2rad(earth_phi), earth_theta, color='white')

    # Add L = 4,8 field lines for noon, dawn, dusk, and midnight
    # Determine plotting order (so field lines don't incorrectly get drawn on top of ones in front of them)
    flons = np.array([0, 90, 180, 270])
    fl_order = get_fl_order(sat_pos)
    flons = flons[fl_order]
    for flon in flons:
        for l in [4, 8]:
            l_color = 'red' if flon == 0 else 'gold' if flon == 90 else 'turquoise' if flon == 270 else 'white'
            try:
                fl_r, fl_theta, fl_phi = field_line(sat_pos, sat_att, sat_pm, 
                                                    l=l, flon=flon, degrees=True, debug=False)
                ax.plot(np.deg2rad(fl_phi), fl_theta, color=l_color)
            except TypeError: continue
    
    # Add Earth terminator line to plot (using try/except in case terminator is occluded)
    try:
        eterm_r, eterm_theta, eterm_phi = terminator_line(sat_pos, sun_vec, sat_att, sat_pm, degrees=True, npts=50, debug=False)
        ax.scatter(np.deg2rad(eterm_phi), eterm_theta, s=0.1, ls='--', color='w', zorder=2)
    except: pass
    return


'''Planar projection (SM equatorial) plotting routines
Routines related to plotting quantities in the SM X-Y plane
'''

def los_u_vec(v_near, v_far):
    '''
    Get the unit vector form of a LOS, given two endpoints of a line defining that vector (each specified as some (3,) array_like).
    v_near should be the tail of the vector (ideally, the s/c location)
    v_far should be the tip of the vector (in the OSSE's case, the furthest point in the grid along the LOS).
    '''
    # Ensure array form.
    v_near = np.array(v_near)
    v_far = np.array(v_far)

    # First, subtract v_near from v_far to shift the line segment that (v_near, v_far) define to the origin (--> conventional vector form).
    v_vec = v_far - v_near
    
    # Convert to a unit vector.
    v_hat = v_vec / np.linalg.norm(v_vec)
    return v_hat


def calc_los_u_vec_from_grid_index(vertex_grid, th_i, ph_i):
    '''
    Does what it says on the box.
    Assumes vertex_grid comes in the form returned by get_corner_grid(), which has shape (3, Nr, Nth, Nph) (with the 3 being x,y,z).
    '''
    # Split x,y,z grids out for readability.
    x_grid = vertex_grid[0,:]
    y_grid = vertex_grid[1,:]
    z_grid = vertex_grid[2,:]
    
    # Get LOS endpoints
    v_near = np.array([x_grid[0,th_i,ph_i], y_grid[0,th_i,ph_i], z_grid[0,th_i,ph_i]])
    v_far = np.array([x_grid[-1,th_i,ph_i], y_grid[-1,th_i,ph_i], z_grid[-1,th_i,ph_i]])
    
    # Calculate the unit vector defined by the LOS endpoints.
    los_u = los_u_vec(v_near, v_far)
    return los_u


def calc_all_los_u_vecs(f_in):
    '''
    Obtain the (unit) direction vectors for all lines of sight in an imaging grid.
    Returns two items, each with shape (3, Nth, Nph): 
    - pixel_corner_vecs (3, Nth, Nph)
    - pixel_center_vecs (3, Nth-1, Nph-1)
    '''
    # Get the corner-centered grid (should have dimensions (3, Nr, Nth, Nph)).
    los_corner_grid = get_corner_grid(f_in=f_in)
    # NOTE: "Nr/Nth/Nph" typically refer to counts of CELLS along each dim, but here counting vertices.
    Nth = np.shape(los_corner_grid)[2]
    Nph = np.shape(los_corner_grid)[3]
    
    # Define two empty grids to hold unit vectors for LOS/pixel corners and centers.
    los_corner_vecs = np.full(shape=(3, Nth, Nph), fill_value=np.nan)
    los_center_vecs = np.full(shape=(3, Nth-1, Nph-1), fill_value=np.nan)

    los_center_grid = np.array(calc_cellgrid(f_in=f_in))
    
    # Doing this the slow way (using nested loops).
    # Calculate corner-centered LOS vectors.
    for th_i in range(Nth):
        for ph_i in range(Nph):
            los_cor_u = calc_los_u_vec_from_grid_index(los_corner_grid, th_i, ph_i)
            los_corner_vecs[:, th_i, ph_i] = los_cor_u
    
    # Calculate cell-centered LOS vectors (NOTE: Simply repeating the loop above but using cell centers instead of corners/vertices)
    for th_i in range(Nth-1):
        for ph_i in range(Nph-1):
            los_cen_u = calc_los_u_vec_from_grid_index(los_center_grid, th_i, ph_i)
            los_center_vecs[:, th_i, ph_i] = los_cen_u
    return los_corner_vecs, los_center_vecs


def calc_xy_los_intersection(sat_pos, los_u):
    '''
    Calculate the x-y planar intersection (x, y, z) of a single LOS vector drawn from sat_pos.
    NOTE: Assumes that such an intersection exists.
    Formula: intersection = sc_posv_sm + t * look_v_unit (where t = -z_sc/z_look_v_unit)
    '''
    # Ensure array form.
    sat_pos = np.array(sat_pos)
    los_u = np.array(los_u)
    
    z_look_vu = los_u[2]
    z_sc = sat_pos[2]
    t = -z_sc/z_look_vu

    intersection = sat_pos + t * los_u
    return intersection


def calc_all_xy_los_intersections(f_in, sat_pos):
    '''
    Use get_corner_grid(), los_u_vec(), and calc_los_u_vec_from_grid_index()
    to get the intersection of every LOS vector drawn from sat_pos to the x-y plane.
    Also calculate los distances to plane, returned as los_lengths.
    '''
    # Get the corner-centered grid (should have dimensions (3, Nr, Nth, Nph)).
    los_cgrid = get_corner_grid(f_in=f_in)
    # NOTE: "Nr/Nth/Nph" typically refer to counts of CELLS along each dim, but here counting vertices.
    Nth = np.shape(los_cgrid)[2]
    Nph = np.shape(los_cgrid)[3]

    # Define an empty grid with dimensions (2, Nth, Nph) that we'll fill with (x, y) coordinates of all LOSs' planar intersections.
    # Note: Using NaN as fill value.
    xy_int_grid = np.full(shape=(2, Nth, Nph), fill_value=np.nan)

    # Also define an array containing the length of each LOS measured from the s/c to the plane.
    # NOTE: This is for the CENTERS of each LOS pixel, so has dimensions (Nth-1, Nph-1).
    los_lengths = np.full(shape=(Nth-1, Nph-1), fill_value=np.nan)
    los_center_grid = np.array(calc_cellgrid(f_in=f_in))
    los_center_xy_int_grid = np.full(shape=(2, Nth-1, Nph-1), fill_value=np.nan)
    
    # Doing this the slow way (using nested loops).
    for th_i in range(Nth):
        for ph_i in range(Nph):
            los_u = calc_los_u_vec_from_grid_index(los_cgrid, th_i, ph_i)
            # Check to make sure that only LOS's that point *down* from the s/c will have their intersections calculated.
            # (If z-component of look vector < 0 ==> look vector points toward plane, so keep it.)
            if los_u[2] < 0:
                xy_int = calc_xy_los_intersection(sat_pos, los_u)
                xy_int_grid[0,th_i,ph_i] = xy_int[0]  # x value
                xy_int_grid[1,th_i,ph_i] = xy_int[1]  # y value
    
    # Calculate cell-centered LOS-plane intersection lengths. Simply repeating the loop above but using cell centers instead of corners/vertices.
    for th_i in range(Nth-1):
        for ph_i in range(Nph-1):
            los_cu = calc_los_u_vec_from_grid_index(los_center_grid, th_i, ph_i)
            # Check to make sure that only LOS's that point *down* from the s/c will have their intersections calculated.
            # (If z-component of look vector < 0 ==> look vector points toward plane, so keep it.)
            # NOTE: May see some mismatches here between cell and corner equivalents, since some pixels may have some corner LOS's pointing out-of-plane, 
            # but their cell-centered LOS might not.
            if los_cu[2] < 0:
                los_cent_xy_int = calc_xy_los_intersection(sat_pos, los_cu)
                los_center_xy_int_grid[0,th_i,ph_i] = los_cent_xy_int[0]  # x value
                los_center_xy_int_grid[1,th_i,ph_i] = los_cent_xy_int[1]  # y value
    
    # Dummy array of zeros (since we assume all of these terminate in the z=0 plane)
    z_dummy = np.zeros(shape=(Nth-1, Nph-1))
    
    # make a 3x(Nth-1)x(Nph-1) array with (x, y, z=0) coordinates for all elements in los_center_xy_int_grid
    los_cent_int_pts = np.array((los_center_xy_int_grid[0], los_center_xy_int_grid[1], z_dummy))

    # Use np.linalg.norm to calculate LOS lengths
    los_lengths = np.linalg.norm(los_cent_int_pts - los_center_grid[:,0,:,:], axis=0)   # Index at the r=0 index, so array shape goes from (3,Nr-1,Nth-1,Nph-1) to (3,Nth-1,Nph-1)
    
    # Also return los_center_xy_int_grid (just the (x, y) components, shape (2,Nth-1,Nph-1)) (useful for contours, which need cell-centered (x, y) coordinates).
    return xy_int_grid, los_lengths, los_center_xy_int_grid


'''Setup functions for planar plots
'''

def dual_half_circle(center=(0,0), radius=1, angle=90, ax=None, colors=('w','k','k'), earth_ec='w', **kwargs):
    '''
    Add two half circles to ax (or the current axes) with the specified facecolors 
    rotated at some angle (in degrees).
    NOTE: A function of the same name (and similar functionality) exists in spacepy already.
    '''
    from matplotlib.patches import Wedge, Circle
    if ax is None:
        ax = plt.gca()
    theta1, theta2 = angle, angle + 180
    
    w1 = Wedge(center, radius, theta1, theta2, fc=colors[1], **kwargs)  # Black wedge (night)
    w2 = Wedge(center, radius, theta2, theta1, fc=colors[0], **kwargs)  # White wedge (day)
   
    # NOTE: Ensure that Circle edge color defaults to white (formerly set automatically by rcParams, 
    # which would lead to inconsistent w/k behavior when using light- vs. dark-mode plotting).
    # NOTE: Allow earth_ec to be specified here (and in setup_planar_view()).
    cr = Circle(center, radius, fc=colors[2], ec=earth_ec, fill=False, **kwargs)
    for wedge in [w1, w2, cr]:
        ax.add_artist(wedge)
    return [w1, w2, cr]


def planar_mask(center=(0,0), radius=4, ax=None, color='0.3', **kwargs):
    '''
    Add a circular mask to a planar plot. 
    By default, covers out to L=4, centered on Earth.
    '''
    from matplotlib.patches import Circle
    if ax is None:
        ax = plt.gca()
    mask = Circle(center, radius, fc=color, fill=True, **kwargs)
    ax.add_artist(mask)
    return mask


def setup_planar_view(xlabel='$X_{SM}$ [$R_E$]', ylabel='$Y_{SM}$ [$R_E$]', xlim=(-40,20), ylim=(-30,30), 
                      doMask=False, ax=None, earth_ec='w', **kwargs):
    '''
    Build the planar plotting axes object and add some standard plot elements
    '''
    if ax is None:
        ax = plt.gca()
    if xlabel is None:
        ax.set_xlabel('$X_{SM}$ [$R_E$]')
    else:
        ax.set_xlabel(xlabel)
    if ylabel is None:
        ax.set_ylabel('$Z_{SM}$ [$R_E$]')
    else:
        ax.set_ylabel(ylabel)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect('equal')
    
    # Standard plot elements
    w1,w2,cr = dual_half_circle(ax=ax, earth_ec=earth_ec, **kwargs, zorder=4)
    if doMask:
        planar_mask(ax=ax, **kwargs, zorder=3.5)
    return ax


'''Planar projection overlay/decoration routines
'''

def show_equatorial_mlt_xyz(ax=None, labels=False, fs=6, text_r=12.2):
    '''
    Plot lines of constant MLT in the SM equatorial plane for every 2 hours of MLT.
    
    Parameters:
        ax: The Axes object to add the overlay to.
        labels: Toggle labels.
        fs: Font size.
        text_r: Text radial distance from origin [Re].
    '''
    if ax is None:
        ax = plt.gca()
    # Get plot limits for text placement.
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    # Multiply by to convert some MLT (in hours) to SM azimuthal angle around Earth [deg].
    mlt2deg = 360/24
    for hour in np.linspace(0, 24, 12, endpoint=False, dtype='int'):
        mltphi = hour*mlt2deg
        mltphi_rad = np.deg2rad(mltphi)
        line_slope = np.tan(mltphi_rad)
        mltstr = str((hour + 12) % 24)   # Account for zero plot angle differing from zero MLT by 12 hours
        color = 'red' if mltphi == 0 else 'gold' if mltphi == 90 else 'white' if mltphi == 180 else 'turquoise' if mltphi == 270 else 'xkcd:light periwinkle'
        ax.axline((0,0), slope=line_slope, ls=':', lw=0.5, color='xkcd:light periwinkle')
        if labels:
            text_x = text_r*np.cos(mltphi_rad)
            text_y = text_r*np.sin(mltphi_rad)
            if ((text_x >= xmin) & (text_x <= xmax) & (text_y >= ymin) & (text_y <= ymax)):
                ax.text(text_x, text_y, mltstr+' MLT', ha='right', va='bottom', fontsize=fs, color=color, 
                        rotation=mltphi+180., rotation_mode='anchor', transform_rotates_text=True, clip_on=True)
                # NOTE: clip_on=True ensures that text will not protrude outside ax.
    return


def show_equatorial_Lshell_xyz(ax=None, labels=False, fs=6, text_angle=-75, npts=200, max_l=20):
    '''
    Plot lines (rings) of constant L-shell in the SM equatorial plane for every 4 Re.
    
    Parameters:
        ax: The Axes object to add the overlay to.
        labels: Toggle labels.
        npts: Number of points used for drawing each L-shell curve.
        max_l: Maximum value of L for which a ring is drawn (defaults to 20 [Re], but must be an integer if otherwise specified).
        fs: Font size.
        text_angle: Azimuthal position (in degrees) of "L=N" labels, measured CCW from +X-axis.
    '''
    if ax is None:
        ax = plt.gca()
    # Get plot limits for text placement.
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    for l in range(4, max_l+1, 4):
        circle_theta = np.linspace(0, 2*np.pi, npts)
        a = l*np.cos(circle_theta)
        b = l*np.sin(circle_theta)
        ax.plot(a, b, ls=':', lw=0.5, color='xkcd:light periwinkle')
        if labels:
            text_x = l*np.cos(np.deg2rad(text_angle))
            text_y = l*np.sin(np.deg2rad(text_angle))
            if ((text_x >= xmin) & (text_x <= xmax) & (text_y >= ymin) & (text_y <= ymax)):
                ax.text(text_x, text_y, 'L='+str(l), ha='center', va='bottom', fontsize=fs, color='xkcd:light periwinkle', 
                        rotation=text_angle+90, rotation_mode='anchor', transform_rotates_text=True, clip_on=True)
                # NOTE: clip_on=True ensures that text will not protrude outside ax.
    return


def add_nice_clock(ax, dt, clockLoc):
    '''
    Add a nice clock to a set of planar axes.
    
    Parameters:
        ax: The Axes object to add the clock to.
        dt: The datetime to make a clock from.
        clockLoc: String indicating whether we want the clock at the top/bottom right/left corner. Valid values: tr, tl, br, bl.
    '''
    clockLoc = clockLoc.lower()
    if clockLoc == 'tr':
        clockXY = (0.75, 0.9)
    elif clockLoc == 'tl':
        clockXY = (0.025, 0.9)
    elif clockLoc == 'br':
        clockXY = (0.75, 0.035)
    elif clockLoc == 'bl':
        clockXY = (0.025, 0.035)
    else:
        raise ValueError('clockLoc must be tr/tl/br/bl.')
    clockStr = "  " + round_seconds(dt).strftime("%H:%M:%S") + "\n" + dt.strftime("%m/%d/%Y")
    # clockStr = "  " + MJD2StrSec(mjd)[:-5] + "\n" + dt.strftime("%m/%d/%Y")
    ax.text(*clockXY, clockStr, color='k', fontsize='medium', transform=ax.transAxes, 
            family='monospace', bbox=dict(boxstyle="round", fc='lightgrey'))
    return


'''Diagnostic routines for planar plots
'''

def plot_vertex_grid(f_in, step=0, savefig=False, f_out=None, imgdir=None, 
                     sat_no=None, sat_pos=None, sat_att=None, sat_pm=None, 
                     los_grid=True, map_grid=False, eq_grid=False, los_corners=False, show_sat=True,
                     dpi=300, mpl_style='dark', xlim=(-40,20), ylim=(-30,30)):
    '''
    For a given chopped GAMERA file, get the LOS pixel corner grids and project each corner into the SM equatorial plane.
    NOTE: Assumes the satellite position remains fixed, so only plots step#0.
    '''
    # Default image name = [f_in]_grid_smproj.png
    if f_out is None: f_out = f_in[-27:]

    # Get MJD from file (for plot annotations)
    mjd = getMJD(f_in, step=step)
    
    # Convert MJD to datetime
    import datetime
    from astropy.time import Time
    dt = Time(mjd, format='mjd').datetime
    print('step #', step, '| dt =', dt)

    # Plot setup (annotations prep)
    if sat_no is not None:
        tw_pos_sm = fetch_TWINS_SM_position(sat_n=sat_no, when=dt)
        tw_att_sm = fetch_TWINS_SM_attitude(sat_n=sat_no, when=dt)
        tw_pm_sm = fetch_TWINS_SM_azimuth(sat_n=sat_no, when=dt)
    else:
        tw_pos_sm = sat_pos
        tw_att_sm = sat_att
        tw_pm_sm = sat_pm
     
    # Set color for NaNs (to mask inner MHD boundary)
    import matplotlib as mpl
    cmap = mpl.colormaps.get_cmap('inferno')
    cmap.set_bad('0.3')  # NOTE: No effect on pcolor() (just works on pcolormesh())

    # Set up axes
    # Set matplotlib style to dark- or light-mode plotting
    if (mpl_style == 'dark'):
        plt.style.use('dark_background')
    elif (mpl_style == 'light'):
        plt.style.use('default')
    else:
        print('mpl_style must be either "light" or "dark." Defaulting to dark-mode plotting.')
        plt.style.use('dark_background')
    fig, ax = plt.subplots(dpi=dpi)
    setup_planar_view(xlabel='$X_{SM}$ [$R_E$]',ylabel='$Y_{SM}$ [$R_E$]',xlim=xlim,ylim=ylim,earth_ec='k')
    if map_grid:
        ax.grid(True, color='darkgrey') # Forces grid color to match the default one used with white background
    
    # Calculate LOS projections
    xy_int_grid, los_len_array, xy_cent_int_grid = calc_all_xy_los_intersections(f_in=f_in, sat_pos=tw_pos_sm)
    
    # Show projected instrument pixel edges if requested.
    inst_grid_edge = 'w'

    # Define an empty array (of NaNs) with dimensions (Nth-1, Nph-1) (blank fill values for pcolor()).
    Nth = np.shape(xy_int_grid)[1]
    Nph = np.shape(xy_int_grid)[2]
    dummy_pixels = np.full(shape=(Nth-1, Nph-1), fill_value=0)
    
    # Plot grid
    if los_grid:
        im = ax.pcolor(xy_int_grid[0], xy_int_grid[1], dummy_pixels, shading='flat', cmap=cmap, edgecolor=inst_grid_edge)
    
    # Add additional markers to plot if requested (showing LOS corner grid, sat location, sat look direction)
    if los_corners:
        ax.plot(xy_int_grid[0], xy_int_grid[1], 'o', ms=0.2, color='#8bd1c5')
    if show_sat:
        plt.scatter(tw_pos_sm[0], tw_pos_sm[1], marker='*', color='red', zorder=6)
        if ((tw_att_sm is not None) and ((tw_att_sm[0] or tw_att_sm[1]) != 0)):
            plt.quiver(tw_pos_sm[0], tw_pos_sm[1], tw_att_sm[0], tw_att_sm[1], color='slategrey', zorder=5)

    # Plot text annotations
    title_string = f_in.rsplit('/', 1)[-1]  # Split full path str at last instance of '/' delimiter, then keep only the last piece (the file name)
    plt.title(title_string)
    ax.text(1.0,-0.15, MJD2StrSec(mjd)[:-5], ha='right', va='bottom', fontsize=6, transform=ax.transAxes)
    ax.text(0.0,-0.15, title_string, ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
    ax.text(0.0,-0.11, str(np.round(tw_pos_sm, decimals=3))+' (SM)', ha='left', va='bottom', fontsize=6, transform=ax.transAxes)
    if sat_no is not None: ax.text(1.0,-0.11, 'TWINS '+str(sat_no), ha='right', va='bottom', fontsize=6, transform=ax.transAxes)
    
    plt.tight_layout()

    # Add SM equatorial MLT and L grids if requested
    if eq_grid:
        # Add equatorial SM grid elements to plot (every 2 MLT, every 4 Re, out to 20 Re)
        show_equatorial_mlt_xyz(ax=ax, labels=True)
        show_equatorial_Lshell_xyz(ax=ax, labels=True)
    
    # Save plots
    if savefig:
        img_name = str(f_out)+'_grid'
        plt.savefig(imgdir+img_name+'_smproj.png')
        plt.close()
    else:
        plt.show()
    return
