'''
Functions related to 3D-generalized dipole-based LOS reprojection to the SM equatorial plane.

Author
------
Joel Tibbetts (joel.tibbetts@unh.edu)

Notes
-----
- Typical steps to use these funcs:
    - 1. Obtain LOS look vector grid, e.g., via calc_all_los_u_vecs(f_in).
    - 2. Call tLr_tan_grid() to obtain t's, L's, and r's (xyz's) of dipole tangency for every LOS in the grid.
    - 3. Feed output r's, L's to project_pts_from_tan_pts() to get planar coordinates of every LOS's dipole projection.
'''

# Import standard modules
import numpy as np

# Import supplemental modules
import Lt_roots as troot
from osse_funcs import pol2cart, cart2pol


def L_of_t(t, a, b, c, x0, y0, z0):
    '''
    Calculate L as a function of the t-parameter and six constants which define an LOS in 3D.

    NOTE: The value returned by this function will be equal to:
    - the L-parameter of an L-shell which intersects the LOS (note: not necessarily tangent)
    
    If the supplied t belongs to a local minimum of L(t), then the returned L 
    will belong to an L-shell which runs *tangent* to the LOS.
    '''
    numer = ((a*t + x0)**2 + (b*t + y0)**2 + (c*t + z0)**2)**(3/2)
    denom = (a*t + x0)**2 + (b*t + y0)**2
    L_val = numer / denom
    return L_val


def rt_LOS(t, a, b, c, x0, y0, z0):
    '''
    Explicit function for r(t) for an LOS in vector form

    Calculate a point along an LOS, given:
    - (a, b, c) -> Direction vector.
    - (x0, y0, z0) -> Starting point.
    - t -> Parametric index along the line.
    '''
    xp = x0 + a*t
    yp = y0 + b*t
    zp = z0 + c*t
    return (xp, yp, zp)


def project_pts_from_tan_pts(L_tan, xyz_tan):
    '''
    Get SM (x,y) coordinates of the planar endpoints of the L-projected points of tangency.
    
    L_tan and xyz_tan are assumed to be pre-computed values for the point of tangency, 
    with shapes (Nth, Nph) for L_tan and (3, Nth, Nph) for xyz_tan.
    
    Returned item has shape (2, Nth, Nph) (same as xyz_tan but with one less row).
    '''
    xy_arr = xyz_tan[:-1]                   # Drop the z-coordinates (last row), keeping only (x,y).
    rp_arr = np.array(cart2pol(*xy_arr))    # (rho,phi) (NOTE: convert to array from tuple)
    # Replace rho with L_tan and convert the result back to Cartesian (x,y) coordinates 
    # to get the final projected points.
    rp_arr[0] = L_tan
    proj_xy = pol2cart(*rp_arr)
    return np.array(proj_xy)


def find_tLr_tan(look_vec, sat_pos, clamp_t=False, debug=False):
    '''
    Wrapper function that uses these analytic methods to obtain the L and t of tangency, along with r(t_tan) 
    for a single LOS.

    Use analytic methods to obtain L and t of tangency, along with r(t_tan).

    For a given LOS vector, calculate the values of t, L(t), and the (x,y,z) along that LOS 
    at which the LOS encounters a tangent L-shell.

    NOTE: If clamp_t, then do the following for any t_tan < 0 (which would indicate a point of tangency behind the s/c):
    Treat any negative-t LOS as invalid (ineligible for projection) --> Set its r_tan and L_tan to NaN.
    '''
    # Calculate all t-roots and feed into L(t).
    # NOTE: Keep Re(t) only.
    possible_ts = troot.all_troots(*look_vec, *sat_pos, debug=debug).real
    possible_Ls = L_of_t(possible_ts, *look_vec, *sat_pos)
    
    # Identify which t-root gives the smallest L (which should be the L of tangency).
    i_minL = np.nanargmin(possible_Ls)
    t_tan = possible_ts[i_minL]
    L_tan = possible_Ls[i_minL]
    r_tan = rt_LOS(t_tan, *look_vec, *sat_pos)  # The (x,y,z) coordinates of the point of tangency.
    
    # Warn user if LOS-L tangent point is behind spacecraft (characterized by a negative t-parameter).
    if t_tan < 0:
        print(f't_tan < 0 encountered: t_tan={str(t_tan)} | (a,b,c)={str(look_vec)} | (x0,y0,z0)={str(sat_pos)}')
        if clamp_t:
            # Clamp r_tan (x,y,z) and L_tan of any invalid LOS to NaN so it won't be projected.
            r_tan = (np.nan, np.nan, np.nan)
            L_tan = np.nan
    return t_tan, L_tan, r_tan


def tLr_tan_grid(look_vecs, sat_pos, clamp_t=False, debug=False):
    '''
    Wrapper function that applies find_tLr_tan() to a whole grid of LOSs.
    Also handles filling any invalid (away-from-plane) LOSs with NaNs.
    The idea is that the output of this can be fed into project_pts_from_tan_pts(L_tans, r_tans)
    to get the stand-in for xy_int_grid.

    Apply find_tLr_tan() to a whole grid of LOSs.
    Equivalent to find_tLxyz_tan_A()
    
    Assumes look_vecs has shape (3, Nth, Nph).

    Returns the following arrays:
    - t_tans : shape=(Nth, Nph)
    - L_tans : shape=(Nth, Nph)
    - r_tans : shape=(3, Nth, Nph)
    - t_bads : shape=(Nth, Nph) --> 0 for valid LOSs, 1 for any LOS with a negative t_tan.
    '''
    Nth = np.shape(look_vecs)[1]
    Nph = np.shape(look_vecs)[2]

    # Build empty arrays. Fill value=NaN.
    t_tans = np.full(shape=(Nth, Nph), fill_value=np.nan)
    L_tans = np.full(shape=(Nth, Nph), fill_value=np.nan)
    r_tans = np.full(shape=(3, Nth, Nph), fill_value=np.nan)
    t_bads = np.full(shape=(Nth, Nph), fill_value=0)

    for ith in range(Nth):
        for iph in range(Nph):
            look_vec = look_vecs[:, ith, iph]
            # If an LOS is aimed above the plane (has a +z component (nonnegative)), leave its index filled with NaNs.
            # Otherwise, continue for valid LOSs.
            if look_vec[-1] < 0:
                t_tan, L_tan, r_tan = find_tLr_tan(look_vec, sat_pos, clamp_t, debug=debug)
                t_tans[ith, iph] = t_tan
                L_tans[ith, iph] = L_tan
                r_tans[:,ith,iph] = r_tan
                # If a t_tan is negative (indicating a point of tangency behind the s/c), flag it as bad.
                if t_tan < 0:
                    t_bads[ith, iph] = 1
    return t_tans, L_tans, r_tans, t_bads
