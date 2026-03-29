'''Frequently (re)used HyENA OSSE functions.

Author
------
Joel Tibbetts (joel.tibbetts@unh.edu)

Notes
- Groupings of code in this file:
    - Utilities for handling .h5 data
    - Distribution function-related routines
    - Misc. utilities for OSSE calculations
'''

# Import standard modules
import numpy as np
import h5py
import matplotlib.pyplot as plt
import datetime as dt

# Kaipy imports
import kaipy.kaiH5 as kh5
import kaipy.kaiViz as kv

# Program constants
# 


'''HDF5 data utilities'''
def get_grid_dims(f_in, nStp = 0):
    '''
    Get dimensions of the chopped grid from one of the MHD moments arrays
    NOTE: Dimensions returned reflect the number of cells, not vertices
    NOTE: Using P here is slightly hacky, but similar to kh5.getDims().
    '''
    try:
        Nr, Ntheta, Nphi = np.shape(kh5.PullVar(f_in,'P',nStp))
    except KeyError:
        # Account for multifluid possibility
        try:
            Nr, Ntheta, Nphi = np.shape(kh5.PullVar(f_in,'P1',nStp))
        except KeyError:
            Nr, Ntheta, Nphi = np.shape(kh5.PullVar(f_in,'P2',nStp))
    return Nr, Ntheta, Nphi

def get_mhd_moments(f_in, nStp = 0):
    '''
    Get pressure [nPa], Density [cm^-3]
    '''
    P_arr = kh5.PullVar(f_in,'P',nStp)
    D_arr = kh5.PullVar(f_in,'D',nStp)
    return P_arr, D_arr

def getMJD(fname,step):
    '''
    Get MJD from file for a specific Step
    '''
    with h5py.File(fname,'r') as hf:
        stepID = "Step#%d"%(step)
        mjd = hf[stepID].attrs.get('MJD')
    return mjd

def round_seconds(obj: dt.datetime) -> dt.datetime:
    '''
    Round datetimes to nearest second (borrowed from https://stackoverflow.com/a/49309848)
    '''
    if obj.microsecond >= 500_000:
        obj += dt.timedelta(seconds=1)
    return obj.replace(microsecond=0)

def MJD2StrSec(m0):
    '''
    Convert MJD to human-readable string for plot annotations.
    Adapted from numSteps.py (under kaiju/scripts/postproc)
    NOTE: Added microseconds using ".%f" to avoid truncating.
    '''
    from astropy.time import Time
    dtObj = Time(m0,format='mjd').datetime
    dtObj = round_seconds(dtObj)    # NOTE: Rounding times to nearest second.
    # tStr = dtObj.strftime("%H:%M:%S") + " " + dtObj.strftime("%m/%d/%Y")      # "HH:MM:SS MM/DD/YYYY"
    # tStr = dtObj.strftime("%Y-%m-%d" + "T" + dtObj.strftime("%H:%M:%S.%f"))   # "YYYY-MM-DDTHH:MM:SS" (ISO format)
    tStr = dtObj.strftime("%Y-%m-%d" + " | " + dtObj.strftime("%H:%M:%S.%f"))   # "YYYY-MM-DD | HH:MM:SS" (for plot annotations)
    return tStr


'''Maxwellian distribution function-related routines'''
# Constants and routines for building and manipulating Maxwellian velocity distribution functions

# Constants and conversion factors
mp = 1.672621911e-27    # kg
kb = 1.38064900e-23     # J/K
kb_eVK = 8.61733326e-5  # eV/K
JtokeV = 6.242e15       # 1 J in keV
JtoeV = 6.242e18        # 1 J in eV
m2tocm2 = 1e4   # multiply to convert m^2 to cm^2
Jm2tokevcm2 = JtokeV * m2tocm2  # Factor to divide J_ion by to convert from [1/(m^2 s sr J)] to [1/(cm^2 s sr keV)]

def calc_energies(m, v):
    '''
    Calculate kinetic energy (in J)
    Used when obtaining energies from velocities
    m: particle mass [kg]
    v: thermal velocity array [m/s]
    '''
    return 0.5*m*(v**2)

def calc_vels(m, W):
    '''
    Calculate velocity (in [m/s]) of a particle with mass "m" [kg] and kinetic energy "W" [keV]
    Used when "converting" energies --> velocities
    m: particle mass [kg]
    W: energy [keV]
    '''
    # Convert W to base SI units [J]
    W_J = W/JtokeV
    return np.sqrt((2/m) * (W_J))

def calc_temps(P, D):
    '''
    Calculate temperature [K] using kb [J/K], P [nPa], and D [#/cc]
    P and D can be either single values or equally sized arrays
    '''
    # NOTE: CATCH FOR NEGATIVE DENSITIES
    P = np.abs(P)
    D = np.abs(D)
    # Assuming P and D are given in default GAMERA output units (P [nPa], D [#/cc])
    # Convert to base SI units
    P_Pa = P*1e-9
    D_m3 = D*1e6
    # Some lines of sight will cross through the inner MHD boundary, where D = 0, resulting in NaNs.
    # Suppress warnings about invalid division.
    with np.errstate(divide='ignore', invalid='ignore'):
        T = P_Pa/(D_m3*kb)  # [K]
    return T

# Calculate Maxwellian velocity and energy distributions (Split into f(v) and f(W))
def calc_maxwellian_v(m, P, D, v, T=None):
    '''
    # Assuming m [kg], D [#/cc], T [K], W [keV]
    # Velocity distribution f(v)
    '''
    # Convert to base SI units
    P_Pa = P*1e-9
    D_m3 = D*1e6
    # Get temperatures
    if T is None:
        T = calc_temps(P, D)
    # Velocity distribution
    # If calculating over a grid, use vectorized version. Otherwise, do calculation normally
    if isinstance(P, (np.ndarray)):
        fv = np.repeat((D_m3*(m/(2*np.pi*kb*T))**(3/2))[...,np.newaxis], v.shape, axis=-1) *\
            np.exp(-calc_energies(m, v)/(kb*np.repeat(T[...,np.newaxis], v.shape, axis=-1)))
    else:
        fv = (D_m3*(m/(2*np.pi*kb*T))**(3/2)) * np.exp(-calc_energies(m, v)/(kb*T))
    return fv

def calc_maxwellian_w(m, P, D, W, T=None):
    '''
    Calculate Maxwellian velocity distribution as a function of particle KEs
    Assuming m [kg], D [#/cc], T [K], W [keV]
    '''
    # Convert to base SI units
    P_Pa = P*1e-9
    D_m3 = D*1e6
    W_J = W/JtokeV
    # Get temperatures
    if T is None:
        T = calc_temps(P, D)
    # Velocity distribution
    # If calculating over a grid, use vectorized version. Otherwise, do calculation normally
    if isinstance(P, (np.ndarray)):
        # Use a view (broadcast) instead of np.repeat() to save some performance
        fv = np.broadcast_to((D_m3*(m/(2*np.pi*kb*T))**(3/2))[...,None], (*P.shape, W.shape[0])) *\
            np.exp(-W_J/(kb*np.broadcast_to(T[...,None], (*P.shape, W.shape[0]))))
    else:
        fv = (D_m3*(m/(2*np.pi*kb*T))**(3/2)) * np.exp(-W_J/(kb*T))
    return fv


def calc_Jion(m, P, D, W, T=None):
    '''
    Ion source intensity
    Calculate J_ion(W) as described by [Baumjohann & Treumann, 2006]
    - Output units: [1/(m^2 s sr J)]
        - NOTE: Callers of this function must handle conversion to units of [1/(cm^2 s sr keV)].
    - Assumes W is given in [keV]
    - Using the following conversion to replace the (v^2/m) factor: W = m(v^2)/2 ==> (v^2)/m = 2W/(m^2)
    '''
    # Convert W from [keV] to [J]
    W_J = W/JtokeV
    Jion = 2*W_J/(m**2) * calc_maxwellian_w(m, P, D, W, T)  # NOTE: calc_maxwellian_w() expects W in [keV]
    return Jion


'''Charge-exchange cross section for H+ - H collisions
'''
# Data from [Barnett+ 1990] (https://doi.org/10.2172/6570226)
# Energy array [eV/amu]
H_E_arr = np.array([1.2e-01,  2.0e-01,  4.0e-01,  7.0e-01,  1.0e+00,  2.0e+00,  4.0e+00,  7.0e+00,  1.0e+01,  2.0e+01,  4.0e+01,  7.0e+01,  1.0e+02,  2.0e+02,  4.0e+02,  7.0e+02,  1.0e+03,  2.0e+03,  4.0e+03,  7.0e+03,  1.0e+04,  2.0e+04,  4.0e+04,  7.0e+04,  1.0e+05,  2.0e+05,  4.0e+05,  6.3e+05])
# CX cross section [cm^2]
Hcx_arr = np.array([4.96e-15, 4.70e-15, 4.45e-15, 4.24e-15, 4.10e-15, 3.83e-15, 3.58e-15, 3.33e-15, 3.17e-15, 2.93e-15, 2.70e-15, 2.54e-15, 2.44e-15, 2.22e-15, 2.03e-15, 1.88e-15, 1.71e-15, 1.44e-15, 1.20e-15, 9.42e-16, 7.75e-16, 4.45e-16, 1.67e-16, 3.77e-17, 1.01e-17, 6.09e-19, 1.76e-20, 1.35e-21])

def get_cheb_cx(E_data, cx_data, Ws):
    '''
    Chebyshev polynomial fitting for cross-sections
    Does a few things:
    1. Fits a (deg. 8) Chebyshev polynomial series to given input E_data [eV/amu] and cx_data [cm^2] arrays
    - Also accepts a "Ws" [keV] array of energy channels used for calculating distribution functions elsewhere in the OSSE code
    2. Uses this Chebyshev polynomial fit to calculate CX cross-sections for every energy in the Ws array
    Returns: An array of CX cross-sections [cm^2] calculated for every energy in Ws
    NOTE: Performing least-squares Chebyshev fit to ln(E) and ln(cx) data (instead of just (E, cx)) to improve fit accuracy
    '''
    # E_data: Energies where data values of cxcs were measured [eV]
    # cx_data: Charge-exchange cross-sections [cm^2]
    # Ws: array of KEs [keV]
    # Convert Ws to [eV] (to match units of Barnett et al. (1990) data)
    evs = Ws * 1000.0
    evslog = np.log(evs)    # Take ln() because the p() we fit expects input to be in units of log(energy)

    # Fit Chebyshev series to log of data
    from numpy.polynomial import Chebyshev as T
    Elog = np.log(E_data)
    cxlog = np.log(cx_data)
    
    p = T.fit(Elog, cxlog, deg=8)

    # Use p() to calc cxcs across input energies array. Exponentiate at end to fix units.
    cxs_fitted = np.exp(p(evslog))
    return cxs_fitted


'''Geocorona neutral hydrogen density calculations'''
# Related functions used for calculating geocorona neutral H density at arbitrary SM xyz

def get_nH_params(phi_zen):
    '''
    Get hydrogen density parameters for Ostgaard'03 model. Interpolate if phi_zen is between 10° table values
    - Use: Once solar zenith angle is calculated for a given point, interpolate between table values
    Notes:
    - Values from [Ostgaard+ 2003] (https://doi.org/10.1029/2002JA009749)
    - Results are only valid above 3.5 Re (acc. to Ostgaard paper)
    - Below phi < 90°, this function just floors at phi = 90° values. 
    '''
    # Hydrogen density parameters table (Table 2 in paper)
    nH_params = {
        'phi_zenith': np.arange(90, 180.5, 10),                                                   # 90-180 in 10° increments
        'n1': np.array([10000, 10100, 10300, 10600, 10900, 11300, 11600, 11800, 12000, 12000]),   # n_1 [cm^-3]
        'a1': np.array([1.02, 1.01, 0.99, 0.96, 0.93, 0.90, 0.88, 0.86, 0.85, 0.85]),             # alpha_1 [Re]
        'n2': np.array([70, 80, 100, 130, 180, 220, 250, 280, 300, 310]),                         # n_2 [cm^-3]
        'a2': np.array([8.2, 7.9, 7.1, 6.3, 5.7, 5.2, 4.9, 4.8, 4.7, 4.6])                        # alpha_2 [Re]
    }
    
    return (np.interp(phi_zen, nH_params['phi_zenith'], nH_params['n1']),
            np.interp(phi_zen, nH_params['phi_zenith'], nH_params['a1']),
            np.interp(phi_zen, nH_params['phi_zenith'], nH_params['n2']),
            np.interp(phi_zen, nH_params['phi_zenith'], nH_params['a2'])
            )

def get_sun_vec(mjd):
    '''
    Helper function to calculate sun vector for a given timestamp (breaking out into a separate function from solar_phi() saves compute time)
    '''
    from spacepy.coordinates import Coords
    from spacepy.time import Ticktock
    sunvec_GSM = Coords([1,0,0], 'GSM', 'car', use_irbem=False)
    sunvec_GSM.ticks = Ticktock(mjd, 'MJD') # Account for dipole tilt
    # Convert Earth-Sun vector to SM
    sunvec_SM = sunvec_GSM.convert('SM', 'car')
    sunvec_SM = np.squeeze(sunvec_SM.data)
    return sunvec_SM

def solar_phi(vec, sun_vec):
    '''
    Get solar zenith angle between an Earth-cell vector and the Earth-Sun vector.

    vec comes in shaped like (Nph, Nth, Nr, 3) (where 3 is from stacking xx, yy, zz next to one another)
    Need (3,) to be the last dimension of vec in order to work with np.inner()
    Note: If vec is of type float32, but sun_vec is float64, sometimes the inner/norm*norm contains numbers
    slightly outside the domain of arccos(), which is [-1, 1]. Casting vec to float64 avoids this issue.
    '''
    vec = np.array(vec, dtype=np.float64)   # Cast vec as a np.float64 array to help account for domain of arccos
    # phi = arccos((a . b) / |a|*|b|)
    phi = np.arccos(np.inner(vec, sun_vec) / (np.linalg.norm(sun_vec) * np.linalg.norm(vec, axis=-1)))
    return phi  # [radians]

def calc_ost_nH(x, y, z, sun_vec):
    '''
    Full [Ostgaard+ 2003] implementation: Calculate n_H [#/cc] at arb. (x, y, z, sun_vec).
    - Original formula from [Ostgaard+ 2003] (https://doi.org/10.1029/2002JA009749)
    Calls:
    - calc_r()
    - solar_phi()
    - get_nH_params()
    Assumes get_sun_vec() has been called previously, with the result passed in as sun_vec
    x, y, z = cell center locations in SM coordinates [Re]
    '''
    r = calc_r(x, y, z)

    # Get solar zenith angle (in degrees)
    phi_zen = np.atleast_1d(np.rad2deg(solar_phi(np.stack([x, y, z], axis=-1), sun_vec)))  # Use np.stack() along the last axis to get (Nr, Nth, Nph, 3) (3 is for xyz arrs)
    phi_zen[phi_zen < 90] = 90  # NOTE: Simply flooring phi to 90° for any point < 90°.
    
    # Get hydrogen density parameters from table
    n1, a1, n2, a2 = get_nH_params(phi_zen)
    
    # Final expression for hydrogen density model
    Ct = 1  # C(t), normalized Lyman-a column brightness (NOTE: Approximating as 1)
    nH = Ct * (n1 * np.exp(-r / a1) + n2 * np.exp(-r / a2))
    return nH   # [#/cc]

def calc_hyb_nH(x, y, z, sun_vec):
    '''
    Geocorona nH distribution provided by R. DeMajistre.
    Matches nH to [Rairden+ 1986] (https://doi.org/10.1029/JA091iA12p13613) where [Ostgaard+ 2003] isn't valid.
    - [Ostgaard'03] is not valid:
        1. Below 3.5 Re
        2. At solar zenith angles (phi) < 90
    - Rairden symmetric formula implementation from E. Roelof by way of R. DeMajistre
    - x, y, z = cell center locations in SM coordinates [Re]
    '''
    r = calc_r(x, y, z)
    phi_zen = np.rad2deg(solar_phi(np.stack([x, y, z], axis=-1), sun_vec))  # Use np.stack() along the last axis to get (Nr, Nth, Nph, 3) (3 is for xyz arrs)
    
    # Get hydrogen density parameters from table
    n1, a1, n2, a2 = get_nH_params(phi_zen)

    Ct = 1  # C(t), normalized Lyman-a column brightness (NOTE: Approximating as 1)
    nH = Ct * (n1 * np.exp(-r / a1) + n2 * np.exp(-r / a2))

    # Match r<3.5 with [Rairden+ 1986]
    # Constants and expressions from R. DeMajistre
    r1 = 3.5
    c = 1.5
    b = 17.5
    h0 = ( (n1/a1)*np.exp(-r1/a1) + (n2/a2)*np.exp(-r1/a2) ) / ( n1*np.exp(-r1/a1) + n2*np.exp(-r1/a2) ) - ( b*c*np.exp(-c*r1) )**(-1)
    a = Ct * ( n1*np.exp(-r1/a1) + n2*np.exp(-r1/a2) ) / ( np.exp(b*np.exp(-c*r1) - r1/h0) )
    ind = np.where(r <= 3.5)
    if len(ind) > 0:
        nH[ind] = a[ind] * np.exp(b * np.exp(-c * r[ind]) - r[ind]/h0[ind])
    return nH   # [#/cc]

def get_nH_arr(xxc, yyc, zzc, sun_vec, hybrid_nH=False):
    '''
    Calculate nH for each point in a grid
    '''
    if hybrid_nH:
        # Use R. DeMajistre's method which combines [Rairden+ 1986] and [Ostgaard+ 2003].
        nH_arr = calc_hyb_nH(xxc, yyc, zzc, sun_vec)
    else:
        # Use Ostgaard'03 alone.
        nH_arr = calc_ost_nH(xxc, yyc, zzc, sun_vec)
    return nH_arr


'''Helper functions for LOS calculations & misc. geometry-related functions
Mainly, getting arrays of specific quantities along a LOS/within the chopped grid
'''

def calc_cellgrid(f_in, los_cgrid=None):
    '''
    Calculate cell-centered grid using a simple 8-point average
    Given: f_in (input file name)
    xxi, yyi, zzi (cell corner arrays)
    If los_cgrid is passed in manually, ignore f_in.
    '''
    if los_cgrid is not None:
        xxi = los_cgrid[0]
        yyi = los_cgrid[1]
        zzi = los_cgrid[2]
    else:
        xxi = kh5.PullVar(f_in,'X')
        yyi = kh5.PullVar(f_in,'Y')
        zzi = kh5.PullVar(f_in,'Z')
    xxc = 0.125*(xxi[:-1,:-1,:-1]+xxi[1:,:-1,:-1]+xxi[1:,1:,:-1]+xxi[:-1,1:,:-1]+xxi[:-1,:-1,1:]+xxi[1:,:-1,1:]+xxi[1:,1:,1:]+xxi[:-1,1:,1:])
    yyc = 0.125*(yyi[:-1,:-1,:-1]+yyi[1:,:-1,:-1]+yyi[1:,1:,:-1]+yyi[:-1,1:,:-1]+yyi[:-1,:-1,1:]+yyi[1:,:-1,1:]+yyi[1:,1:,1:]+yyi[:-1,1:,1:])
    zzc = 0.125*(zzi[:-1,:-1,:-1]+zzi[1:,:-1,:-1]+zzi[1:,1:,:-1]+zzi[:-1,1:,:-1]+zzi[:-1,:-1,1:]+zzi[1:,:-1,1:]+zzi[1:,1:,1:]+zzi[:-1,1:,1:])
    return xxc, yyc, zzc

def get_corner_grid(f_in):
    '''
    Pull edge/face/corner/vertex-centered grid from file
    Given: f_in (input file name)
    xxi, yyi, zzi (cell corner arrays)
    '''
    xxi = kh5.PullVar(f_in,'X')
    yyi = kh5.PullVar(f_in,'Y')
    zzi = kh5.PullVar(f_in,'Z')
    return np.array([xxi, yyi, zzi])

def dist(x1, y1, z1, x2, y2, z2):
    '''
    Calculate distance between two XYZ coordinates (NOTE: This already exists as math.dist(A, B) in Python 3.8+)
    '''
    d = np.sqrt((x2-x1)**2 + (y2-y1)**2 + (z2-z1)**2)
    return d

def calc_r(x, y, z):
    '''
    Helper function to calculate a point's radial distance from Earth [Re]
    '''
    R = np.sqrt(x**2 + y**2 + z**2)
    return R

def calc_mlat(x, y, z):
    '''
    Calculate magnetic latitude [radians] (angle above magnetic (SM) equator)
    x, y, z = cell center locations in SM coordinates [Re]
    '''
    rxy = calc_r(x, y, 0)   # shadow of r-vector in x-y plane
    mlat = np.arctan2(z, rxy)
    return mlat     # [radians]

def calc_L_shell(x, y, z):
    '''
    Calculate L-shell parameter for a given SM (x, y, z)
    x, y, z = cell center locations in SM coordinates [Re]
    '''
    r = calc_r(x, y, z)
    mlat = calc_mlat(x, y, z)
    L_shell = r / np.cos(mlat)**2
    return L_shell      # [Re]

# Some coordinate transforms (borrowed from https://stackoverflow.com/a/26757297)
def cart2pol(x, y):
    '''
    Compute 2D polar coords (rho, phi) from Cartesian (x, y).
    Can also take a meshgrid-style array of Cartesian (x,y) coordinates if starred 
    (assuming shape (2,Nx,Ny) with row 0 being x-coords and row 1 being y-coords), 
    and return the equivalent (rho, phi) meshgrid.
    Returned array will have shape (2,Nx,Ny).
    '''
    rho = np.sqrt(x**2 + y**2)
    phi = np.arctan2(y, x)
    return (rho, phi)

def pol2cart(rho, phi):
    '''
    Convert 2D polar coordinates to Cartesian.
    Returned array will have shape (2,Nrho,Nph).
    '''
    x = rho * np.cos(phi)
    y = rho * np.sin(phi)
    return (x, y)

def Re_to_cm(l):
    '''
    Convert a distance in [Re] to [cm]
    l: Some length in [Re]
    '''
    Re_cm = 6.3781e8    # 1 Re in cm (nominal Earth equatorial radius; borrowing astropy definition (the SI def))
    return l * Re_cm

def cm_to_Re(l):
    '''
    Convert a distance in [cm] to [Re]
    l: Some length in [cm]
    '''
    Re_cm = 6.3781e8    # 1 Re in cm (nominal Earth equatorial radius; borrowing astropy definition (the SI def))
    return l / Re_cm

def calc_los_dx(xc, yc, zc, verbose=False):
    '''
    Calculate cell-to-cell dx along LOS for integration in [cm]
    NOTE: Relies on the assumption that the grid has a specific structure (hemispherical, evenly spaced along LOS)
    xc, yc, zc are cell-centered XYZ arrays with dimensions Nr, Nth, Nph
    '''
    # Calculate distance from closest to furthest cell along r
    los_dist = dist(xc[0,0,0], yc[0,0,0], zc[0,0,0], xc[-1,0,0], yc[-1,0,0], zc[-1,0,0])
    # Divide by (# R cells - 1) (minus 1 since using cell-centered grid) to get dl along LOS
    los_dx = los_dist / (np.shape(xc)[0] - 1)
    los_dx_cm = Re_to_cm(los_dx)    # convert to cm
    if verbose:
          print('los dx =', np.round(los_dx, 4), '[Re],', np.round(los_dx_cm, 4), '[cm]')
    return los_dx_cm


'''Misc. OSSE-related routines'''
def energy_picker(f_in, e2find):
    '''
    Find the index of a requested energy channel if it exists in f_in. 
    If it does, return its index. 
    If e2find is not in f_in, raise a ValueError.
    '''
    energies = np.squeeze(kh5.PullVar(f_in, vID='energies'))
    e_index = np.squeeze(np.where(energies == e2find))
    if (e_index.size > 0):
        return e_index
    else:
        raise ValueError(f'Energy channel {e2find} not found in {f_in}.')
