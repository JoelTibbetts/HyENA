'''Utilities related to fetching TWINS ephemeris and plotting overlays 
of L-shell, Earth limb, etc. on OSSE skymap plots.

Author
------
Joel Tibbetts (joel.tibbetts@unh.edu)

Notes:
- Much of the logic in these codes assumes a "TWINS-like" FOV and viewing grid construction, 
which typically is a 140° 1-D FOV spun about a middle axis to form a semi-hemispherical grid.
- Some of these routines will work for other grid constructions, but should be used with caution.
'''

# Import standard modules
import datetime
import numpy as np

# Import supplemental modules
from cdasws import CdasWs
from spacepy.coordinates import Coords
from spacepy.time import Ticktock

# Program constants
# Format string for CDAWeb datetime strings.
CDAWEB_DATETIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def km_to_re(dist_km):
    '''
    Convert a distance in [km] to [Re]
    dist_km: Some distance in [km]
    Using 6378.1 km = 1 Re (nominal Earth equatorial radius; borrowing astropy (SI) definition)
    '''
    dist_re = dist_km/6378.1
    return dist_re


def fetch_TWINS_SM_position(sat_n, when, debug=False):
    '''Fetch the Solar Magnetic position of a specified TWINS satellite at a specified time.

    NOTE: TWINS position data cadence on CDAWeb varies. Because of this, search in a window
    of +/- 15 min around "when" and return the position at the closest time, if it exists.
    Heavily borrowed from fetch_satellite_SM_position() in kaipy cdaweb_utils.py by E. Winter.

    Parameters
    ----------
    sat_n : int
        1 or 2, corresponding to TWINS 1 & 2.
    when : datetime.datetime
        datetime for position fetch.
    debug : bool
        If True, print position vector.

    Returns
    -------
    sc_x, sc_y, sc_z : float
        Cartesian SM coordinates of spacecraft (units of Re).
    '''
    # Define key strings for CDAWeb database requests
    dataset = 'TWINS' + str(sat_n) + '_OR_DEF'
    variable = 'FSCGSM'

    # Create the CDAWeb connection
    cdas = CdasWs(timeout=20)

    # Format the start time string
    t0 = when.strftime(CDAWEB_DATETIME_FORMAT)

    # HACK: TWINS position data on CDAWeb often has gaps of 14 minutes, maybe more.
    # Solution: Search +/- 15 minutes from specified start time, find the nearest available time
    # in that range (if it exists; otherwise, return), and return xyz data from that time
    # (and print the nearest time).
    # Use the specified time as the start time, and build a 30-minute window (on either side)
    # (in seconds) to get the "before" and "after" times.
    fifteen_minutes = 900
    t_bef = when - datetime.timedelta(0, fifteen_minutes)
    t_aft = when + datetime.timedelta(0, fifteen_minutes)
    t_0 = t_bef.strftime(CDAWEB_DATETIME_FORMAT)
    t_1 = t_aft.strftime(CDAWEB_DATETIME_FORMAT)

    # Fetch the satellite position from CDAWeb
    status, data = cdas.get_data(dataset, variable, t_0, t_1)

    # Return if no data found
    if data is None:
        print('No data found for', dataset, variable, 'within 15 mins of', t0)
        return None, None, None
    
    # Find the nearest returned timestamp from CDAWeb and its index
    dates = data['Epoch']
    closest_date = min(dates, key=lambda d: abs(d - when))
    closest_date_index = np.squeeze(np.where(dates == closest_date))
    t_closest = closest_date.strftime(CDAWEB_DATETIME_FORMAT)

    # The ephemeris is in Cartesian coordinates.
    # If only 1 position returned, then assume this is the closest position at t0.
    # If multiple positions returned, then get ephemeris at closest_date_index.
    # GSM coordinates have r = SQRT(x**2 + y**2 + z**2) as a 4th element,
    # and we don't need that, so only copy the first 3 elements of any position.
    if data[variable].shape == (3,):
        # Only 1 position was returned, so only keep the first 3 elements.
        # These first 3 elements should be the s/c X, Y, Z at the closest timestamp to t0.
        xyz = data[variable][:3]
    else:
        # More than 1 position was returned, so copy the first 3 elements of the 
        # closest_date_index position.
        xyz = data[variable][closest_date_index, :3]
    
    # Create a Coords object for the Cartesian position in the coordinate system used by the s/c
    # (GSM) at the start time.
    data_coordsys = 'GSM'
    scpos = Coords(xyz, data_coordsys, 'car', use_irbem=False)
    scpos.ticks = Ticktock(t_closest)
    # NOTE: Using closest_date here, but would use t0 in a 1-min version

    # Convert the spacecraft coordinates to SM Cartesian coordinates (and convert from km -> Re).
    smpos = scpos.convert('SM', 'car')
    sc_x = km_to_re(smpos.data[0][0])
    sc_y = km_to_re(smpos.data[0][1])
    sc_z = km_to_re(smpos.data[0][2])

    # Return the spacecraft SM Cartesian coordinates.
    print('Input time:         ', t0)
    print('Closest CDAWeb time:', t_closest)
    if debug: print('smpos =', sc_x, sc_y, sc_z)
    return sc_x, sc_y, sc_z


def fetch_TWINS_SM_attitude(sat_n, when, debug=False):
    '''Fetch the Solar Magnetic attitude vector of a specified TWINS satellite at a specified time.

    CDAWeb TWINS attitude data is ~1-sec cadence, so the first returned set of vector 
    components is assumed to correspond to the requested value of "when".
    Heavily borrowed from fetch_satellite_SM_position() in kaipy cdaweb_utils.py by E. Winter.

    Parameters
    ----------
    sat_n : int
        1 or 2, corresponding to TWINS 1 & 2.
    when : datetime.datetime
        datetime for attitude fetch.
    debug : bool
        If True, print attitude vector.

    Returns
    -------
    pol_x, pol_y, pol_z : float
        Cartesian SM XYZ components (unit vectors, unitless) of spacecraft pointing vector.
    '''
    # Define key strings for CDAWeb database requests
    dataset = 'TWINS' + str(sat_n) + '_AT_DEF'
    variable = 'FPOLARPOINTECI'

    # Create the CDAWeb connection
    cdas = CdasWs(timeout=20)

    # Format the start and end time strings
    t0 = when.strftime(CDAWEB_DATETIME_FORMAT)
    # <HACK>
    # Use the specified time as the start time, and nudge it by adding 1 minute
    # (in seconds) to get the end time.
    one_minute = 60
    t_end = when + datetime.timedelta(0, one_minute)
    # </HACK>
    t1 = t_end.strftime(CDAWEB_DATETIME_FORMAT)

    # Fetch the satellite attitude from CDAWeb
    status, data = cdas.get_data(dataset, variable, t0, t1)

    # Return if no data found
    if data is None:
        print('No data found for', dataset, variable, 'at', t0)
        return None, None, None
    
    # The attitude data are in Cartesian coordinates.
    # Assume the first/only entry returned is the closest attitude vector at t0.
    if data[variable].shape == (3,):
        # Only 1 vector was returned, so only keep the first 3 elements.
        # These first 3 elements should be the s/c att. X, Y, Z at the closest timestamp to t0.
        # NOTE: This condition should never be true for FPOLARPOINTECI.
        at_xyz = data[variable][:3]
    else:
        # More than 1 vector was returned, so copy the first 3 elements of the first vector.
        # NOTE: This is almost always the case since FPOLARPOINTECI has ~1-sec cadence.
        at_xyz = data[variable][0, :3]
    
    # Create a Coords object for the Cartesian vector in the coordinate system used by the s/c
    # on CDAWeb (ECI) at the start time.
    data_coordsys = 'GEI'
    sc_att = Coords(at_xyz, data_coordsys, 'car', use_irbem=False)
    sc_att.ticks = Ticktock(t0)
    if debug: print(f'{sc_att=}')

    # Convert the spacecraft attitude coordinates to SM Cartesian coordinates.
    sm_att = sc_att.convert('SM', 'car')
    pol_x = sm_att.data[0][0]
    pol_y = sm_att.data[0][1]
    pol_z = sm_att.data[0][2]
    if debug: print(f'{sm_att=}')

    # Return the spacecraft SM Cartesian polar pointing vector components.
    return pol_x, pol_y, pol_z


def fetch_TWINS_SM_azimuth(sat_n, when, debug=False):
    '''Fetch the Solar Magnetic azimuthal pointing vector of a specified TWINS satellite 
    at a specified time.

    CDAWeb TWINS azimuth data is ~1-sec cadence, so the first returned set of vector 
    components is assumed to correspond to the requested value of "when".
    Heavily borrowed from fetch_satellite_SM_position() in kaipy cdaweb_utils.py by E. Winter.

    Parameters
    ----------
    sat_n : int
        1 or 2, corresponding to TWINS 1 & 2.
    when : datetime.datetime
        datetime for azimuth fetch.

    Returns
    -------
    az_x, az_y, az_z : float
        Cartesian SM XYZ components (unit vectors, unitless) of spacecraft azimuthal pointing vector.
    '''
    # Define key strings for CDAWeb database requests
    dataset = 'TWINS' + str(sat_n) + '_AT_DEF'
    variable = 'FAZIMUTHALPOINTECI'

    # Create the CDAWeb connection
    cdas = CdasWs(timeout=20)

    # Format the start and end time strings
    t0 = when.strftime(CDAWEB_DATETIME_FORMAT)
    # <HACK>
    # Use the specified time as the start time, and nudge it by adding 1 minute
    # (in seconds) to get the end time.
    one_minute = 60
    t_end = when + datetime.timedelta(0, one_minute)
    # </HACK>
    t1 = t_end.strftime(CDAWEB_DATETIME_FORMAT)

    # Fetch the satellite azimuth from CDAWeb
    status, data = cdas.get_data(dataset, variable, t0, t1)

    # Return if no data found
    if data is None:
        print('No data found for', dataset, variable, 'at', t0)
        return None, None, None
    
    # The azimuth data are in Cartesian coordinates.
    # Assume the first/only entry returned is the closest azimuthal pointing vector at t0.
    if data[variable].shape == (3,):
        # Only 1 vector was returned, so only keep the first 3 elements.
        # These first 3 elements should be the s/c az. vec. X, Y, Z at the closest timestamp to t0.
        # NOTE: This condition should never be true for FAZIMUTHALPOINTECI.
        az_xyz = data[variable][:3]
    else:
        # More than 1 vector was returned, so copy the first 3 elements of the first vector.
        # NOTE: This is almost always the case since FAZIMUTHALECI has ~1-sec cadence.
        az_xyz = data[variable][0, :3]
    
    # Create a Coords object for the Cartesian vector in the coordinate system used by the s/c
    # on CDAWeb (ECI) at the start time.
    data_coordsys = 'GEI'
    sc_az = Coords(az_xyz, data_coordsys, 'car', use_irbem=False)
    sc_az.ticks = Ticktock(t0)
    if debug: print(f'{sc_az=}')

    # Convert the spacecraft azimuth coordinates to SM Cartesian coordinates.
    sm_az = sc_az.convert('SM', 'car')
    az_x = sm_az.data[0][0]
    az_y = sm_az.data[0][1]
    az_z = sm_az.data[0][2]
    if debug: print(f'{sm_az=}')

    # Return the spacecraft SM Cartesian azimuthal pointing vector components.
    return az_x, az_y, az_z


'''
< Adapted routines from TWINS IDL codes by Brandt et al. >
'''


def sphere_basis(north_vec, prime_meridian=None):
    '''
    Returns the 3 rectangular coordinate vectors x,y,z in the standard basis from a spherical
    coordinate system with north as +z. The return value is a 3x3 array with x,y,z coordinate 
    vectors.

    The standard basis is the one used for the north and prime_meridian vectors.

    The spherical coordinate system equatorial phase 0 reference (+x) is determined by 
    prime_meridian. Think of +x as 0 longitude or 0 azimuth.
    
    NOTE: Also accepts p.m. = None, with north_vec = 3x2 (where 1st col of north_vec
    is taken as north, and 2nd col is used as p.m. 
    NOTE: This 3x2 functionality is utilized by field_line() -> sphere2sphere() -> sphere_basis(). 
    north_vec can be given as a 2x3 vector and still work.

    Parameters
    ----------
    north_vec : array_like, float
        +z direction of the spherical coordinates, i.e., the north pole of the viewing sphere.
        Represented as a 3-element vector.
    prime_meridian : array_like, float, optional
        A 3-element vector that lies in the plane of the sphere pole and the zero reference angle
        of the sphere equator (the +x axis). Nothing to do with the prime meridian of Earth.
        If prime_meridian is None, then equatorial phase default is chosen such that +y is in the
        "northerly" [1,0,0] direction (the standard coordinate system is used).

    Returns
    -------
    basis_vecs : ndarray
        A 3x3 array, with each row containing the unit vectors in the standard basis.
    '''
    # Standard basis +z
    z_d = np.array([0., 0., 1.])

    # Special case: If p.m. is undefined and north_vec has shape 3x2 or 2x3, use the second row 
    # of north_vec as p.m. (this functionality is utilized by field_line()).
    north_vec = np.array(north_vec)     # Cast as array to ensure that we can use tuple indexing.
    if ((north_vec.size == 6) & (prime_meridian is None)):
        # Special case: Transpose to 3x2 if north_vec is given as a 2x3 col-major array.
        if north_vec.shape == (2, 3):
            north_vec = north_vec.T
        # We want full vectors here, not components, so slice by column to get 3-element vecs.
        prime_meridian = north_vec[:,1]
        north_vec = north_vec[:,0]      # Important to do this second.

    # x1, y1, z1 are the rectangular coordinates in the standard basis of the spherical system
    z1 = north_vec
    z1 = z1/np.linalg.norm(z1)

    if prime_meridian is not None:
        prime_meridian = np.array(prime_meridian)
        x1 = prime_meridian - np.dot(prime_meridian, z1)*z1
        vx = np.linalg.norm(x1)
        if vx == 0: 
            print('vx = 0; p.m. is along same direction as north.')
            return
        x1 = x1/vx
        y1 = np.cross(z1, x1)
    else:
        y1 = z_d - np.dot(z_d, z1)*z1
        vy = np.linalg.norm(y1)
        if vy == 0:
            # Use canonical coordinates
            x1 = np.array([1., 0., 0.])
            y1 = np.cross(z1, x1)
        else:
            y1 = y1/vy
            # Choose x1 to form a right-hand coordinate system
            x1 = np.cross(y1, z1)
    coord = np.array([x1, y1, z1])
    coord = np.atleast_2d(coord).T
    # NOTE on this return value: 
    # Transpose so that output matches the row-major convention used by related functions. 
    # However, this function is unique in that it does the .T operation at the very end.
    # The math is all done with simple 3-element vectors, so until the very end there's no need
    # to pay attention to row- or column-major conventions.
    return coord


def sphere2xyz(coord, degrees=False):
    '''
    Convert from lat/lon to xyz coordinates. lat/lon is given as (radius, latitude longitude).
    This function is slightly misnamed, since it does not use spherical coordinates 
    (i.e., radius, co-latitude, longitude).

    Parameters
    ----------
    coord : array_like, float
        3xN array of (r, lat, phi)
            r = radius.
            lat = angle from the x,y plane (equator) toward +z.
            phi = measured from +x towards the +y in the equator.
    degrees : bool
        Set to True if angular elements of coord are in units of degrees. Converts these to 
        radians before proceeding with calculations.
    
    Returns
    -------
    coord_xyz : ndarray
        coord converted from spherical to Cartesian coordinates.
    '''
    # Ensure coord is a numpy array to allow for tuple slicing (which lists prohibit)
    # (e.g., to get r, grab every col at the 0th index)
    '''HACK (for dealing with 3xN and 3x1 arrays at the same time):
    1. cast as array
    2. .T --> won't affect a 1D shape=(3,) array
    3. np.atleast_2d() it
    4. .T it again --> Should undo the first .T operation on any 3xN, but for 1D arrays, this 
    will act for the first time on it, turning it into a column vector, changing the now 
    shape=(1, 3) -> to (3, 1).
    This is a silly solution and is only "necessary" because numpy treats single row 
    and column vectors the same, so we add a second dimension and transpose.
    '''
    # <HACK>
    # If coord has shape (3,) the first transpose does nothing. If it's (3,N), it will flip.
    coord = np.array(coord)
    coord = coord.T
    coord = np.atleast_2d(coord)    # If coord is a 1D array, this will add a second dimension.
    coord = coord.T
    # Transpose the (now) 2D coord a 2nd time. If coord was 2D to start, this undoes the 1st.
    # </HACK>
    r = coord[0,:]
    if degrees:
        lat = np.deg2rad(coord[1,:])
        phi = np.deg2rad(coord[2,:])
    else:
        lat = coord[1,:]
        phi = coord[2,:]
    
    z = r*np.sin(lat)
    x = np.cos(phi) * r * np.cos(lat)
    y = np.sin(phi) * r * np.cos(lat)
    coord_xyz = np.array([x, y, z])
    return coord_xyz


def xyz2sphere(rect, degrees=False):
    '''
    Convert from xyz to lat/lon coordinates which are (radius, latitude longitude).
    This function is slightly misnamed, since it does not compute spherical coordinates 
    (i.e., radius, co-latitude, longitude).

    Parameters
    ----------
    rect : array_like, float
        3xN array of (x, y, z)
    degrees : bool
        Set to True to return angular components in units of degrees.
    
    Returns
    -------
    rlatphi : ndarray
        rect converted from Cartesian to (r, lat, phi) spherical coordinates.
    '''
    '''
    NOTE: Performing the same "hack" from sphere2xyz() for handling 3x1 arrays.
    '''
    # <HACK>
    rect = np.array(rect)
    rect = rect.T
    rect = np.atleast_2d(rect)
    rect = rect.T
    # </HACK>
    x = rect[0,:]
    y = rect[1,:]
    z = rect[2,:]
    phi = np.arctan2(y, x)
    lat = np.arctan2(z, np.sqrt(x**2 + y**2))
    r = np.sqrt(x**2 + y**2 + z**2)
    
    if degrees: 
        rlatphi = np.array([r, np.rad2deg(lat), np.rad2deg(phi)])
    else: 
        rlatphi = np.array([r, lat, phi])
    return rlatphi


def sphere2sphere(pts, x1, x2, degrees=False, xyz=False, debug=False):
    '''
    Given two rectangular coordinate systems defined by x1 and x2 (where x1 and x2 are defined in
    the "standard" coordinates) and pts (an array of spherical coordinates in the x1 system), 
    return a 3xN spherical coordinates array of pts converted to the x2 system.

    Alternatively, x1 or x2 can be given as 3x2 or 2x3 arrays (instead of 3x3), specifying 
    the north pole and prime_meridian vectors of their spheres. If this is the case, they are 
    passed to sphere_basis() to calculate their third basis vectors before proceeding. 

    Parameters
    ----------
    pts : array_like, float
        A 3xN array of spherical coordinates in x1, where each row is of the form 
        (radius, latitude, longitude).
    x1 : array_like, float
        A 3x3 array, with each row containing the x,y,z unit vectors of the x1 rectangular
        coordinate system.
    x2 : array_like, float
        A 3x3 array, with each row containing the x,y,z unit vectors of the x2 rectangular
        coordinate system.
    degrees : bool
        Passed to sphere2xyz() and xyz2sphere().
    xyz : bool
        Set to True to return results in Cartesian coordinates, False for spherical.
    debug : bool
        If True, print debug info.

    Returns
    -------
    cx2 : ndarray
        A 3xN array, with each element col being the (r, theta, phi) 
        vectors of pts expressed in the x2 basis.
    '''
    x1 = np.array(x1)
    sz = x1.size
    match sz:
        case 3:
            # If x1 has only 1 vector, set basis vectors of x1 to standard x,y,z
            bx1 = np.array([[1., 0., 0.], [0, 1, 0], [0, 0, 1]])
        case 1:
            # If x1 has only 1 element, set basis vectors of x1 to standard x,y,z
            bx1 = np.array([[1., 0., 0.], [0, 1, 0], [0, 0, 1]])
        case 9:
            # If x2 is 2D and 3x3, that means it has 3 x,y,z basis vectors
            # --> Just use those for bx1.
            bx1 = x1
        case 6:
            # If x1 is 2D and 3x2 --> Get basis vectors, taking the 2 cols of x1
            # as "north" and "prime_meridian" (calculate third basis vector).
            if debug: print(f'sphere basis-ifying {x1=}')
            bx1 = sphere_basis(x1)
        case _:
            print('Invalid input for x1')
            return
    
    # Repeat the above for x2.
    x2 = np.array(x2)
    sz = x2.size
    match sz:
        case 3:
            # If x2 has only 1 vector, set basis vectors of x2 to standard x,y,z
            bx2 = np.array([[1., 0., 0.], [0, 1, 0], [0, 0, 1]])
        case 1:
            # If x2 has only 1 element, set basis vectors of x2 to standard x,y,z
            bx2 = np.array([[1., 0., 0.], [0, 1, 0], [0, 0, 1]])
        case 9:
            # If x2 is 2D and 3x3, that means it has 3 x,y,z basis vectors
            # --> Just use those for bx2.
            bx2 = x2
        case 6:
            # If x2 is 2D and 3x2 --> Get basis vectors, taking the 2 cols of x2
            # as "north" and "prime_meridian" (calculate third basis vector).
            if debug: print(f'sphere basis-ifying {x2=}')
            bx2 = sphere_basis(x2)
        case _:
            print('Invalid input for x2')
            return
    
    if xyz: 
        cx1 = pts
    else: 
        cx1 = sphere2xyz(pts, degrees=degrees)
    
    # bx1: x1 to standard coordinates
    # bx2: x2 to standard coordinates
    left_transform = np.matmul(np.transpose(bx2), bx1)
    cx2 = np.matmul(left_transform, cx1)
    
    # If xyz is set, return result in Cartesian coordinates. Else, convert to spherical.
    if xyz:
        return cx2
    else:
        return xyz2sphere(cx2, degrees=degrees)
    

def earth_boundary(v, north_vec, npts=100, degrees=False, prime_meridian=None, debug=False):
    '''
    Calculate the spherical coordinates of a parameterized Earth boundary curve projected 
    onto a viewing sphere centered at position v and with north_vec the north pole (+z) 
    of the sphere. The input coordinate system is assumed to be an orthogonal Earth-centered
    system.

    Parameters
    ----------
    v : array_like, float
        Center (origin) of viewing sphere (spacecraft position). 
        A 3 element vector in an Earth-centered coordinate frame, in units of Re.
    north_vec : array_like, float
        +z direction of the spherical coordinates, i.e., the north pole of the viewing sphere 
        (spacecraft look direction).
        A 3 element vector in an Earth-centered coordinate frame, in units of Re.
    npts : int
        The number of points in the parameterization. Defaults to 100.
    degrees : bool
        If True, then return angle values in degrees.
    prime_meridian : array_like, float
        A 3 element vector that lies in the plane of the viewing sphere pole and the zero 
        reference angle of the sphere equator (the +x axis).
    debug : bool
        If true, print debug info.

    Returns
    -------
    ce : ndarray
        The spherical coordinates for the parameterized Earth boundary in the reference system 
        given by north_vec (and prime_meridian, if specified). Result is a 3xN array, with 
        rows representing radius, angle from pole, and equatorial angle (r, theta, phi). 
        All returned angles are in radians unless degrees=True.

        NOTE: The "theta" return values of ce need to be subtracted from 90° / (pi/2), since they're 
        calculated as hemispherical *latitudes*, not polar angles from the viewing axis.
        (This is because the calculation assumes the the polar angle is measured inward 
        from the edge of a plot rather than radially out from the center (how matplotlib does it).)
        NOTE: Similarly, need to subtract "phi" values from a correction factor of 180°.
    '''
    v = np.array(v)
    north_vec = np.array(north_vec)
    if north_vec.shape != (3,):
        print('Setting north = [0,0,1]')
        north_vec = np.array([0., 0., 1.])
    
    # The angle from x to y -- uniform over [0,2pi]
    phi = 2*np.pi*np.arange(npts)/(npts-1)

    # theta = Visual angle from the +z (north) pole to the Earth limb using a spherical Earth
    # This angle is a constant for all points in the parameterization in the canonical 
    # spherical coordinates.
    radius = 1.0    # [Re]
    theta = np.arcsin(radius/np.linalg.norm(v))

    # Convert from x-y plane to angle.
    theta = np.pi/2. - theta
    theta = np.repeat(theta, npts)
    
    # Let projection sphere have radius 1.
    rho = np.repeat(1., npts)
    sph = np.array([rho, theta, phi])

    # Compute the rectangular coordinate vectors of the canonical and north
    # spherical coordinate systems.
    x1 = sphere_basis(-v)
    if debug: print('x1=\n', x1, '\n')
    if debug: print('north, p.m =', north_vec, ',', prime_meridian)
    x2 = sphere_basis(north_vec, prime_meridian)
    if debug: print('x2=\n', x2, '\n')

    # Parameterization of Earth boundary in new coordinates
    ce = sphere2sphere(sph, x1, x2, debug=debug)
    earth = sphere2sphere([1., np.pi/2., 0], x1, x2, debug=debug)

    # Correct for matplotlib polar plotting convention
    # (90 - theta, 180 - phi)
    ce[1,:] = np.pi/2 - ce[1,:]
    ce[2,:] = np.pi - ce[2,:]
    earth[1,:] = np.pi/2 - earth[1,:]
    earth[2,:] = np.pi - earth[2,:]

    # Return result in degrees or radians
    if degrees:
        ce[1,:] = np.rad2deg(ce[1,:])
        ce[2,:] = np.rad2deg(ce[2,:])
        earth[1,:] = np.rad2deg(earth[1,:])
        earth[2,:] = np.rad2deg(earth[2,:])
    return ce


def get_sun_vec_SM(when):
    '''
    Calculate the Earth -> Sun vector in SM coordinates for a given datetime.
    Use ISO datetime format.
    Note: Not adapted from TWINS IDL codes.

    Parameters
    ----------
    when : datetime.datetime
        datetime for position fetch.

    Returns
    -------
    sunvec_SM : ndarray
        Vector from the Earth to the Sun in SM Cartesian coordinates.
    '''
    t = when.strftime(CDAWEB_DATETIME_FORMAT)
    from spacepy.coordinates import Coords
    from spacepy.time import Ticktock
    sunvec_GSM = Coords([1,0,0], 'GSM', 'car', use_irbem=False)
    sunvec_GSM.ticks = Ticktock(t, 'ISO') # Account for dipole tilt
    # Convert Earth-Sun vector to SM
    sunvec_SM = sunvec_GSM.convert('SM', 'car')
    sunvec_SM = np.squeeze(sunvec_SM.data)
    return sunvec_SM


def get_fl_order(sat_pos):
    '''
    Utility to get the order in which to plot L-shell field 
    lines so as to avoid incorrect occlusion when plotting skymaps 
    with overlays in matplotlib.
    Note: Not adapted from TWINS IDL codes.

    Ensures field lines don't get incorrectly drawn on top of each other.
    Sets the order of L-lines to plot based on which quadrant sat_pos[0], sat_pos[1] are in.
    
    Assumptions:
    - Plotting at 4 MLon values: [0, 90, 180, 270] 
      (Noon, Dusk, Midnight, Dawn)
    - Default order: [0, 1, 2, 3]
    - Earth is within the instrument FOV
    - sat_pos is defined in 3D Cartesian SM coordinates.
    '''
    sat_x = sat_pos[0]
    sat_y = sat_pos[1]
    match (sat_x > 0, sat_y > 0):
        case (1, 1):
            # (+x, +y) quadrant
            ord = [2, 3, 0, 1]
        case (1, 0):
            # (+x, -y) quadrant
            ord = [1, 2, 0, 3]
        case (0, 0):
            # (-x, -y) quadrant
            ord = [0, 1, 2, 3]
        case (0, 1):
            # (-x, +y) quadrant
            ord = [0, 3, 1, 2]
        case _:
            ord = [0, 1, 2, 3]
    return np.array(ord)


def field_line(sc_pos, sc_axis, sc_prime, l, flon, npts=500, degrees=False, debug=False):
    '''
    Compute field line positions for a given L shell and magnetic longitude within the
    viewing sphere of a TWINS-like imager, accounting for occultation by the Earth limb.
    
    NOTE: Angular components (theta, phi) of result are modified to work with matplotlib 
    polar plotting conventions: theta = (90° - theta), phi = (180° - phi).
    
    Parameters
    ----------
    sc_pos : ndarray, float
        Spacecraft position in SM Cartesian coordinates. A 3 element vector in units of Re.
    sc_axis : ndarray, float
        z axis of instrument coordinate system, i.e., the "north pole" of the s/c view, or 
        the s/c look direction (in SM coordinates).
    sc_prime : ndarray, float
        A 3 element vector representing the "prime meridian" (+x) of the instrument coordinate 
        system (again, in SM coordinates).
    l : float
        L shell to compute in Re (must be >= 1).
    flon : float
        SM longitude of field line to compute in degrees.
    npts : int
        Number of points to calculate along each field line. Default 500.
    degrees : bool
        If True, return angular components in degrees rather than radians.
    debug : bool
        If True, print debug info.

    Returns
    -------
    s : ndarray
        A 3-row array containing the angular (skymap) coordinates (r, theta, phi) of a field 
        line for the specified L-shell and SM longitude. Units of theta, phi default to radians.
    '''
    # Define the magnetic north pole, which is easy here since we're working in SM coordinates.
    mag_sm = np.array([0.,0.,1.])
    
    if l < 1:
        print('l must be > 1')
        return
    
    # Define several quantities.
    # latitude of field line where it intersects 1 Re (footpoint)
    lat1 = np.rad2deg(np.arccos(np.sqrt(1./l)))
    # Latitudes from -fp_lat to +fp_lat
    lat = np.concatenate([[-lat1], np.arange(npts)/(npts-1)*180.-90., [lat1]])
    # Earth-centered radius of the l-shell for each latitude in lat
    r_e = l*np.cos(np.deg2rad(lat))**2
    if debug: print(f'{r_e.shape=}')
    
    # Build array of r, lat, lon for the computed field line
    lon = np.repeat(flon, lat.size)
    d = np.array([r_e, lat, lon])

    # Keep only points beyond 1 Re.
    # Also keep endpoints untouched (hence, avoid these in the call to np.where()).
    re_indices = np.concatenate([[0], np.squeeze(np.where(r_e[1:npts] >= 1.)), [npts+1]])
    d = d[:, re_indices]

    # From SM to instrument coordinates centered at Earth
    d = sphere2sphere(d, mag_sm, [sc_axis, sc_prime], degrees=True, debug=debug)
    d = sphere2xyz(d, degrees=True)

    # Position from SM to instrument coordinates
    p = xyz2sphere(sc_pos, degrees=True)
    p = sphere2sphere(p, 0, [sc_axis, sc_prime], degrees=True, debug=debug)
    p = sphere2xyz(p, degrees=True)
    if debug: print('p shape:', p.shape)
    if debug: print('p:\n', p)

    # To spacecraft centered
    for i in range(0, 3):
        d[i,:] = d[i,:] - p[i]

    # Spacecraft centered distance
    r_sc = np.sqrt(np.sum(d**2, axis=0))    # length = # of remaining pts

    dist = np.sqrt(np.sum(p**2))        # A number
    pe = np.squeeze(-p/dist)            # A 3-element vector (squeeze, else cosa has wrong dims)
    rlimb = np.sqrt(dist**2 - 1.)       # A number
    coslimb = rlimb/dist                # A number
    if debug: print(f'{r_sc.shape=} {dist.shape=} {pe.shape=} {rlimb.shape=} {coslimb.shape=}')
    if debug: print(f'{dist=} {pe=} {rlimb=} {coslimb=}')

    # Cosine of angle between point and Earth direction
    cosa = np.matmul(np.transpose(pe), d)/r_sc  # An array (len = # of remaining pts)
    if debug: print(f'{cosa.shape=}')
    
    # Not hidden
    ii = np.squeeze(np.where((cosa <= coslimb) | (r_sc <= rlimb)))
    if ii.size == 0:
        print(f'No visible points in field line for {l=}, {flon=}')
        return 0
    if ii[0] == -1:
        print('ii[0] == -1')
        return 0
    
    # Instrument lat, lon coordinates
    s = xyz2sphere(d[:,ii], degrees=True)
    if debug: print(f'{s.shape=}')

    # Correct for matplotlib polar plotting convention
    s[1,:] = 90. - s[1,:]
    s[2,:] = 180. - s[2,:]
    
    # Return result in degrees or radians
    if degrees:
        return s
    else:
        s[1,:] = np.deg2rad(s[1,:])
        s[2,:] = np.deg2rad(s[2,:])
    return s


def terminator_line(sc_pos, sun_vec, sc_axis, sc_prime, npts=500, degrees=False, debug=False):
    '''
    Compute the sunlit terminator line on the Earth's surface.
    Returns an array of [radius, lat, lon] of points in instrument coordinates 
    along the terminator.

    Parameters
    ----------
    sc_pos : ndarray, float
        Spacecraft position in SM Cartesian coordinates. A 3 element vector in units of Re.
    sun_vec : ndarray, float
        Earth -> Sun vector in SM Cartesian coordinates. A 3 element vector in units of Re.
    sc_axis : ndarray, float
        z axis of instrument coordinate system, i.e., the "north pole" of the s/c view, or 
        the s/c look direction (in SM coordinates).
    sc_prime : ndarray, float
        A 3 element vector representing the "prime meridian" (+x) of the instrument coordinate 
        system (again, in SM coordinates).
    npts : int
        Number of points to calculate along the terminator. Default 500.
    degrees : bool
        If True, return angular components in degrees rather than radians.
    debug : bool
        If True, print debug info.

    Returns
    -------
    s : ndarray
        A 3-row array containing the angular (skymap) coordinates (r, theta, phi) of the 
        sunlit terminator line on Earth's surface. Units of theta, phi default to radians.
    '''
    # Unit vectors
    sun = sun_vec/np.linalg.norm(sun_vec)
    axis = sc_axis/np.linalg.norm(sc_axis)
    phase = sc_prime/np.linalg.norm(sc_prime)

    # Pick a +z direction that is perpendicular to sun_vec
    if sun[0] == 0:
        z = np.array([1., 0, 0])
    else:
        z = np.array([0, 1., 0])
    # Get a unit vector
    z = (z - np.dot(z, sun)*sun) / np.linalg.norm(z - np.dot(z, sun)*sun)

    # Terminator in (lat, lon) coordinates for this +z with 0 longitude at +x
    nt = npts
    t_lat = np.arange(nt)/(nt-1)*180.-90.
    t_sph = np.array([np.concatenate([t_lat, (t_lat[::-1])[1:nt-1]]), np.concatenate([np.repeat(90., nt), np.repeat(270., nt-2)])])
    d = np.array([np.repeat(1., 2*nt-2), t_sph[0,:], t_sph[1,:]])

    num = nt*2-2

    # To instrument coordinates centered at Earth
    d = sphere2sphere(d, x1=[z, sun], x2=[axis, phase], degrees=True)
    d = sphere2xyz(d, degrees=True)

    # Position to instrument coordinates
    p = sphere2sphere(sc_pos, 0, [sc_axis, phase], degrees=True, xyz=True, debug=debug)

    # To spacecraft centered
    for i in range(0, 3):
        d[i,:] = d[i,:] - p[i]
    
    # Spacecraft-centered distance
    r_sc = np.sqrt(np.sum(d**2, axis=0))

    dist = np.sqrt(np.sum(p**2))
    pe = -p/dist
    rlimb = np.sqrt(dist**2-1.)
    coslimb = rlimb/dist
    # Cosine of angle between point and Earth direction
    cosa = np.matmul(np.transpose(pe), d)/r_sc  # An array (len = # of remaining pts)
    if debug: print(f'{cosa.shape=}')
    
    # Not hidden
    ii = np.squeeze(np.where((cosa <= coslimb) | (r_sc <= rlimb)))
    if ii.size == 0:
        print(f'No visible points on terminator line for {sc_pos=}, {sc_axis=}')
        return 0
    if ii[0] == -1:
        print('ii[0] == -1')
        return 0
    
    # Instrument lat, lon coordinates
    s = xyz2sphere(d[:,ii], degrees=True)
    if debug: print(f'{s.shape=}')

    # Correct for matplotlib polar plotting convention
    s[1,:] = 90. - s[1,:]
    s[2,:] = 180. - s[2,:]
    
    # Return result in degrees or radians
    if degrees:
        return s
    else:
        s[1,:] = np.deg2rad(s[1,:])
        s[2,:] = np.deg2rad(s[2,:])
    return s


'''
</ Adapted routines from TWINS IDL codes by Brandt et al. >
'''


def get_rotated(tw_att_vec, tw_az_vec, debug=False):
    '''
    Calculate the angle (in radians) by which to spin the OSSE skymap array to line up with the 
    real TWINS "prime_meridian" vector (azimuthal pointing vector).

    The calculated angle is subtracted from 180° (to get the supplementary angle) before returning.
    This final angle can be added to the "phi" angle of an OSSE skymap array so that it lines up 
    with the L-shell and Earth limb outlines when plotting.

    Motivation: The s/c pointing vector pulled from CDAWeb and that used in the OSSE (at the 
    chopio.F90 stage) are identical. However, because we define our chopped hemispherical grid simply 
    using 2 degrees of freedom (tilt, yaw) for this grid construction, the resulting 0° azimuthal 
    vector for the OSSE grid is misaligned from the "prime meridian" azimuthal vector contained 
    in the CDAWeb TWINS data. Since the OSSE and real TWINS skymaps share a pointing vector, we 
    can simply calculate the angle between these azimuthal vectors and rotate the skymap images. 
    In other words, we calculate the 3rd DOF required to completely specify the 3D rotation.

    NOTE: Must consider chirality--i.e., whether tw_az_vec, osse_az_vec, and tw_att_vec form a 
    RH or LH trio of vectors. Depending on the sign of their triple product, negate rot_angle 
    if a negative rotation angle is required.

    Parameters
    ----------
    tw_att_vec : ndarray
        A 3xN array representing the central look vector (attitude) of a TWINS spacecraft in 
        Cartesian SM coordinates (Obtained from CDAWeb).
    tw_az_vec : ndarray
        A 3xN array representing the azimuthal vector of TWINS, AKA the "prime meridian" vector,
        in Cartesian SM coordinates (Obtained from CDAWeb).
    debug : bool
        If True, print debug info.
    
    Returns
    -------
    rot_angle : float
        The angle (in radians) to add to an OSSE skymap array to align it with the Earth limb and 
        L-shell overlay on a plot. This angle is derived from tw_az_vec and the azimuthal vector 
        calculated from the tilt and yaw of the polar view axis.
    '''
    # Cartesian SM coordinates for the polar viewing axis vector
    pol_x, pol_y, pol_z = tw_att_vec
    if debug: print('tw pointing vector (SM):', tw_att_vec)
    if debug: print('tw azimuthal vector (SM):', tw_az_vec)

    # Calculate spherical angles for tilt (theta) and yaw (phi) from Cartesian coordinates of 
    # the s/c view axis vector.
    theta = np.arctan2(np.sqrt(pol_x**2 + pol_y**2), pol_z)
    phi = np.arctan2(pol_y, pol_x)
    if debug: print('Spherical angles:\n----------------')
    if debug: print('theta:', np.rad2deg(theta), '\nphi:  ', np.rad2deg(phi))
    
    # Add 90° to theta to get the tilt angle of the pm_osse vector
    theta_pm_osse = theta + np.pi/2
    if debug: print('OSSE p.m. vector polar angle:')
    if debug: print(f'{np.rad2deg(theta_pm_osse)=}')
    if debug: print('----------------')
    
    # Convert (theta_pm_osse, phi) to Cartesian (assuming unit vector length)
    # Cartesian SM coordinates for the azimuthal vector
    az_x = 1*np.sin(theta_pm_osse)*np.cos(phi)
    az_y = 1*np.sin(theta_pm_osse)*np.sin(phi)
    az_z = 1*np.cos(theta_pm_osse)
    if debug: print('Checking orthogonality of components (pol):', np.sqrt(pol_x**2 + pol_y**2 + pol_z**2)/np.linalg.norm(tw_att_vec))
    if debug: print('Checking orthogonality of components (az):', np.sqrt(az_x**2 + az_y**2 + az_z**2))
    osse_az_vec = (az_x, az_y, az_z)
    if debug: print('tw (OSSE) azimuthal vector (SM):', osse_az_vec)
    
    # Check orthogonality of tw_att_vec and osse_az_vec
    if debug: print('Dot product of tw_att_vec and osse_az_vec:', np.dot(tw_att_vec, osse_az_vec))
    if debug: print('Dot product of tw_att_vec and tw_az_vec:  ', np.dot(tw_att_vec, tw_az_vec))

    # Calculate angle between osse_az_vec and the real TWINS prime_meridian vector at this time
    # Angle between 2 vectors = arccos((a . b) / |a|*|b|)
    # Subtracting result from 180° before returning (see notes)
    # NOTE: Must consider chirality--i.e., whether tw_az_vec, osse_az_vec, and tw_att_vec form a RH or LH trio of vectors.
    # We may determine this based on the sign of the triple product: [a . (b x c)]. In our case: [tw_az . (osse_az x tw_att)].
    triple_product = np.dot(tw_az_vec, np.cross(osse_az_vec, tw_att_vec))
    if debug: print(f'{triple_product=}')
    if triple_product > 0:
        # Rotate OSSE image array counterclockwise
        rot_angle = np.pi - np.arccos(np.dot(osse_az_vec, tw_az_vec) / (np.linalg.norm(osse_az_vec) * np.linalg.norm(tw_az_vec)))
    else:
        # Rotate OSSE image array clockwise
        rot_angle = -(np.pi - np.arccos(np.dot(osse_az_vec, tw_az_vec) / (np.linalg.norm(osse_az_vec) * np.linalg.norm(tw_az_vec))))
    if debug: print('Angle to rotate OSSE array by to line up with overlay (deg):', np.rad2deg(rot_angle))
    return rot_angle