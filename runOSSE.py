'''
Main script for processing chopped GAMERA output into simulated ENA fluxes

Author
------
Joel Tibbetts (joel.tibbetts@unh.edu)

Notes:
- 
'''


# Import standard modules.
import argparse
import os

# Import supplemental modules.
import numpy as np

# Import project-specific modules.
from osse_funcs import *
from globals_osse import *

# Program description.
description = '''Process a chopped GAMERA output to produce an osse.h5 file.'''

# Default energy binning when called as a script (4.5 to 100.5 keV in steps of 4 keV).
default_energies = np.arange(4.5, 101, 4)

# Default data directory for reading and saving files.
default_dir_out = DATA_DIR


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
        '-fin', type=str, metavar='f_in',
        help='Name of input HDF5 file (chopped GAMERA output).'
    )
    parser.add_argument(
        '-fout', type=str, metavar='f_out',
        help='Name of HDF5 output_file.osse.h5 to save output to (default: %(default)s).\n\
            Default output file naming convention: "[first chunk of f_in before period, not including path].osse.h5"'
    )
    parser.add_argument(
        '-d', '-outdir', type=str, metavar='dir_out', default=default_dir_out,
        help='Directory to save output to (default: %(default)s).'
    )
    parser.add_argument(
        '-hybGeo', choices=('True', 'False'), default=True,
        help='Whether to use hybrid Ostgaard-Rairden geocorona density model or just Ostgaard alone (default: %(default)s).'
    )
    parser.add_argument(
        '-fluxContrib', '-fc', action='store_true', default=False,
        help='Save contribution of individual cells to J_ENA signal (pre-integration) alongside final J_ENA (default=%(default)s).'
    )
    parser.add_argument(
        '-bit64', action='store_true', default=False,
        help='Store HDF5 output vars as 64-bit floats instead of 32-bit (default: %(default)s).'
    )
    parser.add_argument(
        '-pos', type=str, metavar='sat_pos', default=None,
        help='Satellite position in SM coordinates (default: %(default)s).'
    )
    parser.add_argument(
        '-att', type=str, metavar='sat_att', default=None,
        help='Satellite polar pointing vector in SM coordinates (default: %(default)s).'
    )
    parser.add_argument(
        '-pm', type=str, metavar='sat_pm', default=None,
        help='Satellite azimuthal pointing vector in SM coordinates (default: %(default)s).'
    )
    return parser


def run_and_save_OSSE(energies, f_in, f_out=None, dir_out=default_dir_out, hybrid_nH=True, flux_contrib=False, bit64=False,
                      sat_pos=None, sat_att=None, sat_pm=None):
    '''
    Perform full OSSE calculation to obtain ENA flux and save results to an HDF5 file.
    Can also output several optional intermediate quantities.
    
    Parameters
    ----------
    energies : array_like, float
        Energy channels [keV] to use.
    f_in : str
        Name of GAMERA HDF5 file to read in. Typical example: "chopRTP_cone_test_N.eb3.h5".  
        Note: Must prepend with path to file if calling from a different directory.
    f_out : str, optional
        Name of HDF5 file to write to. Default naming convention: "chopRTP_cone_test_##.osse.h5".
    dir_out : str, optional
        Path under which to save output. Default: default_dir_out
    hybrid_nH : bool, optional
        Whether to use the combined geocorona neutral H density models of Ostgaard'03 and Rairden'86
        or just Ostgaard'03.
    flux_contrib : bool, optional
        Whether to save the contribution to J_ENA from each cell in the 3D grid (the pre-LOS-integration quantity).
    bit64 : bool, optional
        If true, store .h5 output vars as 64-bit floats instead of 32-bit.
    sat_pos : array_like, optional
        A 3-element vector representing the spacecraft location in SM Cartesian coordinates [RE].
    sat_att : array_like, optional
        A 3-element vector representing the spacecraft pointing vector (attitude) 
        in Cartesian SM coordinates.
    sat_pm : array_like, optional
        A 3-element vector representing the imager's azimuthal zero-vector, AKA the "prime meridian," 
        in Cartesian SM coordinates.

    Notes:
    - Excessive use of "del()" is a relic from when this code was run on a machine with limited memory.
    - Some intermediate datasets have their saving operation commented out. Uncomment to include in the .h5 output.
    '''
    if f_out == None:
        # Default output file naming convention: "[first chunk of f_in, not including path].osse.h5"
        # From f_in, trim any preceding path, then append ".osse.h5" to whatever precedes the first "." in the string.
        outstr = (f_in.split('/')[-1]).split('.')[0]
        f_out = os.path.join(dir_out, outstr + '.osse.h5')
        print(f'No output file specified. Defaulting to {f_out=}')
    else:
        # Append output file name to directory where it'll be saved.
        f_out = os.path.join(dir_out, f_out)
        print(f'Saving to {f_out=}')

    # Set bitrate for output file arrays.
    if bit64:
        bitrate = np.float64
    else:
        bitrate = np.float32
    
    with h5py.File(f_in,'r') as f_src:
        with h5py.File(f_out,'a') as f_dest:
            ### Calculate/fetch constant quantities (ones that don't vary across steps)
            
            # Cast energy as an array
            energies = np.array([energies])
            f_dest.create_dataset('/energies', data=energies)

            # Calculate the charge-exchange cross-section [cm^2] for the given energy channel(s)
            cx = get_cheb_cx(E_data=H_E_arr, cx_data=Hcx_arr, Ws=energies)
            f_dest.create_dataset('/cx', data=cx)

            # Copy over X,Y,Z datasets (corner-centered XYZ grid) (with attributes)
            f_src.copy(f_src["X"], f_dest["/"])
            f_src.copy(f_src["Y"], f_dest["/"])
            f_src.copy(f_src["Z"], f_dest["/"])

            # Build (cell-centered) XYZ grid (NOTE: no attributes)
            xx, yy, zz = calc_cellgrid(f_in)
            f_dest.create_dataset('/x_cent', data=xx)
            f_dest.create_dataset('/y_cent', data=yy)
            f_dest.create_dataset('/z_cent', data=zz)

            # Calculate L-shell for each cell center
            L_arr = calc_L_shell(xx, yy, zz)
            f_dest.create_dataset('/L', data=L_arr)
            del(L_arr)

            # Calculate magnetic latitude for each cell center (in degrees)
            mlat_arr = np.rad2deg(calc_mlat(xx, yy, zz))
            f_dest.create_dataset('/MLat', data=mlat_arr)
            
            # Define globals for grid dimensions
            Nr, Nth, Nph = get_grid_dims(f_in)
            f_dest.create_dataset('/Nr',  data=Nr)
            f_dest.create_dataset('/Nth', data=Nth)
            f_dest.create_dataset('/Nph', data=Nph)

            # Calculate LOS length (assuming all LOS are of equal length)
            los_dl = calc_los_dx(xx, yy, zz, verbose=True)
            f_dest.create_dataset('/los_dl', data=los_dl)

            # Flag indicating which geocorona nH model is used. True = hybrid (Ostgaard'03 + Rairden'86), False = Ostgaard'03 alone.
            f_dest.attrs['hybrid_nH_flag'] = hybrid_nH

            # If specified by user, embed sat_pos, sat_att, and sat_pm in this file.
            if sat_pos is not None:
                f_dest.create_dataset('/sat_pos', data=sat_pos)
            if sat_att is not None:
                f_dest.create_dataset('/sat_att', data=sat_att)
            if sat_pm is not None:
                f_dest.create_dataset('/sat_pm', data=sat_pm)
            
            # Progress bars are nice.
            # Check where we're running this from (Jupyter vs. as a script).
            import sys
            if 'ipykernel_launcher.py' in sys.argv[0]:
                from tqdm.notebook import tqdm
            else:
                from tqdm import tqdm

            ### Calculate/fetch per-Step# items
            N_steps,s_Ids = kh5.cntSteps(f_in)
            for step in tqdm(range(0,N_steps), desc=f'Saving steps'):
                stepid = '/Step#%d'%(step)

                # Create all "Step#N" groups
                f_dest.create_group(stepid)

                # Copy attributes to all "Step#N" groups
                for k in f_src[stepid].attrs.keys():
                    aStr = str(k)
                    f_dest[stepid].attrs.create(k,f_src[stepid].attrs[aStr])
                
                # Now that "Step#N" groups have been created, populate them with the datasets we want from the original .h5 file
                f_src.copy(f_src[stepid+'/D'], f_dest[stepid], name='D')
                f_src.copy(f_src[stepid+'/P'], f_dest[stepid], name='P')
            
                # Sun vector in SM coordinates
                sun_vec_sm = get_sun_vec(mjd=f_dest[stepid].attrs['MJD'])
                f_dest.create_dataset(stepid+'/sun_vec_sm', data=sun_vec_sm)

                # Calculate geocorona nH for each Step#
                nH_arr = get_nH_arr(xx, yy, zz, sun_vec_sm, hybrid_nH)
                # f_dest.create_dataset(stepid+'/nH_arr', data=nH_arr, dtype=bitrate)

                # Retrieve pressure and density for following calculations
                p = kh5.PullVar(f_in, 'P', step)
                d = kh5.PullVar(f_in, 'D', step)
                
                # Temperature in each cell
                # temps = calc_temps(p, d)
                # f_dest.create_dataset(stepid+'/T', data=temps)
                # f_dest[stepid+'/T'].attrs['Units'] = 'K'

                # Ion distribution function (velocity distribution, defined as a f(energies))
                # f_W = calc_maxwellian_w(mp, p, d, energies, temps)
                # del(temps)
                # f_dest.create_dataset(stepid+'/f_W', data=f_W, dtype=bitrate)
                # f_dest[stepid+'/f_W'].attrs['Units'] = 's^3 m^-6'
                # del(f_W)
                
                # Ion source intensity (ion flux)
                j_ion_arr = calc_Jion(mp, p, d, energies)
                # Convert units of flux from [1/(m^2 s sr J)] to [1/(cm^2 s sr keV)]
                j_ion_arr /= Jm2tokevcm2
                # f_dest.create_dataset(stepid+'/j_ion', data=j_ion_arr, dtype=bitrate)
                # f_dest[stepid+'/j_ion'].attrs['Units'] = '1/(cm^2 s sr keV)'
                del(p, d)
            
                # LOS-integrated ENA flux [1/(cm^2 s sr keV)]
                # nH_arr is only 3D, so need to copy along the energy "axis" N_energies times (once per energy channel).
                # Use a view to save some performance.
                integrand = j_ion_arr * np.broadcast_to(nH_arr[...,None], (*nH_arr.shape, energies.shape[0]))
                del(j_ion_arr)

                # Save individual cells' contributions to J_ENA pre-integration
                # NOTE: Units of j_ena_contrib will have an extra factor of [1/cm], since this is pre-LOS integration.
                if flux_contrib:
                    j_ena_contrib = integrand * cx
                    f_dest.create_dataset(stepid+'/j_ena_contrib', data=j_ena_contrib, dtype=bitrate)
                    f_dest[stepid+'/j_ena_contrib'].attrs['Units'] = '1/(cm^3 s sr keV)'
                    del(j_ena_contrib)
                
                # INTEGRATE along LOS
                # At this point, integrand has axes [r, theta, phi, energy]
                from scipy import integrate
                j_ena_integrated = integrate.trapezoid(integrand, dx=los_dl, axis=0)
                del(integrand)
                # Multiply result by cx array to get final J_ENA with units of [1/(cm^2 s sr keV)]
                j_ena_arr = np.squeeze(j_ena_integrated * cx)   # Squeeze to eliminate the vestigial (1,) dimension.
                del(j_ena_integrated)

                # Save final J_ENA array
                f_dest.create_dataset(stepid+'/j_ena', data=j_ena_arr, dtype=bitrate)
                f_dest[stepid+'/j_ena'].attrs['Units'] = '1/(cm^2 s sr keV)'
                del(j_ena_arr)

            f_src.close()
            f_dest.close()
    return


if __name__ == "__main__":
    '''Process a chopped GAMERA file to compute simulated ENA fluxes, and save the result to an HDF file.'''

    # Set up the command-line parser.
    parser = create_command_line_parser()

    # Parse the command-line arguments.
    args = parser.parse_args()
    bit64 = args.bit64
    f_in = args.fin
    f_out = args.fout
    dir_out = args.d
    hybrid_nH = args.hybGeo
    do_contrib = args.fluxContrib
    sat_pos = args.pos
    sat_att = args.att
    sat_pm = args.pm
    
    # Use default energy binning if running this as a script.
    energies = default_energies

    # Do the thing!
    run_and_save_OSSE(energies, f_in, f_out, dir_out, hybrid_nH, flux_contrib=do_contrib, bit64=bit64, 
                      sat_pos=sat_pos, sat_att=sat_att, sat_pm=sat_pm)
    print(f'Saved file for {f_in} to directory {dir_out}')
    