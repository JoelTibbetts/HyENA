'''
Routines for handling timesteps from MAGE (specifically, GAMERA) HDF5 files.

Author
------
Joel Tibbetts (joel.tibbetts@unh.edu)

This group of functions was created to handle older MAGE files* which have the occasional near-duplicate timestep in their time series.
(*Ex: 2013 St Patrick's Day storm, oct res run)
These duplicate steps presented a problem when iteratively looping over a MAGE run's timeline in part or in full, 
as subsequent "stp#X" indices would sometimes refer to the same UTC (usually plus some number of milliseconds), 
causing simple loop-based iteration to produce the wrong plot (or return the wrong MAGE data) for a given loop index, 
manifesting as "skipped/dropped" or "duplicate" steps.
'''

# Standard modules
import os
import csv
import pandas as pd
from datetime import timedelta

# Kaipy modules
import kaipy.kaiH5 as kh5
import kaipy.kaiTools as ktools

# Supplementary modules
from osse_funcs import getMJD


def remove_duplicate_ts(dt_list, time_delta_seconds=2):
    '''
    Return a pair of lists containing:
    - All non-duplicate timesteps from a list of MAGE datetimes.
    - The original indices (steps) from the MAGE timeline of the non-duplicate entries.
    
    Note: For all duplicate timesteps within some delta of each other, we remove the second of each pair.
    Note: Assumes that dt_list is pre-sorted.

    NOTE: Edge case: This may break if the first index in dt_list is itself a duplicate of some index preceding it.
    - This can be avoided by only applying this function to _full_ MAGE timelines.
    '''   
    duplelessDts = []   # Results array with duplicate-less times.
    noDupeIs = []       # Results array with the original indices of these non-dupe times.
    skip_next = False

    for i in range(len(dt_list)):
        if skip_next:
            skip_next = False
            continue
        
        current_dt = dt_list[i]
        # Make sure that we're not past the end of the array.
        if i < len(dt_list) - 1:
            next_dt = dt_list[i+1]
            time_diff = abs(next_dt - current_dt)

            if time_diff <= timedelta(seconds=time_delta_seconds):
                # If this pair of steps is within the specified margin of each other, treat them as duplicates.
                # ==> Keep the first item and skip the second one.
                duplelessDts.append(current_dt)
                noDupeIs.append(i)
                skip_next = True
            
            else:
                # If the current and next items aren't close enough, then they aren't a duplicate pair.
                # ==> Keep the first item but don't skip the next one.
                duplelessDts.append(current_dt)
                noDupeIs.append(i)
                # skip_next = False   # I think this is redundant.
        
        else:
            # Remember to add the final item if it doesn't belong to a skipped pair
            duplelessDts.append(current_dt)
            noDupeIs.append(i)
    
    return noDupeIs, duplelessDts


def osse2MageStep_list(o_fin: str, m_fin: str, oStp: int, timeline_fin: str = 'msphere_timeline.csv'):
    '''
    Given an OSSE file and a MAGE file (both .h5), along with a step# from the OSSE file,
    get the corresponding step# for the same time in the MAGE file and a list of non-duplicate steps 
    from the MAGE file that can be used when iterating over MAGE steps in a loop.
    If a pre-existing .csv file with a timeline of safe MAGE steps cannot be found, warns user and produces one.
    Based on osse2MageStep(), but designed to handle older MAGE files which occasionally have duplicate timesteps.

    Args:
        o_fin: The OSSE .h5 file.
        m_fin: The MAGE .h5 file.
        oStp: The step # from o_fin to find the corresponding step # of in m_fin.
        timeline_fin (optional): Name of a CSV file (assumed to be in the same directory as m_fin) containing two columns: 
        "good_steps" (int) and "good_dts" (datetime), which together comprise a timeline of "safe" MAGE steps (without duplicates) 
        and their associated datetimes.

    Returns:
        mStp (int): MAGE step corresponding to the same time as oStp.
        mStp_index (int): Index (NOTE: index, not step) of the MAGE step which corresponds to the same time as oStp.
        mage_steps (list): List of safe (non-duplicate) MAGE steps.
    
    How this is meant to be used:
        Because some successive steps in the MAGE timeline refer to duplicate times (for older files), 
        a plot-making loop should find the *INDEX* of the first MAGE step corresponding to oStp's time (mStp_index), 
        and iterate over the mage_steps list starting at mStp_index.

    NOTE: Distinguishing between "index/indices" and "step/steps" here to mean the following:
        - Index: Value meant to index the full MAGE timeline list.
        - Step: A specific MAGE step # that refers to a unique moment in the run.
    
    NOTE: Handle the MAGE "s0" offset in this routine (when saving a fresh "msphere_timeline.csv" file).
        Why and how we do this:
        - Need to obtain s0 of the MAGE run since any step #s obtained from a MAGE run via kh5.getTs() or kh5.MageStep() 
        will be short of the step# you would want to use for requesting a specific plot by an amount "s0."
        - In other words, using kh5.MageStep(some_datetime, mage_file) will return a step# that is s0 steps *behind* the actual step# you'd need 
        for plotting a plot for "some_datetime." This is because the first step of the run is really s0, which is not always 0.
        - Example: Step returned by kh5.MageStep(datetime=07:18:00) --> (276) is s0=22 steps behind 07:18:00.
            ==> The actual data for t=07:18:00 can be found at step=(276+s0)=298.
        - Generally: `plot_nstep2use = MageStep_nstep + gsph.s0`
    
    NOTE: 
        KEY DIFFERENCE FROM osse2MageStep(): 
            osse2MageStep() returns the MAGE *step* for oStp, but osse2MageStep_list() also returns the *index* of where that step can be found 
            in the mage_steps list. Here, "mStp" is the actual step# that can be used for summoning MAGE data (equivalent to the output of osse2MageStep()). 
            TL;DR: mStp = mage_steps[mStp_index].
    '''
    # Search for msphere_timeline.csv in same directory as m_fin.
    mage_dir = m_fin.rsplit('/', 1)[0]   # Get the path of m_fin
    csv_path = os.path.join(mage_dir, timeline_fin)
    
    if os.path.isfile(csv_path):
        # Read in the safe timeline and find the closest step to oStp.
        print(f'Timeline file {timeline_fin} found at {csv_path}. Obtaining index of MAGE step closest to oStp.')
    else:
        # Warn user and build "msphere_timeline.csv" here.
        print(f'Warning: No timeline file found in {mage_dir}. Creating timeline file without duplicate steps: {timeline_fin}')

        # Make the file via remove_duplicate_ts()
        mage_mjds = kh5.getTs(m_fin, aID='MJD')
        mage_dts = ktools.MJD2UT(mage_mjds)
        good_mage_steps, good_dts = remove_duplicate_ts(mage_dts, time_delta_seconds=2)
        
        # Obtain s0 offset for the MAGE run, and add it to every step.
        nStps, sids = kh5.cntSteps(m_fin)   # This is the only way to get s0 from a msphere_.h5 file name (without opening a whole gamsph pipe)
        s0 = sids[0]
        good_mage_steps = [stp+s0 for stp in good_mage_steps]   # Add s0 offset to every step
        
        # Bundle steps and datetimes together for saving to file.
        timeline_tuples = zip(good_mage_steps, good_dts)
        
        # Column headers
        fields = ['good_steps', 'good_dts']
        with open(os.path.join(mage_dir, 'msphere_timeline.csv'), 'w') as out:
            csv_out=csv.writer(out)
            csv_out.writerow(fields)
            csv_out.writerows(timeline_tuples)

        # Update csv_path to point to the newly-created msphere_timeline.csv.
        csv_path = os.path.join(mage_dir, 'msphere_timeline.csv')
        
    # Get the OSSE datetime for oStp for comparison.
    o_mjd = getMJD(o_fin, oStp)
    o_dt = ktools.MJD2UT(o_mjd)

    # Get lists of MAGE steps and non-duplicate datetimes from file.
    timeline_df = pd.read_csv(csv_path)
    mage_steps = timeline_df['good_steps'].to_list()
    mage_dts = pd.to_datetime(timeline_df['good_dts'], format='mixed')
    mage_dts = [ts.to_pydatetime() for ts in mage_dts]      # Convert from pandas timestamp format to datetime.datetime

    # Find the index of the closest datetime to o_dt in the list and the actual step#.
    mStp_index = kh5.LocDT(mage_dts, o_dt)
    mStp = mage_steps[mStp_index]
    print(f'For {oStp=}, {mStp_index=}, {mage_steps[mStp_index]=} @ {mage_dts[mStp_index]}')
    
    return mStp, mStp_index, mage_steps


def osse2MageStep(o_fin, m_fin, oStp):
    '''
    Given an OSSE file and a MAGE file (both .h5), along with a step# from the OSSE file,
    get the corresponding step# for the same time in the MAGE file.

    NOTE: In theory, this works correctly (albeit often slowly), but *can* run afoul of the duplicate/dropped 
    MAGE steps issue if m_fin contains duplicate timesteps (see description of osse2MageStep_list()).

    Args:
        o_fin: The OSSE .h5 file.
        m_fin: The MAGE .h5 file.
        oStp: The step # from o_fin to find the corresponding step # of in m_fin.
    
    Returns:
        mStp: The step # in the MAGE file corresponding to the same time.
    '''
    # NOTE: Need to add s0 to result so that mStp corresponds to the right time.
    '''
    Steps:
    - From o_fin, get MJD at oStp
    - Convert MJD to datetime
    - Use MageStep(m_fin) to get the closest step from m_fin
    - Get s0, add to result before returning to account for s0 offset.
    '''
    print('OSSE:')
    o_mjd = kh5.getTs(o_fin, aID='MJD')[oStp]   # Get MJD from OSSE file at oStp
    o_dt = ktools.MJD2UT(o_mjd)                 # Convert to datetime.datetime
    print('MAGE:')
    nStps, sids = kh5.cntSteps(m_fin)   # This is the only way to get s0 from a msphere_.h5 file name (without opening a whole gamsph pipe)
    s0 = sids[0]
    mStp = kh5.MageStep(o_dt, m_fin) + s0       # Account for s0 offset to get desired step
    return(mStp)
