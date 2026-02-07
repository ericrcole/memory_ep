#!/home1/rdehaan/.conda/envs/eeg3/bin/python

def ClusterRunSpectral(param_index, cluster_path_json):
    import pandas as pd
    import numpy as np
    import xarray as xr
    import os
    import sys
    import json
    import linecache
    
    import dill, pickle
    import mne
    from ptsa.data.filters import ButterworthFilter
    from ptsa.data.filters import MorletWaveletFilter
    
    ### PARAMS ###

    # load parameters
    linecache.clearcache()  # ghost in the code...
    ps = json.loads(linecache.getline(cluster_path_json, param_index + 1))
    
    cluster_path = ps['cluster_path']
    module_path = ps['module_path']
    project_path = ps['project_path']
    log_file_name = ps['log_file_name']
    
    os.chdir(cluster_path)
    sys.path.append(module_path)
    
    # import modules not in virtual environment
    from brain_labels import MTL_labels, LTC_labels, PFC_labels, OTHER_labels, ALL_labels # all location labels
    from SWRmodule import get_bp_tal_struct, get_elec_regions,getMTLregions,\
                        Log, LogDFExceptionLine, getBadChannels, correctEEGoffset, getElectrodeRanges
    from general import superVstack, CMLReadDFRow
    HPC_labels, ENT_labels, PHC_labels = getMTLregions(MTL_labels)
    
    smokescreen = ps['smokescreen']
    
    transform = ps['transform']  # morlet, multitapers
    
    save_values = True
    # whether to z-score across events
    zscore = ps['zscore']
    
    start_time = ps['start_time']
    end_time = ps['end_time']
    buf = ps['buffer']  # to remove edge effects during wavelet convolution
    if transform == "multitapers" and buf != 0:
        print("Warning: multitapers implemented to not use buffer. Buffer being set to zero.")
        buf = 0
    filt_ranges = ps['filt_ranges']
    spec_freqs = ps['spec_freqs']
    
    event_type = ps['event_type']
    
    ###############

    recalled = []  # for storing encoding success
    list_idx = []
    item_nums = []
    repeats = []  # total repetitions
    sess_pows = []  # for storing our computed spectral powers
    sess_num = []
    sub_sess_names = []
    sub_names = []

    program_ran = False

#     try:
    with open('temp_df.p', 'rb') as f: ### change here to avoid overwrite
        temp_df = dill.load(f)
    row = temp_df[param_index]

    # get contacts for each session
    reader = CMLReadDFRow(row)
#     CMLReader(rd['subject'], rd['experiment'], rd['session'], \
#                      montage=rd['montage'], localization=rd['localization'])

    # get bipolar pairs
    sub = row.subject
    mont = int(row.montage)        
    loc = int(row.localization)
    exp = row.experiment
    session = row.session
    # get events
    evs = reader.load('task_events')
    if event_type != "all" and event_type:
        evs = evs.query('type == @event_type')
    
    if smokescreen:
        evs = evs[:48]

    pairs = reader.load('pairs')

    ## Usual spectral method
    eeg = reader.load_eeg(events=evs, rel_start=start_time-buf, rel_stop=end_time+buf, scheme=pairs)

#     import pdb; pdb.set_trace()
    eeg_ptsa = eeg.to_ptsa(recarray=True) # xarray comes out of PTSA!!
    del eeg # clear variable or will run into memory allocation errors

    # apply notch filter(s) (e.g., to remove line noise)
    for filt_range in filt_ranges:
        eeg_ptsa = ButterworthFilter(timeseries=eeg_ptsa, freq_range=filt_range, filt_type='stop', order=4).filter()

    if transform == "morlet":
        wf = MorletWaveletFilter(timeseries=eeg_ptsa, freqs=spec_freqs, width=5, output='power', cpus=2)
        # output shape: (freqs, events, elecs, time)
        pow_wavelet = wf.filter()
        del wf
        del eeg_ptsa

        # remove buffer period
        pows = pow_wavelet.isel(time = ((pow_wavelet.time>=start_time) & (pow_wavelet.time<=end_time)))
        del pow_wavelet

        pows = np.log10(pows)  # division by zero runtime errors in log10 imply taking np.log10(0). np.log10(x) for x < 0 produces "invalid value" errors

        # average power across the whole time interval
        avg_pows = pows.mean('time')
        del pows

    elif transform == "multitapers":
        from PS3module import get_multitaper_power_with_freqs
        # events already isolated with relative start/end times
        time_range = [0, end_time - start_time]

        # fdone: frequencies from multitapers
        pows, fdone = get_multitaper_power_with_freqs(eeg_ptsa, time_range, spec_freqs)
        events = eeg_ptsa.coords["event"][:]
        channel = eeg_ptsa.coords["channel"][:]

        del eeg_ptsa

        # pows: (frequency, event, channel)
        pows = np.transpose(pows, (2, 0, 1))
        pows = np.log10(pows)  # division by zero runtime errors in log10 imply taking np.log10(0). np.log10(negative values) produces "invalid value" errors

        # take mean band power around spec_freqs in (mostly, except for lowest band) non-overlapping bands symmetric around spec_freqs
        band_pows = []
        for idx in range(len(spec_freqs)):
            diff = spec_freqs[idx]/2 if idx == 0 else (spec_freqs[idx] - spec_freqs[idx - 1])/2
            band = np.array([-diff, diff]) + spec_freqs[idx]

            mask = (fdone > band[0]) & (fdone < band[1])
            band_pows.append(pows[mask].mean(axis=0).reshape(1, *pows.shape[1:]))
        del pows
        avg_pows = np.concatenate(band_pows, axis=0)
        del band_pows
        avg_pows = xr.DataArray(avg_pows, coords={'frequency': spec_freqs, 'event': events.data, 'channel': channel.data}, 
                            dims=['frequency', 'event', 'channel'])
    else:
        raise ValueError

    # check for NaNs and exclude lists containing events with NaNs (known that some events have constant voltage values on some channels, leading to zero powers for frequencies).
    # might be better to exclude channels depending on whether issues extend to a large proportion of events...

    if zscore:
        z_pows = (avg_pows-avg_pows.mean('event'))/avg_pows.std('event')
    else:
        z_pows = avg_pows
    del avg_pows

    sub_sess_names = [sub+'-'+str(session)]

    program_ran = True
    Log(f"Cluster run with params {ps} (subject {sub} session {session}, subject-session index {param_index}) successful.", log_file_name)

#     except Exception as e:
#         LogDFExceptionLine(row, e, log_file_name)
    
    if program_ran:
        # get strings for path name for save and loading cluster data
        if os.path.isdir(cluster_path) == False:
            os.mkdir(cluster_path)
        fn = os.path.join(cluster_path, 'z_power_'+exp+'_'+sub+'_'+str(session)+'_buff.p')
        dump_dict = {'sub_sess_names': sub_sess_names,
                     'experiment': exp,
                     'subject': sub,
                     'session': session,
                     'sess_pows': z_pows,
                     'params': ps,
                     'param_index': param_index,
                     'cluster_path_json': cluster_path_json
                    }
        if save_values:
            with open(fn,'wb') as f:
                pickle.dump(dump_dict, f)
                print(f"saved {fn}")
            return 0
        else:
            return dump_dict  # save_values = False used for debugging without cluster; may not function correctly if non-integer value returned to cluster
    else:
        return 1  # return error code to cluster upon failure
    

    
# run single cluster run (allows for separate jobs to be managed by qsub)
# ./parallel.sh ClusterRunSpectral.py session_idx /scratch/rdehaan/{exp_name}/data/ClusterRunSpectral_json_params.txt
if __name__ == "__main__":
    import sys
    params = int(sys.argv[1])
    cluster_path_json = sys.argv[2]
    print(params, cluster_path_json)
    out = ClusterRunSpectral(params, cluster_path_json)
    print(f'finished cluster run with parameters {params}, {cluster_path_json}!')
    