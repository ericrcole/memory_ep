#!/home1/ercole/.conda/envs/environmentname/bin/python
#ClusterRunEPBP_json_params.txt
def ClusterRunEPBP(param_index, cluster_path_json):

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

    from scipy.stats import ttest_ind
    import math
    
    from cmlreaders import CMLReader
#     print('CML readers version:')
#     print(cmlreaders.__version__)
    
    verbose = False
    shifted = False
    ### PARAMS ###
    freq_sel = 10.0  #stimulation frequency for evoked potentials
    freq_bp = 200.0  #stimulation frequency for computing bandpowers

    #parameters for bandpower computation
    HFAfreqs = np.logspace(np.log10(4.5),np.log10(100),30)[18:] # values Uma used (12 from 30:100)
    n_cycles = HFAfreqs/2
    TBW = 2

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
    from general import superVstack, CMLReadDFRow, multi_label_select
    from PS3module_modified import get_multitaper_power_with_freqs, get_multitaper_power, find_sat_events, artifactExclusion
    from EPmodule import segment_ep_fs, ep_index, ep_index_filt_sd, ep_index_corr, ep_index_corr_sd, ep_index_filt, find_chan_nums_pairs, segment_ep_not500, get_wm_dists_v2, get_elec_regions_v2, get_offsets_10Hz, segment_eeg_10Hz, remove_sp_exp_decays, shift_eeg_10Hz, fit_exp_linear, remove_sp_exp_decays
    import warnings
    import time
    from data_util import ptsa_to_mne
    import mne
    
    import mne_connectivity
    from connectivity_util import countdown_to_resting, get_resting_state_connectivity

    HPC_labels, ENT_labels, PHC_labels = getMTLregions(MTL_labels)

    smokescreen = ps['smokescreen']

    transform = ps['transform']  # morlet, multitapers

    save_values = True
    save_means = True
    compute_fcpre = False
    
    # whether to z-score across events
    zscore = ps['zscore']

    start_time_pre = ps['start_time_pre']
    end_time_pre = ps['end_time_pre']
    start_time_post = ps['start_time_post']
    end_time_post = ps['end_time_post']

    buf = ps['buffer']  # to remove edge effects during wavelet convolution
    if transform == "multitapers" and buf != 0:
        print("Warning: multitapers implemented to not use buffer. Buffer being set to zero.")
        buf = 0
    filt_ranges = ps['filt_ranges']
    spec_freqs = ps['spec_freqs']

    event_type = ps['event_type']
    
    save_sp = ps['save_sp']

    ###############

    recalled = []  # for storing encoding success
    list_idx = []
    item_nums = []
    repeats = []  # total repetitions
    sess_pows = []  # for storing our computed spectral powers
    sess_num = []
    sub_sess_names = []
    sub_names = []

    program_ran = True

    #     try:
    
    with open('temp_df.p', 'rb') as f: ### change here to avoid overwrite
        temp_df = dill.load(f)
    
    row = temp_df[param_index]
    
    # get contacts for each session
    ###reader = CMLReadDFRow(row) #original line
    rd = row._asdict()
    reader = CMLReader(subject=rd['subject'], experiment=rd['experiment'], session=rd['session'], 
                         montage=rd['montage'], localization=rd['localization'])

    # get bipolar pairs
    sub = row.subject
    mont = int(row.montage)        
    loc = int(row.localization)
    exp = row.experiment
    session = row.session
    
    print('Starting ' + sub + '-'+exp + '-' + str(session) + '...')
    
    # get events
    evs = reader.load('task_events')
    evs = evs[2:-2]
    #evs = evs[:-1] #new addition to account for event at boundaries of EEG
    evs_all = evs
    if event_type != "all" and event_type:
        if isinstance(event_type, list):
            evs = multi_label_select(evs, "type", event_type)
        else:
            assert isinstance(event_type, str)
            evs = evs.query('type == @event_type')
    
    
    
    if smokescreen:
        evs = evs[:48]

    stim_param = evs['stim_params'][:]
    
    try:
        localization = reader.load('localization')
    except:
        localization = []

    pairs = reader.load('pairs')
    contacts = reader.load('contacts')

    try:
        electrode_categories = reader.load('electrode_categories')
        ec_exist = True
    except:
        print('No electrode categories')
        elecrode_categories = []
        ec_exist = False

    trials_sel_log = np.zeros(len(stim_param))
    trials_sel_int = []
    trials_bp_int = []
    trials_sel_high = []

    # get amplitudes and frequencies for all stim-on trials; get max amplitude
    amp_vals = []
    freq_vals = []
    for k in np.arange(len(trials_sel_log)):
        if (evs['type'].iloc[k] == 'STIM_ON'):
            amp_vals.append(stim_param.iloc[k][0]['amplitude'])
            freq_vals.append(stim_param.iloc[k][0]['pulse_freq'])
            param_temp = stim_param.iloc[k][0]
    amp_sel = np.max(np.array(amp_vals))
    freqs_unique = np.unique(np.array(freq_vals))

    if (not (np.any(freqs_unique == freq_sel)) or not (np.any(freqs_unique == freq_bp))):
        print(sub + '-' + str(session) +': No low-frequency parameters')
        return 1
    ## Usual spectral method

    ###collecting contact region labels;
        # TO DO: doesn't use the full hierarchy from John's code because PS2 subjects don't have localization.json
        # create equivalent function in EP module instead
    loc_string = 'wb.region'

    cathode = param_temp['cathode_number']
    anode = param_temp['anode_number']
    
    contact_inds1 = pairs['contact_1']
    contact_inds2 = pairs['contact_2']

    for k2 in np.arange(0,len(contacts)):
        if cathode == contacts['contact'][k2]:
            cathode = k2
            cathode_tag = contacts['label'][cathode]
        if anode == contacts['contact'][k2]:
            anode = k2
            anode_tag = contacts['label'][anode]
            
    stim_inds = np.logical_or(pairs.label.str.contains(cathode_tag),pairs.label.str.contains(anode_tag))
    
    q = np.logical_and(pairs.label.str.contains(cathode_tag),pairs.label.str.contains(anode_tag))
    try:
        stim_pair_ind = np.where(q)[0][0]
    except:
        stim_pair_ind = np.where(q)[0]
            
    labels_pairs = get_elec_regions_v2(localization, pairs, 'pairs')
    labels_contacts = get_elec_regions_v2(localization, contacts, 'contacts')

#     if 'avg.x' in contacts:
#                 temp_coord = np.append(contacts.iloc[channel]['avg.x'],np.append(contacts.iloc[channel]['avg.y'],contacts.iloc[channel]['avg.z']))
#             elif 'ind.x' in contacts:
#                 temp_coord = np.append(contacts.iloc[channel]['ind.x'],np.append(contacts.iloc[channel]['ind.y'],contacts.iloc[channel]['ind.z']))
#             else:
#                 temp_coord = np.empty(3); temp_coord[:] = np.nan
#             contact_array.append(temp_coord)

    pair_labels = labels_pairs[0]
    pair_label_types = labels_pairs[1]
    
    contact_labels = labels_contacts[0]
    contact_label_types = labels_contacts[1]
    
    if 'ind.x' in contacts:
        cathode_mni = np.array([contacts['ind.x'][cathode],contacts['ind.y'][cathode],contacts['ind.z'][cathode]])
        anode_mni = np.array([contacts['ind.x'][anode],contacts['ind.y'][anode],contacts['ind.z'][anode]])
    elif 'avg.x' in contacts:
        cathode_mni = np.array([contacts['avg.x'][cathode],contacts['avg.y'][cathode],contacts['avg.z'][cathode]])
        anode_mni = np.array([contacts['avg.x'][anode],contacts['avg.y'][anode],contacts['avg.z'][anode]])
    
        

#     for k2 in np.arange(0,len(labels_temp)):
#         if ('wb.region' in pairs.keys()) and (not pd.isnull(labels_temp[k2])):
#             labels_temp[k2] = pairs['wb.region'].iloc[k2]
#             label_types.append('wb.region')
#         else:
#             labels_temp[k2] = pairs['avg.region'].iloc[k2]
#             label_types.append('avg.region')

     
    if 'ind.x' in pairs:
        mni_x = pairs['ind.x']
        mni_y = pairs['ind.y']
        mni_z = pairs['ind.z']  
    elif 'avg.x' in pairs:
        mni_x = pairs['avg.x']
        mni_y = pairs['avg.y']
        mni_z = pairs['avg.z']  

    
    cathode_label = contact_labels[cathode]
    anode_label = contact_labels[anode]    
    
    print('Cathode: ' + str(contact_labels[cathode]))
    print('Anode: ' + str(contact_labels[anode])) 
    
    trials_sp = []
    if save_sp:
        event_type_sp = 'STIM_SINGLE_PULSE'
        if 'STIM_SINGLE_PULSE' in evs_all['type'].unique():
            event_type = 'single_pulse'
            has_sp = 'True'
            amps_sp = []
            evs_sp = evs_all.query('type == @event_type_sp')
            print('Got here 1')
            eeg_sp = reader.load_eeg(events = evs_sp,rel_start = 0, rel_stop = 500)
            eeg_sp = eeg_sp.data
            trials_sp = np.array(evs_sp.index.tolist())
                                 
            for param in evs_sp.iterrows():
                amps_sp.append((param[1]['stim_params'][0]['amplitude']))
            amps_sp = np.array(amps_sp)
        else:
            event_type = '10Hz'
            has_sp = 'False'
            evs_sp = []
            amps_sp = []
            eeg_sp = []
            trials_sp = []
    
    print('No. BP events: ' + str(len(evs)))
    eeg = reader.load_eeg(events=evs, rel_start=start_time_pre-buf, rel_stop=end_time_pre+buf, scheme=pairs)
    fs = eeg.samplerate
    eeg_ptsa = eeg.to_ptsa(recarray=True) # xarray comes out of PTSA!!
    del eeg # clear variable or will run into memory allocation errors

    # apply notch filter(s) (e.g., to remove line noise)
    for filt_range in filt_ranges:
        eeg_ptsa = ButterworthFilter(freq_range=filt_range, filt_type='stop', order=4).filter(eeg_ptsa)


    if (transform == "multitapers") and ps['compute_pre']:

        # events already isolated with relative start/end times
        time_range = [0, end_time_pre - start_time_pre]

        # fdone: frequencies from multitapers
        pows, fdone = get_multitaper_power_with_freqs(eeg_ptsa, time_range, spec_freqs)

        theta_pre,freqs_theta = get_multitaper_power(eeg_ptsa, time=time_range,freqs = np.array([4, 10])) 
        hfa_pre, freqs_hfa = get_multitaper_power(eeg_ptsa, time=time_range,freqs = np.array([30, 100])) 

        events = eeg_ptsa.coords["event"][:]
        channel = eeg_ptsa.coords["channel"][:]

        # pows: (frequency, event, channel)
        pows = np.transpose(pows, (2, 0, 1))
        pows = np.log10(pows)  # division by zero runtime errors in log10 imply taking np.log10(0). np.log10(negative values) produces "invalid value" errors

        # take mean band power between consecutive spec_freqs
        band_pows = []
        spec_freqs.sort()
        for idx in range(len(spec_freqs) - 1):
            mask = (fdone > spec_freqs[idx]) & (fdone < spec_freqs[idx+1])
            band_pows.append(pows[mask].mean(axis=0).reshape(1, *pows.shape[1:]))
        del pows
        avg_pows = np.concatenate(band_pows, axis=0)
        del band_pows
        clpows_pre = xr.DataArray(avg_pows, coords={'frequency': spec_freqs[:-1], 'event': events.data, 'channel': channel.data}, 
                            dims=['frequency', 'event', 'channel'])
    else:
        raise ValueError
        
    # sess_eeg = eeg_pre.resample(sample_rate).to_mne()
    # sess_conn = get_resting_state_connectivity(sess_eeg, sample_rate)
    
    # del sess_eeg
        
    eeg_pre = eeg_ptsa  #save pre-stim eeg for channel exclusion criteria
    
    del eeg_ptsa
    eeg = reader.load_eeg(events=evs, rel_start=start_time_post, rel_stop=end_time_post, scheme=pairs)
    fs = eeg.samplerate
    eeg_ptsa = eeg.to_ptsa(recarray=True) # xarray comes out of PTSA!!
    del eeg # clear variable or will run into memory allocation errors

    # apply notch filter(s) (e.g., to remove line noise)
    for filt_range in filt_ranges:
        eeg_ptsa = ButterworthFilter(freq_range=[58.,62.], filt_type='stop', order=4).filter(eeg_ptsa)

    if (transform == "multitapers") and ps['compute_post']:

        # events already isolated with relative start/end times
        time_range = [0, np.abs(end_time_post - start_time_post)]

        # fdone: frequencies from multitapers
        pows, fdone = get_multitaper_power_with_freqs(eeg_ptsa, time_range, spec_freqs)

        theta_post,freqs_theta = get_multitaper_power(eeg_ptsa, time=time_range,freqs = np.array([4, 10])) 
        hfa_post, freqs_pre = get_multitaper_power(eeg_ptsa, time=time_range,freqs = np.array([30, 100])) 

        events = eeg_ptsa.coords["event"][:]
        channel = eeg_ptsa.coords["channel"][:]

        # pows: (frequency, event, channel)
        pows = np.transpose(pows, (2, 0, 1))
        pows = np.log10(pows)  # division by zero runtime errors in log10 imply taking np.log10(0). np.log10(negative values) produces "invalid value" errors

        # take mean band power between consecutive spec_freqs
        band_pows = []
        spec_freqs.sort()
        for idx in range(len(spec_freqs) - 1):
            mask = (fdone > spec_freqs[idx]) & (fdone < spec_freqs[idx+1])
            band_pows.append(pows[mask].mean(axis=0).reshape(1, *pows.shape[1:]))
        del pows
        avg_pows = np.concatenate(band_pows, axis=0)
        del band_pows
        clpows_post = xr.DataArray(avg_pows, coords={'frequency': spec_freqs[:-1], 'event': events.data, 'channel': channel.data}, 
                            dims=['frequency', 'event', 'channel'])
    else:
        raise ValueError
    
    acceptable_saturations = 9 # more than this # of 0s flagged. 
    sat_events = find_sat_events(eeg_ptsa, acceptable_saturations)
    theta_post[sat_events] = np.nan
    theta_pre[sat_events] = np.nan
    hfa_post[sat_events] = np.nan
    hfa_pre[sat_events] = np.nan # .T?
    
    if verbose:
        display('HFA pow shape:')
        display(np.shape(hfa_pre))
    
    # post-stim artifact exclusion based on pre-post shifts in mean or variance of raw EEG (Solomon et al., 2018)
    # note: hard-coded pre/post intervals of -950:-50 ms relative to stim onset and 50:950 ms relative to offset
    art_pvals, art_lev_pvals = artifactExclusion(eeg_pre, eeg_ptsa)
    bad_tags = electrode_categories['bad_channel'][:]
    # exclude pairs containing stim contacts
    
    stim_tag = cathode_tag + '-' + anode_tag
    
    bad_tags.append(cathode_tag)
    bad_tags.append(anode_tag)
    chan_exclude = np.logical_or(art_pvals<0.01, art_lev_pvals<0.01)
    for exclude_ind in np.arange(len(pairs)):
        for tagtemp in bad_tags:
            if tagtemp in pairs.iloc[exclude_ind]['label']:
                chan_exclude[exclude_ind] = True
                
    # mono-contacts to exclude across all events
    exclude_elecs = set()
    # pairs to exclude across all events
    exclude_pairs = list(pairs.label[chan_exclude])

    # TODO: need to combine excluded contacts across PS/LS sessions 
    # or to separately compute delta-classifier metrics for different sessions?

    # compute classifier deltas
    clf_deltas = []   #need to initialize as empty if no classifier file

    exclude_pair_clfs = dict()
    exclude_pair_AUCs = dict()
    # compute classifier deltas
    clf_deltas = []   # need to initialize as empty if no classifier file
    exclude_pair_clfs = []
    clf_pre = []
    clf_post = []
    
    ps["compute_clf_delta"] = False
    if ps["compute_clf_delta"]:
        model_file = ps["classifier_file"]
        with open(model_file, 'rb') as f: clf_results = pickle.load(f)
        print(f"Computing classifier deltas. Loading {model_file}")
        if sub in clf_results:
            clf_results = clf_results[sub]


            # retrain classifier to exclude stim contacts and any bad contacts

            # label each stim event by tuple of all (potentially multiple) stim pairs active during the event
            def get_stim_event_label(ev):
                return tuple((set([p["anode_label"], p["cathode_label"]]) for p in ev["stim_params"]))

            # get stim contacts for an event
            from functools import reduce
            def get_stim_elecs(stim_label):
                return reduce(set.union, stim_label)

            # get unique sets of stimulation contact(s) in each session
            stim_labels = [get_stim_event_label(ev) for _, ev in evs.iterrows()]
            unique_stim_labels = []
            for stim_label in stim_labels:
                if stim_label not in unique_stim_labels:
                    unique_stim_labels.append(stim_label)

            split_pairs = [p["label"].split("-") for _, p in pairs.iterrows()]

            from sklearn.base import clone
            exclude_pair_clfs = dict()
            y = clf_results["y"]
            total_exclude_elecs = exclude_elecs
            for stim_label in unique_stim_labels:
                stim_elecs = get_stim_elecs(stim_label)
                # for excluding all stimulation contacts for a session 
                # this way all events have same classifier and artifacts could potentially hang over longer than a single event
                total_exclude_elecs = total_exclude_elecs.union(stim_elecs)

                # for excluding only stimulation contacts for a given event
    #             total_exclude_elecs = stim_elecs.union(exclude_elecs)
    #             exclude_pairs = list()
    #             for pair in split_pairs:
    #                 for exclude_elec in total_exclude_elecs:
    #                     if exclude_elec in pair:
    #                         # include pair in both orders
    #                         exclude_pairs.append("-".join([pair[0], pair[1]]))
    #                         exclude_pairs.append("-".join([pair[1], pair[0]]))

    #             X = clf_results["X"].unstack("feature").drop_sel(channel=exclude_pairs, errors="ignore").stack(feature=["frequency", "channel"])
    #             clf = clone(clf_results["classifier"])
    #             clf.fit(X, y)
    #             exclude_pair_clfs[stim_label] = clf

            for pair in split_pairs:
                for exclude_elec in total_exclude_elecs:
                    if exclude_elec in pair:
                        # include pair in both orders
                        exclude_pairs.append("-".join([pair[0], pair[1]]))
                        exclude_pairs.append("-".join([pair[1], pair[0]]))
            exclude_pairs = list(set(exclude_pairs))

            X = clf_results["X"].unstack("feature").drop_sel(channel=exclude_pairs, errors="ignore").stack(feature=["frequency", "channel"])
            clf = clone(clf_results["classifier"])
            clf.fit(X, y)
            exclude_pair_clfs["all"] = clf  # exclude all channels
            
            # evaluate retrained classifier
            exclude_pair_AUCs['all'] = "NOT IMPLEMENTED"

            # z-score parameter search spectral features across session
            clpows_pre_zscored = (clpows_pre - clpows_pre.mean("event"))/clpows_pre.std("event")
            clpows_post_zscored = (clpows_post - clpows_post.mean("event"))/clpows_post.std("event")
            clpows_pre_zscored = clpows_pre_zscored.transpose("event", ...).stack(feature=["frequency", "channel"])
            clpows_post_zscored = clpows_post_zscored.transpose("event", ...).stack(feature=["frequency", "channel"])

            # compute delta-classifier metrics with retrained classifiers
            # exclude channels and reshape
            clpows_pre_ev = clpows_pre_zscored.unstack("feature").drop_sel(channel=exclude_pairs, errors="ignore").stack(feature=["frequency", "channel"])
            clpows_post_ev = clpows_post_zscored.unstack("feature").drop_sel(channel=exclude_pairs, errors="ignore").stack(feature=["frequency", "channel"])

            # check that coordinates are the same between classifier and pre-stim/post-stim features; will catch changes in montage and/or frequency shifts
            match_dims = True
            for dim in X.coords:
                if dim != "event":
                    match_dims = match_dims and np.array_equal(np.array(X.coords[dim]), np.array(clpows_pre_ev.coords[dim])) and\
                    np.array_equal(np.array(X.coords[dim]), np.array(clpows_post_ev.coords[dim]))
                    
            if not match_dims:
                message = f"Warning: Subject: {sub}: Classifier-delta: features used to train classifier do not match features for stim experiment; potentially due to mismatch between montage/localization, for which no delta-classifier metrics are available."
                Log(message, log_file_name)
            else:
                clf_pre = clf.predict_proba(clpows_pre_ev)[:, 0]
                clf_post = clf.predict_proba(clpows_post_ev)[:, 0]
                clf_deltas = clf_post - clf_pre
                print('Done computing classifier deltas')
            
            # for computing deltas with event-specific stim contacts dropped
        #         for idx, (_, ev) in enumerate(evs.iterrows()):  # can't seem to index into xarray using the recarrays that cml.reader spits out for the EEG 'event' coordinate
        #             clpows_pre_ev = clpows_pre_zscored.isel([idx])
        #             clpows_post_ev = clpows_post_zscored.isel([idx])
        #             # check that events line up
        # #                 can just check event index if needed
        #             assert pd.Series(as_dict(clpows_pre_ev.coords[0].data)) == ev
        #             assert np.all(clpows_pre_ev.coords["event"] == clpows_post_ev.coords["event"]).item()

        #             # exclude channels and reshape
        #             clpows_pre_ev = clpows_pre_ev.unstack("feature").drop_sel(channel=excluded_contacts).stack(feature=["frequency", "channel"])
        #             clpows_post_ev = clpows_post_ev.unstack("feature").drop_sel(channel=excluded_contacts).stack(feature=["frequency", "channel"])

        # #             clf = exclude_pair_clfs[get_stim_event_label(ev)]
        #             clf_pre = clf.predict_proba(clpows_pre_ev)[0, 0]
        #             clf_post = clf.predict_proba(clpows_post_ev)[0, 0]
        #             clf_deltas.append(clf_post - clf_pre)

    if event_type == 'single_pulse':
        t_start = -50 #time before stimulation start to plot
        t_end = 100    #time after start of stimulation to end plot (duration is 500 ms)
        # try -50, 100 for single pulse; 0, 500 for 10 Hz
        if shifted:
            t_start = -200
            t_end = -50
    else:
        t_start = 0
        t_end = 550
        if shifted:
            t_start = -600
            t_end = -50
        
    amp_type = 'max'  #max = pick max amplitude; 'sweep' = show plots of all amplitudes
                        #'avg' or anything else, average across amplitudes in plots
    amp_closest = 1000 #if 'closest': pick amplitude closest to this value for each exp
    #filtering settings
    notch = False     #set as True to remove 60 Hz line noise
    bandpass = False   #set as True to bandpass filter in range of stim frequency to clear most noise
    highpass = True    #use highpass filter to remove DC offset
    
    subtract_exp = True
    reject_artifacts = True
    
    amps_bp = []
    freqs_bp = []
    bp_inds = []
    counter = 0
    for ev in evs.itertuples():            #display(ev.Index)
        if ev.stim_params[0]['pulse_freq'] == 200:
            amps_bp.append(ev.stim_params[0]['amplitude'])
            freqs_bp.append(ev.stim_params[0]['pulse_freq'])
            if ev.stim_params[0]['amplitude'] == amp_sel:
                bp_inds.append(counter)
        counter = counter + 1
    amps_bp = np.array(amps_bp)
    freqs_bp = np.array(freqs_bp)
    
    if event_type == 'single_pulse':
        sel_events = evs_all.query('type == "STIM_SINGLE_PULSE"')
        stim_param = sel_events['stim_params'][:]

        amps = []; freqs = []; ev_inds = []; trials_sel = []
        for ev in sel_events.itertuples():
            #display(ev.Index)
            amps.append(ev.stim_params[0]['amplitude'])
            freqs.append(ev.stim_params[0]['pulse_freq'])
            ev_inds.append(ev.Index)

        amps = np.array(amps); freqs = np.array(freqs); ev_inds = np.array(ev_inds)
        if amp_type == 'max':
            amp_max = np.max(np.unique(amps))
            
            sel_events = sel_events.iloc[amps == amp_max]
            trials_sel = np.where(amps == amp_max)
        
        amps_unique = np.unique(amps)
        
        eeg_data = reader.load_eeg(events=sel_events, rel_start=t_start, rel_stop=t_end, scheme = pairs)
        off_events = evs_all.query('type == "STIM_OFF"')
        if shifted:
            eeg_off = reader.load_eeg(events=off_events, rel_start=-50+1000, rel_stop=100+1000, scheme = pairs)
        else:
            eeg_off = reader.load_eeg(events=off_events, rel_start=t_start+1000, rel_stop=t_end+1000, scheme = pairs)
    elif event_type == '10Hz':

        sel_events = evs_all.query('type == "STIM_ON"')

        amps = []; freqs = []; ev_inds = []
        for ev in sel_events.itertuples():
            #display(ev.Index)
            amps.append(ev.stim_params[0]['amplitude'])
            freqs.append(ev.stim_params[0]['pulse_freq'])
            ev_inds.append(ev.Index)

        amps = np.array(amps); freqs = np.array(freqs); ev_inds = np.array(ev_inds)
        if amp_type == 'max':
            amp_max = np.max(np.unique(amps))
            trials_sel = np.logical_and(amps == amp_max, freqs == 10)
            sel_events = sel_events.iloc[trials_sel]
        elif amp_type == 'closest':
            arr_temp = np.unique(amps)
            amp_max = arr_temp[np.abs(arr_temp - amp_closest).argmin()]
            trials_sel = np.logical_and(amps == amp_max, freqs == 10)
            sel_events = sel_events.iloc[trials_sel]

        eeg_data = reader.load_eeg(events=sel_events, rel_start=t_start, rel_stop=t_end, scheme = pairs)

        off_events = evs_all.query('type == "STIM_OFF"')
        if shifted:
            eeg_off = reader.load_eeg(events=off_events, rel_start=0+1000, rel_stop=550+1000, scheme = pairs)
        else:
            eeg_off = reader.load_eeg(events=off_events, rel_start=t_start+1000, rel_stop=t_end+1000, scheme = pairs)
        trials_sel = np.where(trials_sel)

    #compute theta power, hfa, FC during pre-low-frequency stim events
    eeg_pre_sp = reader.load_eeg(events=sel_events, rel_start=-500, rel_stop=-50, scheme = pairs)
    #if event_type == 'single_pulse':
    time_range = [0, 450]
    eeg_pre_sp = eeg_pre_sp.to_ptsa(recarray=True)
            
    if verbose:
        display('sp eeg shape:')
        display(np.shape(eeg_pre_sp))
    theta_pre_sp,freqs_theta_sp = get_multitaper_power(eeg_pre_sp, time=time_range,freqs = np.array([4, 10])) 
    hfa_pre_sp, freqs_hfa_sp = get_multitaper_power(eeg_pre_sp, time=time_range,freqs = np.array([30, 100])) 

    fc_pre = []
    
    if compute_fcpre:
        #display(sel_events[0:1])
        #display(type(sel_events))
        for trial_ind in np.arange(0,np.shape(eeg_pre_sp)[0]):
            sess_eeg = reader.load_eeg(sel_events[trial_ind:trial_ind+1], rel_start=-500, rel_stop=-50, scheme=pairs)
            sess_eeg = sess_eeg.resample(fs).to_mne()
            #fmin = 4
            #fmax = 14

            con = mne_connectivity.spectral_connectivity_epochs(sess_eeg,
                                                     method='coh',
                                                     mode='multitaper',
                                                     sfreq=fs,
                                                     fmin=4, 
                                                     fmax=14,
                                                     faverage=True,
                                                     tmin=-0.5,
                                                     tmax = -0.05,
                                                     mt_adaptive=False,
                                                     n_jobs=1,
                                                     verbose=False)

            con = con._obj.data.reshape(sess_eeg._data.shape[1], sess_eeg._data.shape[1])
            con_symmetric = np.nansum(np.array([con, con.T]), 0)
            fc_pre.append(con_symmetric)
            #display(sess_eeg)
            #sess_eeg = eeg_pre_sp[trial_ind].resample(fs).to_mne()
            #fc_pre.append(get_resting_state_connectivity(sess_eeg, fs))
            
    if verbose:
        display('FC num. trials:')
        display(len(fc_pre))
    fs = eeg_data.samplerate
        
    eeg_data = eeg_data.to_ptsa(recarray=True)
    eeg_off = eeg_off.to_ptsa(recarray=True)
    
    # if (shifted) and (event_type == 'single_pulse'):
    #     shift_val = round(150./1000.*fs)
    #     eeg_data.shift(time=shift_val)
    # elif (shifted) and (event_type == '10Hz'):
    #     shift_val = round(550./1000.*fs)
    #     eeg_data.shift(time=shift_val)
    
    eeg_shape= np.shape(eeg_ptsa)
    num_chan = eeg_shape[1]
    
    #display(eeg_data['time'])
    
    if shifted and (event_type == 'single_pulse'):
        eeg_data = eeg_data.assign_coords(time=(eeg_data.time + 150))
        #eeg_data.assign_coords(time=("time", eeg_data['time'].data + 150))
    elif shifted and (event_type == '10Hz'):
        eeg_data = eeg_data.assign_coords(time=(eeg_data.time + 600))
        #eeg_data.assign_coords(time=("time", eeg_data['time'].data + 600))
    #display(eeg_data['time'])
        
    if bandpass:
        eeg_data = ButterworthFilter(freq_range=[1.,100.], filt_type='bandpass', order=4).filter(eeg_data)
        eeg_off = ButterworthFilter(freq_range=[1.,100.], filt_type='bandpass', order=4).filter(eeg_off)    

    if highpass:
        eeg_data = ButterworthFilter(freq_range=[1.], filt_type='highpass', order=4).filter(eeg_data)
        eeg_off = ButterworthFilter(freq_range=[1.], filt_type='highpass', order=4).filter(eeg_off) 

        eeg_data = ButterworthFilter(freq_range=[58.,62.], filt_type='stop', order=4).filter(eeg_data)
        eeg_off = ButterworthFilter(freq_range=[58.,62.], filt_type='stop', order=4).filter(eeg_off)
        
    if event_type == '10Hz':
        eeg_data, offsets_ms = shift_eeg_10Hz(eeg_data)
        eeg_segmented = segment_eeg_10Hz(eeg_data)
        
        if save_means:
            from scipy.io import savemat
            n_trials = np.shape(eeg_segmented)[0]
            ep_means = dict()
            ep_means['ep_means'] = np.array(np.mean(eeg_segmented.data,axis=0))
            ep_means['fs'] = fs
            ep_means['sp_serr'] = np.array(np.std(eeg_segmented.data,axis=0))/np.sqrt(n_trials)
            fn = os.path.join(cluster_path, exp+'_'+sub+'_'+str(session)+'_epmeans.mat')
            savemat(fn, ep_means)
            
        if subtract_exp:
            eeg_segmented, zscores, kvals = remove_sp_exp_decays(eeg_segmented,3,40,5)

        eeg_data_avg = np.mean(eeg_segmented, axis=0)
        eeg_data_sd = np.std(eeg_segmented, axis=0)
        
        eeg_off_avg = np.mean(eeg_off, axis=0)
        eeg_off_sd = np.std(eeg_off, axis=0)
    else:
        if save_means:
            from scipy.io import savemat
            n_trials = np.shape(eeg_data)[0]
            ep_means = dict()
            ep_means['ep_means'] = np.array(np.mean(eeg_data.data,axis=0))
            ep_means['fs'] = fs
            ep_means['sp_serr'] = np.array(np.std(eeg_data.data,axis=0))/np.sqrt(n_trials)
            fn = os.path.join(cluster_path, exp+'_'+sub+'_'+str(session)+'_epmeans.mat')
            savemat(fn, ep_means)
            
        if subtract_exp:
            eeg_data, zscores, kvals = remove_sp_exp_decays(eeg_data,3,40,5)
        
        eeg_data_avg = np.mean(eeg_data, axis=0)
        eeg_data_sd = np.std(eeg_data, axis=0)
        
        eeg_off_avg = np.mean(eeg_off, axis=0)
        eeg_off_sd = np.std(eeg_off, axis=0)        
    
    print('Loaded and processed EEG for EP detection')
    print('Shape (trials x channels x samples):')
    eeg_shape = np.shape(eeg_data)
    print(np.shape(eeg_data))
    
    bp_temp = []
    corr_temp = []
    epi_temp = []
    bp_temp_pre = []
    bp_temp_post = []

    ep_rms = []
    
    freqs_mne = np.arange(20, 200, 1)
    
    for ch in np.arange(0,eeg_shape[1]):
        #loop over channels
        if event_type == '10Hz':
            chan_eeg_off = eeg_off.isel(channel=[ch])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mne_eeg_off = ptsa_to_mne(chan_eeg_off)
            spec_off = mne.time_frequency.tfr_morlet(mne_eeg_off, freqs_mne, n_cycles=1)
            f_idx1 = np.where(spec_off[0].freqs>12)[0][0]
            f_idx2 = np.where(spec_off[0].freqs<200)[0][-1]
            pow_off = np.mean(np.mean(spec_off[0].data[0,f_idx1:f_idx2, :]))
            bp_temp_pre.append(pow_off)
        
        if event_type=='single_pulse':
            chan_eeg = eeg_data.isel(channel=ch)
        elif event_type == '10Hz':
            chan_eeg = eeg_segmented.isel(channel=ch)

        t_idx1 = np.where(chan_eeg['time']>8)[0][0]
        t_idx2 = np.where(chan_eeg['time']<75)[0][-1]

        corrmat = np.corrcoef(chan_eeg[:,t_idx1:t_idx2])
        #plt.imshow(corrmat,vmin = -1, vmax = 1,cmap='inferno')
        corr_temp.append(np.mean(np.mean(corrmat)))

        if event_type=='single_pulse':
            chan_eeg = eeg_data.isel(channel=[ch])
        elif event_type == '10Hz':
            chan_eeg = eeg_segmented.isel(channel=[ch])
        #chan_eeg = eeg_data.sel(channel = eeg_data['channel'][ch])
        #ax = plt.subplot(int(np.ceil(len(stim_chans)/cols)), cols, istim+1)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mne_eeg = ptsa_to_mne(chan_eeg)
        sys.stdout = open(os.devnull, 'w')
        
        spec = mne.time_frequency.tfr_morlet(mne_eeg, freqs_mne, n_cycles=1)
        
        f_idx1 = np.where(spec[0].freqs>12)[0][0]
        f_idx2 = np.where(spec[0].freqs<200)[0][-1]

        if event_type == 'single_pulse':
            t_idx1_off = np.where(chan_eeg['time']>-40)[0][0]
            t_idx2_off = np.where(chan_eeg['time']<-10)[0][-1]
            pow_off = np.mean(np.mean(spec[0].data[0,f_idx1:f_idx2, t_idx1_off:t_idx2_off]))
        #t_idx_off = (spec[0].times>-.04)*(spec[0].times<-.01)
        ep_rms_temp = []
        for tr_ind in np.arange(0,np.shape(chan_eeg)[0]):
            ep_rms_temp.append(np.sqrt(np.sum(np.square(chan_eeg[tr_ind,t_idx1:t_idx2]))))
            
        ep_rms.append(ep_rms_temp)
            ###RMS VAL
        pow_on = np.mean(np.mean(spec[0].data[0,f_idx1:f_idx2, t_idx1:t_idx2]))
        bp_temp.append(np.log10(pow_on/pow_off))
        bp_temp_post.append(pow_on)
        bp_temp_pre.append(pow_off)
        
        sys.stdout = sys.__stdout__
        epi_temp.append(bp_temp[ch]*corr_temp[ch])

    corr_temp = np.array(corr_temp)
    bp_temp = np.array(bp_temp)
    bp_temp_post = np.array(bp_temp_post)
    bp_temp_pre = np.array(bp_temp_pre)
    epi_temp = np.array(epi_temp)
    ep_rms = np.array(ep_rms)
    
    print('Done computing ep biomarkers :)')

    #####
#     contact_pvals = []
#     contact_tvals = []
#     contact_avg_cmpr = []

    theta_pvals = []
    theta_tvals = []
    theta_avg_increase = []

    hfa_pvals = []
    hfa_tvals = []
    hfa_avg_increase = []

#     ep_array = ep_inds_corr
#     ep_array_off = ep_inds_corr_off

#     amp_bp = np.array(amp_bp)
#     amp_ep = np.array(amp_ep)
#     events_ep_all = np.array(events_ep_all)
#     events_ep_max = np.array(events_ep_max)
#     events_bp_all = np.array(events_bp_all)
#     events_bp_max = np.array(events_bp_max)


#     for k1 in np.arange(0,np.shape(ep_array)[0]):
#     loopind = 0
#     stat_inds = np.array(amp_ep)==amp_sel
#     for k1 in np.arange(0,num_chan):
#         stat, p = ttest_ind(np.array(ep_array[k1])[stat_inds], np.array(ep_array_off[k1]))
#         #display(str(len(ep_array[k1])) + '-' + str(len(ep_array[k2])))
#         contact_pvals.append(p)
#         contact_tvals.append(stat)

#         if np.mean(np.array(ep_array[k1])[stat_inds]) > np.mean(np.array(ep_array_off[k1])):
#             contact_avg_cmpr.append(True)
#         else:
#             contact_avg_cmpr.append(False)
#         loopind = loopind+1
    events_bp_max = np.where(np.logical_and(amps_bp == amp_max, freqs_bp == 200))[0]
# xfmul
    for k1 in np.arange(0,num_chan):
        stat_theta, p_theta = ttest_ind(theta_pre[events_bp_max,k1], theta_post[events_bp_max,k1])
        if np.mean(theta_pre[events_bp_max,k1]) > np.mean(theta_post[events_bp_max,k1]):
            theta_avg_increase.append(True)
        else:
            theta_avg_increase.append(False)

        theta_pvals.append(p_theta)
        theta_tvals.append(stat_theta)

        stat_hfa, p_hfa = ttest_ind(hfa_pre[events_bp_max,k1], hfa_post[events_bp_max,k1])
        if np.mean(hfa_pre[events_bp_max,k1]) > np.mean(hfa_post[events_bp_max,k1]):
            hfa_avg_increase.append(True)
        else:
            hfa_avg_increase.append(False)
        hfa_pvals.append(p_hfa)
        hfa_tvals.append(stat_hfa)

    #contact_avg_cmpr = np.array(contact_avg_cmpr, dtype=bool)
    theta_avg_increase = np.array(theta_avg_increase, dtype=bool)
    hfa_avg_increase = np.array(hfa_avg_increase, dtype=bool)

    #sig_contacts = (np.logical_and(np.array(contact_pvals)<0.0005, contact_avg_cmpr))
    sig_contacts = corr_temp > 0.2
    if reject_artifacts:
        for ch in np.arange(0,num_chan):
            if (kvals[ch] < -0.15) and (np.abs(zscores[ch]) > 2.5):
                sig_contacts[ch] = False
            
    sig_theta = (np.array(theta_pvals)<0.05)
    sig_hfa = (np.array(hfa_pvals)<0.05)

    print("Number of significant contacts: " + str(sum(sig_contacts)))

    sub_sess_names = [sub+'-'+str(session)]

    chan_iis = find_chan_nums_pairs(pairs,electrode_categories,'interictal')
    chan_soz = find_chan_nums_pairs(pairs,electrode_categories,'soz')
    chan_bad = find_chan_nums_pairs(pairs,electrode_categories,'bad_channel')
    
    cathode_wmdist = get_wm_dists_v2(sub,[contacts['ind.x'][cathode]],[contacts['ind.y'][cathode]],[contacts['ind.z'][cathode]])
    anode_wmdist = get_wm_dists_v2(sub,[contacts['ind.x'][anode]],[contacts['ind.y'][anode]],[contacts['ind.z'][anode]])
    pairs_wmdist = get_wm_dists_v2(sub,pairs['ind.x'],pairs['ind.y'],pairs['ind.z'])
    
    program_ran = True
    Log(f"Cluster run with params\n{ps}\n(subject {sub} session {session}, subject-session index {param_index}) successful.", log_file_name)
    
    fn = os.path.join(cluster_path, exp+'_'+sub+'_'+str(session)+'_EPBP.p')
    print(fn)
    
    if smokescreen:
        print("Smokescreen run ran successfully through to file save-out (files not saved to prevent overwriting real data). Would have saved to:")
        print(fn)
    elif program_ran:
        # get strings for path name for save and loading cluster data
        if os.path.isdir(cluster_path) == False:
            os.mkdir(cluster_path)
        dump_dict = {'sub_sess_names': sub_sess_names,
                     'experiment': exp,'subject_ID': sub,
                     'df_row': row,
                     'n_chan': num_chan,'session': session,
                     'mni_x':mni_x, 'mni_y':mni_y, 'mni_z':mni_z,
                     'region_labels': pair_labels,'cathode_num':cathode,'anode_num':anode,
                     'cathode_label':cathode_label,'anode_label':anode_label,
                     'cathode_tag':cathode_tag, 'anode_tag':anode_tag,
                     'cathode_mni':cathode_mni, 'anode_mni':anode_mni,
                     'label_types':pair_label_types,
                     'stim_pair_ind':stim_pair_ind,
                     'stim_inds':stim_inds,
                     
                     'amp_selected': amp_max,
                     'amps_all': amps_unique,
                     'corr_features': corr_temp, 
                     'bp_features':bp_temp,'bp_post':bp_temp_post,
                     'epi_features': epi_temp,
                     'sig_contacts': sig_contacts,
                     'rms_vals': ep_rms,
   
                     'chan_soz': np.array(chan_soz), 'chan_iis': np.array(chan_iis), 
                     'chan_bad': np.array(chan_bad), 'chan_exclude': chan_exclude,
                     'clpows_pre': clpows_pre,  # pre-stim spectral features
                     'theta_pre': theta_pre,'hfa_pre': hfa_pre,
                     'clpows_post': clpows_post,  # post-stim spectral features
                     'theta_post': theta_post,'hfa_post': hfa_post,
                     'theta_pvals': np.array(theta_pvals), 'hfa_pvals':np.array(hfa_pvals),
                     'theta_tvals': np.array(theta_tvals), 'hfa_tvals':np.array(hfa_tvals),
                     'sig_theta':sig_theta,'sig_hfa':sig_hfa,
                     'amp_bp':amps, 'freqs_bp': freqs,
                     
                     'exclude_pairs': exclude_pairs,  # pairs excluded in computing classifier deltas
                     'exclude_pair_clfs': exclude_pair_clfs,  # classifier(s) trained on performance tasks (e.g. free recall)
                     'exclude_pair_AUCs': exclude_pair_AUCs,  # AUCs of retrained classifier(s)
                     'clf_pre': clf_pre,  # pre-stim predicted classifier probability
                     'clf_post': clf_post,  # post-stim predicted classifier probability
                     'clf_deltas': clf_deltas,  # pre-post delta in predicted classifier probability
                     'params': ps, 'param_index': param_index,
                     'cluster_path_json': cluster_path_json,
                     
                     'cathode_wmdist':cathode_wmdist,
                     'anode_wmdist':anode_wmdist,
                     'pairs_wmdist':pairs_wmdist,
                     'has_sp': has_sp,  #saving single pulse events
                     'eeg_sp': eeg_sp,
                     'amps_sp': amps_sp,
                     'trials_sp':trials_sp,
                     
                     'theta_pre_sp': theta_pre_sp,
                     'hfa_pre_sp': hfa_pre_sp,
                     'fc_pre': fc_pre,
                     
                     'ep_means': eeg_data_avg,
                     'ep_sd': eeg_data_sd
                    }

        if save_values:
            with open(fn,'wb') as f:
                dill.dump(dump_dict, f)
                print(f"saved {fn}")
            return 0
        else:
            return 1  # save_values = False used for debugging without cluster; may not function correctly if non-integer value returned to cluster
    else:
        return 1  # return error code to cluster upon failure
 # return error code to cluster upon failure

#         if save_values:
#             with open(fn,'wb') as f:
#                 pickle.dump(dump_dict, f)
#                 print(f"saved {fn}")
#             return 0
#         else:
#             return dump_dict  # save_values = False used for debugging without cluster; may not function correctly if non-integer value returned to cluster
#     else:
#         return 1  # return error code to cluster upon failure
#      # return error code to cluster upon failure

    
# run single cluster run (allows for separate jobs to be managed by qsub)
# ./parallel.sh ClusterRunSpectral.py session_idx /scratch/rdehaan/{exp_name}/data/ClusterRunSpectral_json_params.txt
if __name__ == "__main__":
    import sys
    params = int(sys.argv[1])
    cluster_path_json = sys.argv[2]
    print(params, cluster_path_json)
    out = ClusterRunEPBP(params, cluster_path_json)
    print(f'finished cluster run with parameters {params}, {cluster_path_json}!')
    