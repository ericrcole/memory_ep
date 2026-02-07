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
    from general import superVstack, CMLReadDFRow
    from PS3module_modified import get_multitaper_power_with_freqs, get_multitaper_power
    from EPmodule import segment_ep, ep_index, ep_index_filt_sd, ep_index_corr, ep_index_corr_sd, ep_index_filt, find_chan_nums_pairs, segment_ep_not500

    HPC_labels, ENT_labels, PHC_labels = getMTLregions(MTL_labels)

    smokescreen = ps['smokescreen']

    transform = ps['transform']  # morlet, multitapers

    save_values = True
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
    
    print('Starting' + sub + '-'+exp + '-' + str(session) + '...')
    
    # get events
    evs = reader.load('task_events')
    if event_type != "all" and event_type:
        evs = evs.query('type == @event_type')

    if smokescreen:
        evs = evs[:48]

    stim_events = evs[evs['type']=='STIM_ON']
    stim_param = evs['stim_params'][:]

    pairs = reader.load('pairs')
    contacts =reader.load('contacts')

    electrode_categories = reader.load('electrode_categories')

    trials_sel_log = np.zeros(len(stim_param))
    trials_sel_int = []
    trials_bp_int = []
    trials_sel_high = []

    amp_vals = []
    freq_vals = []
    for k in np.arange(len(trials_sel_log)):
        if (evs['type'][k] == 'STIM_ON'):
            amp_vals.append(stim_param[k][0]['amplitude'])
            freq_vals.append(stim_param[k][0]['pulse_freq'])
            param_temp = stim_param[k][0]
    amp_sel = np.max(np.array(amp_vals))
    freqs_unique = np.unique(np.array(freq_vals))
        #get amplitudes and frequencies for all stim-on trials; get max amplitude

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

    mni_x = []
    mni_y = []
    mni_z = []

    for k2 in np.arange(0,len(contacts)):
        if cathode == contacts['contact'][k2]:
            cathode = k2
        if anode == contacts['contact'][k2]:
            anode = k2

    try:
        print('Cathode: ' + str(contacts[loc_string][cathode]))
        print('Anode: ' + str(contacts[loc_string][anode]))   
    except:
        loc_string = 'avg.region'

    try:
        cathode_mni = np.array([contacts['ind.x'][cathode],contacts['ind.y'][cathode],contacts['ind.z'][cathode]])
        anode_mni = np.array([contacts['ind.x'][anode],contacts['ind.y'][anode],contacts['ind.z'][anode]])
    except:
        cathode_mni = np.array([contacts['mni.x'][cathode],contacts['mni.y'][cathode],contacts['mni.z'][cathode]])
        anode_mni = np.array([contacts['mni.x'][anode],contacts['mni.y'][anode],contacts['mni.z'][anode]])
        
    labels_temp = pairs[loc_string]
    label_types = []

    for k2 in np.arange(0,len(labels_temp)):
        if ('wb.region' in pairs.keys()) and (not pd.isnull(labels_temp[k2])):
            labels_temp[k2] = pairs['wb.region'][k2]
            label_types.append('wb.region')
        else:
            labels_temp[k2] = pairs['avg.region'][k2]
            label_types.append('avg.region')

    #         mni_x.append((contacts['mni_x'][contact_inds1[k2]] + contacts['mni_x'][contact_inds2[k2]])/2)
    #         mni_y.append((contacts['mni_y'][contact_inds1[k2]] + contacts['mni_y'][contact_inds2[k2]])/2)
    #         mni_z.append((contacts['mni_z'][contact_inds1[k2]] + contacts['mni_z'][contact_inds2[k2]])/2)
    mni_x = pairs['ind.x']
    mni_y = pairs['ind.y']
    mni_z = pairs['ind.z']

    contact_labels = labels_temp

    print('Cathode: ' + str(contact_labels[cathode]))
    print('Anode: ' + str(contact_labels[anode]))            

    eeg = reader.load_eeg(events=evs, rel_start=start_time_pre-buf, rel_stop=end_time_pre+buf, scheme=pairs)
    fs = eeg.samplerate
    #     import pdb; pdb.set_trace()
    eeg_ptsa = eeg.to_ptsa(recarray=True) # xarray comes out of PTSA!!
    del eeg # clear variable or will run into memory allocation errors

    # apply notch filter(s) (e.g., to remove line noise)
    for filt_range in filt_ranges:
        eeg_ptsa = ButterworthFilter(freq_range=[58.,62.], filt_type='stop', order=4).filter(eeg_ptsa)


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
        clpows_pre = xr.DataArray(avg_pows, coords={'frequency': spec_freqs, 'event': events.data, 'channel': channel.data}, 
                            dims=['frequency', 'event', 'channel'])
    else:
        raise ValueError

    del eeg_ptsa
    eeg = reader.load_eeg(events=evs, rel_start=start_time_post, rel_stop=end_time_post, scheme=pairs)
    fs = eeg.samplerate
    #     import pdb; pdb.set_trace()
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
        clpows_post = xr.DataArray(avg_pows, coords={'frequency': spec_freqs, 'event': events.data, 'channel': channel.data}, 
                            dims=['frequency', 'event', 'channel'])
    else:
        raise ValueError

    #process EP's for during-stimulation block
    eeg = reader.load_eeg(events=evs, rel_start=0, rel_stop=500, scheme=pairs)
    fs = eeg.samplerate
    #     import pdb; pdb.set_trace()
    eeg_ptsa = eeg.to_ptsa(recarray=True) # xarray comes out of PTSA!!
    del eeg # clear variable or will run into memory allocation errors

    for filt_range in filt_ranges:
        eeg_ptsa = ButterworthFilter(freq_range=[5.,20.], filt_type='pass', order=4).filter(eeg_ptsa)

    eeg_shape= np.shape(eeg_ptsa)
    num_chan = eeg_shape[1]

    ### Starting block for computing evoked potential index
    events_ep_max = []
    events_ep_all = []
    events_ep_sig = []

    ep_mean = []
    ep_sd = []
    ep_traces = []
    ep_inds = []

    ep_mean_filt = []
    ep_sd_filt = []
    ep_traces_filt = []
    ep_inds_filt = []
    ep_inds_corr = []

    ep_stimsegs = []
    ep_stimsegs_filt = []

    amp_ep = []
    amp_bp = []
    ep_trials = []
    bp_trials = []
    ep_trials_max = []
    bp_trials_max = []

    amp_bp = []
    events_bp_all=[]
    events_bp_max = []

    for k2 in np.arange(0,len(evs)):
        if evs['type'][k2] == 'STIM_ON':
            param_temp = evs['stim_params'][k2][0]
            if param_temp['pulse_freq'] == 10.0:
                amp_ep.append(param_temp['amplitude'])
                ep_trials.append(k2)
                if param_temp['amplitude'] == amp_sel:
                    ep_trials_max.append(k2)
            elif param_temp['pulse_freq'] == 200.0:
                amp_bp.append(param_temp['amplitude'])
                bp_trials.append(k2)
                if param_temp['amplitude'] == amp_sel:
                    bp_trials_max.append(k2)

    ep_sig_counter = 0
    for k1 in np.arange(0,num_chan):
        ep_traces_temp = []
        ep_mean_temp = []
        ep_sd_temp = []
        ep_inds_temp = []

        ep_traces_temp_filt = []
        ep_mean_temp_filt = []
        ep_sd_temp_filt = []
        ep_inds_temp_filt = []
        ep_inds_temp_corr = []

        ep_stimsegs_temp = []
        ep_stimsegs_temp_filt = []

        events_ep_counter = 0
        for k2 in np.arange(0,len(evs)):
            if (evs['type'][k2] == 'STIM_ON'):
                param_temp = stim_param[k2][0]
            else: 
                continue
            #offset = events_df['eegoffset'][trials_sel_int[k2]]
            #if offset == -1:
            #    continue

            if param_temp['pulse_freq'] == 10.0:

                data_seg = eeg_ptsa[k2,k1,:]
                

                ep_stimsegs_temp.append(data_seg)
                #ep_stimsegs_temp_filt.append(data_filtered)

                if param_temp['stim_duration'] == 500:
                    temptrace,tempmean,tempsd = segment_ep(data_seg,param_temp,fs)
                    if (k1== 0) and (k2 == 0):   
                        events_ep_all.append(k2)
                        print('EEG segment length: ' + str(len(data_seg)))
                elif param_temp['n_pulses'] == 5:
                    temptrace,tempmean,tempsd = segment_ep_not500(data_seg,param_temp,fs)
                    if (k1== 0) and (k2 == 0):   
                        events_ep_all.append(k2)
                        print('EEG segment length: ' + str(len(data_seg)))
                else: 
                    print('Weird parameter stuff going on')
                    continue

                #temptrace_filt,tempmean_filt,tempsd_filt = segment_ep(data_filtered,param_temp,fs)

                tempind = ep_index(tempmean,tempsd)
                #tempind_filt = ep_index_filt(data_filtered)
                tempind_filt = ep_index_filt_sd(data_seg,tempsd)
                tempind_corr = ep_index_corr(data_seg,tempsd)

                ep_mean_temp.append(tempmean)
                #print(np.shape(temptrace))
                ep_traces_temp.append(temptrace)
                ep_sd_temp.append(tempsd)
                ep_inds_temp.append(tempind)

    #             ep_mean_temp_filt.append(tempmean_filt)
    #             ep_traces_temp_filt.append(temptrace_filt)
    #             ep_sd_temp_filt.append(tempsd_filt)
    #            ep_inds_temp_filt.append(tempind_filt)
                ep_inds_temp_corr.append(tempind_corr)
                if (param_temp['amplitude'] == amp_sel) and (k1 == 0):
                    events_ep_max.append(events_ep_counter)

            if (param_temp['pulse_freq'] == 200.0) and (k1 == 0):
                events_bp_all.append(events_ep_counter)
                if (param_temp['amplitude'] == amp_sel):
                    events_bp_max.append(events_ep_counter)

            events_ep_counter = events_ep_counter+1
                #keep track of trial indices for 200 Hz params
    #               

        ep_mean.append(ep_mean_temp)
        ep_sd.append(ep_sd_temp)
        ep_traces.append(ep_traces_temp)
        ep_inds.append(ep_inds_temp)

        ep_mean_filt.append(ep_mean_temp_filt)
        ep_sd_filt.append(ep_sd_temp_filt)
        ep_traces_filt.append(ep_traces_temp_filt)
        ep_inds_filt.append(ep_inds_temp_filt)
        ep_inds_corr.append(ep_inds_temp_corr)

        ep_stimsegs.append(ep_stimsegs_temp)
        ep_stimsegs_filt.append(ep_stimsegs_temp_filt)

    print('Done segmenting stim trials :)')

    #Loading EEG for pre-stim trials to compute stim-off EP values
    del eeg_ptsa
    eeg = reader.load_eeg(events=evs, rel_start=-500, rel_stop=0, scheme=pairs)
    fs = eeg.samplerate
    #     import pdb; pdb.set_trace()
    eeg_ptsa = eeg.to_ptsa(recarray=True) # xarray comes out of PTSA!!
    del eeg # clear variable or will run into memory allocation errors

    for filt_range in filt_ranges:
        eeg_ptsa = ButterworthFilter(freq_range=[5.,20.], filt_type='pass', order=4).filter(eeg_ptsa)

    temp_dur = param_temp['stim_duration']

    ep_mean_off = []
    ep_sd_off = []
    ep_traces_off = []
    ep_inds_off = []

    ep_mean_filt_off = []
    ep_sd_filt_off = []
    ep_traces_filt_off = []
    ep_inds_filt_off = []
    ep_inds_corr_off = []

    ep_stimsegs_off = []
    ep_stimsegs_filt_off = []


    for k1 in np.arange(0,num_chan):
        ep_traces_temp = []
        ep_mean_temp = []
        ep_sd_temp = []
        ep_inds_temp = []

        ep_traces_temp_filt = []
        ep_mean_temp_filt = []
        ep_sd_temp_filt = []
        ep_inds_temp_filt = []
        ep_inds_temp_corr = []

        ep_stimsegs_temp = []
        ep_stimsegs_temp_filt = []

        #only load stim-off events right before max amplitude parameters, for statistical test of max amp vs. off
        for k2 in events_ep_max:
            #param_temp = stim_param[trials_off_int[k2]][0]
            if (evs['type'][k2] == 'STIM_ON'):
                param_temp = stim_param[k2][0]
            else: 
                continue
            data_seg = eeg_ptsa[k2,k1,:]

            ep_stimsegs_temp_filt.append(data_seg)

            if param_temp['stim_duration'] == 500:
                temptrace,tempmean,tempsd = segment_ep(data_seg,param_temp,fs)
            elif param_temp['n_pulses'] == 5:
                temptrace,tempmean,tempsd = segment_ep_not500(data_seg,param_temp,fs)
            else: 
                print('Weird parameter stuff going on')
                continue

            tempind = ep_index_corr(tempmean,tempsd)
            #tempind_filt = ep_index_filt(data_filtered)
            #tempind_filt = ep_index_filt_sd(data_filtered,tempsd)
            #tempind_corr = ep_index_corr_sd(data_filtered,tempsd)

            ep_mean_temp.append(tempmean)
            #print(np.shape(temptrace))
            ep_traces_temp.append(temptrace)
            ep_sd_temp.append(tempsd)
            ep_inds_temp.append(tempind)

    #         ep_mean_temp_filt.append(tempmean_filt)
    #         ep_traces_temp_filt.append(temptrace_filt)
    #         ep_sd_temp_filt.append(tempsd_filt)
    #         ep_inds_temp_filt.append(tempind_filt)
            ep_inds_temp_corr.append(tempind_corr)

        ep_mean_off.append(ep_mean_temp)
        ep_sd_off.append(ep_sd_temp)
        ep_traces_off.append(ep_traces_temp)
        ep_inds_off.append(ep_inds_temp)

    #     ep_mean_filt_off.append(ep_mean_temp_filt)
    #     ep_sd_filt_off.append(ep_sd_temp_filt)
    #     ep_traces_filt_off.append(ep_traces_temp_filt)
    #     ep_inds_filt_off.append(ep_inds_temp_filt)
        ep_inds_corr_off.append(ep_inds_temp_corr)

        ep_stimsegs_off.append(ep_stimsegs_temp)
        ep_stimsegs_filt_off.append(ep_stimsegs_temp_filt)

    print('Done segmenting stim-off trials :)')

    contact_pvals = []
    contact_tvals = []
    contact_avg_cmpr = []

    theta_pvals = []
    theta_tvals = []
    theta_avg_increase = []

    hfa_pvals = []
    hfa_tvals = []
    hfa_avg_increase = []

    ep_array = ep_inds_corr
    ep_array_off = ep_inds_corr_off

    amp_bp = np.array(amp_bp)
    amp_ep = np.array(amp_ep)
    events_ep_all = np.array(events_ep_all)
    events_ep_max = np.array(events_ep_max)
    events_bp_all = np.array(events_bp_all)
    events_bp_max = np.array(events_bp_max)


    #for k1 in np.arange(0,np.shape(ep_array)[0]):
    loopind = 0
    stat_inds = np.array(amp_ep)==amp_sel
    for k1 in np.arange(0,num_chan):
        stat, p = ttest_ind(np.array(ep_array[k1])[stat_inds], np.array(ep_array_off[k1]))
        #display(str(len(ep_array[k1])) + '-' + str(len(ep_array[k2])))
        contact_pvals.append(p)
        contact_tvals.append(stat)

        if np.mean(np.array(ep_array[k1])[stat_inds]) > np.mean(np.array(ep_array_off[k1])):
            contact_avg_cmpr.append(True)
        else:
            contact_avg_cmpr.append(False)
        loopind = loopind+1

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

    contact_avg_cmpr = np.array(contact_avg_cmpr, dtype=bool)
    theta_avg_increase = np.array(theta_avg_increase, dtype=bool)
    hfa_avg_increase = np.array(hfa_avg_increase, dtype=bool)

    sig_contacts = (np.logical_and(np.array(contact_pvals)<0.0005, contact_avg_cmpr))
    sig_theta = (np.array(theta_pvals)<0.05)
    sig_hfa = (np.array(hfa_pvals)<0.05)

    print("Number of significant contacts: " + str(sum(sig_contacts)))

    sub_sess_names = [sub+'-'+str(session)]

    program_ran = True
    Log(f"Cluster run with params {ps} (subject {sub} session {session}, subject-session index {param_index}) successful.", log_file_name)

    chan_iis = find_chan_nums_pairs(pairs,electrode_categories,'interictal')
    chan_soz = find_chan_nums_pairs(pairs,electrode_categories,'soz')
    chan_bad = find_chan_nums_pairs(pairs,electrode_categories,'bad_channel')


    #     except Exception as e:
    #         LogDFExceptionLine(row, e, log_file_name)

    if program_ran:
        # get strings for path name for save and loading cluster data
        if os.path.isdir(cluster_path) == False:
            os.mkdir(cluster_path)
        fn = os.path.join(cluster_path, exp+'_'+sub+'_'+str(session)+'_EPBP.p')
        dump_dict = {'sub_sess_names': sub_sess_names,
                     'experiment': exp,'subject_ID': sub,'n_chan': num_chan,'session': session,
                     'mni_x':mni_x, 'mni_y':mni_y, 'mni_z':mni_z,
                     'region_labels': contact_labels,'cathode_num':cathode,'anode_num':anode,
                     'cathode_label':contact_labels[cathode],'anode_label':contact_labels[anode],
                     'cathode_mni':cathode_mni, 'anode_mni':anode_mni,
                     'label_types':label_types,'ep_mean': ep_mean, 'ep_mean_off': ep_mean_off,
                     'ep_inds':ep_array,'ep_inds_off':ep_array_off,
                     'contact_pvals': contact_pvals, 'contact_avg_cmpr':contact_avg_cmpr,
                     'sig_contacts': sig_contacts,
                     'chan_soz': np.array(chan_soz), 'chan_iis': np.array(chan_iis), 
                     'chan_bad': np.array(chan_bad),
                     'clpows_pre': clpows_pre,'theta_pre': theta_pre,'hfa_pre': hfa_pre,
                     'clpows_post': clpows_post,'theta_post': theta_post,'hfa_post': hfa_post,
                     'theta_pvals': np.array(theta_pvals), 'hfa_pvals':np.array(hfa_pvals),
                     'theta_tvals': np.array(theta_tvals), 'hfa_tvals':np.array(hfa_tvals),
                     'sig_theta':sig_theta,'sig_hfa':sig_hfa,
                     'amp_ep':amp_ep, 'amp_bp':amp_bp,
                     'params': ps, 'param_index': param_index,
                     'cluster_path_json': cluster_path_json
                    }
    #         ep_df = {'subject_ID': patient_ID[loop_counter], 'n_chan': num_chan, 
    #                  'mni_x':contacts['mni.x'],'mni_y':contacts['mni.y'],'mni_z':contacts['mni.z'],
    #                  'region_labels': contact_labels,'cathode_num':cathode,'anode_num':anode,
    #                  'cathode_label':contact_labels[cathode], 'anode_label':contact_labels[anode],
    #                  'label_types':label_types, 'ep_mean': ep_mean, 'ep_mean_off': ep_mean_off,
    #                  'ep_inds':ep_inds_corr,'ep_inds_off':ep_inds_corr_off,
#                  'contact_pvals': contact_pvals2, 'sig_contacts_005': sig_contacts,
#                  'sig_contacts_001': sig_contacts_001, 'sig_contacts_bonf': sig_contacts_bonf,
#                  'chan_soz': chan_soz, 'chan_iis': chan_iis, 'chan_bad': chan_bad,
#                  'theta_pre':theta_pre,'theta_post':theta_post,
#                  'hfa_pre':hfa_pre, 'hfa_post':hfa_post,
#                  'theta_pvals': theta_pvals, 'hfa_pvals':hfa_pvals,
#                  'sig_theta_001':sig_theta_001,'sig_hfa_001':sig_hfa_001,
#                  'amp_ep':amp_ep,'amp_bp':amp_bp
#                  }
        if save_values:
            with open(fn,'wb') as f:
                pickle.dump(dump_dict, f)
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
    