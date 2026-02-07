#Creating functions for data signal processing stuff
import numpy as np

def reref_avg(data):
    import numpy as np
    data_bp = data
    data_mean = np.mean(data,axis=1)
    num_chan = np.shape(data)[1]
    for k in np.arange(0,num_chan):
        data_bp[0,k,:] = data_bp[0,k,:] - data_mean

    return data_bp
        
def reref_bipolar(data):
    import numpy as np
    chan_x = contacts['mni.x']
    chan_y = contacts['mni.y']
    chan_z = contacts['mni.z']
    num_chan = np.shape(data)[1]
    data_bp = data
    
    for k in np.arange(0,num_chan):
        c_ep = np.array([chan_x[k]] + [chan_y[k]] + [chan_z[k]])
        if k == 0:
            data_bp[0,k,:] = data_bp[0,k,:] - data_bp[0,k+1,:]
        elif k == num_chan-1:
            data_bp[0,k,:] = data_bp[0,k,:] - data_bp[0,k-1,:]
        else:
            c1 = np.array([chan_x[k-1]] + [chan_y[k-1]] + [chan_z[k-1]])
            c2 = np.array([chan_x[k+1]] + [chan_y[k+1]] + [chan_z[k+1]])
            #display(c1)
            d1 = np.linalg.norm(c_ep-c1)
            d2 = np.linalg.norm(c_ep-c2)
            if d1<d2:
                data_bp[0,k,:] = data_bp[0,k,:] - data_bp[0,k-1,:]
            if d2<d1:
                data_bp[0,k,:] = data_bp[0,k,:] - data_bp[0,k+1,:]
    return data_bp

def segment_ep(data_seg, param_temp, fs):
    import numpy as np
    #pulse_seg_dur = int(np.ceil(param_temp['stim_duration']/1000*fs) / param_temp['n_pulses'])
    pulse_seg_dur = int(np.ceil(param_temp['stim_duration']/1000*fs) / 5)
    pulse_times = np.arange(0,len(data_seg),pulse_seg_dur)
    ep_segs = np.zeros((param_temp['n_pulses'],pulse_seg_dur))
    counter = 0
    for k in pulse_times:
        seg = data_seg[k:k+pulse_seg_dur]
        seg = seg - np.median(seg)
        ep_segs[counter] = seg
        counter = counter+1
    
    mean_trace = np.mean(ep_segs, axis=0)
    sd_trace = np.std(ep_segs, axis=0)
    
    return ep_segs, mean_trace, sd_trace

def segment_ep_not500(data_seg, param_temp, fs):
    import numpy as np
    #pulse_seg_dur = int(np.ceil(param_temp['stim_duration']/1000*fs) / param_temp['n_pulses'])
    pulse_seg_dur = int(np.ceil(500/1000*fs) / 5)
    pulse_times = np.arange(0,len(data_seg),pulse_seg_dur)
    ep_segs = np.zeros((param_temp['n_pulses'],pulse_seg_dur))
    counter = 0
    for k in pulse_times:
        seg = data_seg[k:k+pulse_seg_dur]
        seg = seg - np.median(seg)
        ep_segs[counter] = seg
        counter = counter+1
    
    mean_trace = np.mean(ep_segs, axis=0)
    sd_trace = np.std(ep_segs, axis=0)
    
    return ep_segs, mean_trace, sd_trace
    
def ep_index(ep_mean,ep_sd):
    import numpy as np
    return np.abs(np.trapz(ep_mean))/np.mean(ep_sd)

#def ep_index_corr(ep_mean,ep_sd):
#    return (np.trapz(np.abs(ep_mean)))/np.mean(ep_sd)

def ep_filt(sig,fs):
    sos = signal.butter(4, [5, 20], 'bandpass', fs=fs, output = 'sos')
    filtered = signal.sosfilt(sos, sig)
    return filtered

def ep_index_filt(filtered):
    import numpy as np
    return np.log(np.mean(np.power(filtered/10**3,2)))

def ep_index_filt_sd(filtered, ep_sd):
    import numpy as np
    return np.log(np.mean(np.power(filtered,2))/np.mean(ep_sd))

def ep_index_corr(filtered, ep_sd):
    import numpy as np
    corr_avg = np.mean(np.mean(np.corrcoef(filtered)))
    ep_val = np.log(np.mean(np.power(filtered,2))*corr_avg)
    return ep_val

def ep_index_corr_sd(filtered,temp_sd):
    import numpy as np
    corr_avg = np.mean(np.mean(np.corrcoef(filtered)))
    return np.log(np.mean(np.power(filtered,2))*corr_avg/np.mean(ep_sd))

def plot_channels(contacts, channels, col):
                  #ax = plt.axes(projection='3d')
    ax.scatter3D(contacts['mni.x'][channels], contacts['mni.y'][channels], contacts['mni.z'][channels], c=col)

def plot_channels_msize(contacts, channels, col, msize):
    #ax = plt.axes(projection='3d')
    ax.scatter3D(contacts['mni.x'][channels], contacts['mni.y'][channels], contacts['mni.z'][channels], c=col, s =msize)
    return
  
def maxk(array, k):
    idxs_if_sorted = np.argsort(array)
    idxs_of_interest = idxs_if_sorted[-1:-1*k-1:-1]
    vals_of_interest = array[idxs_of_interest]
    return vals_of_interest, idxs_of_interest

def count_areas(area_list):
    #print(respond_areas)
    area_set = set(area_list)
    respond_areas_unique = list(area_set)
    #print(respond_areas_unique)
    areas_unique_count = dict.fromkeys(respond_areas_unique , 0)
    #display(areas_unique_count)

    for k in np.arange(0,len(area_list)):
        areas_unique_count[area_list[k]] = areas_unique_count[area_list[k]] + 1
        
    #areas_unique_count = {k: areas_unique_count[k] for k in areas_unique_count if not isnan(k)}
    return areas_unique_count
    

def bar_plot_areas(area_list):
    areas_bar = area_list.keys()
    areas_bar_vals = area_list.values()
    plt.barh(list(areas_bar), areas_bar_vals)
    #plt.title('Top ' + str(top_N) +' Channels')
    
def find_chan_nums(contacts, electrode_categories, label):
    import numpy as np
    #given al electrode categories struct, returns indices of contacts assigned a given label
    if electrode_categories[label] == 'NONE':
        return []
    else:
        chan_IDs = []
        for k1 in electrode_categories[label]:
            for k2 in np.arange(0,len(contacts['label'])):
                if k1 in contacts['label'][k2]:
                    chan_IDs.append(k2)
            #display(k1 in contacts['label'].unique())
        return chan_IDs
    
def find_chan_nums_pairs(pairs, electrode_categories, label):
    import numpy as np
    #given al electrode categories struct, returns indices of contacts assigned a given label
    if electrode_categories[label] == 'NONE':
        return []
    else:
        chan_IDs = []
        for k1 in electrode_categories[label]:
            for k2 in np.arange(0,len(pairs['label'])):
                if k1 in pairs['label'][k2]:
                    chan_IDs.append(k2)
            #display(k1 in contacts['label'].unique())
        return chan_IDs

def Loc2PairsTranslation(pairs,localizations):
    # localizations is all the possible contacts and bipolar pairs locations
    # pairs is the actual bipolar pairs recorded (plugged in to a certain montage of the localization)
    # this finds the indices that translate the localization pairs to the pairs/tal_struct
    import numpy as np
    loc_pairs = localizations.type.pairs
    loc_pairs = np.array(loc_pairs.index)
    split_pairs = [pair.upper().split('-') for pair in pairs.label] # pairs.json is usually upper anyway but things like "micro" are not
    pairs_to_loc_idxs = []
    for loc_pair in loc_pairs:
        loc_pair = [loc.upper() for loc in loc_pair] # pairs.json is always capitalized so capitalize location.pairs to match (e.g. Li was changed to an LI)
        loc_pair = list(loc_pair)
        idx = (np.where([loc_pair==split_pair for split_pair in split_pairs])[0])
        if len(idx) == 0:
            loc_pair.reverse() # check for the reverse since sometimes the electrodes are listed the other way
            idx = (np.where([loc_pair==split_pair for split_pair in split_pairs])[0])
            if len(idx) == 0:
                idx = ' '
        pairs_to_loc_idxs.extend(idx)

    return pairs_to_loc_idxs # these numbers you see are the index in PAIRS frame that the localization.pairs region will get put

def Loc2ContactsTranslation(contacts,localizations):
    # ERC: Updated version of loc2pairstranslation that matches the dfs for individual contacts
    import numpy as np
    loc_pairs = localizations.type.contacts
    loc_pairs = np.array(loc_pairs.index)
    split_pairs = contacts.label
    pairs_to_loc_idxs = []
    for loc_pair in loc_pairs:
        loc_pair = loc_pair.upper() # pairs.json is always capitalized so capitalize location.pairs to match 
        idx = (np.where([loc_pair==split_pair for split_pair in split_pairs])[0])
        if len(idx) == 0:
            idx = ' '
        pairs_to_loc_idxs.extend(idx)
    
    return pairs_to_loc_idxs

def get_elec_regions_v2(localizations,pairs,df_type): 
    # 2022-07-22: some small changes by Eric to get locations for either bipolar pairs or individual contacts
    # contacts = reader.load('contacts'); localizations = reader.load('localization');
    # out = get_elec_regions_v2(localizations, contacts, 'contacts')
    # for pairs, pass pairs as 2nd arg and use df_type = 'pairs' instead 
    import numpy as np
    from copy import copy
    regs = []    
    atlas_type = []
    pair_number = []
    has_stein_das = 0
    
    # if localization.json exists get the names from each atlas
    if len(localizations) > 1: 
        # pairs that were recorded and possible pairs from the localization are typically not the same.
        # so need to translate the localization region names to the pairs...which I think is easiest to just do here

        # get an index for every pair in pairs
        if df_type == 'pairs':
            loc_translation = Loc2PairsTranslation(pairs,localizations)
        elif df_type == 'contacts':
            loc_translation = Loc2ContactsTranslation(pairs,localizations)
        
        loc_dk_names = ['' for _ in range(len(pairs))]
        loc_MTL_names = copy(loc_dk_names) 
        loc_wb_names = copy(loc_dk_names)
        for i,loc in enumerate(loc_translation):
            
            if loc != ' ': # set it to this when there was no localization.pairs
                
                if 'atlases.mtl' in localizations: # a few (like 5) of the localization.pairs don't have the MTL atlas
                    
                    loc_MTL_names[loc] = localizations['atlases.mtl'][df_type][i] # MTL field from pairs in localization.json
                    has_MTL = 1
                else:
                    has_MTL = 0 # so can skip in below
                loc_dk_names[loc] = localizations['atlases.dk'][df_type][i]
                loc_wb_names[loc] = localizations['atlases.whole_brain'][df_type][i]   
            else:
                has_MTL = 0
                
    for pair_ct in range(len(pairs)):
        try:
            pair_number.append(pair_ct) # just to keep track of what pair this was in subject
            pair_atlases = pairs.iloc[pair_ct] #tal_struct[pair_ct].atlases
            if 'stein.region' in pair_atlases: # if 'stein' in pair_atlases.dtype.names:
                test_region = str(pair_atlases['stein.region'])
                if (test_region is not None) and (len(test_region)>1) and \
                   (test_region not in 'None') and (test_region != 'nan'):
                    regs.append(test_region.lower())
#             if 'stein' in pair_atlases.dtype.names:  ### OLD WAY FROM TAL_STRUCT...leaving as example
#                 if (pair_atlases['stein']['region'] is not None) and (len(pair_atlases['stein']['region'])>1) and \
#                    (pair_atlases['stein']['region'] not in 'None') and (pair_atlases['stein']['region'] != 'nan'):
#                     regs.append(pair_atlases['stein']['region'].lower())
                    atlas_type.append('stein')
                    has_stein_das = 1 # temporary thing just to see where stein/das stopped annotating
                    continue # back to top of for loop
                else:
                    pass # keep going in loop
            if 'das.region' in pair_atlases:
                test_region = str(pair_atlases['das.region'])
                if (test_region is not None) and (len(test_region)>1) and \
                   (test_region not in 'None') and (test_region != 'nan'):
                    regs.append(test_region.lower())
                    atlas_type.append('das')
                    has_stein_das = 1
                    continue
                else:
                    pass
            if len(localizations) > 1 and has_MTL==1:             # 'MTL' from localization.json
                if loc_MTL_names[pair_ct] != '' and loc_MTL_names[pair_ct] != ' ':
                    if str(loc_MTL_names[pair_ct]) != 'nan': # looking for "MTL" field in localizations.json
                        regs.append(loc_MTL_names[pair_ct].lower())
                        atlas_type.append('MTL_localization')
                        continue
                    else:
                        pass
                else:
                    pass
            if len(localizations) > 1:             # 'whole_brain' from localization.json
                if loc_wb_names[pair_ct] != '' and loc_wb_names[pair_ct] != ' ':
                    if str(loc_wb_names[pair_ct]) != 'nan': # looking for "MTL" field in localizations.json
                        regs.append(loc_wb_names[pair_ct].lower())
                        atlas_type.append('wb_localization')
                        continue
                    else:
                        pass
                else:
                    pass
            if 'wb.region' in pair_atlases:
                test_region = str(pair_atlases['wb.region'])
                if (test_region is not None) and (len(test_region)>1) and \
                   (test_region not in 'None') and (test_region != 'nan'):
                    regs.append(test_region.lower())
                    atlas_type.append('wb')
                    continue
                else:
                    pass
            if len(localizations) > 1:             # 'dk' from localization.json
                if loc_dk_names[pair_ct] != '' and loc_dk_names[pair_ct] != ' ':
                    if str(loc_dk_names[pair_ct]) != 'nan': # looking for "dk" field in localizations.json
                        regs.append(loc_dk_names[pair_ct].lower())
                        atlas_type.append('dk_localization')
                        continue
                    else:
                        pass
                else:
                    pass
            if 'dk.region' in pair_atlases:
                test_region = str(pair_atlases['dk.region'])
                if (test_region is not None) and (len(test_region)>1) and \
                   (test_region not in 'None') and (test_region != 'nan'):
                    regs.append(test_region.lower())
                    atlas_type.append('dk')
                    continue
                else:
                    pass
            if 'ind.corrected.region' in pair_atlases: # I don't think this ever has a region label but just in case
                test_region = str(pair_atlases['ind.corrected.region'])
                if (test_region is not None) and (len(test_region)>1) and \
                   (test_region not in 'None') and (test_region not in 'nan'):
                    regs.append(test_region.lower())
                    atlas_type.append('ind.corrected')
                    continue
                else:
                    pass  
            if 'ind.region' in pair_atlases:
                test_region = str(pair_atlases['ind.region'])
                if (test_region is not None) and (len(test_region)>1) and \
                   (test_region not in 'None') and (test_region != 'nan'):
                    regs.append(test_region.lower())
                    atlas_type.append('ind')
                    # [tal_struct[i].atlases.ind.region for i in range(len(tal_struct))] # if you want to see ind atlases for comparison to above
                    # have to run this first though to work in pdb dubugger: globals().update(locals())                  
                    continue
                else:
                    regs.append('No atlas')
                    atlas_type.append('No atlas')
            else: 
                regs.append('No atlas')
                atlas_type.append('No atlas')
        except AttributeError:
            regs.append('error')
            atlas_type.append('error')
    return np.array(regs),np.array(atlas_type),np.array(pair_number),has_stein_das

def get_wm_dists_v2(s, indx, indy, indz):
    #updated version of wm dist; now loops through an array of coordinates 
    import nibabel
    import numpy as np
    
    coordsR, faces = nibabel.freesurfer.io.read_geometry('/data/eeg/freesurfer/subjects/'+s+'/surf/rh.white')
    coordsL, faces = nibabel.freesurfer.io.read_geometry('/data/eeg/freesurfer/subjects/'+s+'/surf/lh.white')
    coords = np.vstack([coordsR, coordsL])
    wm_dists = []
    
    for ind in np.arange(0,len(indx)):
    #Get distance to nearest white matter
        
        xyz = [indx[ind], indy[ind], indz[ind]]
        coords_diff = np.array([coords[:, 0]-xyz[0], coords[:, 1]-xyz[1], coords[:, 2]-xyz[2]]).T
        coords_dist = np.sqrt(np.sum(coords_diff**2, 1))
        wm_dists.append(np.min(coords_dist))
    
    return np.array(wm_dists)

def group_elec_regions(region_labels):
    #takes output of get_elec_regions and assigns grouping into broader region categories
    #
    #after consulting with Neal: angular gyrus (parietal not LTC), central operculum (frontal), 
    #corpus callosum, subcallosal (limbic), BA35/36 (perirhinal -> MTL), orbital gyrus, 
    #basal ganglia - putamen, caudate etc, thalamus, gyrus rectus =frontal, 
    #difference between planum polare and temporale (both temporal cortical structures), subiculum = HPC
    #pre and postcentral gyrus (medial segment?), banks of sts
    #parsorbitalis, parstriangularis, pericalcarine: all frontal
    #
    # Right now, this grouping seems reasonable based on frequency across all the stim data (PS2, LS/OPS); 
    # edit the below lists later to focus on different hypotheses (circuit of papez, more focus on frontal structures etc)
    import numpy as np
    
    region_labels = ['None' if v is None else v for v in list(region_labels)]
    
    HPC_regions = ['Hippocampus','Ca1','Ca3','Dg','Sub']
    MTL_regions = ['Entorhinal','Erc','Ec','Entorhinal','Fusiform','Ba35','Ba36','Parahippocampal','Phc','Perirhinal','Prc']
    WM_regions = ['White Matter','Callosum', 'Wm']
    LTC_regions = ['Temporal','Temporal Gyrus','Lingual','Planum Polare','Planum Temporale','Temporal Pole','Transverse Temporal','bankssts']  #lingual gyrus = temporal?
    LMB_regions = ['Cingulate','Insula','Amygdala','Accumbens','Subcallosal','Amy']
    FRNT_regions = ['Orbital','Calc','Central Operculum','Frontal Pole','Frontal','Gyrus Rectus',
                   'Precentral','Parsorbitalis','Parstriangularis','Pericalcarine','Supramarginal','Motor','Pfc']
#                    'supramarginal','motor','precentral','postcentral']
#     CTX_regions = ['ang','aorg','porg','calc','operculum','cuneus','frp','gyrus rectus','occipital',
#                    'supramarginal','motor','precentral','postcentral']
#     SUBC_regions = ['caudate','putamen','thalamus','cerebellum']
    OTHER = ['Angular','Occipital','Caudate','Putamen','Thalamus','Cerebellum','Calcarine','Parietal','Cuneus','Postcentral','Mcg']
    EXCLUDE = ['Vent','None','No atlas']
    
    HPC_regions = HPC_regions + list(map(str.lower, HPC_regions))
    MTL_regions = MTL_regions + list(map(str.lower, MTL_regions))
    WM_regions = WM_regions + list(map(str.lower, WM_regions))
    LTC_regions = LTC_regions + list(map(str.lower, LTC_regions))
    LMB_regions = LMB_regions + list(map(str.lower, LMB_regions))
    FRNT_regions = FRNT_regions + list(map(str.lower, FRNT_regions))
    OTHER = OTHER + list(map(str.lower, OTHER))
    EXCLUDE = EXCLUDE + list(map(str.lower, EXCLUDE))
    
    grouped_regions = [ [] for _ in range(len(region_labels)) ]
    
    for k1 in np.arange(0,len(region_labels)):
        temp_string = region_labels[k1]
        
        if '"sulcus"' == temp_string: grouped_regions[k1] = 'LTC'
        
        if any(ext in temp_string for ext in HPC_regions):
            grouped_regions[k1] = 'HPC'
            if 'subcallosal' in temp_string.lower(): grouped_regions[k1] = 'LMB'
            continue
            
        elif any(ext in temp_string for ext in MTL_regions):
            grouped_regions[k1] = 'MTL'
                #handle edge cases; 'ERC' for ent. cortex is in "opERCulum"
            if 'frontal operculum' in temp_string.lower(): grouped_regions[k1] = 'FRNT'
            if 'central operculum' in temp_string.lower(): grouped_regions[k1] = 'FRNT'
            if 'parietal operculum' in temp_string.lower(): grouped_regions[k1] = 'OTHER'
            if 'precentral' in temp_string.lower(): grouped_regions[k1] = 'FRNT'
            continue
            
        elif any(ext in temp_string for ext in WM_regions):
            grouped_regions[k1] = 'WM'
            continue
            
        elif any(ext in temp_string for ext in LTC_regions):
            grouped_regions[k1] = 'LTC'
            continue
            
        elif any(ext in temp_string for ext in LMB_regions):
            grouped_regions[k1] = 'LMB'
            continue
            
        elif any(ext in temp_string for ext in FRNT_regions):
            grouped_regions[k1] = 'FRNT'
            continue
            
        elif any(ext in temp_string for ext in OTHER):
            grouped_regions[k1] = 'OTHER'
            continue
            
        elif any(ext in temp_string for ext in EXCLUDE):
            grouped_regions[k1] = 'NONE'
            continue
        else:
            grouped_regions[k1] = 'NONE'
            
    return grouped_regions
        
def clean_poststim_artifacts_mean(eeg_pre, eeg_post, sd_thresh, fs):
    #perform post-stim mean subtraction to reduce stim decay artifact
    #if post-stim mean for a given channel is more than 
    #sd_thresh standard deviations from pre-stim mean
    import pandas as pd
    mean_pre = np.mean(np.mean(eeg_pre, axis = 2), axis = 0)
    std_pre = np.mean(np.std(eeg_pre, axis = 2), axis = 0)
    #mean_post = np.quantile(np.mean(eeg_post,axis = 0),.95,1)
    mean_post = np.mean(eeg_post[:,:,0],axis = 0)
    
    chs_corrected = []
    for idx in np.arange(0,np.shape(eeg_post)[1]):
        z_shift = np.abs(mean_post[idx] - mean_pre[idx])/std_pre[idx]
        if z_shift > sd_thresh:
            #decay_smoothed = pd.Series(np.mean(eeg_post[:,idx,:], axis = 0)).rolling(window=int(np.round(fs/10))).mean().fillna(method='bfill')
                #smooth using 250 ms moving average
            decay_smoothed = pd.Series(np.mean(eeg_post[:,idx,:], axis = 0)).ewm(span=int(np.round(fs/10))).mean()
            for idx2 in np.arange(0,np.shape(eeg_post)[0]):
                eeg_post[idx2,idx,:] = eeg_post[idx2,idx,:] - decay_smoothed
            chs_corrected.append(idx)
        
    return eeg_post, np.array(chs_corrected)

def clean_poststim_artifacts_trial(eeg_pre, eeg_post, sd_thresh, fs):
    #perform post-stim mean subtraction to reduce stim decay artifact
    #if post-stim for a given channel/trial is more than 
    #sd_thresh standard deviations from pre-stim mean
    #TODO: make this one not take forever
    import pandas as pd
    mean_pre = np.mean(np.mean(eeg_pre, axis = 2), axis = 0)
    std_pre = np.mean(np.std(eeg_pre, axis = 2), axis = 0)
    #mean_post = np.mean(eeg_post[:,:,0],axis = 0)
    
    chs_corrected = np.full((np.shape(eeg_post)[1]), False)
    for idx in np.arange(0,np.shape(eeg_post)[1]):
        for idx2 in np.arange(0,np.shape(eeg_post)[0]):
            z_shift = np.abs(eeg_post[idx2,idx,0] - mean_pre[idx])/std_pre[idx]
            if z_shift > sd_thresh:
                decay_smoothed = pd.Series(np.mean(eeg_post[:,idx,:], axis = 0)).ewm(span=int(np.round(fs/4))).mean()
                #decay_smoothed = pd.Series(np.mean(eeg_post[:,idx,:], axis = 0)).rolling(window=int(np.round(fs/10))).mean().fillna(method='bfill')
                    #smooth using 250 ms moving average
                for idx2 in np.arange(0,np.shape(eeg_post)[0]):
                    eeg_post[idx2,idx,:] = eeg_post[idx2,idx,:] - decay_smoothed
                chs_corrected[idx] = True
        
    return eeg_post, np.array(chs_corrected)

def clean_poststim_artifacts_by_pair(eeg_pre, eeg_post, ev_pairs, smooth_trace, sd_thresh, fs):
    #split events by which pair was stimulated;
    # then perform post-stim mean subtraction to reduce stim decay artifact
    #if post-stim for a given channel/trial is more than 
    #sd_thresh standard deviations from pre-stim mean
    import pandas as pd
    from scipy.signal import savgol_filter
    
    mean_pre = np.mean(np.mean(eeg_pre, axis = 2), axis = 0)
    std_pre = np.mean(np.std(eeg_pre, axis = 2), axis = 0)
    #mean_post = np.mean(eeg_post[:,:,0],axis = 0)
    
    pairs_unique = np.unique(ev_pairs)
    inds_all = np.arange(0,len(ev_pairs))
    chs_corrected = np.full((np.shape(eeg_post)[1]), False)
    
    for s_pair in pairs_unique:
        inds_for_pair = inds_all[ev_pairs == s_pair]
        
        for idx in np.arange(0,np.shape(eeg_post)[1]):
            z_shift = np.abs(np.mean(eeg_post[inds_for_pair,idx,0]) - mean_pre[idx])/std_pre[idx]
            if z_shift > sd_thresh:
                #if event passes threshold, fit mean and subtract from each indiv. trial
                decay_trace = np.mean(eeg_post[inds_for_pair,idx,:], axis = 0)
                
                if smooth_trace:
                    #decay_smoothed = pd.Series(decay_trace).ewm(span=int(np.round(fs/4))).mean()
                    window_size = int(np.round(.401*fs))
                    if (window_size %2) == 0:
                        window_size = int(window_size + 1) #window for savgol must be odd
                    decay_smoothed = savgol_filter(decay_trace,window_size,2)
                else:
                    decay_smoothed = decay_trace
                    
                for idx2 in inds_for_pair:
                    #loop through all trials where that pair was stimmed
                    eeg_post[idx2,idx,:] = eeg_post[idx2,idx,:] - decay_smoothed
                chs_corrected[idx] = True

    return eeg_post, np.array(chs_corrected)

def get_offsets_sp(eeg_data):
    #get offset times of stimulation artifact for each trial
    #in an xarray (trials x channels x samples)
    eeg_ch_mean = np.mean(eeg_data, axis = 1)
    offsets = []; offsets_ms = []
    for tr in np.arange(0,np.shape(eeg_ch_mean)[0]):
        ind_stim = np.argmax(np.abs(eeg_ch_mean[tr,:].data))
        offsets.append(ind_stim)
        offsets_ms.append(eeg_ch_mean.time[ind_stim])
    idx_0 = np.abs(np.array(eeg_ch_mean.time)).argmin()
    offsets = np.array(offsets)-idx_0
    offsets_ms = np.array(offsets_ms)
    return offsets, offsets_ms

def shift_eeg_sp(eeg_data):
    offsets,offsets_ms = get_offsets_sp(eeg_data)
    for tr in np.arange(0,np.shape(eeg_data)[0]):
        eeg_data[tr,:,:] = eeg_data[tr,:,:].shift({'time': -offsets[tr]}, fill_value = 0)
    return eeg_data

def get_offsets_10Hz(eeg_data, t1, t2):
    #get offset times of stimulation artifact for each trial
    #in an xarray (trials x channels x samples)
    eeg_ch_mean = np.mean(eeg_data, axis = 1)
    offsets = []; offsets_ms = []
    ind1 = np.abs(np.array(eeg_ch_mean.time)-t1).argmin()
    ind2 = np.abs(np.array(eeg_ch_mean.time)-t2).argmin()
    for tr in np.arange(0,np.shape(eeg_ch_mean)[0]):
        ind_stim = np.argmax(np.abs(eeg_ch_mean[tr,ind1:ind2].data))
        offsets.append(ind_stim)
        offsets_ms.append(eeg_ch_mean.time[ind_stim])
    idx_0 = np.abs(np.array(eeg_ch_mean.time)).argmin()
    offsets = np.array(offsets)-idx_0
    offsets_ms = np.array(offsets_ms)
    return offsets, offsets_ms

def shift_eeg_10Hz(eeg_data):
    offsets,offsets_ms = get_offsets_10Hz(eeg_data, 0, 50)
    for tr in np.arange(0,np.shape(eeg_data)[0]):
        eeg_data[tr,:,:] = eeg_data[tr,:,:].shift({'time': -offsets[tr]}, fill_value = 0)
    return eeg_data, offsets_ms

def segment_ep_fs(data_seg, fs):
    #pulse_seg_dur = int(np.ceil(param_temp['stim_duration']/1000*fs) / param_temp['n_pulses'])
    pulse_seg_dur = int(np.ceil(500/1000*fs) / 5)
    pulse_times = np.arange(0,int(np.ceil(500/1000*fs)),pulse_seg_dur)
    ep_segs = np.zeros((5,pulse_seg_dur))
    counter = 0
    for k in pulse_times:
        seg = data_seg[k:k+pulse_seg_dur]
        seg = seg - np.median(seg)
        ep_segs[counter] = seg
        counter = counter+1
    
    mean_trace = np.mean(ep_segs, axis=0)
    sd_trace = np.std(ep_segs, axis=0)
    
    return ep_segs, mean_trace, sd_trace

def segment_eeg_10Hz(eeg_data):
    import xarray as xr
    #create ptsa array where each trial is the averaged segmented EP trace of 10 Hz trials
    ep_temp, mean_temp, sd_temp = segment_ep_fs(np.squeeze(eeg_data[0,0,:]),eeg_data['samplerate'])
    seg_data = np.full([np.shape(eeg_data)[0],np.shape(eeg_data)[1], len(mean_temp)], np.nan)
    for tr in np.arange(0,np.shape(eeg_data)[0]):
        for ch in np.arange(0,np.shape(eeg_data)[1]):
            ep_segs, mean_trace, sd_trace  = segment_ep_fs(np.squeeze(eeg_data[tr,ch,:]),eeg_data['samplerate'])
            seg_data[tr,ch,:] = mean_trace
            
    temp = {'event': eeg_data.coords['event'],
       'channel': eeg_data.coords['channel'],
       'time': np.linspace(0,100,len(mean_temp)),
        'samplerate': eeg_data.coords['samplerate']}
    #display(temp)
    eeg_segmented = xr.DataArray(data = seg_data,
                        dims=["event", "channel", "time"],
                        coords = temp)
    return eeg_segmented

def fit_exp_linear(t, y, C=0):
    y = y - C
    y = np.log(y)
    K, A_log = np.polyfit(t, y, 1)
    A = np.exp(A_log)
    return A, K

def fit_exp_nonlinear(t, y):
    opt_parms, parm_cov = sp.optimize.curve_fit(model_func, t, y, maxfev=1000)
    A, K, C = opt_parms
    return A, K, C

def remove_sp_exp_decays(eeg_data,t1,t2,sd_thresh):
    zscores = []
    kvals = []
    eeg_mean = np.mean(eeg_data, axis = 0)
    eeg_std = np.std(eeg_data, axis = 0)
    t_idx1 = np.where(eeg_mean['time']>t1)[0][0]
    t_idx2 = np.where(eeg_mean['time']<t2)[0][-1]
    for ch in np.arange(0,np.shape(eeg_mean)[0]):
        zscore = eeg_mean[ch,t_idx1]/np.mean(eeg_std[ch,:])
        if zscore<0:
            isneg = True
        else: 
            isneg = False
        zscores.append((zscore))
        tempseg = eeg_mean[ch,t_idx1:t_idx2]
        if isneg:
            tempseg = -tempseg
        tempseg = tempseg - np.min(tempseg) + .0001
        t_fit = eeg_mean['time'][t_idx1:t_idx2]
        A,k = fit_exp_linear(t_fit, tempseg)
        kvals.append(k)
        if (np.abs(zscore)>sd_thresh) and (np.abs(k) > 0.01):
            #display('Channel ' + str(ch) + ': '); display(A); display(k)
            exp_curve = A * np.exp(k * t_fit)
            for tr in np.arange(0,np.shape(eeg_data)[0]):
                if isneg:
                    eeg_data[tr,ch,t_idx1:t_idx2] = eeg_data[tr,ch,t_idx1:t_idx2]+exp_curve
                else:
                    eeg_data[tr,ch,t_idx1:t_idx2] = eeg_data[tr,ch,t_idx1:t_idx2]-exp_curve
    zscores = np.array(zscores)
    kvals = np.array(kvals)
    return eeg_data, zscores, kvals