#Creating functions for data signal processing stuff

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
