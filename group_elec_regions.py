import numpy as np

# group_elec_regions()
# Author: Eric Cole

# after consulting with Neal Laxpati, an Emory neurosurgery resident: 
# angular gyrus (parietal not LTC), central operculum (frontal), 
# corpus callosum, subcallosal (limbic), BA35/36 (perirhinal -> MTL), orbital gyrus, 
# basal ganglia - putamen, caudate etc, thalamus, gyrus rectus =frontal, 
# difference between planum polare and temporale (both temporal cortical structures), subiculum = HPC
# pre and postcentral gyrus (medial segment?), banks of sts
# parsorbitalis, parstriangularis, pericalcarine: all frontal
#
# Right now, this grouping seems reasonable based on frequency across all the stim data (PS2, LS/OPS); 
# edit the below lists later to focus on different hypotheses (circuit of papez, more focus on frontal structures etc)

# Edited 2023-12-27 by Riley DeHaan.
# Added all regions from all subject montages in 'r1' protocol on cmlreaders
# Broke out separate groups for parietal cortex (PAR_regions) and occipital cortex (OCC_regions)
# Moved 'Lingual' to OCC_regions from LTC since lingual gyrus is in neither the 
# temporal lobe nor lateral cortex but is more a part of occipital cortex. 
# Moved 'Pericalcarine' and 'Calc' to OCC_regions since calcarine sulcus and pericalcarine cortex are 
# in occipital cortex rather than frontal cortex. 
# added 'ca2' to HPC_regions
# added 'phg' (presumably parahippocampal gyrus) to MTL_regions
# added 'acg' (presumably anterior cingulate gyrus) to LMB_regions in line with 'Cingulate' being placed there
# added 'pcg' (presumably posterior cingulate gyrus) to LMB_regions in line with 'Cingulate' being placed there
# added 'brain stem' to OTHER
# added 'unknown', 'misc', 'clear label', 'head' to EXCLUDE
HPC_regions = ['Hippocampus','Ca1','ca2','Ca3','Dg','Sub']
MTL_regions = ['Entorhinal','Erc','Ec','Entorhinal','Fusiform','Ba35','Ba36','Parahippocampal','Phc','Perirhinal','Prc','phg','"sulcus"','sulcus']
WM_regions = ['White Matter','Callosum', 'Wm']
LTC_regions = ['Temporal','Temporal Gyrus','Planum Polare','Planum Temporale',
               'Temporal Pole','Transverse Temporal','bankssts', 'mtg', 'left tc','right tc','left stg', 'right stg']
LMB_regions = ['Cingulate','Insula','Amygdala','Accumbens','Subcallosal','Amy','acg','pcg','Mcg']
FRNT_regions = ['Orbital','Central Operculum','Frontal Pole','Frontal','Gyrus Rectus',
               'Precentral','Parsorbitalis','Parstriangularis','Motor','Pfc']
#                'supramarginal','motor','precentral','postcentral']
# CTX_regions = ['ang','aorg','porg','calc','operculum','cuneus','frp','gyrus rectus','occipital',
#                'supramarginal','motor','precentral','postcentral']
# SUBC_regions = ['caudate','putamen','thalamus','cerebellum']
OCC_regions = ['Occipital','Calc','Pericalcarine','Calcarine','Lingual']
PAR_regions = ['Angular','Parietal','Supramarginal','Cuneus','Postcentral']
OTHER = ['Caudate','Putamen','Thalamus','Cerebellum',
         'paracentral','pallidum','basal forebrain','brain stem']
EXCLUDE = ['Vent','None','No atlas','unknown','misc','clear label','head']

HPC_regions = HPC_regions + list(map(str.lower, HPC_regions))
MTL_regions = MTL_regions + list(map(str.lower, MTL_regions))
WM_regions = WM_regions + list(map(str.lower, WM_regions))
LTC_regions = LTC_regions + list(map(str.lower, LTC_regions))
LMB_regions = LMB_regions + list(map(str.lower, LMB_regions))
FRNT_regions = FRNT_regions + list(map(str.lower, FRNT_regions))
PAR_regions = PAR_regions + list(map(str.lower, PAR_regions))
OCC_regions = OCC_regions + list(map(str.lower, OCC_regions))
OTHER = OTHER + list(map(str.lower, OTHER))
EXCLUDE = EXCLUDE + list(map(str.lower, EXCLUDE))
    
def group_elec_regions(region_labels):
    # takes output of get_elec_regions() and assigns grouping into broader region categories
    region_labels = ['None' if v is None else v for v in list(region_labels)]
    grouped_regions = [ [] for _ in range(len(region_labels)) ]
    
    for k1 in np.arange(0, len(region_labels)):
        temp_string = region_labels[k1]
        
        if any([ext in temp_string for ext in HPC_regions]):
            grouped_regions[k1] = 'HPC'
            if 'subcallosal' in temp_string.lower(): grouped_regions[k1] = 'LMB'
        elif any([ext in temp_string for ext in MTL_regions]):
            grouped_regions[k1] = 'MTL'
            # handle edge cases; 'ERC' for ent. cortex is in "opERCulum"
            if 'frontal operculum' in temp_string.lower(): grouped_regions[k1] = 'FRNT'
            if 'central operculum' in temp_string.lower(): grouped_regions[k1] = 'FRNT'
            if 'parietal operculum' in temp_string.lower(): grouped_regions[k1] = 'OTHER'
            if 'precentral' in temp_string.lower(): grouped_regions[k1] = 'FRNT'
            if 'gyrus rectus' in temp_string.lower(): grouped_regions[k1] = 'FRNT'
        elif any([ext in temp_string for ext in WM_regions]):
            grouped_regions[k1] = 'WM'
        elif any([ext in temp_string for ext in LTC_regions]):
            grouped_regions[k1] = 'LTC'
        elif any([ext in temp_string for ext in LMB_regions]):
            grouped_regions[k1] = 'LMB'
        elif any([ext in temp_string for ext in FRNT_regions]):
            # need to assign FRNT before parietal regions since 'angular' is in some FRNT regions
            grouped_regions[k1] = 'FRNT'
        elif any([ext in temp_string for ext in PAR_regions]):
            grouped_regions[k1] = 'PAR'
        elif any([ext in temp_string for ext in OCC_regions]):
            grouped_regions[k1] = 'OCC'
        elif any([ext in temp_string for ext in OTHER]):
            grouped_regions[k1] = 'OTHER'
        elif any([ext in temp_string for ext in EXCLUDE]):
            grouped_regions[k1] = 'NONE'
        else:
            raise ValueError(f'Region label {temp_string} has no matched region. Please update group_elec_regions().')
            
    return grouped_regions