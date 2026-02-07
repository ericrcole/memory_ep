import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.markers import TICKDOWN
import seaborn as sns

from scipy import stats
from scipy.stats import ttest_1samp, ttest_rel
from statsmodels.stats.multitest import fdrcorrection


''' TODO
extend to retrieval period events
extend to non-FR-style experiments
'''

def cleanEvents(word_evs_df, rec_evs_df=None, word_eeg=None, rec_eeg=None, drop_list=True, list_length=None, min_events=None, drop_practice_list=True):
    '''
    Performs several common data cleaning operations on CMLReaders events dataframes.
    
    Excludes lists/events in events dataframe for any of the following (optional) conditions:
    1. List is a practice list (list ID values < 1)
    2. Incorrect list length
    3. Non-RepFR: Lists contain duplicate words (drop list otherwise)
    4. RepFR: Lists with non-standard repeats values. We could potentially fix this by looking at the item numbers.
    5. eegoffset < 0, indicating there is no EEG for this event and it needs to be removed (and probably the whole list with it since this typically means the EEG was not recording for the whole list).
    6. Retrieval event "serialpos" = -999 indicates an intrusion. Any other coded retrieval values for e.g., previous list vs. out-of-entire-task intrusions?
    7. Dropping lists or events with NaNs and infinities
    
    Excludes entirety of input dataframes with fewer than min_events items after exclusions
    
    
    TODO:
    Known data corrections:
    1. Fix EEG timing offset for retrieval period events for a subset of patients who ran FR1, catFR1, and maybe other FRx/catFRx tasks 
    (John wrote about this on the Wiki)
    2. ISI length changed somewhere in SYS3 I think (Dani reported on this for CED, 11/18/21; I have the slides for more details)
    3. Enforce electrode pair distance <= 20 mm (drop pair otherwise)
    
    Other general quality checks:
    1. Math distractor performance thresholds (requires evs_df to contain all events)
    
    param word_evs_df: pd.DataFrame, (encoding) WORD events dataframe
    param rec_evs_df: pd.DataFrame, (recall period) REC_WORD events dataframe
    param word_eeg: xr.DataArray, EEG data (with axes "frequency", "word_events", and "channel") to filter
    param rec_eeg: xr.DataArray, EEG data (with axes "frequency", "rec_word_events", and "channel") to filter
    param drop_list=True: bool, whether to drop lists with the above list condition violations or only the individual events.
    param list_length: int, correct list length.
    param min_events: int, minimum number of word events (after exclusions) before entire dataframe is excluded.
    param drop_practice_list: bool, whether to drop practice lists. Default: True
    returns: word_evs_df_masked, pd.DataFrame, copy of <events> dataframe with excluded events removed
             word_mask, ndarray[bool], mask array indicating events not excluded
             word_eeg_masked, xr.DataArray, copy of <eeg> with excluded events removed (if word_eeg is not None)
             rec_evs_df_masked, pd.DataFrame, copy of <events> dataframe with excluded events removed (if rec_evs_df is not None)
             rec_mask, ndarray[bool], mask array indicating events not excluded (if rec_evs_df is not None)
             rec_eeg_masked, xr.DataArray, copy of <eeg> with excluded events removed (if rec_evs_df and rec_eeg are not None)
   '''
    
    if not drop_list:
         raise NotImplementedError
    
    # initialize mask and remove practice lists
    if drop_practice_list:
        word_mask = np.array(word_evs_df.list > 0).astype(bool)
        if rec_evs_df is not None: rec_mask = np.array(rec_evs_df.list > 0).astype(bool)
    else:
        word_mask = np.ones(len(word_evs_df)).astype(bool)
        if rec_evs_df: rec_mask = np.ones(len(rec_evs_df)).astype(bool)
    
    if word_eeg is not None:
        assert "event" in word_eeg.coords, f"'event' coord not present in word_eeg:\n{word_eeg.coords}"
        len_eeg = len(word_eeg.coords["event"])
        len_evs = len(word_evs_df)
        assert len_eeg==len_evs, f"len(word_eeg) ({len_eeg}) not equal to len(word_evs_df) ({len_evs})"

    if rec_eeg is not None: assert rec_evs_df is not None, "Must include rec_evs_df if rec_eeg is included."
    if rec_eeg is not None:
        assert "event" in rec_eeg.coords, f"'event' coord not present in rec_eeg:\n{rec_eeg.coords}"
        len_eeg = len(rec_eeg.coords["event"])
        len_evs = len(rec_evs_df)
        assert len_eeg==len_evs, f"len(rec_eeg) ({len_eeg}) not equal to len(rec_evs_df) ({len_evs})"

    # iterate through unique subjects and sessions to allow for loading across different subjects/sessions
    for s in np.unique(word_evs_df.subject):
        sub_df = word_evs_df.loc[word_evs_df["subject"]==s]
        for sess in np.unique(sub_df.session):
            sess_df = sub_df.loc[sub_df["session"]==sess]
            for li in np.unique(sess_df.list):
                drop_li = False
                list_df = sess_df.loc[sess_df["list"]==li]
                # inverted mask
                list_idx = np.array((word_evs_df["subject"] != s) |\
                                    (word_evs_df["session"] != sess) |\
                                    (word_evs_df["list"] != li))
                if rec_evs_df is not None:
                    rec_list_idx = np.array((rec_evs_df["subject"] != s) |\
                                            (rec_evs_df["session"] != sess) |\
                                            (rec_evs_df["list"] != li))

                if len(list_df) != list_length:
                    print(f"List {li} sess {sess} sub {s} has length {len(list_df)} != {list_length} and has been excluded.")
                    drop_li = True
                    
                if word_eeg is not None:
                    list_eeg = word_eeg.loc[:, ~list_idx]
                    if np.any(np.isnan(list_eeg.data)):
                        print(f"Contains NaNs: Sub {s} sess {sess} list {li} (encoding word events) is excluded.")
                        drop_li = True
                    if np.any(np.isinf(list_eeg.data)):
                        print(f"Contains Infs: Sub {s} sess {sess} list {li} (encoding word events) is excluded.")
                        drop_li = True

                if rec_eeg is not None:
                    rec_list_eeg = rec_eeg.loc[:, ~rec_list_idx]
                    if np.any(np.isnan(rec_list_eeg.data)):
                        print(f"Contains NaNs: Sub {s} sess {sess} list {li} (recall word events) is excluded.")
                        drop_li = True
                    if np.any(np.isinf(rec_list_eeg.data)):
                        print(f"Contains Infs: Sub {s} sess {sess} list {li} (recall word events) is excluded.")
                        drop_li = True

                if drop_li:
                    word_mask = np.logical_and(word_mask, list_idx)
                    if rec_evs_df is not None: rec_mask = np.logical_and(rec_mask, rec_list_idx)

    n_events = sum(word_mask.astype(int))
    if min_events is not None and n_events < min_events:
        print(f"Number of remaining word (encoding) events after exclusions {n_events} < min_events = {min_events}. Dropping all events.")
        word_mask = np.zeros(word_mask.shape).astype(bool)
        if rec_evs_df is not None: rec_mask = np.zeros(rec_mask.shape).astype(bool)
    
    word_evs_df_masked = word_evs_df.copy(deep=True)
    word_evs_df_masked = word_evs_df_masked.loc[word_mask]
    return_tuple = (word_evs_df_masked, word_mask)
    if word_eeg is not None:
        word_eeg_masked = word_eeg.copy(deep=True).loc[:, word_mask]
        return_tuple = (*return_tuple, word_eeg_masked)

    if rec_evs_df is not None:
        rec_evs_df_masked = rec_evs_df.copy(deep=True)
        rec_evs_df_masked = rec_evs_df_masked.loc[rec_mask]
        return_tuple = (*return_tuple, rec_evs_df_masked, rec_mask)
        if rec_eeg is not None: 
            rec_eeg_masked = rec_eeg.copy(deep=True).loc[:, rec_mask]
            return_tuple = (*return_tuple, rec_eeg_masked)
    
    return return_tuple

def hedges_g(outcomes1, outcomes2):
    n1 = len(outcomes1); n2 = len(outcomes2)
    mu1 = outcomes1.mean(); mu2 = outcomes2.mean()
    var1 = np.var(outcomes1, ddof=1); var2 = np.var(outcomes2, ddof=1)
    sd_pooled = np.sqrt(((n1-1)*var1 + (n2-1)*var2)/(n1 + n2 - 2))

    g = (mu2 - mu1)/sd_pooled
    # population effect correction
    g *= 1 - 3/(4*(n1 + n2) - 9)
    return g

# R-style summary stats
def summary(a):
    _, minmax, mean, _, _, _ = stats.describe(a)
    iqr_lower, iqr_upper = stats.scoreatpercentile(a, 25), stats.scoreatpercentile(a, 75)
    return {"min": minmax[0], "IQR_25": iqr_lower, "mean": mean, "IQR_75": iqr_upper, "max": minmax[1], "std": np.std(a, ddof=1)}

def capitalize_first(s):
    return s[:1].capitalize() + s[1:]

def within_subject_se(block_factor, indep_factor, dep_factor, df, norm_type="cousineau", num_indep=None, return_df=False):
    '''
    :param block_factor: str, column name of block (between-subjects) factor
    :param indep_factor: str, column name of independent (within-subjects) factor
    :param dep_factor: str, column name of dependent variable
    :param df: DataFrame, df with data
    :param norm_type: str (Optional), type of within-subject error bars. Only "cousineau" supported for now.
    :param num_indep: int (Optional), number of independent factors for correction factors. Allows for excluding NaN values.
    :param return_df: bool (Optional), whether to return within-subjects mean-normalized dataframe
    '''
    
    # within-subjects variance correction for error bars from Cousineau, 2005
    # requires correction factor of M/(M-1) where M is the number of within-block/subject conditions (Morey, 2008)
    if norm_type == "cousineau":
        df_norm = df.copy()
        grand_mean = df_norm[dep_factor].mean()
        for b in np.unique(df_norm[block_factor]):
            temp = df_norm[df_norm[block_factor] == b][dep_factor]
            df_norm.loc[df_norm[block_factor] == b, dep_factor] = temp.sub(temp.mean() - grand_mean)

        se = np.array(df_norm.groupby(indep_factor)[dep_factor].sem(ddof=1).reset_index()[dep_factor])

        if num_indep is None: num_indep = se.shape[0]
        correction = num_indep/(num_indep - 1)
        se *= correction
        
    else: raise ValueError

    if return_df: return se, df_norm
    else: return se

# TODO pass in arbitrary matplotlib args as a dict, remove misc. args that were added ad hoc
def error_line_plot(block, indep, dep, df, within=True, label="", num_indep=None, order_indep=None, make_fig=True, fill_between=False, bar_plot=False, linestyle="-"):
    if within: se = within_subject_se(block, indep, dep, df, num_indep=num_indep)
    else: se = np.array(df.groupby(indep)[dep].sem(ddof=1))
    within = df.groupby(indep)[dep].mean().reset_index()
    within["sem"] = se
    # reorder categorical (string-type) variables manually
    if order_indep:
        for ind in np.unique(within[indep]): within.loc[within[indep] == ind, "order"] = order_indep[ind]
        within = within.sort_values(["order", indep])
    # capitalize string-type independent variables
    if isinstance(within.loc[0, indep], str):
        for i in range(len(within)): within.loc[i, indep] = capitalize_first(within.loc[i, indep])

    if make_fig: fig = plt.figure(figsize=(5, 5))
    if fill_between:
        plt.plot(within[indep], within[dep], label=label, linestyle=linestyle)
        plt.fill_between(within[indep], within[dep] + within["sem"], within[dep] - within["sem"], alpha=0.2)
#         plt.errorbar(within[indep], within[dep], yerr=within["sem"], marker='.', markersize=12, capsize=5, markeredgewidth=2, label=label)
    elif bar_plot:
        plt.bar(within[indep], within[dep], label=label, alpha=0.5)
        plt.errorbar(within[indep], within[dep], yerr=within["sem"], marker='.', markersize=12, capsize=5, markeredgewidth=2, label=label, linestyle="none")
    else:
        plt.errorbar(within[indep], within[dep], yerr=within["sem"], marker='.', markersize=12, capsize=5, markeredgewidth=2, label=label, linestyle=linestyle)
    min_rcr = np.min(within[dep] - within["sem"])
    max_rcr = np.max(within[dep] + within["sem"])
    range_rcr = max_rcr - min_rcr
    plt.ylim(bottom=min_rcr - 0.05*range_rcr if not bar_plot else 0.0, top=max_rcr + 0.05*range_rcr)
    plt.xticks(fontsize=15); plt.yticks(fontsize=15)
    if make_fig: return within, fig
    else: return within

def makePairwiseComparisonPlot(comp_data, comp_names, col_names, figsize=(7, 4), connect_samples=True, test_pairs=None, connect_errorbars=False):
    # make a pairwise comparison errorbar plot with swarm and FDR significance overlaid
    # comp_data: list of vectors of pairwise comparison data
    # comp_names: list of labels for each pairwise comparison
    # col_names: list of 2 names: 1st is what is in data, 2nd is what the grouping of the labels 
    # connect_samples: bool, whether to draw lines between corresponding samples across groups. 
    
    # make dataframe
    comp_df = pd.DataFrame(columns=col_names)
    for i in range(len(comp_data)):
        # remove NaNs
        comp_data[i] = np.array(comp_data[i])[~np.isnan(comp_data[i])]
        
        temp = pd.DataFrame(columns=col_names)
        temp['pairwise_data'] = comp_data[i]
        temp['grouping'] = np.tile(comp_names[i], len(comp_data[i]))
        comp_df = comp_df.append(temp, ignore_index=False, sort=True)

    figSub, axSub = plt.subplots(1, 1, figsize=figsize)
    sns.swarmplot(x='grouping', y='pairwise_data', data=comp_df, ax=axSub, size=3, color=(1.0, 0, 0.), alpha=0.4)
    axSub.set_xticklabels(axSub.get_xmajorticklabels(), fontsize = 15)
    plt.yticks(fontsize=15)

    if len(comp_data) > 1:
        p_values, fdr_pvalues = pairwise_tests(comp_data, test_pairs=test_pairs, verbose=True)
    else: p_values = None; fdr_pvalues = None

    if connect_samples:
        for i in range(len(comp_data) - 1):
            assert len(comp_data[i]) == len(comp_data[i+1]), "All sample vectors must have same length to connect samples."
            
            locs0 = axSub.get_children()[i].get_offsets()
            locs1 = axSub.get_children()[i+1].get_offsets()

            for i in range(locs1.shape[0]):
                x = [locs0[i, 0], locs1[i, 0]]
                y = [locs0[i, 1], locs1[i, 1]]
                axSub.plot(x, y, color="black", alpha=0.05)
    
    axSub.errorbar(range(len(comp_names)), [np.mean(i) for i in comp_data], 
                   yerr = [np.std(i, ddof=1)/np.sqrt(len(i)) for i in comp_data], 
                   color = (0.0, 0.0, 1.0), marker='.', markersize=15, capsize=9, markeredgewidth=1.5, alpha=1.0,
                   linestyle="-" if connect_errorbars else "")
    axSub.plot([axSub.get_xlim()[0], axSub.get_xlim()[1]], [0, 0], linewidth=2, linestyle='--', color=(0, 0, 0), label='_nolegend_')

    axSub.set_ylim(np.min([0.45, np.min(comp_data) - 0.05]), np.min([np.max([1.0, np.max(comp_data) + 0.05]), 1.2]))
    plt.xlabel(col_names[0], size=20)
    plt.ylabel(col_names[1], size=20)
    figSub.tight_layout()

    return p_values, fdr_pvalues, figSub

# adds print statements and data formatting to makePairwiseComparisonPlot()
def outcome_comparison_plot(data_dict, filter_names=None, metric_name="AUC", connect_samples=True, connect_errorbars=False, test_pairs=None, figsize=(5, 5)):
    for n in filter_names:
        print(f"Model {n}: mean {metric_name} ± SE: ", str(np.round(100*np.nanmean(data_dict[n]),2))+' ± '\
              +str(np.round(100*np.nanstd(data_dict[n], ddof=1)/np.sqrt(len(data_dict[n])),2)))

    comps = [data_dict[n] for n in filter_names]
    comp_data = []
    for dataset in comps:
        comp_data.append(dataset)
    comp_names = [f'{capitalize_first(n)}' for n in filter_names]
    col_names = [r'Model', f'{metric_name} $\pm$ 1 SE']

    fig = makePairwiseComparisonPlot(comp_data, comp_names, col_names, 
                                       figsize=figsize, 
                                       connect_samples=connect_samples,
                                       connect_errorbars=connect_errorbars,
                                       test_pairs=test_pairs)
    plt.plot([-0.5, 6.5], [0.5, 0.5], '--')
    return fig

def significance_bar(start, end, height, displaystring=None, pval=None, linewidth=1.2, markersize=8, boxpad=0.3, fontsize=15, color='k'):
    if displaystring is None:
        assert pval is not None
        displaystring = "***" if pval < 0.001 else " **" if pval < 0.01 else " * " if pval < 0.05 else "n.s."

    # draw a line with downticks at the ends
    plt.plot([start,end],[height]*2,'-',color = color,lw=linewidth,marker = TICKDOWN,markeredgewidth=linewidth,markersize = markersize)
    # draw the text with a bounding box covering up the line
    plt.text(0.5*(start+end),height,displaystring, ha = 'center', va='center' if "*" in displaystring else "bottom", size = fontsize)

def regplot(df, indep, dep, r_x=0.03, r_y=0.87):
    ax = sns.regplot(x=indep, y=dep, data=df)
    r, p = stats.pearsonr(df[indep], df[dep])
    ax.text(r_x, r_y, f"r = {r:0.3}\np = {p:0.3}", transform=ax.transAxes, size=12)
    plt.xticks(size=15); plt.yticks(size=15)

def split_df(df, col, splits=2):
    l = len(df); assert l >= splits
    sep = np.array([round(a) for a in np.linspace(0, l, splits + 1)])
    df_split = df.loc[:, [col]].copy()
    df_split["split"] = [i for i in range(splits) for _ in range(sep[i], sep[i+1])]
    return df_split

def pairwise_tests(data, test_pairs=None, verbose=False):
    '''
    FDR-corrected pairwise tests (paired t-tests only for now)
    :param data: ndarray (samples, observations per sample)
    :param test_pairs (Optional): list[tuple[int, int]], list of tuples containing indices of paired samples (rows in data) to test
    :param verbose: bool (Optional)
    '''
    p_values = []
    if test_pairs is None:
        if verbose: print("FDR-corrected paired t-tests of the first sample vs. the others:")
        for i in range(1, len(data)):
            p_values.append(ttest_rel(data[i], data[0])[1])
    else:
        if verbose:
            print("FDR-corrected paired t-tests:")
        for i, j in test_pairs:
            p_values.append(ttest_rel(data[i], data[j])[1])
    # use positive dependence assumption given the comparisons are against the same "control" sample, leading to correlated p-values.
    if test_pairs is None:
        sig_after_correction, fdr_pvalues = fdrcorrection(p_values, method="poscorr")
    else:
        print("Warning: pairwise_tests falling on back on more conservative FDR method assuming negative correlation of p-values for non-None test_pairs parameter.")
        sig_after_correction, fdr_pvalues = fdrcorrection(p_values, method="negcorr")
    
    if verbose: 
        print("p-values: ", p_values)
        print('FDR-corrected p-values: ', fdr_pvalues)
    return p_values, fdr_pvalues

# adapted from https://zhiyzuo.github.io/Pearson-Correlation-CI-in-Python/
def pearsonr_ci(x,y,alpha=0.05,fisher=False):
    ''' calculate Pearson correlation along with the confidence interval using scipy and numpy
    Parameters
    ----------
    x, y : iterable object such as a list or np.array
      Input for correlation calculation
    alpha : float
      Significance level. 0.05 by default
    Returns
    -------
    r : float
      Pearson's correlation coefficient
    pval : float
      The corresponding p value
    lo, hi : float
      The lower and upper bound of confidence intervals
    '''

    r, p = stats.pearsonr(x,y)
    # Fisher's transformation (more accurate than standard method below according to Dingman & Perry, 2015)
    if fisher:
        r_z = np.arctanh(r)
        se = 1/np.sqrt(x.size-3)
        z = stats.norm.ppf(1-alpha/2)
        lo_z, hi_z = r_z-z*se, r_z+z*se
        lo, hi = np.tanh((lo_z, hi_z))
    else:
        # standard method (Bowley, 1928)
        se = (1 - r**2)/np.sqrt(len(x) - 1)
        lo, hi = r - se, r + se
    return r, p, (lo, hi)

def autocorr_seq(arr, conf=0.95):
    '''
    Computes autocorrelations, CIs, and p-values for a collection of non-overlapping sequences of equal length
    :param arr: ndarray (n_sequences, sequence_length)
    '''
    corrs = list(); cis = list(); ps = list()
    for i in range(arr.shape[1]):
        x = arr[:, i:]
        y = arr[:, :-i] if i > 0 else arr
        r, p, ci = pearsonr_ci(x.reshape(-1), y.reshape(-1), alpha=1-conf)
        corrs.append(r); cis.append(ci); ps.append(p)
    return corrs, cis, ps

# aggregate correlations via Fisher transformations
def aggregate_corrs(corrs, axis=None):
    return np.tanh(np.nanmean(np.arctanh(corrs), axis=axis))

if __name__ == "__main__":
    import pandas as pd
    from functools import reduce
    
    plot = False
    
    list_len = 12
    num_lists = 3
    
#     # test item-level autocorrelation computations
#     arr = np.random.normal(size=(500000, list_len))
#     autocorrs, cis, ps = autocorr_seq(arr)
#     # quick sanity check that autocorrelations of IID white noise are approximately zero; may randomly (but rarely) fail
#     assert np.all(np.abs(np.array(autocorrs[1:])) < 0.01)
    
#     # test item-level autocorrelation computations with controlled autocorrelations from AR(1) autoregression
#     true_autoreg = 0.4
#     arr = np.random.normal(size=(500000, list_len + 1))
#     arr = true_autoreg * arr[:, :list_len] + arr[:, 1:]
#     autocorrs, cis, ps = autocorr_seq(arr)
#     true_autocorr = true_autoreg/(1 + true_autoreg**2)
#     assert np.all(np.abs(np.array(autocorrs[1]) - true_autocorr) < 0.01) and np.all(np.abs(np.array(autocorrs[2:])) < 0.01)

    
#     recall_list = [1, 0, 0, 0,   0, 0, 0, 0,   0,
#                    1, 1, 0, 0,   0, 1, 0, 0,   0, 0, 0, 1,
#                    0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0
#                    ]
#     # test list length exclusion
#     df = pd.DataFrame({"subject": ["Rtest"]*len(recall_list), "session": [0]*len(recall_list), 
#           "list": [1] * (list_len-3) + [2] * list_len + [3] * (list_len-1),
#           "recalled": recall_list
#           })
#     cleaned_df, mask, rec_cleaned_df, rec_mask = cleanEvents(word_evs_df=df, word_eeg=None, rec_evs_df=df, rec_eeg=None, drop_list=True, list_length=list_len, min_events=None)
#     correct_df = pd.DataFrame({"subject": ["Rtest"]*list_len, "session": [0]*list_len, 
#           "list": [2] * list_len, "recalled": [1, 1, 0, 0,   0, 1, 0, 0,   0, 0, 0, 1]})
#     assert (correct_df == cleaned_df.values).all().all(), "List length exclusion test failed for word events."
#     assert (correct_df == rec_cleaned_df.values).all().all(), "List length exclusion test failed for recall events."

#     # test practice list exclusion
#     df = pd.DataFrame({"subject": ["Rtest"]*list_len*3, "session": [0]*list_len*3, 
#           "list": [0] * list_len + [1] * list_len + [2] * list_len,
#           "recalled": [1, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 1,
#                        1, 1, 0, 0,   0, 1, 0, 0,   0, 0, 0, 1,
#                        0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 1
#                        ]
#           })

#     cleaned_df, mask, rec_cleaned_df, rec_mask = cleanEvents(word_evs_df=df, word_eeg=None, rec_evs_df=df, rec_eeg=None, drop_list=True, list_length=list_len, min_events=None)
#     correct_df = pd.DataFrame({"subject": ["Rtest"]*list_len*2, "session": [0]*list_len*2, 
#           "list": reduce(lambda a, b : a + b, [[i+1] * list_len for i in range(2)]),
#           "recalled": [1, 1, 0, 0,   0, 1, 0, 0,   0, 0, 0, 1,
#                        0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 1
#                        ]
#           })
#     assert (correct_df == cleaned_df.values).all().all(), "Practice list exclusion test failed for word events."
#     assert (correct_df == rec_cleaned_df.values).all().all(), "Practice list exclusion test failed for recall events."

#     # test NaN exclusion for eeg xarrays
#     df = pd.DataFrame({"subject": ["Rtest"]*list_len*5, "session": [0]*list_len*5, 
#           "list": [1] * list_len + [2] * list_len + [3] * list_len + [4] * list_len + [5] * list_len,
#           "recalled": [1, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 1,
#                        1, 1, 0, 0,   0, 1, 0, 0,   0, 0, 0, 1,
#                        0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 1,
#                        1, 0, 0, 1,   0, 1, 0, 1,   1, 0, 0, 1,
#                        0, 0, 1, 1,   1, 0, 1, 0,   0, 1, 0, 1,
#                        ]
#           })

#     n_events = len(df["recalled"])
#     eeg = xr.DataArray(data=np.arange(n_events * 4).astype(float).reshape(2, n_events, 2),
#                        coords={"frequency": [1, 10], "event": [i for i in range(n_events)], "channel": [1, 2]},
#                        dims=["frequency", "event", "channel"])
#     eeg.loc[1, list_len + 5, 1] = np.nan  # NaN in second list
#     eeg.loc[1, list_len*3 + 5, 1] = np.inf  # Inf in fourth list
#     cleaned_df, mask, cleaned_eeg, rec_cleaned_df, rec_mask, rec_cleaned_eeg = cleanEvents(word_evs_df=df, word_eeg=eeg, rec_evs_df=df, rec_eeg=eeg, drop_list=True, list_length=list_len, min_events=None)
# #     cleaned_df, mask, rec_cleaned_df, rec_mask = cleanEvents(word_evs_df=df, word_eeg=None, rec_evs_df=df, drop_list=True, list_length=list_len, min_events=24)
# #     correct_df = pd.DataFrame({"subject": [], "session": [], "list": [], "recalled": []})
# #     assert (correct_df == cleaned_df.values).all().all(), "Min events exclusion test failed."
# #     assert (correct_df == rec_cleaned_df.values).all().all(), "Min events exclusion test failed."
#     correct_df = pd.DataFrame({"subject": ["Rtest"]*list_len*3, "session": [0]*list_len*3, 
#           "list": [1] * list_len + [3] * list_len + [5] * list_len,
#           "recalled": [1, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 1,
#                        0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 1,
#                        0, 0, 1, 1,   1, 0, 1, 0,   0, 1, 0, 1,
#                        ]
#           })
#     correct_eeg = xr.DataArray(data=np.arange(n_events * 4).astype(float).reshape(2, n_events, 2),
#                        coords={"frequency": [1, 10], "event": [i for i in range(n_events)], "channel": [1, 2]},
#                        dims=["frequency", "event", "channel"])
#     m = np.ones(n_events).astype(bool)
#     m[12:24] = False
#     m[36:48] = False
#     correct_eeg = correct_eeg.loc[:, m]
#     assert (correct_df == cleaned_df.values).all().all() and\
#             (cleaned_eeg == correct_eeg).all().all(), "EEG data NaN/Inf value list exclusion test failed for word events."
#     assert (correct_df == rec_cleaned_df.values).all().all() and\
#             (rec_cleaned_eeg == correct_eeg).all().all(), "EEG data NaN/Inf value list exclusion test failed for recall events."


    
#     # test list length exclusion
#     recall_list = [1, 0, 0, 0,   0, 0, 0, 0,   0,
#                    1, 1, 0, 0,   0, 1, 0, 0,   0, 0, 0, 1,
#                    0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0
#                    ]
#     df = pd.DataFrame({"subject": ["Rtest"]*len(recall_list), "session": [0]*len(recall_list), 
#           "list": [1] * (list_len-3) + [2] * list_len + [3] * (list_len-1),
#           "recalled": recall_list
#           })
#     cleaned_df, mask, rec_cleaned_df, rec_mask = cleanEvents(word_evs_df=df, word_eeg=None, rec_evs_df=df, drop_list=True, list_length=list_len, min_events=24)
#     correct_df = pd.DataFrame({"subject": [], "session": [], "list": [], "recalled": []})
#     assert (correct_df == cleaned_df.values).all().all(), "Min events exclusion test failed for word events."
#     assert (correct_df == rec_cleaned_df.values).all().all(), "Min events exclusion test failed for recall events."
    
