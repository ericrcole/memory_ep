%%% EP_stats

df_dir = './EP_stats_dfs/';

%% figure 3
sdf = readtable([df_dir, 'fig3.csv']);
sdf.ep_corr = atanh(sdf.ep_corr);

disp(size(sdf))
sdf = group_and_average(sdf);
disp(size(sdf))

disp(size(sdf))
%model = fitlme(sdf, 'ep_corr ~ is_LTC*rec_loc');

model = fitlme(sdf, 'ep_corr ~ is_LTC*rec_loc');
%model = fitlme(sdf, 'ep_corr ~ is_LTC*rec_loc + (is_LTC|subject)');
%model = fitlme(sdf, 'ep_corr ~ is_LTC + (is_LTC|sub_tag)');
%maybe just intercept for subject
%nested effect, subject:shank?

disp(model)
disp(model.Coefficients.pValue)
    %groups=stats_df["subject"], vc_formula={"rec_loc": "0 + C(rec_loc)"})


%% figure 4b
sdf = readtable([df_dir, 'fig4_AP.csv']);
sdf.ep_corr = atanh(sdf.ep_corr);


disp(size(sdf))
sdf = group_and_average(sdf);
disp(size(sdf))

%model = fitlme(sdf, 'ep_corr ~ stim_group + (1|rec_loc)');

model = fitlme(sdf, 'ep_corr ~ stim_group*rec_loc');
%model = fitlme(sdf, 'ep_corr ~ stim_group*rec_loc');

disp(model)
disp(model.Coefficients.pValue)
disp(size(sdf))
    %groups=stats_df["subject"], vc_formula={"rec_loc": "0 + C(rec_loc)"})

%% figure 4c
sdf = readtable([df_dir, 'fig4_WM.csv']);
sdf.ep_corr = atanh(sdf.ep_corr);

disp(size(sdf))
sdf = group_and_average(sdf);
disp(size(sdf))

model = fitlme(sdf, 'ep_corr ~ wm_prox*rec_loc');
%model = fitlme(sdf, 'ep_corr ~ wm_prox*rec_loc + (1|rec_region)');
%model = fitlme(sdf, 'ep_corr ~ wm_prox + (1|subject)');

disp(model)
disp(model.Coefficients.pValue)

%% figure 4d
sdf = readtable([df_dir, 'fig4_MTG.csv']);
sdf.ep_corr = atanh(sdf.ep_corr);

non_empty_rows_idx = ~strcmp(sdf.gyrus, "");

    % Keep only the rows that are not empty in the specified column
sdf = sdf(non_empty_rows_idx, :);

disp(size(sdf))
sdf = group_and_average(sdf);
disp(size(sdf))

tmp = sdf.gyrus;
sdf.gyrus(strcmp(tmp,'STG')) = 0;
sdf.gyrus(strcmp(tmp,'ITG')) = 0;
sdf.gyrus(strcmp(tmp,'MTG')) = 1;



model = fitlme(sdf, 'ep_corr ~ gyrus*rec_loc');
%model = fitlme(sdf, 'ep_corr ~ gyrus*rec_loc + (1|rec_region)');
%model = fitlme(sdf, 'ep_corr ~ gyrus');

disp(model)
disp(model.Coefficients.pValue)

%% figure 5b
sdf = readtable([df_dir, 'fig5_FC_v2.csv']);
sdf.ep_corr = atanh(sdf.ep_corr);

disp(size(sdf))
sdf = group_and_average(sdf);
disp(size(sdf))

%model = fitlme(sdf, 'FC ~ is_ep + (1|rec_loc:subject)');
model = fitlme(sdf, 'FC ~ is_ep + (1|subject:rec_loc)');

disp(model)
disp(model.Coefficients.pValue)

%% figure 5d
sdf = readtable([df_dir, 'fig5_BP.csv']);
sdf.ep_corr = atanh(sdf.ep_corr);

disp(size(sdf))
sdf = group_and_average(sdf);
disp(size(sdf))

%model = fitlme(sdf, 'dHFA ~ ep_sig + (ep_sig|subject) + (ep_sig|rec_loc)');
%model = fitlme(sdf, 'dHFA ~ ep_sig + (ep_sig|sub_tag:subject)');
model = fitlme(sdf, 'dHFA ~ ep_sig*rec_loc + (1|subject)');

disp(model)
disp(model.Coefficients.pValue)

%model = fitlme(sdf, 'dtheta ~ ep_sig + (ep_sig|subject) + (ep_sig|rec_loc)');
model = fitlme(sdf, 'dtheta ~ ep_sig*rec_loc + (1|subject)');

disp(model)
disp(model.Coefficients.pValue)

%% figure 5d one-directional test


%model = fitlme(sdf, 'dHFA ~ ep_sig + (ep_sig|subject) + (ep_sig|rec_loc)');
%model = fitlme(sdf, 'dHFA ~ ep_sig + (ep_sig|sub_tag:subject)');
model = fitlme(sdf, 'dHFA ~ 1 + (1|subject)');

disp(model)
disp(model.Coefficients.pValue)

%model = fitlme(sdf, 'dtheta ~ ep_sig + (ep_sig|subject) + (ep_sig|rec_loc)');
model = fitlme(sdf, 'dtheta ~ 1 + (1|subject)');

disp(model)
disp(model.Coefficients.pValue)

% print('Test for HFA change:\n')
% model = smf.mixedlm("dHFA ~ ep_sig", bp_df, groups=bp_df['subject'])
% result = model.fit()
% print(result.summary())
% print(result.pvalues)
% 
% print('Test for theta change:\n')
% model = smf.mixedlm("dtheta ~ ep_sig", bp_df, groups=bp_df['subject'])
% result = model.fit()
% print(result.summary())
% print(result.pvalues)

%% 
%disp(mode_categorical(sdf.stim_loc))
sdf_test = group_and_average(sdf)

function T_out = group_and_average(T)
%GROUP_AND_AVERAGE Group table by sub_tag and rec_region.
%   Averages numeric columns (ignoring NaNs),
%   preserves most common string/categorical values (ignoring missing),
%   and outputs one row per unique (sub_tag, rec_region).

% Group by keys
[G, groupKeys] = findgroups(T(:, {'sub_tag', 'rec_region'}));

% Initialize output table with grouping keys
T_out = groupKeys;

% Get other variable names
vars = setdiff(T.Properties.VariableNames, {'sub_tag', 'rec_region'});

for v = vars
    col = T.(v{1});
    
    if isnumeric(col)
        % Average numeric columns, ignoring NaN
        avgVals = splitapply(@(x) mean(x, 'omitnan'), col, G);
        T_out.(v{1}) = avgVals;
        
    elseif iscellstr(col) || isstring(col) || iscategorical(col)
        % Most common (mode) string/categorical, ignoring missing
        modeVals = splitapply(@(x) mode_categorical(x), col, G);
        T_out.(v{1}) = modeVals;
        
    else
        % Fallback: take first value per group
        firstVals = splitapply(@(x) x(1), col, G);
        T_out.(v{1}) = firstVals;
    end
end

end

% --- Helper function for most common value (ignores missing) ---
function val = mode_categorical(x)
    % Convert to string array for uniform handling
    if iscell(x), x = string(x); end
    x = x(~ismissing(x)); % remove missing entries
    if isempty(x)
        val = missing;
        return;
    end
    cats = unique(x);
    counts = arrayfun(@(c) sum(x == c), cats);
    [~, idx] = max(counts);
    val = cats(idx);
end
