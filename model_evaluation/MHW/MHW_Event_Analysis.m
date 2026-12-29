%% ================================================================
%  Yellow-Bohai Sea MHW Evaluation, 2022-2023
%
%  Figure panel labels:
%    Figure 1: (a), centered below Date label
%    Figure 2: (b), centered below Date label
%    Figure 3: left (a), right (b), below rotated x tick labels
%
%  Original MHW calculation workflow is retained.
%% ================================================================

clc;
clear;
close all;

%% 1. User settings

data_path = 'Z:\OSTIA\OSTIA';
output_dir = './MSCT-PE-FVCOM-results_2010_2023';

file_fvcom = fullfile(output_dir, ...
    'MSCT-PE-FVCOM_test_fvcom.npy');
file_corrected = fullfile(output_dir, ...
    'MSCT-PE-FVCOM_test_predictions.npy');
file_ostia = fullfile(output_dir, ...
    'MSCT-PE-FVCOM_test_observations.npy');
file_mask = fullfile(output_dir, ...
    'MSCT-PE-FVCOM_test_mask.npy');
file_dates = fullfile(output_dir, ...
    'MSCT-PE-FVCOM_test_dates_unix_ns.npy');

lon_min = 117;
lon_max = 127;
lat_min = 35.5;
lat_max = 41.5;

clim_start = datetime(1982,1,1);
clim_end   = datetime(2021,12,31);

det_start = datetime(2022,1,1);
det_end   = datetime(2023,12,31);

percentile_threshold = 90;
window_half_width = 5;
smooth_window = 31;
minimum_duration = 5;
maximum_gap = 2;

result_dir = fullfile(output_dir,'MHW_2022_2023_results');
if ~exist(result_dir,'dir')
    mkdir(result_dir);
end

%% 1.1 Figure style

FONT_NAME = 'Times New Roman';

FONT_SIZE_AXIS = 14;
FONT_SIZE_LABEL = 16;
FONT_SIZE_TITLE = 18;
FONT_SIZE_LEGEND = 14;
FONT_SIZE_SUBTITLE = 14;
FONT_SIZE_BAR_TICK = 14;
FONT_SIZE_PANEL = 18;

AXIS_LINE_WIDTH = 1.0;
LINE_WIDTH_OSTIA = 1.5;
LINE_WIDTH_MODEL = 1.3;
LINE_WIDTH_THRESHOLD = 1.5;
FIGURE_DPI = 300;

set(groot, ...
    'defaultAxesFontName',FONT_NAME, ...
    'defaultTextFontName',FONT_NAME, ...
    'defaultAxesFontSize',FONT_SIZE_AXIS, ...
    'defaultTextFontSize',FONT_SIZE_AXIS, ...
    'defaultAxesLineWidth',AXIS_LINE_WIDTH, ...
    'defaultAxesTickDir','out', ...
    'defaultAxesBox','on', ...
    'defaultLegendFontName',FONT_NAME, ...
    'defaultLegendFontSize',FONT_SIZE_LEGEND, ...
    'defaultLegendBox','off', ...
    'defaultLineLineWidth',LINE_WIDTH_MODEL);

fprintf('\n====================================================\n');
fprintf('YELLOW-BOHAI SEA MHW EVALUATION: 2022-2023\n');
fprintf('====================================================\n');

%% 2. Check required files

required_files = {file_fvcom; file_corrected; file_ostia; file_mask; file_dates};

for k = 1:numel(required_files)
    if ~exist(required_files{k},'file')
        error('Required file not found: %s',required_files{k});
    end
end

if exist('readNPY','file') ~= 2
    error('Cannot find readNPY.m. Add npy-matlab to the MATLAB path.');
end

%% 3. Load daily SST arrays

fprintf('\nStep 1: Loading daily SST arrays...\n');

fvcom_all = double(readNPY(file_fvcom));
corrected_all = double(readNPY(file_corrected));
ostia_all = double(readNPY(file_ostia));
mask_all = double(readNPY(file_mask));
dates_raw = readNPY(file_dates);

model_dates = convertNpyDates(dates_raw);
model_dates = model_dates(:);

fprintf('FVCOM shape:     %s\n',mat2str(size(fvcom_all)));
fprintf('Corrected shape: %s\n',mat2str(size(corrected_all)));
fprintf('OSTIA shape:     %s\n',mat2str(size(ostia_all)));
fprintf('Mask shape:      %s\n',mat2str(size(mask_all)));
fprintf('Date count:      %d\n',numel(model_dates));

if size(fvcom_all,1) ~= numel(model_dates)
    error('The first SST dimension does not match the number of dates.');
end

if ~isequal(size(fvcom_all),size(corrected_all),size(ostia_all),size(mask_all))
    error('The four SST/mask arrays do not have identical dimensions.');
end

if any(isnat(model_dates))
    error('NaT values were found in the model date array.');
end

if numel(unique(model_dates)) ~= numel(model_dates)
    error('Duplicate dates were found in the model date array.');
end

[model_dates,sort_idx] = sort(model_dates);
fvcom_all = fvcom_all(sort_idx,:,:);
corrected_all = corrected_all(sort_idx,:,:);
ostia_all = ostia_all(sort_idx,:,:);
mask_all = mask_all(sort_idx,:,:);

fprintf('Model date range: %s to %s\n', ...
    datestr(model_dates(1)),datestr(model_dates(end)));

%% 4. Extract 2022-2023 evaluation period

fprintf('\nStep 2: Extracting 2022-2023 data...\n');

target_dates = (det_start:caldays(1):det_end)';
n_target = numel(target_dates);

% Keep the complete daily calendar; missing days remain NaN.
fvcom_daily = nan(n_target,1);
corrected_daily = nan(n_target,1);
ostia_daily = nan(n_target,1);

for k = 1:numel(model_dates)

    d = model_dates(k);
    if d < det_start || d > det_end
        continue;
    end

    day_idx = find(target_dates == d,1);
    if isempty(day_idx)
        continue;
    end

    f = squeeze(fvcom_all(k,:,:));
    c = squeeze(corrected_all(k,:,:));
    o = squeeze(ostia_all(k,:,:));
    m = squeeze(mask_all(k,:,:));

    valid = isfinite(f) & isfinite(c) & isfinite(o) & (m > 0.5);

    if any(valid(:))
        fvcom_daily(day_idx) = mean(f(valid),'omitnan');
        corrected_daily(day_idx) = mean(c(valid),'omitnan');
        ostia_daily(day_idx) = mean(o(valid),'omitnan');
    end
end

fprintf('Target calendar days: %d\n',n_target);
fprintf('Valid OSTIA days: %d\n',sum(isfinite(ostia_daily)));
fprintf('Valid FVCOM days: %d\n',sum(isfinite(fvcom_daily)));
fprintf('Valid corrected days: %d\n',sum(isfinite(corrected_daily)));

daily_table = table(target_dates,ostia_daily,fvcom_daily,corrected_daily, ...
    'VariableNames',{'Date','OSTIA_SST','FVCOM_SST','Corrected_SST'});

writetable(daily_table, ...
    fullfile(result_dir,'Regional_mean_SST_2022_2023.csv'));

%% 5. Read OSTIA 1982-2021 climatology

fprintf('\nStep 3: Reading OSTIA climatology data...\n');

clim_dates = (clim_start:caldays(1):clim_end)';
n_clim = numel(clim_dates);
ostia_clim_daily = nan(n_clim,1);

years_clim = 1982:2021;
first_file = true;

for y = years_clim

    file_name = sprintf('OSTIA_%d0101_%d0101.nc',y,y+1);
    file_path = fullfile(data_path,file_name);

    if ~exist(file_path,'file')
        warning('Missing OSTIA file: %s',file_path);
        continue;
    end

    fprintf('Reading: %s\n',file_name);

    if first_file
        lon = double(ncread(file_path,'lon'));
        lat = double(ncread(file_path,'lat'));

        [~,lon1] = min(abs(lon-lon_min));
        [~,lon2] = min(abs(lon-lon_max));
        [~,lat1] = min(abs(lat-lat_min));
        [~,lat2] = min(abs(lat-lat_max));

        first_file = false;
    end

    sst = double(ncread(file_path,'analysed_sst'));

    % Convert Kelvin to Celsius when required.
    if nanmax(sst(:)) > 200
        sst = sst - 273.15;
    end

    sst_region = sst(lon1:lon2,lat1:lat2,:);
    nt_file = size(sst_region,3);
    regional_sst = nan(nt_file,1);

    for t = 1:nt_file
        field = sst_region(:,:,t);
        valid = isfinite(field);
        if any(valid(:))
            regional_sst(t) = mean(field(valid));
        end
    end

    t_raw = double(ncread(file_path,'time'));

    % Retain the time origin used in the original script.
    file_dates = datetime(1981,1,1) + seconds(t_raw);
    file_dates = file_dates(:);

    if numel(file_dates) ~= numel(regional_sst)
        error('OSTIA time and SST dimensions do not match: %s',file_name);
    end

    for t = 1:numel(file_dates)
        d = dateshift(file_dates(t),'start','day');

        if d < clim_start || d > clim_end
            continue;
        end

        idx = find(clim_dates == d,1);
        if ~isempty(idx)
            ostia_clim_daily(idx) = regional_sst(t);
        end
    end
end

if first_file
    error('No OSTIA climatology files were successfully loaded.');
end

fprintf('Climatology calendar days: %d\n',n_clim);
fprintf('Valid climatology days: %d\n',sum(isfinite(ostia_clim_daily)));

if sum(isfinite(ostia_clim_daily)) < 0.8*n_clim
    warning(['A substantial number of OSTIA climatology days are missing. ', ...
        'Check the NetCDF files and time units.']);
end

%% 6. Calculate common OSTIA Q90 threshold

fprintf('\nStep 4: Calculating OSTIA climatology and Q90...\n');

clim_doy = climateDayOfYear(clim_dates);
q90_raw = nan(366,1);
clim_mean_raw = nan(366,1);

for d = 1:366

    distance = abs(clim_doy-d);
    distance = min(distance,366-distance);

    select = distance <= window_half_width & isfinite(ostia_clim_daily);
    values = ostia_clim_daily(select);

    if numel(values) >= 10
        q90_raw(d) = prctile(values,percentile_threshold);
        clim_mean_raw(d) = mean(values,'omitnan');
    end
end

q90 = circularSmooth(q90_raw,smooth_window);
clim_mean = circularSmooth(clim_mean_raw,smooth_window);

if any(~isfinite(q90))
    error('The Q90 threshold contains NaN values. Check OSTIA baseline completeness.');
end

target_doy = climateDayOfYear(target_dates);
threshold_daily = q90(target_doy);
climatology_daily = clim_mean(target_doy); %#ok<NASGU>

clim_table = table((1:366)',clim_mean,q90, ...
    'VariableNames',{'Calendar_Day','OSTIA_Climatology_Mean','OSTIA_Q90'});

writetable(clim_table, ...
    fullfile(result_dir,'OSTIA_1982_2021_climatology_Q90.csv'));

%% 7. Detect MHW events

fprintf('\nStep 5: Detecting MHW events...\n');

events_ostia = detectRegionalMHW( ...
    target_dates,ostia_daily,threshold_daily,minimum_duration,maximum_gap);

events_fvcom = detectRegionalMHW( ...
    target_dates,fvcom_daily,threshold_daily,minimum_duration,maximum_gap);

events_corrected = detectRegionalMHW( ...
    target_dates,corrected_daily,threshold_daily,minimum_duration,maximum_gap);

%% 8. Summary statistics

fprintf('\nStep 6: Calculating MHW statistics...\n');

stats_ostia = summarizeMHW(events_ostia);
stats_fvcom = summarizeMHW(events_fvcom);
stats_corrected = summarizeMHW(events_corrected);

dataset_names = {'OSTIA';'Original FVCOM';'MSCT-PE-FVCOM'};

stats_table = table( ...
    dataset_names, ...
    [stats_ostia.event_count;stats_fvcom.event_count;stats_corrected.event_count], ...
    [stats_ostia.total_mhw_days;stats_fvcom.total_mhw_days;stats_corrected.total_mhw_days], ...
    [stats_ostia.mean_duration;stats_fvcom.mean_duration;stats_corrected.mean_duration], ...
    [stats_ostia.max_duration;stats_fvcom.max_duration;stats_corrected.max_duration], ...
    [stats_ostia.max_intensity;stats_fvcom.max_intensity;stats_corrected.max_intensity], ...
    [stats_ostia.mean_intensity;stats_fvcom.mean_intensity;stats_corrected.mean_intensity], ...
    [stats_ostia.cumulative_intensity;stats_fvcom.cumulative_intensity;stats_corrected.cumulative_intensity], ...
    'VariableNames',{'Dataset','Event_Count','Total_MHW_Days', ...
    'Mean_Duration_days','Max_Duration_days','Max_Intensity_C', ...
    'Mean_Intensity_C','Cumulative_Intensity_C_days'});

disp(stats_table);
writetable(stats_table,fullfile(result_dir,'MHW_summary_statistics.csv'));

%% 9. Errors relative to OSTIA

fprintf('\nStep 7: Comparing errors relative to OSTIA...\n');

metric_names = {'Event_Count';'Total_MHW_Days';'Mean_Duration_days'; ...
    'Max_Duration_days';'Max_Intensity_C';'Mean_Intensity_C'; ...
    'Cumulative_Intensity_C_days'};

reference_values = [stats_ostia.event_count;stats_ostia.total_mhw_days; ...
    stats_ostia.mean_duration;stats_ostia.max_duration; ...
    stats_ostia.max_intensity;stats_ostia.mean_intensity; ...
    stats_ostia.cumulative_intensity];

fvcom_values = [stats_fvcom.event_count;stats_fvcom.total_mhw_days; ...
    stats_fvcom.mean_duration;stats_fvcom.max_duration; ...
    stats_fvcom.max_intensity;stats_fvcom.mean_intensity; ...
    stats_fvcom.cumulative_intensity];

corrected_values = [stats_corrected.event_count;stats_corrected.total_mhw_days; ...
    stats_corrected.mean_duration;stats_corrected.max_duration; ...
    stats_corrected.max_intensity;stats_corrected.mean_intensity; ...
    stats_corrected.cumulative_intensity];

fvcom_error = abs(fvcom_values-reference_values);
corrected_error = abs(corrected_values-reference_values);

improvement_pct = nan(size(fvcom_error));
valid_improvement = fvcom_error > 0;

improvement_pct(valid_improvement) = ...
    (fvcom_error(valid_improvement)-corrected_error(valid_improvement)) ./ ...
    fvcom_error(valid_improvement)*100;

improvement_pct(fvcom_error == 0 & corrected_error == 0) = 0;

improvement_table = table(metric_names,reference_values,fvcom_values, ...
    corrected_values,fvcom_error,corrected_error,improvement_pct, ...
    'VariableNames',{'Metric','OSTIA_Reference','FVCOM','Corrected', ...
    'FVCOM_Absolute_Error','Corrected_Absolute_Error','Improvement_Percent'});

disp(improvement_table);
writetable(improvement_table, ...
    fullfile(result_dir,'MHW_correction_improvement.csv'));

%% 10. Save individual event tables

writeEventTable(events_ostia,fullfile(result_dir,'OSTIA_MHW_events.csv'));
writeEventTable(events_fvcom,fullfile(result_dir,'FVCOM_MHW_events.csv'));
writeEventTable(events_corrected,fullfile(result_dir,'MSCT_PE_MHW_events.csv'));

%% 11. Figure 1: Regional mean SST and Q90 threshold, panel (a)

fprintf('\nStep 8: Plotting figures...\n');

fig = figure('Color','w','Position',[100 100 1400 650]);

plot(target_dates,ostia_daily,'k-','LineWidth',LINE_WIDTH_OSTIA);
hold on;
plot(target_dates,fvcom_daily,'b-','LineWidth',LINE_WIDTH_MODEL);
plot(target_dates,corrected_daily,'r-','LineWidth',LINE_WIDTH_MODEL);
plot(target_dates,threshold_daily,'--','Color',[0.2 0.6 0.2], ...
    'LineWidth',LINE_WIDTH_THRESHOLD);

xlabel('Date','FontName',FONT_NAME,'FontSize',FONT_SIZE_LABEL);
ylabel('Regional Mean SST (°C)','FontName',FONT_NAME,'FontSize',FONT_SIZE_LABEL);

title('Regional Mean SST and MHW Threshold', ...
    'FontName',FONT_NAME,'FontSize',FONT_SIZE_TITLE,'FontWeight','normal');

lgd = legend('OSTIA','Original FVCOM','MSCT-PE-FVCOM', ...
    'OSTIA-derived Q_{90}','Location','best');
set(lgd,'FontName',FONT_NAME,'FontSize',FONT_SIZE_LEGEND,'Box','off');

ax = gca;
set(ax,'FontName',FONT_NAME,'FontSize',FONT_SIZE_AXIS, ...
    'LineWidth',AXIS_LINE_WIDTH,'TickDir','out','Box','on','Layer','top');

% Manually reserve a dedicated bottom band for the panel label.
ax.Units = 'normalized';
ax.Position = [0.12 0.25 0.83 0.64];

month_names = {'Jan','Feb','Mar','Apr','May','Jun', ...
    'Jul','Aug','Sep','Oct','Nov','Dec'};
tick_dates = datetime(2022,1,1):calmonths(3):datetime(2023,10,1);
tick_labels = arrayfun(@(d) ...
    sprintf('%s%d',month_names{month(d)},year(d)), ...
    tick_dates,'UniformOutput',false);

xticks(tick_dates);
xticklabels(tick_labels);
xlim([det_start det_end]);
grid on;

% Place panel label in its own band, below the Date xlabel.
annotation(fig,'textbox',[0.46 0.1 0.08 0.035], ...
    'String','(a)','Units','normalized', ...
    'FontName',FONT_NAME,'FontSize',FONT_SIZE_PANEL, ...
    'FontWeight','normal','HorizontalAlignment','center', ...
    'VerticalAlignment','middle','EdgeColor','none');

exportgraphics(fig,fullfile(result_dir,'Regional_SST_Q90_2022_2023.png'), ...
    'Resolution',FIGURE_DPI);

%% 12. Figure 2: SST exceedance relative to Q90, panel (b)

ostia_intensity = ostia_daily-threshold_daily;
fvcom_intensity = fvcom_daily-threshold_daily;
corrected_intensity = corrected_daily-threshold_daily;

ostia_intensity(~isfinite(ostia_daily)) = NaN;
fvcom_intensity(~isfinite(fvcom_daily)) = NaN;
corrected_intensity(~isfinite(corrected_daily)) = NaN;

fig = figure('Color','w','Position',[100 100 1400 650]);

plot(target_dates,ostia_intensity,'k-','LineWidth',LINE_WIDTH_OSTIA);
hold on;
plot(target_dates,fvcom_intensity,'b-','LineWidth',LINE_WIDTH_MODEL);
plot(target_dates,corrected_intensity,'r-','LineWidth',LINE_WIDTH_MODEL);
yline(0,'--','Color',[0.3 0.3 0.3],'LineWidth',1.0);

xlabel('Date','FontName',FONT_NAME,'FontSize',FONT_SIZE_LABEL);
ylabel('SST Exceedance Relative to Q_{90} (°C)', ...
    'FontName',FONT_NAME,'FontSize',FONT_SIZE_LABEL);

title('SST Exceedance Relative to the Common Q_{90} Threshold', ...
    'FontName',FONT_NAME,'FontSize',FONT_SIZE_TITLE,'FontWeight','normal');

lgd = legend('OSTIA','Original FVCOM','MSCT-PE-FVCOM', ...
    'Zero Exceedance','Location','best');
set(lgd,'FontName',FONT_NAME,'FontSize',FONT_SIZE_LEGEND,'Box','off');

ax = gca;
set(ax,'FontName',FONT_NAME,'FontSize',FONT_SIZE_AXIS, ...
    'LineWidth',AXIS_LINE_WIDTH,'TickDir','out','Box','on','Layer','top');

% Same plot-area geometry as Figure 1.
ax.Units = 'normalized';
ax.Position = [0.12 0.25 0.83 0.64];

month_names = {'Jan','Feb','Mar','Apr','May','Jun', ...
    'Jul','Aug','Sep','Oct','Nov','Dec'};
tick_dates = datetime(2022,1,1):calmonths(3):datetime(2023,10,1);
tick_labels = arrayfun(@(d) ...
    sprintf('%s%d',month_names{month(d)},year(d)), ...
    tick_dates,'UniformOutput',false);

xticks(tick_dates);
xticklabels(tick_labels);
xlim([det_start det_end]);
grid on;

annotation(fig,'textbox',[0.46 0.1 0.08 0.035], ...
    'String','(b)','Units','normalized', ...
    'FontName',FONT_NAME,'FontSize',FONT_SIZE_PANEL, ...
    'FontWeight','normal','HorizontalAlignment','center', ...
    'VerticalAlignment','middle','EdgeColor','none');

exportgraphics(fig,fullfile(result_dir,'MHW_intensity_2022_2023.png'), ...
    'Resolution',FIGURE_DPI);

%% 13. Figure 3: Mean MHW duration and intensity, panels (a) and (b)

fig = figure('Color','w','Position',[100 100 1400 700]);

% Left subplot: Mean MHW duration
ax1 = subplot(1,2,1);
bar([stats_ostia.mean_duration,stats_fvcom.mean_duration, ...
    stats_corrected.mean_duration]);

set(ax1,'XTick',1:3,'XTickLabel',dataset_names, ...
    'XTickLabelRotation',30, ...
    'FontName',FONT_NAME,'FontSize',FONT_SIZE_BAR_TICK, ...
    'LineWidth',AXIS_LINE_WIDTH,'TickDir','out','Box','on');

ylabel('Mean Duration (days)', ...
    'FontName',FONT_NAME,'FontSize',FONT_SIZE_LABEL);
title('Mean MHW Duration','FontName',FONT_NAME, ...
    'FontSize',FONT_SIZE_SUBTITLE,'FontWeight','normal');
grid on;

% Right subplot: Mean MHW intensity
ax2 = subplot(1,2,2);
bar([stats_ostia.mean_intensity,stats_fvcom.mean_intensity, ...
    stats_corrected.mean_intensity]);

set(ax2,'XTick',1:3,'XTickLabel',dataset_names, ...
    'XTickLabelRotation',30, ...
    'FontName',FONT_NAME,'FontSize',FONT_SIZE_BAR_TICK, ...
    'LineWidth',AXIS_LINE_WIDTH,'TickDir','out','Box','on');

ylabel('Mean Intensity (°C)', ...
    'FontName',FONT_NAME,'FontSize',FONT_SIZE_LABEL);
title('Mean MHW Intensity','FontName',FONT_NAME, ...
    'FontSize',FONT_SIZE_SUBTITLE,'FontWeight','normal');
grid on;

% Move both axes upward to leave enough room for rotated tick labels
% and a separate panel-label band at the bottom.
ax1.Units = 'normalized';
ax2.Units = 'normalized';
ax1.Position = [0.12 0.39 0.34 0.48];
ax2.Position = [0.59 0.39 0.34 0.48];

% Labels centered beneath each subplot and below the x tick labels.
annotation(fig,'textbox',[0.25 0.17 0.08 0.035], ...
    'String','(a)','Units','normalized', ...
    'FontName',FONT_NAME,'FontSize',FONT_SIZE_PANEL, ...
    'FontWeight','normal','HorizontalAlignment','center', ...
    'VerticalAlignment','middle','EdgeColor','none');

annotation(fig,'textbox',[0.72 0.17 0.08 0.035], ...
    'String','(b)','Units','normalized', ...
    'FontName',FONT_NAME,'FontSize',FONT_SIZE_PANEL, ...
    'FontWeight','normal','HorizontalAlignment','center', ...
    'VerticalAlignment','middle','EdgeColor','none');

exportgraphics(fig,fullfile(result_dir,'MHW_duration_intensity_comparison.png'), ...
    'Resolution',FIGURE_DPI);

%% 14. Print final results

fprintf('\n====================================================\n');
fprintf('FINAL MHW RESULTS: 2022-2023\n');
fprintf('====================================================\n');

printMHWStats('OSTIA',stats_ostia);
printMHWStats('Original FVCOM',stats_fvcom);
printMHWStats('MSCT-PE-FVCOM',stats_corrected);

fprintf('\nImprovement relative to OSTIA:\n');
for k = 1:numel(metric_names)
    fprintf(['%-30s FVCOM error=%10.4f, ', ...
        'Corrected error=%10.4f, Improvement=%8.2f%%\n'], ...
        metric_names{k},fvcom_error(k),corrected_error(k),improvement_pct(k));
end

fprintf('\nAll results saved to:\n%s\n',result_dir);
fprintf('\nMHW evaluation finished.\n');

%% ================================================================
%  Local functions
%% ================================================================

function dates = convertNpyDates(raw)

    if isdatetime(raw)
        dates = raw(:);
        dates = dateshift(dates,'start','day');
        return;
    end

    if iscell(raw)
        dates = datetime(string(raw(:)));
        dates = dateshift(dates,'start','day');
        return;
    end

    if isstring(raw) || ischar(raw)
        dates = datetime(string(raw(:)));
        dates = dateshift(dates,'start','day');
        return;
    end

    raw = double(raw(:));
    if isempty(raw)
        error('The date array is empty.');
    end

    medval = median(abs(raw),'omitnan');

    % numpy datetime64[ns]
    if medval > 1e15
        dates = datetime(1970,1,1) + seconds(raw/1e9);
    % numpy datetime64[us]
    elseif medval > 1e12
        dates = datetime(1970,1,1) + seconds(raw/1e6);
    % numpy datetime64[ms]
    elseif medval > 1e10
        dates = datetime(1970,1,1) + seconds(raw/1e3);
    % Unix seconds
    elseif medval > 1e8
        dates = datetime(1970,1,1) + seconds(raw);
    else
        error(['Unrecognized NPY date representation. ', ...
            'Inspect the original date array.']);
    end

    dates = dates(:);
    dates = dateshift(dates,'start','day');
end


function doy = climateDayOfYear(dates)

    dates = dates(:);
    doy = day(dates,'dayofyear');

    is_nonleap = ~isLeapYear(year(dates));
    after_feb = month(dates) > 2;

    doy(is_nonleap & after_feb) = doy(is_nonleap & after_feb)+1;
end


function tf = isLeapYear(y)

    tf = (mod(y,4)==0 & mod(y,100)~=0) | mod(y,400)==0;
end


function y = circularSmooth(x,window)

    x = x(:);
    half = floor(window/2);

    x_ext = [x(end-half+1:end);x;x(1:half)];
    y_ext = movmean(x_ext,window,'omitnan');

    y = y_ext(half+1:half+numel(x));
end


function events = detectRegionalMHW(dates,sst,threshold,min_duration,max_gap)

    dates = dates(:);
    sst = sst(:);
    threshold = threshold(:);

    valid = isfinite(sst) & isfinite(threshold);
    exceed = valid & (sst > threshold);

    starts = find(diff([false;exceed])==1);
    ends = find(diff([exceed;false])==-1);

    if isempty(starts)
        events = emptyEventTable();
        return;
    end

    % Merge events separated by <= max_gap valid days.
    merged_starts = starts(1);
    merged_ends = ends(1);

    for k = 2:numel(starts)

        gap_start = merged_ends(end)+1;
        gap_end = starts(k)-1;
        gap_length = starts(k)-merged_ends(end)-1;

        gap_valid = true;
        if gap_length > 0
            gap_valid = all(valid(gap_start:gap_end));
        end

        if gap_length <= max_gap && gap_valid
            merged_ends(end) = ends(k);
        else
            merged_starts(end+1,1) = starts(k);
            merged_ends(end+1,1) = ends(k);
        end
    end

    event_start = datetime.empty(0,1);
    event_end = datetime.empty(0,1);
    duration = [];
    max_intensity = [];
    mean_intensity = [];
    cumulative_intensity = [];

    for k = 1:numel(merged_starts)

        s = merged_starts(k);
        e = merged_ends(k);
        dur = e-s+1;

        if dur < min_duration
            continue;
        end

        event_intensity = sst(s:e)-threshold(s:e);

        if any(~isfinite(event_intensity))
            continue;
        end

        event_start(end+1,1) = dates(s);
        event_end(end+1,1) = dates(e);
        duration(end+1,1) = dur;
        max_intensity(end+1,1) = max(event_intensity);
        mean_intensity(end+1,1) = mean(event_intensity);
        cumulative_intensity(end+1,1) = sum(event_intensity);
    end

    events = table(event_start,event_end,duration,max_intensity, ...
        mean_intensity,cumulative_intensity, ...
        'VariableNames',{'Start_Date','End_Date','Duration_days', ...
        'Max_Intensity_C','Mean_Intensity_C','Cumulative_Intensity_C_days'});
end


function events = emptyEventTable()

    events = table(datetime.empty(0,1),datetime.empty(0,1), ...
        zeros(0,1),zeros(0,1),zeros(0,1),zeros(0,1), ...
        'VariableNames',{'Start_Date','End_Date','Duration_days', ...
        'Max_Intensity_C','Mean_Intensity_C','Cumulative_Intensity_C_days'});
end


function stats = summarizeMHW(events)

    stats.event_count = height(events);

    if isempty(events)
        stats.total_mhw_days = 0;
        stats.mean_duration = NaN;
        stats.max_duration = NaN;
        stats.max_intensity = NaN;
        stats.mean_intensity = NaN;
        stats.cumulative_intensity = 0;
        return;
    end

    stats.total_mhw_days = sum(events.Duration_days);
    stats.mean_duration = mean(events.Duration_days);
    stats.max_duration = max(events.Duration_days);
    stats.max_intensity = max(events.Max_Intensity_C);

    % Duration-weighted event mean intensity.
    stats.mean_intensity = ...
        sum(events.Mean_Intensity_C.*events.Duration_days) / ...
        sum(events.Duration_days);

    stats.cumulative_intensity = sum(events.Cumulative_Intensity_C_days);
end


function writeEventTable(events,path)

    writetable(events,path);
end


function printMHWStats(name,stats)

    fprintf('\n%s\n',name);
    fprintf('Event count:              %d\n',stats.event_count);
    fprintf('Total MHW days:           %.2f\n',stats.total_mhw_days);
    fprintf('Mean duration:            %.2f days\n',stats.mean_duration);
    fprintf('Maximum duration:         %.2f days\n',stats.max_duration);
    fprintf('Maximum intensity:        %.4f C\n',stats.max_intensity);
    fprintf('Mean intensity:            %.4f C\n',stats.mean_intensity);
    fprintf('Cumulative intensity:     %.4f C days\n',stats.cumulative_intensity);
end
