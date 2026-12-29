
%% ========================================================================

clear;
clc;
close all;

%% ==================== 1. 参数设置 ====================

start_date = datetime(2026,1,1);
end_date   = datetime(2026,6,30);

expected_days = days(end_date-start_date)+1;  % 2026-01-01至2026-06-30共181天

lon_min = 117;
lon_max = 127;

lat_min = 35.5;
lat_max = 41.5;

output_dir = ...
    'D:\GFS sdp\GFS_FVCOM_2026_0101_0630';

if ~exist(output_dir,'dir')
    mkdir(output_dir);
end

%% ==================== 2. 文件路径 ====================

% OSTIA：仅使用2026年文件，覆盖目标时间范围
ostia_files = {
    'Z:\OSTIA\OSTIA\OSTIA_ns_20260101_20261223_new.nc'
};

% OSTIA文件起始日期
% 按文件名对应的逐日时间轴，从2026-01-01开始
ostia_start_dates = datetime(2026,1,1);

% GFS WIND：按实际文件名修改
wind_files = {
    'D:\GFS sdp\GFS_WIND_2026_merged.nc'
};

% GFS HEAT：按实际文件名修改
heat_files = {
    'D:\GFS sdp\GFS_HEAT_2026_merged.nc'
};

% 2026年FVCOM
fvcom_root = 'D:\GFS sdp';
fvcom_pattern = 'sdp_avg_*.nc';

%% ==================== 3. 文件存在性检查 ====================

fprintf('\n============================================\n');
fprintf('GFS + OSTIA + FVCOM 2026年上半年数据处理\n');
fprintf('============================================\n');

fprintf('目标时间：%s 至 %s\n', ...
    datestr(start_date),datestr(end_date));

fprintf('预期总天数：%d\n',expected_days);

for f = 1:length(ostia_files)
    if ~isfile(ostia_files{f})
        error('找不到OSTIA文件：%s',ostia_files{f});
    end
end

for f = 1:length(wind_files)
    if ~isfile(wind_files{f})
        error('找不到GFS WIND文件：%s',wind_files{f});
    end
end

for f = 1:length(heat_files)
    if ~isfile(heat_files{f})
        error('找不到GFS HEAT文件：%s',heat_files{f});
    end
end

%% ==================== 4. OSTIA网格分辨率检查 ====================

fprintf('\n========== 2026年OSTIA网格分辨率检查 ==========\n');

% 本程序仅使用2026年OSTIA文件
lon_all = double(ncread(ostia_files{1},'longitude'));
lat_all = double(ncread(ostia_files{1},'latitude'));

lon_all = lon_all(:);
lat_all = lat_all(:);

% 参考网格也只保留研究区域
lon_t = lon_all(lon_all >= lon_min & lon_all <= lon_max);
lat_t = lat_all(lat_all >= lat_min & lat_all <= lat_max);

if isempty(lon_t) || isempty(lat_t)
    error('2026年OSTIA文件不包含设定的研究区域。');
end

fprintf('\n2026 OSTIA研究区域网格：\n');
fprintf('经度范围：%.8f 至 %.8f\n',min(lon_t),max(lon_t));
fprintf('纬度范围：%.8f 至 %.8f\n',min(lat_t),max(lat_t));
fprintf('经度网格数量：%d\n',length(lon_t));
fprintf('纬度网格数量：%d\n',length(lat_t));
fprintf('经度间距中位数：%.8f\n',median(abs(diff(lon_t))));
fprintf('纬度间距中位数：%.8f\n',median(abs(diff(lat_t))));

fprintf('==============================================\n');

%% ==================== 5. 读取并拼接OSTIA ====================

fprintf('\n========== 读取OSTIA ==========\n');

OSTIA_2026 = [];
all_ostia_dates = [];

for f = 1:length(ostia_files)

    file_path = ostia_files{f};

    fprintf('\n读取OSTIA文件：%s\n',file_path);

    lon = double(ncread(file_path,'longitude'));
    lat = double(ncread(file_path,'latitude'));

    lon = lon(:);
    lat = lat(:);

    % 文件按2026-01-01起始排列；只读取目标181天，避免读取7-12月数据
    sst_info = ncinfo(file_path,'analysed_sst');
    sst_dims = [sst_info.Dimensions.Length];

    if numel(sst_dims) ~= 3 || sst_dims(3) < expected_days
        error('OSTIA文件时间维度不足，无法读取完整的2026-01-01至2026-06-30数据。');
    end

    sst = double(ncread(file_path,'analysed_sst', ...
        [1,1,1],[length(lon),length(lat),expected_days]));

    sst = replace_fillvalue(file_path,'analysed_sst',sst);

    % Kelvin转摄氏度
    sst = sst - 273.15;

    if ndims(sst) ~= 3
        error('OSTIA SST不是三维数据：%s',file_path);
    end

    if size(sst,1) ~= length(lon) || ...
       size(sst,2) ~= length(lat)

        error(['OSTIA SST维度与经纬度不一致。\n' ...
            '文件：%s\nSST维度：%s'], ...
            file_path,mat2str(size(sst)));

    end

    % 筛选目标区域
    lon_idx = lon >= lon_min & lon <= lon_max;
    lat_idx = lat >= lat_min & lat <= lat_max;

    if ~any(lon_idx) || ~any(lat_idx)
        error('OSTIA文件不包含目标区域：%s',file_path);
    end

    % 仅使用2026年OSTIA文件；裁剪目标区域，不进行跨文件网格匹配
    sst = sst(lon_idx,lat_idx,:);

    % 检查裁剪后的坐标与第4节建立的2026年参考网格一致
    lon_current = lon(lon_idx);
    lat_current = lat(lat_idx);

    if length(lon_current) ~= length(lon_t) || ...
       length(lat_current) ~= length(lat_t) || ...
       any(abs(lon_current-lon_t) > 1e-8) || ...
       any(abs(lat_current-lat_t) > 1e-8)
        error('OSTIA文件坐标与2026年参考网格不一致。');
    end

    % 根据文件起始日期生成逐日时间轴
    file_dates = ostia_start_dates(f) + ...
        days(0:size(sst,3)-1);

    fprintf('OSTIA记录数：%d\n',size(sst,3));

    fprintf('文件日期：%s 至 %s\n', ...
        datestr(file_dates(1)), ...
        datestr(file_dates(end)));

    OSTIA_2026 = cat(3,OSTIA_2026,sst);

    all_ostia_dates = [all_ostia_dates;file_dates(:)];

end

% 2026年日期排序
[all_ostia_dates,sort_idx] = sort(all_ostia_dates);

OSTIA_2026 = OSTIA_2026(:,:,sort_idx);

% 日期去重
[unique_dates,unique_idx] = unique(all_ostia_dates,'stable');

all_ostia_dates = unique_dates;

OSTIA_2026 = OSTIA_2026(:,:,unique_idx);

% 严格筛选2026-01-01至2026-06-30
date_mask = all_ostia_dates >= start_date & ...
            all_ostia_dates <= end_date;

all_dates = all_ostia_dates(date_mask);

OSTIA_2026 = OSTIA_2026(:,:,date_mask);

if isempty(all_dates)
    error('OSTIA目标时间范围内没有数据。');
end

% 检查日期连续性
if any(days(diff(all_dates)) ~= 1)
    error('OSTIA时间轴存在日期缺失或不连续。');
end

total_days = length(all_dates);

fprintf('\nOSTIA拼接完成。\n');

fprintf('日期：%s 至 %s\n', ...
    datestr(all_dates(1)),datestr(all_dates(end)));

fprintf('总天数：%d\n',total_days);

fprintf('空间维度：%d × %d\n', ...
    length(lon_t),length(lat_t));

if total_days ~= expected_days
    warning('OSTIA实际天数为%d，预期为%d。', ...
        total_days,expected_days);
end

save(fullfile(output_dir, ...
    'OSTIA_2026_0101_0630.mat'), ...
    'OSTIA_2026','all_dates','lon_t','lat_t','-v7.3');

%% ==================== 6. 生成海陆掩码 ====================

fprintf('\n========== 生成海陆掩码 ==========\n');

valid_count = sum(isfinite(OSTIA_2026),3);

sea_mask = double(valid_count > total_days*0.9);

sea_mask(sea_mask==0) = NaN;

[LON_t,LAT_t] = ndgrid(lon_t,lat_t);

fprintf('有效海洋网格数量：%d\n', ...
    sum(isfinite(sea_mask(:))));

save(fullfile(output_dir, ...
    'sea_mask_GFS_2026_0101_0630.mat'),'sea_mask');

%% ==================== 7. 读取GFS时间和坐标 ====================

fprintf('\n========== 读取GFS数据 ==========\n');

wind_vars = {'U10','V10'};

heat_vars = {
    'short_wave'
    'long_wave'
    'air_pressure'
    'air_temperature'
};

all_vars = [wind_vars,heat_vars'];

WIND = cell(length(wind_files),1);
wind_times = cell(length(wind_files),1);

HEAT = cell(length(heat_files),1);
heat_times = cell(length(heat_files),1);

% 2026年GFS WIND文件
for f = 1:length(wind_files)

    wind_times{f} = read_nc_time(wind_files{f});
    % 后续逐日读取时仅请求2026-01-01至2026-06-30的日期

    WIND{f}.lon = get_first_coordinate( ...
        double(ncread(wind_files{f},'XLONG')));

    WIND{f}.lat = get_first_coordinate( ...
        double(ncread(wind_files{f},'XLAT')));

    if f == 1

        gfs_lon = WIND{f}.lon;
        gfs_lat = WIND{f}.lat;

    else

        check_same_grid(gfs_lon,gfs_lat, ...
            WIND{f}.lon,WIND{f}.lat,wind_files{f});

    end

end

% 2026年GFS HEAT文件
for f = 1:length(heat_files)

    heat_times{f} = read_nc_time(heat_files{f});
    % 后续逐日读取时仅请求2026-01-01至2026-06-30的日期

    HEAT{f}.lon = get_first_coordinate( ...
        double(ncread(heat_files{f},'XLONG')));

    HEAT{f}.lat = get_first_coordinate( ...
        double(ncread(heat_files{f},'XLAT')));

    check_same_grid(gfs_lon,gfs_lat, ...
        HEAT{f}.lon,HEAT{f}.lat,heat_files{f});

end

% GFS变量维度检查
for f = 1:length(wind_files)

    for k = 1:length(wind_vars)

        check_gfs_variable( ...
            wind_files{f},wind_vars{k}, ...
            length(wind_times{f}),size(gfs_lon));

    end

end

for f = 1:length(heat_files)

    for k = 1:length(heat_vars)

        check_gfs_variable( ...
            heat_files{f},heat_vars{k}, ...
            length(heat_times{f}),size(gfs_lon));

    end

end

fprintf('GFS网格及变量维度检查完成。\n');

%% ==================== 8. GFS逐日平均及插值 ====================

fprintf('\n========== GFS逐日平均 ==========\n');

GFS = struct();

for k = 1:length(all_vars)

    GFS.(all_vars{k}) = NaN( ...
        length(lon_t),length(lat_t),total_days,'single');

end

gfs_day_mask = false(total_days,1);

for d = 1:total_days

    cur_date = all_dates(d);

    fprintf('\nGFS处理：%s\n',datestr(cur_date));

    % WIND
    for k = 1:length(wind_vars)

        var_name = wind_vars{k};

        daily_data = read_gfs_daily_multi( ...
            wind_files,wind_times,var_name,cur_date);

        if any(isfinite(daily_data(:)))

            interp_data = interpolate_to_target( ...
                gfs_lon,gfs_lat,daily_data,LON_t,LAT_t);

            GFS.(var_name)(:,:,d) = single(interp_data);

        end

    end

    % HEAT
    for k = 1:length(heat_vars)

        var_name = heat_vars{k};

        daily_data = read_gfs_daily_multi( ...
            heat_files,heat_times,var_name,cur_date);

        if any(isfinite(daily_data(:)))

            interp_data = interpolate_to_target( ...
                gfs_lon,gfs_lat,daily_data,LON_t,LAT_t);

            GFS.(var_name)(:,:,d) = single(interp_data);

        end

    end

    % 六个变量均有有效数据
    all_valid = true;

    for k = 1:length(all_vars)

        current_data = GFS.(all_vars{k})(:,:,d);

        if ~any(isfinite(current_data(:)))
            all_valid = false;
        end

    end

    gfs_day_mask(d) = all_valid;

    if all_valid
        fprintf('GFS完成：%s\n',datestr(cur_date));
    else
        fprintf('GFS数据不完整：%s\n',datestr(cur_date));
    end

end

save(fullfile(output_dir, ...
    'GFS_2026_0101_0630.mat'), ...
    'GFS','gfs_day_mask','all_dates','-v7.3');

fprintf('\nGFS有效天数：%d / %d\n', ...
    sum(gfs_day_mask),total_days);

%% ==================== 9. FVCOM处理 ====================

fprintf('\n========== 处理FVCOM ==========\n');

FVCOM = struct();

fvcom_vars = {'temp','km','u','v'};

for k = 1:length(fvcom_vars)

    FVCOM.(fvcom_vars{k}) = NaN( ...
        length(lon_t),length(lat_t),total_days,'single');

end

actual_days_mask = false(total_days,1);

fvcom_files = dir(fullfile(fvcom_root,fvcom_pattern));

if isempty(fvcom_files)
    error('没有找到FVCOM文件：%s', ...
        fullfile(fvcom_root,fvcom_pattern));
end

[~,sort_idx] = sort({fvcom_files.name});
fvcom_files = fvcom_files(sort_idx);

fprintf('找到FVCOM文件数量：%d\n',length(fvcom_files));

for f = 1:length(fvcom_files)

    name = fvcom_files(f).name;

    file_path = fullfile(fvcom_files(f).folder,name);

    fprintf('\n处理FVCOM：%s\n',name);

    try

        fvcom_time = read_nc_time(file_path);

        if isempty(fvcom_time)
            warning('FVCOM没有有效时间记录：%s',name);
            continue;
        end

        file_date = dateshift(fvcom_time(1),'start','day');

        % 2026年FVCOM仅处理2026-01-01至2026-06-30的文件日期
        if file_date < start_date || file_date > end_date
            continue;
        end

        day_idx = find(all_dates==file_date,1);

        if isempty(day_idx)
            continue;
        end

        if actual_days_mask(day_idx)
            warning('日期重复，跳过后续文件：%s',name);
            continue;
        end

        % 读取FVCOM变量
        temp = double(ncread(file_path,'temp'));
        km   = double(ncread(file_path,'km'));
        u    = double(ncread(file_path,'u'));
        v    = double(ncread(file_path,'v'));

        lon  = double(ncread(file_path,'lon'));
        lat  = double(ncread(file_path,'lat'));

        lonc = double(ncread(file_path,'lonc'));
        latc = double(ncread(file_path,'latc'));

        % FillValue处理
        temp = replace_fillvalue(file_path,'temp',temp);
        km   = replace_fillvalue(file_path,'km',km);
        u    = replace_fillvalue(file_path,'u',u);
        v    = replace_fillvalue(file_path,'v',v);

        % 保留原程序表层提取约定
        temp = squeeze(temp(:,1,1));
        km   = squeeze(km(:,1,1));
        u    = squeeze(u(:,1,1));
        v    = squeeze(v(:,1,1));

        lon = lon(:);
        lat = lat(:);
        lonc = lonc(:);
        latc = latc(:);

        if length(temp)~=length(lon) || ...
           length(km)~=length(lon)

            error('FVCOM temp/km与节点坐标长度不一致。');

        end

        if length(u)~=length(lonc) || ...
           length(v)~=length(lonc)

            error('FVCOM u/v与单元中心坐标长度不一致。');

        end

        if length(lon)~=length(lat) || ...
           length(lonc)~=length(latc)

            error('FVCOM经纬度坐标长度不一致。');

        end

        if sum(isfinite(temp))>5

            FVCOM.temp(:,:,day_idx) = single( ...
                interpolate_to_target(lon,lat,temp,LON_t,LAT_t));

        end

        if sum(isfinite(km))>5

            FVCOM.km(:,:,day_idx) = single( ...
                interpolate_to_target(lon,lat,km,LON_t,LAT_t));

        end

        if sum(isfinite(u))>5

            FVCOM.u(:,:,day_idx) = single( ...
                interpolate_to_target(lonc,latc,u,LON_t,LAT_t));

        end

        if sum(isfinite(v))>5

            FVCOM.v(:,:,day_idx) = single( ...
                interpolate_to_target(lonc,latc,v,LON_t,LAT_t));

        end

        
        % 检查FVCOM四个变量是否存在有效网格

        temp_check = FVCOM.temp(:,:,day_idx);
        km_check   = FVCOM.km(:,:,day_idx);
        u_check    = FVCOM.u(:,:,day_idx);
        v_check    = FVCOM.v(:,:,day_idx);

        temp_valid = any(isfinite(temp_check(:)));
        km_valid   = any(isfinite(km_check(:)));
        u_valid    = any(isfinite(u_check(:)));
        v_valid    = any(isfinite(v_check(:)));


        fvcom_valid = temp_valid && km_valid && u_valid && v_valid;

        actual_days_mask(day_idx) = fvcom_valid;

        if fvcom_valid
            fprintf('FVCOM完成：%s\n',datestr(file_date));
        else
            fprintf('FVCOM变量不完整：%s\n',datestr(file_date));
        end

    catch ME

        fprintf('FVCOM文件处理失败：%s\n',name);
        fprintf('错误原因：%s\n',ME.message);

    end

end

save(fullfile(output_dir, ...
    'FVCOM_2026_0101_0630.mat'), ...
    'FVCOM','actual_days_mask','all_dates','-v7.3');

fprintf('\nFVCOM有效天数：%d / %d\n', ...
    sum(actual_days_mask),total_days);

%% ==================== 10. 数据时间对齐 ====================

fprintf('\n========== 数据时间对齐 ==========\n');

ostia_day_mask = false(total_days,1);

for d = 1:total_days

    current_data = OSTIA_2026(:,:,d);

    ostia_day_mask(d) = any(isfinite(current_data(:)));

end

aligned_mask = ostia_day_mask & ...
               gfs_day_mask & ...
               actual_days_mask;

valid_idx = find(aligned_mask);

valid_days = length(valid_idx);

fprintf('\n时间对齐统计：\n');

fprintf('OSTIA有效天数：%d\n',sum(ostia_day_mask));
fprintf('GFS有效天数：%d\n',sum(gfs_day_mask));
fprintf('FVCOM有效天数：%d\n',sum(actual_days_mask));
fprintf('共同有效天数：%d\n',valid_days);

if valid_days==0
    error('没有找到三套数据共同有效的日期。');
end

fprintf('共同有效日期：%s 至 %s\n', ...
    datestr(all_dates(valid_idx(1))), ...
    datestr(all_dates(valid_idx(end))));

%% ==================== 11. 构建14通道数据 ====================

fprintf('\n========== 构建14通道数据 ==========\n');

lon_dim = length(lon_t);
lat_dim = length(lat_t);

% 最终数据格式：[时间, 通道, 经度, 纬度]
data = NaN(valid_days,14,lon_dim,lat_dim,'single');

[LonGrid,LatGrid] = ndgrid(lon_t,lat_t);

for n = 1:valid_days

    t = valid_idx(n);

    fprintf('合并第 %d / %d 天：%s\n', ...
        n,valid_days,datestr(all_dates(t)));

    slab = NaN(14,lon_dim,lat_dim,'single');

    % 1. OSTIA SST
    slab(1,:,:) = single(OSTIA_2026(:,:,t));

    % 2. GFS U10
    slab(2,:,:) = GFS.U10(:,:,t);

    % 3. GFS V10
    slab(3,:,:) = GFS.V10(:,:,t);

    % 4. short_wave
    slab(4,:,:) = GFS.short_wave(:,:,t);

    % 5. long_wave
    slab(5,:,:) = GFS.long_wave(:,:,t);

    % 6. air_pressure
    slab(6,:,:) = GFS.air_pressure(:,:,t);

    % 7. FVCOM SST
    slab(7,:,:) = FVCOM.temp(:,:,t);

    % 8. FVCOM km
    slab(8,:,:) = FVCOM.km(:,:,t);

    % 9. FVCOM u
    slab(9,:,:) = FVCOM.u(:,:,t);

    % 10. FVCOM v
    slab(10,:,:) = FVCOM.v(:,:,t);

    % 11. 经度
    slab(11,:,:) = single(LonGrid);

    % 12. 纬度
    slab(12,:,:) = single(LatGrid);

    % 13. 时间归一化
    if valid_days>1
        slab(13,:,:) = single((n-1)/(valid_days-1));
    else
        slab(13,:,:) = 0;
    end

    % 14. air_temperature
    slab(14,:,:) = GFS.air_temperature(:,:,t);

    % 海陆掩码
    for ch = [1:10,14]

        current_slice = squeeze(slab(ch,:,:));

        current_slice = current_slice .* single(sea_mask);

        slab(ch,:,:) = current_slice;

    end

    data(n,:,:,:) = slab;

end

%% ==================== 12. 保存最终数据集 ====================

fprintf('\n========== 保存最终数据集 ==========\n');

var_names = {
    'sat_T'
    'U10'
    'V10'
    'short_wave'
    'long_wave'
    'air_pressure'
    'FVCOM_T'
    'FVCOM_km'
    'FVCOM_u'
    'FVCOM_v'
    'lon'
    'lat'
    'time'
    'air_temperature'
};

valid_dates = all_dates(valid_idx);

save(fullfile(output_dir, ...
    'data_with_mask_GFS_2026_0101_0630.mat'), ...
    'data','var_names','valid_dates','valid_idx','all_dates', ...
    'aligned_mask','gfs_day_mask','actual_days_mask', ...
    'ostia_day_mask','lon_t','lat_t','sea_mask','-v7.3');

fprintf('最终数据集保存完成。\n');

fprintf('数据维度：[ %d, %d, %d, %d ]\n', ...
    size(data,1),size(data,2),size(data,3),size(data,4));

%% ==================== 13. 保存时间对齐表 ====================

fprintf('\n========== 保存时间对齐表 ==========\n');

T = table;

T.Date = all_dates(:);
T.OSTIA = ostia_day_mask;
T.GFS = gfs_day_mask;
T.FVCOM = actual_days_mask;
T.Aligned = aligned_mask;

writetable(T,fullfile(output_dir, ...
    'GFS_OSTIA_FVCOM_alignment_2026_0101_0630.csv'));

%% ==================== 14. 可视化验证 ====================

fprintf('\n========== 可视化验证 ==========\n');

fig_dir = fullfile(output_dir,'figures');

if ~exist(fig_dir,'dir')
    mkdir(fig_dir);
end

t = valid_idx(1);

figure('Position',[100,100,1500,800]);

subplot(2,3,1);

imagesc(lon_t,lat_t,OSTIA_2026(:,:,t)');
axis xy;
colorbar;
title(sprintf('OSTIA SST - %s',datestr(all_dates(t))));
xlabel('Longitude');
ylabel('Latitude');

subplot(2,3,2);

imagesc(lon_t,lat_t,GFS.U10(:,:,t)');
axis xy;
colorbar;
title('GFS U10');
xlabel('Longitude');
ylabel('Latitude');

subplot(2,3,3);

imagesc(lon_t,lat_t,GFS.air_temperature(:,:,t)');
axis xy;
colorbar;
title('GFS Air Temperature');
xlabel('Longitude');
ylabel('Latitude');

subplot(2,3,4);

imagesc(lon_t,lat_t,FVCOM.temp(:,:,t)');
axis xy;
colorbar;
title('FVCOM SST');
xlabel('Longitude');
ylabel('Latitude');

subplot(2,3,5);

imagesc(lon_t,lat_t,FVCOM.km(:,:,t)');
axis xy;
colorbar;
title('FVCOM km');
xlabel('Longitude');
ylabel('Latitude');

subplot(2,3,6);

imagesc(lon_t,lat_t,sea_mask');
axis xy;
colorbar;
title('Sea Mask');
xlabel('Longitude');
ylabel('Latitude');

saveas(gcf,fullfile(fig_dir, ...
    'GFS_FVCOM_OSTIA_validation_2026_0101_0630.png'));

close(gcf);

%% ==================== 15. 最终统计 ====================

fprintf('\n============================================\n');
fprintf('所有数据处理完成！\n');
fprintf('============================================\n');

fprintf('目标时间：%s 至 %s\n', ...
    datestr(start_date),datestr(end_date));

fprintf('预期天数：%d\n',expected_days);
fprintf('OSTIA实际天数：%d\n',total_days);

fprintf('OSTIA有效天数：%d\n',sum(ostia_day_mask));
fprintf('GFS有效天数：%d\n',sum(gfs_day_mask));
fprintf('FVCOM有效天数：%d\n',sum(actual_days_mask));
fprintf('共同有效天数：%d\n',valid_days);

fprintf('最终数据维度：[ %d, %d, %d, %d ]\n', ...
    size(data,1),size(data,2),size(data,3),size(data,4));

fprintf('\n输出目录：\n%s\n',output_dir);

fprintf('\n各通道有效数据比例：\n');

for ch = 1:14

    current_data = data(:,ch,:,:);

    valid_ratio = sum(isfinite(current_data(:))) / ...
        numel(current_data);

    fprintf('通道 %02d (%s)：%.2f%%\n', ...
        ch,var_names{ch},valid_ratio*100);

end

%% ========================================================================
%                           本地函数
%% ========================================================================

function dates = read_nc_time(file_path)

    info = ncinfo(file_path);

    names = {info.Variables.Name};

    if ~ismember('time',names)
        error('文件缺少time变量：%s',file_path);
    end

    time_raw = double(ncread(file_path,'time'));
    time_raw = time_raw(:);

    units = char(ncreadatt(file_path,'time','units'));

    token = regexp(strtrim(units), ...
        '(days|hours|seconds)\s+since\s+(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2}:\d{2}))?', ...
        'tokens','once','ignorecase');

    if isempty(token)
        error('无法解析time单位：%s',units);
    end

    unit_name = lower(token{1});
    origin_date = token{2};

    if length(token)>=3 && ~isempty(token{3})
        origin_clock = token{3};
    else
        origin_clock = '00:00:00';
    end

    origin = datetime( ...
        [origin_date,' ',origin_clock], ...
        'InputFormat','yyyy-MM-dd HH:mm:ss');

    switch unit_name

        case 'days'
            dates = origin + days(time_raw);

        case 'hours'
            dates = origin + hours(time_raw);

        case 'seconds'
            dates = origin + seconds(time_raw);

        otherwise
            error('不支持的time单位：%s',unit_name);

    end

end

function coord = get_first_coordinate(coord)

    coord = double(coord);

    if ndims(coord)>2
        coord = coord(:,:,1);
    end

end

function check_same_grid(lon1,lat1,lon2,lat2,file_name)

    if ~isequal(size(lon1),size(lon2)) || ...
       ~isequal(size(lat1),size(lat2))

        error('GFS文件网格维度不一致：%s',file_name);

    end

    if max(abs(lon1(:)-lon2(:)))>1e-5 || ...
       max(abs(lat1(:)-lat2(:)))>1e-5

        error('GFS文件经纬度网格不一致：%s',file_name);

    end

end

function check_gfs_variable(file_path,var_name,n_time,grid_size)

    info = ncinfo(file_path,var_name);

    if length(info.Dimensions)~=3
        error('GFS变量%s不是三维变量：%s', ...
            var_name,file_path);
    end

    expected = [grid_size(1),grid_size(2),n_time];

    actual = [info.Dimensions.Length];

    if ~isequal(actual,expected)

        error(['GFS变量%s维度不匹配。\n' ...
            '文件：%s\n实际维度：[ %s ]\n预期维度：[ %s ]'], ...
            var_name,file_path, ...
            num2str(actual),num2str(expected));

    end

end

function daily_data = read_gfs_daily_multi( ...
    files,time_cells,var_name,cur_date)

    all_slices = {};
    all_times = datetime.empty(0,1);

    for f = 1:length(files)

        current_times = time_cells{f};

        current_days = dateshift(current_times,'start','day');

        idx = find(current_days==cur_date);

        if isempty(idx)
            continue;
        end

        info = ncinfo(files{f},var_name);

        nx = info.Dimensions(1).Length;
        ny = info.Dimensions(2).Length;

        for k = 1:length(idx)

            current_idx = idx(k);
            current_time = current_times(current_idx);

            % 避免文件之间重复时次
            if any(all_times==current_time)
                continue;
            end

            slice = double(ncread( ...
                files{f},var_name, ...
                [1,1,current_idx],[nx,ny,1]));

            slice = replace_fillvalue( ...
                files{f},var_name,slice);

            all_slices{end+1} = slice;
            all_times(end+1,1) = current_time;

        end

    end

    if isempty(all_slices)

        info = ncinfo(files{1},var_name);

        daily_data = NaN( ...
            info.Dimensions(1).Length, ...
            info.Dimensions(2).Length);

        return;

    end

    % 按时次排序
    [~,sort_idx] = sort(all_times);

    all_slices = all_slices(sort_idx);

    sum_data = zeros(size(all_slices{1}));
    valid_count = zeros(size(all_slices{1}));

    for k = 1:length(all_slices)

        slice = all_slices{k};

        valid = isfinite(slice);

        sum_data(valid) = sum_data(valid)+slice(valid);

        valid_count(valid) = valid_count(valid)+1;

    end

    daily_data = NaN(size(sum_data));

    valid = valid_count>0;

    daily_data(valid) = ...
        sum_data(valid)./valid_count(valid);

end

function data = replace_fillvalue(file_path,var_name,data)

    try

        fv = ncreadatt(file_path,var_name,'_FillValue');

        data(data==double(fv)) = NaN;

    catch
    end

    try

        mv = ncreadatt(file_path,var_name,'missing_value');

        data(data==double(mv)) = NaN;

    catch
    end

    data(~isfinite(data)) = NaN;

end

function interp_data = interpolate_to_target( ...
    lon,lat,raw,LON_t,LAT_t)

    lon = double(lon(:));
    lat = double(lat(:));
    raw = double(raw(:));

    valid = isfinite(lon) & ...
            isfinite(lat) & ...
            isfinite(raw);

    if sum(valid)<5

        interp_data = NaN(size(LON_t));

        return;

    end

    x = lon(valid);
    y = lat(valid);
    z = raw(valid);

    % 去除重复坐标
    [xy_unique,ia] = unique([x,y],'rows','stable');

    x = xy_unique(:,1);
    y = xy_unique(:,2);
    z = z(ia);

    if length(z)<5

        interp_data = NaN(size(LON_t));

        return;

    end

    F = scatteredInterpolant( ...
        x,y,z,'linear','nearest');

    interp_data = F(LON_t,LAT_t);

end
