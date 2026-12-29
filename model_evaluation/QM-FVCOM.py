

import os
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature


# ========================= 1. Configuration =========================
MAT_PATH = (
    r'D:\CNN\春季数据处理\output_2010_2023_full_year_strict'
    r'\data_with_mask_2010_2023_full_year.mat'
)

# Must match OUTPUT_DIR in QM_FVCOM_bias_correction.py.
QM_RESULT_DIR = './QM-FVCOM-results_2010_2023'

# Evaluation outputs.
OUTPUT_DIR = './QM-FVCOM-evaluation_2010_2023'

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.unicode_minus": False
})


# ========================= 2. Load coordinates =========================
def load_coordinates(mat_path):
    if not os.path.isfile(mat_path):
        raise FileNotFoundError(f'MAT file not found: {mat_path}')

    with h5py.File(mat_path, 'r') as f:
        raw = f['data'][:]

    data = np.transpose(raw, (3, 2, 1, 0))
    lon = data[0, 10, :, 0]
    lat = data[0, 11, 0, :]
    return lon, lat


# ========================= 3. Load QM test results =========================
def load_qm_results(result_dir):
    required = {
        'corrected': 'QM_corrected_SST_test.npy',
        'fvcom': 'FVCOM_SST_test.npy',
        'ostia': 'OSTIA_SST_test.npy',
        'test_mask': 'test_mask.npy',
        'test_indices': 'test_indices.npy'
    }

    arrays = {}
    for key, filename in required.items():
        path = os.path.join(result_dir, filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f'Missing QM output: {path}\n'
                'Run QM_FVCOM_bias_correction.py first.'
            )
        arrays[key] = np.load(path)

    corrected = arrays['corrected'].astype(np.float64)
    fvcom = arrays['fvcom'].astype(np.float64)
    ostia = arrays['ostia'].astype(np.float64)
    mask = arrays['test_mask'] > 0.5

    if corrected.shape != fvcom.shape or corrected.shape != ostia.shape:
        raise ValueError(
            f'Array shape mismatch: QM={corrected.shape}, '
            f'FVCOM={fvcom.shape}, OSTIA={ostia.shape}'
        )
    if mask.shape != corrected.shape:
        raise ValueError(
            f'Test-mask shape mismatch: mask={mask.shape}, '
            f'SST={corrected.shape}'
        )

    # Use the same valid test pixels for FVCOM and QM.
    valid = (
        mask
        & np.isfinite(fvcom)
        & np.isfinite(ostia)
        & np.isfinite(corrected)
    )

    return corrected, fvcom, ostia, valid, arrays['test_indices']

# ========================= 4. Save daily test results =========================
def save_daily_test_results(
        corrected, fvcom, ostia, valid, test_indices, output_dir
):
    """
    Save daily QM predictions and corresponding FVCOM/OSTIA SST
    for the complete test period.
    """

    os.makedirs(output_dir, exist_ok=True)

    corrected = np.asarray(corrected, dtype=np.float32)
    fvcom = np.asarray(fvcom, dtype=np.float32)
    ostia = np.asarray(ostia, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    test_indices = np.asarray(test_indices)

    # Check array dimensions
    if not (corrected.shape == fvcom.shape == ostia.shape == valid.shape):
        raise ValueError(
            f"Shape mismatch: QM={corrected.shape}, "
            f"FVCOM={fvcom.shape}, OSTIA={ostia.shape}, "
            f"mask={valid.shape}"
        )

    if corrected.shape[0] != len(test_indices):
        raise ValueError(
            f"Test index length ({len(test_indices)}) does not match "
            f"test data length ({corrected.shape[0]})."
        )

    # Apply the same valid mask to all three SST datasets
    corrected_save = np.where(valid, corrected, np.nan)
    fvcom_save = np.where(valid, fvcom, np.nan)
    ostia_save = np.where(valid, ostia, np.nan)

    # Save daily SST data
    np.save(
        os.path.join(output_dir, 'QM_test_predictions.npy'),
        corrected_save
    )

    np.save(
        os.path.join(output_dir, 'QM_test_observations.npy'),
        ostia_save
    )

    np.save(
        os.path.join(output_dir, 'QM_test_fvcom.npy'),
        fvcom_save
    )

    # Save valid mask and test indices
    np.save(
        os.path.join(output_dir, 'QM_test_mask.npy'),
        valid.astype(np.uint8)
    )

    np.save(
        os.path.join(output_dir, 'QM_test_indices.npy'),
        test_indices
    )

    print('\nDaily test results saved:')
    print(f'  QM predictions: {corrected_save.shape}')
    print(f'  FVCOM SST:      {fvcom_save.shape}')
    print(f'  OSTIA SST:      {ostia_save.shape}')
    print(f'  Valid mask:     {valid.shape}')
    print(f'  Test indices:   {test_indices.shape}')


# ========================= 4. Metrics =========================
def calculate_metrics(pred, obs, valid):
    valid = valid & np.isfinite(pred) & np.isfinite(obs)
    if not np.any(valid):
        raise ValueError('No valid samples found for metric calculation.')

    err = pred[valid] - obs[valid]
    return {
        'RMSE': float(np.sqrt(np.mean(err ** 2))),
        'MAE': float(np.mean(np.abs(err))),
        'Bias': float(np.mean(err)),
        'N': int(valid.sum())
    }


def calculate_spatial_metrics(pred, obs, valid):
    err = pred - obs
    count = valid.sum(axis=0)
    has_data = count > 0

    rmse = np.full(count.shape, np.nan, dtype=np.float64)
    mae = np.full(count.shape, np.nan, dtype=np.float64)
    bias = np.full(count.shape, np.nan, dtype=np.float64)

    sq_sum = np.sum(np.where(valid, err ** 2, 0.0), axis=0)
    abs_sum = np.sum(np.where(valid, np.abs(err), 0.0), axis=0)
    err_sum = np.sum(np.where(valid, err, 0.0), axis=0)

    rmse[has_data] = np.sqrt(sq_sum[has_data] / count[has_data])
    mae[has_data] = abs_sum[has_data] / count[has_data]
    bias[has_data] = err_sum[has_data] / count[has_data]
    return rmse, mae, bias, count


# ========================= 5. Geographic plotting =========================
def plot_spatial_map(data, lon, lat, title, cbar_label, save_path,
                     cmap='turbo', vmin=None, vmax=None, symmetric=False):
    lon_grid, lat_grid = np.meshgrid(lon, lat)

    if symmetric:
        max_abs = float(np.nanmax(np.abs(data)))
        if not np.isfinite(max_abs) or max_abs == 0:
            max_abs = 1.0
        vmin, vmax = -max_abs, max_abs

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_axes(
        [0.08, 0.15, 0.75, 0.75],
        projection=ccrs.PlateCarree()
    )

    im = ax.pcolormesh(
        lon_grid, lat_grid, data.T,
        cmap=cmap, vmin=vmin, vmax=vmax,
        shading='auto',
        transform=ccrs.PlateCarree(),
        zorder=1
    )

    ax.set_extent(
        [float(np.nanmin(lon)), float(np.nanmax(lon)),
         float(np.nanmin(lat)), float(np.nanmax(lat))],
        crs=ccrs.PlateCarree()
    )
    ax.add_feature(
        cfeature.LAND.with_scale('10m'),
        facecolor='white', edgecolor='black',
        linewidth=0.3, zorder=3
    )
    ax.add_feature(
        cfeature.COASTLINE.with_scale('10m'),
        linewidth=0.6, edgecolor='black', zorder=4
    )

    xticks = np.arange(117, 127.1, 2)
    yticks = np.arange(35.5, 41.6, 1)
    ax.set_xticks(xticks, crs=ccrs.PlateCarree())
    ax.set_yticks(yticks, crs=ccrs.PlateCarree())
    ax.set_xticklabels([f'{x:g}E' for x in xticks], fontsize=13)
    ax.set_yticklabels([f'{y:g}N' for y in yticks], fontsize=13)
    ax.set_title(title, fontsize=17, fontweight='bold', pad=10)

    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.015, pos.y0, 0.02, pos.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(cbar_label, fontsize=14)
    cb.ax.tick_params(labelsize=12)

    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.005)
    plt.close(fig)
    print(f'Saved: {save_path}')


def plot_mean_sst_maps(fvcom, corrected, ostia, valid, lon, lat, output_dir):
    def valid_mean(arr):
        count = valid.sum(axis=0)
        total = np.sum(np.where(valid, arr, 0.0), axis=0)
        out = np.full(count.shape, np.nan, dtype=np.float64)
        ok = count > 0
        out[ok] = total[ok] / count[ok]
        return out

    fvcom_mean = valid_mean(fvcom)
    qm_mean = valid_mean(corrected)
    ostia_mean = valid_mean(ostia)

    all_values = np.concatenate([
        ostia_mean[np.isfinite(ostia_mean)],
        fvcom_mean[np.isfinite(fvcom_mean)],
        qm_mean[np.isfinite(qm_mean)]
    ])
    vmin = max(-2, float(np.nanmin(all_values)) - 2)
    vmax = min(35, float(np.nanmax(all_values)) + 2)

    plot_spatial_map(
        ostia_mean, lon, lat, 'OSTIA Mean SST', 'SST (°C)',
        os.path.join(output_dir, 'QM-OSTIA-SST_mean.png'),
        cmap='turbo', vmin=vmin, vmax=vmax
    )
    plot_spatial_map(
        fvcom_mean, lon, lat, 'Original FVCOM Mean SST', 'SST (°C)',
        os.path.join(output_dir, 'QM-FVCOM-SST_mean.png'),
        cmap='turbo', vmin=vmin, vmax=vmax
    )
    plot_spatial_map(
        qm_mean, lon, lat, 'Quantile Mapping Mean SST', 'SST (°C)',
        os.path.join(output_dir, 'QM-corrected-SST_mean.png'),
        cmap='turbo', vmin=vmin, vmax=vmax
    )

    np.save(os.path.join(output_dir, 'QM_mean_SST.npy'), qm_mean)
    np.save(os.path.join(output_dir, 'FVCOM_mean_SST.npy'), fvcom_mean)
    np.save(os.path.join(output_dir, 'OSTIA_mean_SST.npy'), ostia_mean)


# ========================= 6. Main =========================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print('=' * 65)
    print('Quantile Mapping FVCOM SST: test-set evaluation')
    print('=' * 65)

    lon, lat = load_coordinates(MAT_PATH)
    corrected, fvcom, ostia, valid, test_indices = load_qm_results(
        QM_RESULT_DIR
    )

    # Save daily SST results for subsequent statistical analysis
    save_daily_test_results(
        corrected=corrected,
        fvcom=fvcom,
        ostia=ostia,
        valid=valid,
        test_indices=test_indices,
        output_dir=OUTPUT_DIR
    )

    print(f'Test array shape: {corrected.shape}')
    print(f'Test index range: {test_indices[0]} - {test_indices[-1]}')
    print(f'Valid paired test samples: {int(valid.sum()):,}')

    qm_metrics = calculate_metrics(corrected, ostia, valid)
    fvcom_metrics = calculate_metrics(fvcom, ostia, valid)

    rmse_improvement = (
        (fvcom_metrics['RMSE'] - qm_metrics['RMSE'])
        / fvcom_metrics['RMSE'] * 100
    )
    mae_improvement = (
        (fvcom_metrics['MAE'] - qm_metrics['MAE'])
        / fvcom_metrics['MAE'] * 100
    )

    print('\nOverall test-set evaluation')
    print(
        f"FVCOM: RMSE={fvcom_metrics['RMSE']:.4f}, "
        f"MAE={fvcom_metrics['MAE']:.4f}, "
        f"Bias={fvcom_metrics['Bias']:.4f}"
    )
    print(
        f"QM:    RMSE={qm_metrics['RMSE']:.4f}, "
        f"MAE={qm_metrics['MAE']:.4f}, "
        f"Bias={qm_metrics['Bias']:.4f}"
    )
    print(f'RMSE improvement: {rmse_improvement:.2f}%')
    print(f'MAE improvement: {mae_improvement:.2f}%')

    metrics_df = pd.DataFrame([
        {'Method': 'Original FVCOM', **fvcom_metrics},
        {'Method': 'Quantile Mapping', **qm_metrics}
    ])
    metrics_df['RMSE_improvement_percent'] = [0.0, rmse_improvement]
    metrics_df['MAE_improvement_percent'] = [0.0, mae_improvement]
    metrics_df.to_csv(
        os.path.join(OUTPUT_DIR, 'QM-evaluation_metrics.csv'),
        index=False, encoding='utf-8-sig'
    )

    # Spatial RMSE, MAE and Bias maps.
    qm_rmse, qm_mae, qm_bias, count = calculate_spatial_metrics(
        corrected, ostia, valid
    )
    fv_rmse, fv_mae, fv_bias, _ = calculate_spatial_metrics(
        fvcom, ostia, valid
    )

    np.save(os.path.join(OUTPUT_DIR, 'QM_rmse_model.npy'), qm_rmse)
    np.save(os.path.join(OUTPUT_DIR, 'QM_rmse_fvcom.npy'), fv_rmse)
    np.save(os.path.join(OUTPUT_DIR, 'QM_mae_model.npy'), qm_mae)
    np.save(os.path.join(OUTPUT_DIR, 'QM_mae_fvcom.npy'), fv_mae)
    np.save(os.path.join(OUTPUT_DIR, 'QM_bias_model.npy'), qm_bias)
    np.save(os.path.join(OUTPUT_DIR, 'QM_bias_fvcom.npy'), fv_bias)
    np.save(os.path.join(OUTPUT_DIR, 'QM_valid_count.npy'), count)
    np.save(
        os.path.join(OUTPUT_DIR, 'QM_rmse_improvement.npy'),
        fv_rmse - qm_rmse
    )
    np.save(
        os.path.join(OUTPUT_DIR, 'QM_mae_improvement.npy'),
        fv_mae - qm_mae
    )

    common_vmax = float(np.nanmax([np.nanmax(qm_rmse), np.nanmax(fv_rmse)]))
    plot_spatial_map(
        fv_rmse, lon, lat, 'Original FVCOM RMSE', 'RMSE (°C)',
        os.path.join(OUTPUT_DIR, 'QM-FVCOM-rmse_final.png'),
        cmap='turbo', vmin=0, vmax=common_vmax
    )
    plot_spatial_map(
        qm_rmse, lon, lat, 'Quantile Mapping RMSE', 'RMSE (°C)',
        os.path.join(OUTPUT_DIR, 'QM-model_rmse_final.png'),
        cmap='turbo', vmin=0, vmax=common_vmax
    )
    plot_spatial_map(
        fv_bias, lon, lat, 'Original FVCOM Bias', 'Bias (°C)',
        os.path.join(OUTPUT_DIR, 'QM-FVCOM-bias.png'),
        cmap='RdBu_r', symmetric=True
    )
    plot_spatial_map(
        qm_bias, lon, lat, 'Quantile Mapping Bias', 'Bias (°C)',
        os.path.join(OUTPUT_DIR, 'QM-model-bias.png'),
        cmap='RdBu_r', symmetric=True
    )

    plot_mean_sst_maps(
        fvcom, corrected, ostia, valid, lon, lat, OUTPUT_DIR
    )

    print('\nEvaluation completed.')
    print(f'Results saved to: {os.path.abspath(OUTPUT_DIR)}')


if __name__ == '__main__':
    main()
