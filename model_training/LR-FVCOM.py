
import os
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========================= 1. User configuration =========================
MAT_PATH = (
    r'D:\CNN\春季数据处理\output_2010_2023_full_year_strict'
    r'\data_with_mask_2010_2023_full_year.mat'
)
OUTPUT_DIR = './LinearRegression-FVCOM-results_2010_2023'

# Verified FVCOM SST channel in `data` AFTER
# np.transpose(raw_data, (3, 2, 1, 0)).
FVCOM_DATA_CHANNEL = 6

TARGET_DATA_CHANNEL = 0  # OSTIA SST in the original data, as in your MSCT code
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15           # retained for the same 70/15/15 chronological split
MIN_TRAIN_SAMPLES = 30     # minimum paired samples at a grid cell
FLOAT_DTYPE = np.float64


# ========================= 2. Metrics =========================
def calculate_metrics(pred, obs, valid):
    """Calculate pooled metrics over all valid test time-grid samples."""
    valid = valid & np.isfinite(pred) & np.isfinite(obs)
    if not np.any(valid):
        return np.nan, np.nan, np.nan, 0

    err = pred[valid] - obs[valid]
    rmse = np.sqrt(np.mean(err ** 2))
    mae = np.mean(np.abs(err))
    bias = np.mean(err)
    return float(rmse), float(mae), float(bias), int(valid.sum())


# ========================= 3. Load original, unnormalized data =========================
def load_data():
    if not os.path.isfile(MAT_PATH):
        raise FileNotFoundError(f'MAT file not found: {MAT_PATH}')

    with h5py.File(MAT_PATH, 'r') as f:
        raw_data = f['data'][:]

    print('Raw HDF5 shape:', raw_data.shape)
    data = np.transpose(raw_data, (3, 2, 1, 0))
    print('Transposed data shape:', data.shape)

    if not (0 <= FVCOM_DATA_CHANNEL < data.shape[1]):
        raise ValueError(
            f'FVCOM_DATA_CHANNEL={FVCOM_DATA_CHANNEL} is outside '
            f'the available range 0..{data.shape[1]-1}.'
        )

    fvcom = np.asarray(data[:, FVCOM_DATA_CHANNEL, :, :], dtype=FLOAT_DTYPE)
    ostia = np.asarray(data[:, TARGET_DATA_CHANNEL, :, :], dtype=FLOAT_DTYPE)

    # Match the time construction in the original MSCT script:
    # 2010-01-01 to 2023-12-31, excluding January 1 of each year.
    full_time = pd.date_range('2010-01-01', '2023-12-31', freq='D')
    time = full_time[~((full_time.month == 1) & (full_time.day == 1))]
    if len(time) != data.shape[0]:
        raise ValueError(
            f'Time length ({len(time)}) != data length ({data.shape[0]}). '
            'Check the time preprocessing against the original MSCT code.'
        )

    # Same chronological split convention as the original MSCT script.
    n = len(time)
    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)
    train_idx = np.arange(0, train_end)
    val_idx = np.arange(train_end, val_end)
    test_idx = np.arange(val_end, n)

    print('\nChronological split:')
    print(f'Train: {time[train_idx[0]].date()} to {time[train_idx[-1]].date()} '
          f'({len(train_idx)} days)')
    print(f'Validation (not used to fit): {time[val_idx[0]].date()} to '
          f'{time[val_idx[-1]].date()} ({len(val_idx)} days)')
    print(f'Test: {time[test_idx[0]].date()} to {time[test_idx[-1]].date()} '
          f'({len(test_idx)} days)')

    print('\nSelected channels:')
    print(f'FVCOM SST: data channel {FVCOM_DATA_CHANNEL}')
    print(f'OSTIA SST: data channel {TARGET_DATA_CHANNEL}')
    print('FVCOM SST range (finite):',
          np.nanpercentile(fvcom[np.isfinite(fvcom)], [0, 50, 100]))
    print('OSTIA SST range (finite):',
          np.nanpercentile(ostia[np.isfinite(ostia)], [0, 50, 100]))

    return fvcom, ostia, train_idx, test_idx, time


# ========================= 4. Pixel-wise linear regression =========================
def fit_pixelwise_linear_regression(fvcom, ostia, train_idx):
    """
    Fit y = a*x + b separately at each grid cell.
    Only paired finite training samples are used.
    """
    _, height, width = fvcom.shape
    slope = np.full((height, width), np.nan, dtype=FLOAT_DTYPE)
    intercept = np.full((height, width), np.nan, dtype=FLOAT_DTYPE)
    n_fit = np.zeros((height, width), dtype=np.int32)

    for iy in range(height):
        for ix in range(width):
            x = fvcom[train_idx, iy, ix]
            y = ostia[train_idx, iy, ix]
            valid = np.isfinite(x) & np.isfinite(y)
            n = int(valid.sum())
            n_fit[iy, ix] = n

            if n < MIN_TRAIN_SAMPLES:
                continue

            xv = x[valid]
            yv = y[valid]

            # Degenerate FVCOM series: use a constant OSTIA climatological
            # mean for this grid cell rather than an unstable slope.
            if np.nanstd(xv) < 1e-10:
                slope[iy, ix] = 0.0
                intercept[iy, ix] = np.mean(yv)
            else:
                # Least-squares solution for y = a*x + b.
                A = np.column_stack((xv, np.ones_like(xv)))
                coef, _, _, _ = np.linalg.lstsq(A, yv, rcond=None)
                slope[iy, ix] = coef[0]
                intercept[iy, ix] = coef[1]

    fitted = np.isfinite(slope) & np.isfinite(intercept)
    print('\nLinear regression fitting:')
    print(f'Grid cells with fitted relationships: {fitted.sum()} / {height*width}')
    print(f'Minimum training pairs required: {MIN_TRAIN_SAMPLES}')
    return slope, intercept, n_fit


def apply_pixelwise_linear_regression(fvcom, slope, intercept):
    corrected = (
        fvcom * slope[np.newaxis, :, :] +
        intercept[np.newaxis, :, :]
    )
    # Where no reliable regression was fitted, preserve original FVCOM SST.
    no_fit = ~np.isfinite(slope) | ~np.isfinite(intercept)
    corrected[:, no_fit] = fvcom[:, no_fit]
    return corrected


# ========================= 5. Main =========================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fvcom, ostia, train_idx, test_idx, time = load_data()

    slope, intercept, n_fit = fit_pixelwise_linear_regression(
        fvcom, ostia, train_idx
    )
    corrected_all = apply_pixelwise_linear_regression(
        fvcom, slope, intercept
    )

    fvcom_test = fvcom[test_idx]
    ostia_test = ostia[test_idx]
    corrected_test = corrected_all[test_idx]

    # Use exactly the same paired-valid FVCOM/OSTIA test pixels for both
    # original and corrected metrics.
    valid_test = np.isfinite(fvcom_test) & np.isfinite(ostia_test)

    raw_rmse, raw_mae, raw_bias, raw_n = calculate_metrics(
        fvcom_test, ostia_test, valid_test
    )
    lr_rmse, lr_mae, lr_bias, lr_n = calculate_metrics(
        corrected_test, ostia_test, valid_test
    )

    print('\n' + '=' * 64)
    print('TEST PERFORMANCE: Linear Regression FVCOM SST correction')
    print('=' * 64)
    print(f'Original FVCOM: RMSE={raw_rmse:.4f}, MAE={raw_mae:.4f}, '
          f'Bias={raw_bias:.4f}, N={raw_n}')
    print(f'Linear Regression: RMSE={lr_rmse:.4f}, MAE={lr_mae:.4f}, '
          f'Bias={lr_bias:.4f}, N={lr_n}')
    if raw_rmse > 0:
        print(f'RMSE improvement: {(raw_rmse-lr_rmse)/raw_rmse*100:.2f}%')

    metrics = pd.DataFrame([
        {'Method': 'Original FVCOM', 'RMSE': raw_rmse,
         'MAE': raw_mae, 'Bias': raw_bias, 'N': raw_n},
        {'Method': 'Pixel-wise Linear Regression', 'RMSE': lr_rmse,
         'MAE': lr_mae, 'Bias': lr_bias, 'N': lr_n}
    ])
    metrics.to_csv(
        os.path.join(OUTPUT_DIR, 'LinearRegression_metrics.csv'),
        index=False, encoding='utf-8-sig'
    )

    np.save(os.path.join(OUTPUT_DIR, 'LR_corrected_SST_test.npy'),
            corrected_test.astype(np.float32))
    np.save(os.path.join(OUTPUT_DIR, 'FVCOM_original_SST_test.npy'),
            fvcom_test.astype(np.float32))
    np.save(os.path.join(OUTPUT_DIR, 'OSTIA_SST_test.npy'),
            ostia_test.astype(np.float32))
    np.save(os.path.join(OUTPUT_DIR, 'test_indices.npy'), test_idx)
    np.save(os.path.join(OUTPUT_DIR, 'LR_slope.npy'), slope.astype(np.float32))
    np.save(os.path.join(OUTPUT_DIR, 'LR_intercept.npy'), intercept.astype(np.float32))
    np.save(os.path.join(OUTPUT_DIR, 'LR_training_sample_count.npy'), n_fit)

    # Spatial RMSE maps, computed on the same valid test pairs.
    err_raw = fvcom_test - ostia_test
    err_lr = corrected_test - ostia_test
    count = valid_test.sum(axis=0)

    raw_rmse_map = np.full(count.shape, np.nan, dtype=FLOAT_DTYPE)
    lr_rmse_map = np.full(count.shape, np.nan, dtype=FLOAT_DTYPE)
    has_data = count > 0
    raw_rmse_map[has_data] = np.sqrt(
        np.nansum(np.where(valid_test, err_raw ** 2, np.nan), axis=0)[has_data]
        / count[has_data]
    )
    lr_rmse_map[has_data] = np.sqrt(
        np.nansum(np.where(valid_test, err_lr ** 2, np.nan), axis=0)[has_data]
        / count[has_data]
    )

    np.save(os.path.join(OUTPUT_DIR, 'FVCOM_RMSE_map.npy'), raw_rmse_map)
    np.save(os.path.join(OUTPUT_DIR, 'LR_RMSE_map.npy'), lr_rmse_map)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    im0 = axes[0].imshow(raw_rmse_map.T, origin='lower', aspect='auto')
    axes[0].set_title(f'Original FVCOM (RMSE={raw_rmse:.3f} °C)')
    axes[0].set_xlabel('Grid index')
    axes[0].set_ylabel('Grid index')
    plt.colorbar(im0, ax=axes[0], label='RMSE (°C)')

    im1 = axes[1].imshow(lr_rmse_map.T, origin='lower', aspect='auto')
    axes[1].set_title(f'Linear Regression (RMSE={lr_rmse:.3f} °C)')
    axes[1].set_xlabel('Grid index')
    axes[1].set_ylabel('Grid index')
    plt.colorbar(im1, ax=axes[1], label='RMSE (°C)')

    fig.savefig(
        os.path.join(OUTPUT_DIR, 'LinearRegression_RMSE_maps.png'),
        dpi=300, bbox_inches='tight'
    )
    plt.close(fig)

    print(f'\nResults saved to: {os.path.abspath(OUTPUT_DIR)}')


if __name__ == '__main__':
    main()
