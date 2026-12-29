import os
import json
import warnings

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import cartopy.crs as ccrs
import cartopy.feature as cfeature


# ============================================================
# 1. Configuration
# ============================================================

ERA5_MAT_PATH = (
    r"D:\CNN\春季数据处理\output_2010_2023_full_year_strict"
    r"\data_with_mask_2010_2023_full_year.mat"
)

# GFS MAT file: already contains 2026-01-01 to 2026-06-30
GFS_MAT_PATH = (
    r"D:\GFS sdp"
    r"\GFS_FVCOM_2026_0101_0630"
    r"\data_with_mask_GFS_2026_0101_0630.mat"
)

OUTPUT_DIR = (
    r"D:\CNN\Linear Regression"
    r"\LinearRegression-FVCOM-GFS-evaluation_2026_0101_0630"
)

# Raw MAT channel indices
OSTIA_CHANNEL = 0
FVCOM_SST_CHANNEL = 6

# ERA5 chronological split
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

# At least two valid pairs are required for OLS.
MIN_TRAIN_SAMPLES = 2

# GFS evaluation period
GFS_START_DATE = "2026-01-01"
GFS_END_DATE = "2026-06-30"

# Expected number of daily GFS records
EXPECTED_GFS_DAYS = 181

# MAT time channel (normalized 0-1 sequence, not actual dates)
TIME_CHANNEL = 12

# Plot settings
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.unicode_minus": False
})

warnings.filterwarnings("ignore", category=RuntimeWarning)


# Generate the target evaluation dates.
GFS_EVALUATION_DATES = pd.date_range(
    start=GFS_START_DATE,
    end=GFS_END_DATE,
    freq="D"
)

if len(GFS_EVALUATION_DATES) != EXPECTED_GFS_DAYS:
    raise ValueError(
        f"Expected {EXPECTED_GFS_DAYS} evaluation dates, "
        f"but generated {len(GFS_EVALUATION_DATES)}."
    )


# ============================================================
# 2. General MAT loading
# ============================================================

def load_mat_data(mat_path):

    if not os.path.isfile(mat_path):
        raise FileNotFoundError(
            f"MAT file not found:\n{mat_path}"
        )

    print("\nLoading MAT file:")
    print(mat_path)

    with h5py.File(mat_path, "r") as f:
        if "data" not in f:
            raise KeyError(
                f"'data' dataset not found in {mat_path}"
            )
        raw = f["data"][:]

    print("Original MAT shape:", raw.shape)

    if raw.ndim != 4:
        raise ValueError(
            f"Expected 4D MAT array, got {raw.ndim}D."
        )

    # MATLAB: (W, H, channels, N)
    # Python: (N, channels, H, W)
    data = np.transpose(raw, (3, 2, 1, 0))

    print("Transformed shape:", data.shape)

    required_channel = max(
        OSTIA_CHANNEL,
        FVCOM_SST_CHANNEL,
        TIME_CHANNEL,
        11
    )

    if data.shape[1] <= required_channel:
        raise ValueError(
            "MAT file does not contain the required channels. "
            f"Available channels: {data.shape[1]}, "
            f"required maximum index: {required_channel}."
        )

    return data


def load_coordinates(data):

    lon = data[0, 10, :, 0].astype(np.float64)
    lat = data[0, 11, 0, :].astype(np.float64)

    return lon, lat


# ============================================================
# 3. ERA5 dates and chronological split
# ============================================================

def generate_era5_dates(n_samples):

    # Original full-year strict dataset:
    # 2010-01-02 to 2023-12-31.
    # January 1 is excluded from every year.
    all_dates = pd.date_range(
        start="2010-01-01",
        end="2023-12-31",
        freq="D"
    )

    dates = all_dates[
        ~(
            (all_dates.month == 1) &
            (all_dates.day == 1)
        )
    ]

    if len(dates) != n_samples:
        raise ValueError(
            "ERA5 date count does not match MAT samples.\n"
            f"Generated dates: {len(dates)}\n"
            f"MAT samples: {n_samples}\n"
            "Please check the original MATLAB date construction."
        )

    return dates


def chronological_split(n_samples):

    train_end = int(n_samples * TRAIN_RATIO)
    val_end = train_end + int(n_samples * VAL_RATIO)

    train_indices = np.arange(0, train_end)
    val_indices = np.arange(train_end, val_end)
    test_indices = np.arange(val_end, n_samples)

    return train_indices, val_indices, test_indices


# ============================================================
# 4. Load ERA5 training data
# ============================================================

def load_era5_training_data():

    data = load_mat_data(ERA5_MAT_PATH)

    fvcom = data[:, FVCOM_SST_CHANNEL, :, :].astype(np.float64)
    ostia = data[:, OSTIA_CHANNEL, :, :].astype(np.float64)

    lon, lat = load_coordinates(data)
    dates = generate_era5_dates(data.shape[0])

    train_indices, val_indices, test_indices = (
        chronological_split(data.shape[0])
    )

    print("\nERA5 data information:")
    print("Samples:", data.shape[0])
    print("FVCOM shape:", fvcom.shape)
    print("OSTIA shape:", ostia.shape)
    print(
        "Valid OSTIA fraction:",
        round(float(np.isfinite(ostia).mean()), 4)
    )
    print("Time coverage:", dates[0], "to", dates[-1])

    print("\nERA5 chronological split:")
    print("Training samples:", len(train_indices))
    print("Validation samples:", len(val_indices))
    print("Testing samples:", len(test_indices))

    return {
        "fvcom": fvcom,
        "ostia": ostia,
        "lon": lon,
        "lat": lat,
        "dates": dates,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "test_indices": test_indices
    }


# ============================================================
# 5. Fit pixel-wise OLS using ERA5 training data only
# ============================================================

def fit_pixelwise_lr(fvcom, ostia, train_indices):

    print("\nFitting pixel-wise LR using ERA5 training data only...")

    x = fvcom[train_indices]
    y = ostia[train_indices]

    if x.shape != y.shape:
        raise ValueError(
            f"ERA5 shape mismatch: FVCOM={x.shape}, OSTIA={y.shape}"
        )

    valid = np.isfinite(x) & np.isfinite(y)
    count = np.sum(valid, axis=0).astype(np.int32)

    x_valid = np.where(valid, x, 0.0)
    y_valid = np.where(valid, y, 0.0)

    sum_x = np.sum(x_valid, axis=0)
    sum_y = np.sum(y_valid, axis=0)

    mean_x = np.full(sum_x.shape, np.nan, dtype=np.float64)
    mean_y = np.full(sum_y.shape, np.nan, dtype=np.float64)

    enough = count >= MIN_TRAIN_SAMPLES
    mean_x[enough] = sum_x[enough] / count[enough]
    mean_y[enough] = sum_y[enough] / count[enough]

    # Avoid NaN propagation at grid cells with insufficient samples.
    safe_mean_x = np.where(enough, mean_x, 0.0)
    safe_mean_y = np.where(enough, mean_y, 0.0)

    dx = np.where(valid, x - safe_mean_x[None, :, :], 0.0)
    dy = np.where(valid, y - safe_mean_y[None, :, :], 0.0)

    covariance_sum = np.sum(dx * dy, axis=0)
    variance_sum = np.sum(dx ** 2, axis=0)

    slope = np.full(mean_x.shape, np.nan, dtype=np.float64)
    intercept = np.full(mean_x.shape, np.nan, dtype=np.float64)

    fit_valid = (
        enough &
        np.isfinite(variance_sum) &
        (variance_sum > 1e-12)
    )

    slope[fit_valid] = (
        covariance_sum[fit_valid] / variance_sum[fit_valid]
    )

    intercept[fit_valid] = (
        mean_y[fit_valid] -
        slope[fit_valid] * mean_x[fit_valid]
    )

    fit_valid &= np.isfinite(slope) & np.isfinite(intercept)

    slope[~fit_valid] = np.nan
    intercept[~fit_valid] = np.nan

    print("\nERA5 LR fitting completed.")
    print(
        f"Valid fitted grid cells: "
        f"{int(fit_valid.sum())}/{fit_valid.size}"
    )

    print("Training paired sample count per grid cell:")
    print(
        "Minimum:", int(count.min()),
        "Maximum:", int(count.max()),
        "Mean:", round(float(count.mean()), 2)
    )

    return slope, intercept, fit_valid, count


# ============================================================
# 6. Save ERA5 LR coefficients
# ============================================================

def save_lr_parameters(slope, intercept, fit_valid, count, output_dir):

    path = os.path.join(
        output_dir,
        "LR_ERA5_training_parameters.npz"
    )

    np.savez_compressed(
        path,
        slope=slope,
        intercept=intercept,
        fit_valid=fit_valid.astype(np.uint8),
        training_count=count
    )

    print("\nERA5 LR parameters saved:")
    print(path)

    return path


# ============================================================
# 7. Load GFS data directly (no temporal slicing)
# ============================================================

def load_gfs_data():

    print("\nLoading GFS evaluation data directly...")
    print("Evaluation period:", GFS_START_DATE, "to", GFS_END_DATE)

    # The MAT file already contains the required 181 daily records.
    # No source-period construction or temporal slicing is needed.
    data = load_mat_data(GFS_MAT_PATH)

    # --------------------------------------------------------
    # 1. Verify the number of records
    # --------------------------------------------------------

    if data.shape[0] != EXPECTED_GFS_DAYS:
        raise ValueError(
            "GFS MAT record count does not match the expected "
            "evaluation period.\n"
            f"Expected records: {EXPECTED_GFS_DAYS}\n"
            f"Actual records: {data.shape[0]}\n"
            f"Expected period: {GFS_START_DATE} to {GFS_END_DATE}\n"
            "Please check the input MAT file."
        )

    target_dates = GFS_EVALUATION_DATES

    print("\nGFS evaluation data information:")
    print("Number of records:", data.shape[0])
    print("Expected records:", EXPECTED_GFS_DAYS)
    print("Evaluation period:", target_dates[0], "to", target_dates[-1])

    # --------------------------------------------------------
    # 2. Read spatial coordinates
    # --------------------------------------------------------

    lon, lat = load_coordinates(data)

    print(
        f"Longitude: {np.nanmin(lon):.4f} "
        f"to {np.nanmax(lon):.4f}"
    )
    print(
        f"Latitude: {np.nanmin(lat):.4f} "
        f"to {np.nanmax(lat):.4f}"
    )

    # --------------------------------------------------------
    # 3. Inspect the MAT time channel
    # --------------------------------------------------------

    # The time channel is used only to check the ordering of records.
    # Calendar dates are assigned from the known 181-day evaluation period.
    time_values = np.asarray(
        data[:, TIME_CHANNEL, 0, 0],
        dtype=np.float64
    )

    print("\nGFS time-channel inspection:")
    print("Number of time values:", len(time_values))
    print("First 10 values:", time_values[:10])
    print("Last 10 values:", time_values[-10:])

    if not np.all(np.isfinite(time_values)):
        raise ValueError(
            "GFS time channel contains non-finite values."
        )

    if len(time_values) > 1:
        time_differences = np.diff(time_values)

        print(
            "Unique time differences:",
            np.unique(time_differences)
        )

        if not np.all(time_differences > 0):
            raise RuntimeError(
                "GFS time channel is not strictly increasing. "
                "Please check the chronological order of the MAT records."
            )

    # --------------------------------------------------------
    # 4. Extract FVCOM SST and OSTIA SST
    # --------------------------------------------------------

    fvcom = data[
        :, FVCOM_SST_CHANNEL, :, :
    ].astype(np.float64)

    ostia = data[
        :, OSTIA_CHANNEL, :, :
    ].astype(np.float64)

    print("\nExtracted GFS data:")
    print("FVCOM shape:", fvcom.shape)
    print("OSTIA shape:", ostia.shape)

    # --------------------------------------------------------
    # 5. Verify spatial and temporal dimensions
    # --------------------------------------------------------

    if fvcom.shape != ostia.shape:
        raise ValueError(
            f"GFS FVCOM and OSTIA shapes differ: "
            f"{fvcom.shape} vs {ostia.shape}"
        )

    if fvcom.shape[0] != len(target_dates):
        raise ValueError(
            "GFS data length does not match evaluation dates."
        )

    if fvcom.shape[1:] != (
            len(lon),
            len(lat)
    ):
        raise ValueError(
            "GFS SST dimensions do not match coordinate dimensions.\n"
            f"SST grid: {fvcom.shape[1:]}\n"
            f"Coordinate grid: ({len(lon)}, {len(lat)})"
        )



    print(
        "Valid OSTIA fraction:",
        round(float(np.isfinite(ostia).mean()), 4)
    )

    print(
        "Valid FVCOM fraction:",
        round(float(np.isfinite(fvcom).mean()), 4)
    )

    return {
        "fvcom": fvcom,
        "ostia": ostia,
        "lon": lon,
        "lat": lat,
        "dates": target_dates
    }


# ============================================================
# 8. Apply fixed ERA5 LR parameters to GFS
# ============================================================

def apply_lr_to_gfs(fvcom, slope, intercept, fit_valid):

    print("\nApplying fixed ERA5 LR parameters to GFS...")

    if fvcom.shape[1:] != slope.shape:
        raise ValueError(
            "GFS grid does not match ERA5 LR parameter grid.\n"
            f"GFS grid: {fvcom.shape[1:]}\n"
            f"LR grid: {slope.shape}"
        )

    corrected = (
        slope[None, :, :] * fvcom +
        intercept[None, :, :]
    )

    prediction_valid = (
        np.isfinite(fvcom) &
        fit_valid[None, :, :]
    )

    corrected[~prediction_valid] = np.nan

    print("GFS corrected shape:", corrected.shape)
    print(
        "Valid corrected fraction:",
        round(float(np.isfinite(corrected).mean()), 4)
    )

    return corrected


# ============================================================
# 9. Metrics
# ============================================================

def calculate_metrics(pred, obs, valid):

    valid = valid & np.isfinite(pred) & np.isfinite(obs)

    if not np.any(valid):
        return {
            "RMSE": np.nan,
            "MAE": np.nan,
            "Bias": np.nan,
            "N": 0
        }

    err = pred[valid] - obs[valid]

    return {
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(np.abs(err))),
        "Bias": float(np.mean(err)),
        "N": int(valid.sum())
    }


def calculate_spatial_metrics(pred, obs, valid):

    valid = valid & np.isfinite(pred) & np.isfinite(obs)
    err = pred - obs

    count = valid.sum(axis=0)
    has_data = count > 0

    rmse = np.full(count.shape, np.nan)
    mae = np.full(count.shape, np.nan)
    bias = np.full(count.shape, np.nan)

    sq_sum = np.sum(
        np.where(valid, err ** 2, 0.0),
        axis=0
    )

    abs_sum = np.sum(
        np.where(valid, np.abs(err), 0.0),
        axis=0
    )

    err_sum = np.sum(
        np.where(valid, err, 0.0),
        axis=0
    )

    rmse[has_data] = np.sqrt(
        sq_sum[has_data] / count[has_data]
    )

    mae[has_data] = (
        abs_sum[has_data] / count[has_data]
    )

    bias[has_data] = (
        err_sum[has_data] / count[has_data]
    )

    return rmse, mae, bias, count


# ============================================================
# 10. Save daily GFS external evaluation results
# ============================================================

def save_daily_results(
    corrected, fvcom, ostia, valid, dates, output_dir
):

    os.makedirs(output_dir, exist_ok=True)

    corrected_paired = np.where(
        valid, corrected, np.nan
    )

    fvcom_paired = np.where(
        valid, fvcom, np.nan
    )

    ostia_paired = np.where(
        valid, ostia, np.nan
    )

    np.save(
        os.path.join(output_dir, "LR_GFS_corrected_SST_full.npy"),
        corrected.astype(np.float32)
    )

    np.save(
        os.path.join(output_dir, "LR_GFS_corrected_SST_paired.npy"),
        corrected_paired.astype(np.float32)
    )

    np.save(
        os.path.join(output_dir, "LR_GFS_FVCOM_SST_paired.npy"),
        fvcom_paired.astype(np.float32)
    )

    np.save(
        os.path.join(output_dir, "LR_GFS_OSTIA_SST.npy"),
        ostia_paired.astype(np.float32)
    )

    np.save(
        os.path.join(output_dir, "LR_GFS_valid_mask.npy"),
        valid.astype(np.uint8)
    )

    np.save(
        os.path.join(output_dir, "LR_GFS_dates.npy"),
        np.array(dates.strftime("%Y-%m-%d"), dtype="U10")
    )

    print("\nDaily GFS results saved.")
    print("Corrected full field:", corrected.shape)
    print("Paired evaluation field:", corrected_paired.shape)
    print("Valid mask:", valid.shape)

    return corrected_paired, fvcom_paired, ostia_paired


# ============================================================
# 11. Geographic plotting
# ============================================================

def plot_spatial_map(
    data, lon, lat, title, cbar_label, save_path,
    cmap="turbo", vmin=None, vmax=None, symmetric=False
):

    lon_grid, lat_grid = np.meshgrid(lon, lat)

    if symmetric:
        finite = np.abs(data[np.isfinite(data)])

        if finite.size == 0:
            print("Skip empty map:", title)
            return

        max_abs = float(np.max(finite))

        if max_abs == 0:
            max_abs = 1e-6

        vmin, vmax = -max_abs, max_abs

    fig = plt.figure(figsize=(7, 5))

    ax = fig.add_axes(
        [0.08, 0.15, 0.75, 0.75],
        projection=ccrs.PlateCarree()
    )

    im = ax.pcolormesh(
        lon_grid,
        lat_grid,
        data.T,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        shading="auto",
        transform=ccrs.PlateCarree(),
        zorder=1
    )

    ax.set_extent(
        [
            float(np.nanmin(lon)),
            float(np.nanmax(lon)),
            float(np.nanmin(lat)),
            float(np.nanmax(lat))
        ],
        crs=ccrs.PlateCarree()
    )

    ax.add_feature(
        cfeature.LAND.with_scale("10m"),
        facecolor="white",
        edgecolor="black",
        linewidth=0.3,
        zorder=3
    )

    ax.add_feature(
        cfeature.COASTLINE.with_scale("10m"),
        linewidth=0.6,
        edgecolor="black",
        zorder=4
    )

    xticks = np.arange(117, 127.1, 2)
    yticks = np.arange(35.5, 41.6, 1)

    ax.set_xticks(xticks, crs=ccrs.PlateCarree())
    ax.set_yticks(yticks, crs=ccrs.PlateCarree())

    ax.set_xticklabels(
        [f"{x:g}E" for x in xticks],
        fontsize=12
    )

    ax.set_yticklabels(
        [f"{y:g}N" for y in yticks],
        fontsize=12
    )

    ax.set_title(
        title,
        fontsize=16,
        fontweight="bold",
        pad=10
    )

    pos = ax.get_position()

    cax = fig.add_axes([
        pos.x1 + 0.015,
        pos.y0,
        0.02,
        pos.height
    ])

    cb = fig.colorbar(im, cax=cax)
    cb.set_label(cbar_label, fontsize=13)
    cb.ax.tick_params(labelsize=11)

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.005
    )

    plt.close(fig)

    print("Saved:", save_path)


# ============================================================
# 12. Mean SST maps
# ============================================================

def plot_mean_sst_maps(
    fvcom, corrected, ostia, valid, lon, lat, output_dir
):

    def valid_mean(arr):

        count = valid.sum(axis=0)

        total = np.sum(
            np.where(valid, arr, 0.0),
            axis=0
        )

        out = np.full(
            count.shape,
            np.nan,
            dtype=np.float64
        )

        ok = count > 0

        out[ok] = total[ok] / count[ok]

        return out

    fvcom_mean = valid_mean(fvcom)
    lr_mean = valid_mean(corrected)
    ostia_mean = valid_mean(ostia)

    all_values = np.concatenate([
        ostia_mean[np.isfinite(ostia_mean)],
        fvcom_mean[np.isfinite(fvcom_mean)],
        lr_mean[np.isfinite(lr_mean)]
    ])

    if all_values.size == 0:
        raise ValueError("No valid SST values for mean maps.")

    vmin = max(
        -2.0,
        float(np.nanmin(all_values)) - 2.0
    )

    vmax = min(
        35.0,
        float(np.nanmax(all_values)) + 2.0
    )

    plot_spatial_map(
        ostia_mean,
        lon,
        lat,
        "OSTIA Mean SST",
        "SST (°C)",
        os.path.join(output_dir, "GFS-OSTIA-SST_mean.png"),
        cmap="turbo",
        vmin=vmin,
        vmax=vmax
    )

    plot_spatial_map(
        fvcom_mean,
        lon,
        lat,
        "Original GFS-FVCOM Mean SST",
        "SST (°C)",
        os.path.join(output_dir, "GFS-FVCOM-SST_mean.png"),
        cmap="turbo",
        vmin=vmin,
        vmax=vmax
    )

    plot_spatial_map(
        lr_mean,
        lon,
        lat,
        "ERA5-trained LR Corrected Mean SST",
        "SST (°C)",
        os.path.join(output_dir, "GFS-LR-corrected-SST_mean.png"),
        cmap="turbo",
        vmin=vmin,
        vmax=vmax
    )

    np.save(
        os.path.join(output_dir, "LR_GFS_mean_SST.npy"),
        lr_mean
    )

    np.save(
        os.path.join(output_dir, "FVCOM_GFS_mean_SST.npy"),
        fvcom_mean
    )

    np.save(
        os.path.join(output_dir, "OSTIA_GFS_mean_SST.npy"),
        ostia_mean
    )


# ============================================================
# 13. Main evaluation
# ============================================================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("ERA5-trained LR external evaluation using GFS-forced FVCOM")
    print(
        f"Evaluation period: {GFS_START_DATE} to {GFS_END_DATE}"
    )
    print("Expected GFS records:", EXPECTED_GFS_DAYS)
    print("=" * 70)

    # A. Load ERA5 and create chronological split
    era5 = load_era5_training_data()

    # B. Fit LR using ERA5 training data only
    slope, intercept, fit_valid, training_count = fit_pixelwise_lr(
        era5["fvcom"],
        era5["ostia"],
        era5["train_indices"]
    )

    parameter_path = save_lr_parameters(
        slope,
        intercept,
        fit_valid,
        training_count,
        OUTPUT_DIR
    )

    # C. Load the GFS MAT file directly.
    # The file already contains the complete 181-day evaluation period.
    # No temporal slicing is performed.
    gfs = load_gfs_data()

    # Check geographical grid consistency
    if era5["fvcom"].shape[1:] != gfs["fvcom"].shape[1:]:
        raise ValueError("ERA5 and GFS grid shapes differ.")

    if not np.allclose(
        era5["lon"],
        gfs["lon"],
        rtol=0,
        atol=1e-5,
        equal_nan=True
    ):
        raise ValueError("ERA5 and GFS longitude grids differ.")

    if not np.allclose(
        era5["lat"],
        gfs["lat"],
        rtol=0,
        atol=1e-5,
        equal_nan=True
    ):
        raise ValueError("ERA5 and GFS latitude grids differ.")

    # D. Apply fixed ERA5 LR parameters to GFS
    corrected = apply_lr_to_gfs(
        gfs["fvcom"],
        slope,
        intercept,
        fit_valid
    )

    # E. Independent paired evaluation against concurrent OSTIA
    fvcom = gfs["fvcom"]
    ostia = gfs["ostia"]

    valid = (
        np.isfinite(fvcom) &
        np.isfinite(ostia) &
        np.isfinite(corrected)
    )

    corrected_paired, fvcom_paired, ostia_paired = save_daily_results(
        corrected=corrected,
        fvcom=fvcom,
        ostia=ostia,
        valid=valid,
        dates=gfs["dates"],
        output_dir=OUTPUT_DIR
    )

    # F. Overall metrics
    lr_metrics = calculate_metrics(
        corrected_paired,
        ostia_paired,
        valid
    )

    fvcom_metrics = calculate_metrics(
        fvcom_paired,
        ostia_paired,
        valid
    )

    rmse_improvement = (
        (
            fvcom_metrics["RMSE"] -
            lr_metrics["RMSE"]
        ) / fvcom_metrics["RMSE"] * 100
        if fvcom_metrics["RMSE"] > 0 else np.nan
    )

    mae_improvement = (
        (
            fvcom_metrics["MAE"] -
            lr_metrics["MAE"]
        ) / fvcom_metrics["MAE"] * 100
        if fvcom_metrics["MAE"] > 0 else np.nan
    )

    print("\n" + "=" * 65)
    print("GFS EXTERNAL EVALUATION RESULTS")
    print("=" * 65)

    print(
        f"Original FVCOM: RMSE={fvcom_metrics['RMSE']:.4f}, "
        f"MAE={fvcom_metrics['MAE']:.4f}, "
        f"Bias={fvcom_metrics['Bias']:.4f}, "
        f"N={fvcom_metrics['N']:,}"
    )

    print(
        f"ERA5-trained LR: RMSE={lr_metrics['RMSE']:.4f}, "
        f"MAE={lr_metrics['MAE']:.4f}, "
        f"Bias={lr_metrics['Bias']:.4f}, "
        f"N={lr_metrics['N']:,}"
    )

    print(f"RMSE improvement: {rmse_improvement:.2f}%")
    print(f"MAE improvement: {mae_improvement:.2f}%")

    metrics_df = pd.DataFrame([
        {
            "Method": "Original GFS-FVCOM",
            **fvcom_metrics
        },
        {
            "Method": "ERA5-trained LR",
            **lr_metrics
        }
    ])

    metrics_df["RMSE_improvement_percent"] = [
        0.0,
        rmse_improvement
    ]

    metrics_df["MAE_improvement_percent"] = [
        0.0,
        mae_improvement
    ]

    metrics_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "LR-GFS-external-evaluation_metrics.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # G. Daily metrics
    daily_rows = []

    for i, date in enumerate(gfs["dates"]):

        daily_lr = calculate_metrics(
            corrected_paired[i],
            ostia_paired[i],
            valid[i]
        )

        daily_fvcom = calculate_metrics(
            fvcom_paired[i],
            ostia_paired[i],
            valid[i]
        )

        daily_rows.append({
            "Date": date.strftime("%Y-%m-%d"),
            "LR_RMSE": daily_lr["RMSE"],
            "LR_MAE": daily_lr["MAE"],
            "LR_Bias": daily_lr["Bias"],
            "FVCOM_RMSE": daily_fvcom["RMSE"],
            "FVCOM_MAE": daily_fvcom["MAE"],
            "FVCOM_Bias": daily_fvcom["Bias"],
            "Valid_pixels": daily_lr["N"]
        })

    pd.DataFrame(daily_rows).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "LR-GFS-daily_metrics.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # H. Spatial metrics
    lr_rmse, lr_mae, lr_bias, count = calculate_spatial_metrics(
        corrected_paired,
        ostia_paired,
        valid
    )

    fv_rmse, fv_mae, fv_bias, _ = calculate_spatial_metrics(
        fvcom_paired,
        ostia_paired,
        valid
    )

    arrays_to_save = {
        "LR_GFS_rmse.npy": lr_rmse,
        "FVCOM_GFS_rmse.npy": fv_rmse,
        "LR_GFS_mae.npy": lr_mae,
        "FVCOM_GFS_mae.npy": fv_mae,
        "LR_GFS_bias.npy": lr_bias,
        "FVCOM_GFS_bias.npy": fv_bias,
        "LR_GFS_valid_count.npy": count,
        "LR_GFS_rmse_improvement.npy": fv_rmse - lr_rmse,
        "LR_GFS_mae_improvement.npy": fv_mae - lr_mae
    }

    for filename, array in arrays_to_save.items():
        np.save(
            os.path.join(OUTPUT_DIR, filename),
            array
        )

    finite_rmse = np.concatenate([
        lr_rmse[np.isfinite(lr_rmse)],
        fv_rmse[np.isfinite(fv_rmse)]
    ])

    if finite_rmse.size == 0:
        raise ValueError("No valid spatial RMSE values.")

    common_vmax = float(np.max(finite_rmse))

    plot_spatial_map(
        fv_rmse,
        gfs["lon"],
        gfs["lat"],
        "Original GFS-FVCOM RMSE",
        "RMSE (°C)",
        os.path.join(OUTPUT_DIR, "GFS-FVCOM-RMSE.png"),
        cmap="turbo",
        vmin=0,
        vmax=common_vmax
    )

    plot_spatial_map(
        lr_rmse,
        gfs["lon"],
        gfs["lat"],
        "ERA5-trained LR RMSE",
        "RMSE (°C)",
        os.path.join(OUTPUT_DIR, "GFS-LR-RMSE.png"),
        cmap="turbo",
        vmin=0,
        vmax=common_vmax
    )

    plot_spatial_map(
        fv_bias,
        gfs["lon"],
        gfs["lat"],
        "Original GFS-FVCOM Bias",
        "Bias (°C)",
        os.path.join(OUTPUT_DIR, "GFS-FVCOM-Bias.png"),
        cmap="RdBu_r",
        symmetric=True
    )

    plot_spatial_map(
        lr_bias,
        gfs["lon"],
        gfs["lat"],
        "ERA5-trained LR Bias",
        "Bias (°C)",
        os.path.join(OUTPUT_DIR, "GFS-LR-Bias.png"),
        cmap="RdBu_r",
        symmetric=True
    )

    # I. Mean SST maps
    plot_mean_sst_maps(
        fvcom=fvcom_paired,
        corrected=corrected_paired,
        ostia=ostia_paired,
        valid=valid,
        lon=gfs["lon"],
        lat=gfs["lat"],
        output_dir=OUTPUT_DIR
    )

    # J. Metadata
    metadata = {
        "method": "Pixel-wise ordinary least squares regression",
        "training_dataset": "ERA5-forced FVCOM",
        "external_dataset": "GFS-forced FVCOM",
        "training_period": [
            str(era5["dates"][0].date()),
            str(
                era5["dates"][
                    era5["train_indices"][-1]
                ].date()
            )
        ],
        "external_evaluation_period": [
            GFS_START_DATE,
            GFS_END_DATE
        ],
        "gfs_input_file": GFS_MAT_PATH,
        "gfs_input_total_samples": int(len(gfs["fvcom"])),
        "era5_total_samples": int(len(era5["fvcom"])),
        "era5_training_samples": int(len(era5["train_indices"])),
        "era5_validation_samples": int(len(era5["val_indices"])),
        "era5_testing_samples": int(len(era5["test_indices"])),
        "gfs_external_samples": int(len(gfs["fvcom"])),
        "minimum_training_pairs_per_grid": MIN_TRAIN_SAMPLES,
        "fvcom_raw_mat_channel": FVCOM_SST_CHANNEL,
        "ostia_raw_mat_channel": OSTIA_CHANNEL,
        "gfs_ostia_used_for_fitting": False,
        "gfs_parameters_refitted": False,
        "gfs_temporal_slicing_performed": False,
        "parameter_file": os.path.basename(parameter_path),
        "metrics": {
            "Original_FVCOM": fvcom_metrics,
            "ERA5_trained_LR": lr_metrics
        }
    }

    with open(
        os.path.join(OUTPUT_DIR, "LR_GFS_metadata.json"),
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            metadata,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 70)
    print("LR GFS EXTERNAL EVALUATION COMPLETED")
    print("=" * 70)
    print("Evaluation period:", GFS_START_DATE, "to", GFS_END_DATE)
    print("Evaluation samples:", len(gfs["fvcom"]))
    print("Output directory:")
    print(os.path.abspath(OUTPUT_DIR))


if __name__ == "__main__":
    main()
