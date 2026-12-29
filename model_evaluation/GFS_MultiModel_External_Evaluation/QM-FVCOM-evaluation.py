import os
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

# GFS MAT file directly contains the requested 181-day period.
GFS_MAT_PATH = (
    r"D:\GFS sdp"
    r"\GFS_FVCOM_2026_0101_0630"
    r"\data_with_mask_GFS_2026_0101_0630.mat"
)

OUTPUT_DIR = (
    r"D:\CNN\QM-FVCOM-GFS-evaluation_2026_0101_0630"
)

# GFS evaluation period
START_DATE = "2026-01-01"
END_DATE = "2026-06-30"
EXPECTED_DAYS = 181

# ERA5 chronological split
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

# QM configuration
N_QUANTILES = 1001
MIN_SAMPLES = 30

# Raw MAT channel:
# 0 = OSTIA SST
# 6 = FVCOM temperature
# 12 = normalized time
FVCOM_RAW_CHANNEL = 6
OSTIA_RAW_CHANNEL = 0
TIME_RAW_CHANNEL = 12

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.unicode_minus": False
})


# ============================================================
# 2. Data loading
# ============================================================

def load_mat_data(mat_path):
    """
    Load MATLAB v7.3 MAT data.

    Original MATLAB shape:
        (120, 200, 14, N)

    Transformed Python shape:
        (N, 14, 200, 120)
    """

    if not os.path.isfile(mat_path):
        raise FileNotFoundError(
            f"MAT file not found:\n{mat_path}"
        )

    print(f"\nLoading MAT file:\n{mat_path}")

    with h5py.File(mat_path, "r") as f:

        if "data" not in f:
            raise KeyError(
                "Variable 'data' not found in MAT file."
            )

        raw = f["data"][:]

    print("Original MAT shape:", raw.shape)

    if raw.ndim != 4:
        raise ValueError(
            f"Expected a 4D MAT array, got {raw.ndim}D."
        )

    data = np.transpose(raw, (3, 2, 1, 0))

    print("Transformed shape:", data.shape)

    if data.ndim != 4 or data.shape[1] < 14:
        raise ValueError(
            f"Unexpected MAT data shape: {data.shape}"
        )

    return data


def load_era5_training_data(mat_path):
    """
    Load ERA5 SST data and construct the original chronological
    2010-2023 time sequence.

    January 1 is excluded from each year, following the
    original ERA5 dataset convention.
    """

    data = load_mat_data(mat_path)

    fvcom = data[:, FVCOM_RAW_CHANNEL, :, :].astype(
        np.float32
    )

    ostia = data[:, OSTIA_RAW_CHANNEL, :, :].astype(
        np.float32
    )

    lon = data[0, 10, :, 0].astype(np.float64)
    lat = data[0, 11, 0, :].astype(np.float64)

    full_time = pd.date_range(
        start="2010-01-01",
        end="2023-12-31",
        freq="D"
    )

    time = full_time[
        ~((full_time.month == 1) & (full_time.day == 1))
    ]

    if len(time) != data.shape[0]:
        raise ValueError(
            "ERA5 date length does not match MAT sample count.\n"
            f"Dates: {len(time)}, samples: {data.shape[0]}"
        )

    mask = np.isfinite(ostia)

    print("\nERA5 data information:")
    print("Samples:", len(fvcom))
    print("FVCOM shape:", fvcom.shape)
    print("OSTIA shape:", ostia.shape)
    print("Valid OSTIA fraction:", f"{mask.mean():.4f}")
    print("Time coverage:", time[0], "to", time[-1])

    return {
        "fvcom": fvcom,
        "ostia": ostia,
        "mask": mask,
        "lon": lon,
        "lat": lat,
        "time": time
    }


def load_gfs_data(mat_path):
    """
    Load the GFS MAT file directly.

    The input file already contains the requested period:
        2026-01-01 to 2026-06-30

    No temporal slicing is performed.

    The 181 records are assigned to the corresponding daily
    evaluation dates.
    """

    data = load_mat_data(mat_path)

    # --------------------------------------------------------
    # Check the number of GFS records
    # --------------------------------------------------------

    if len(data) != EXPECTED_DAYS:
        raise ValueError(
            "Unexpected number of records in the GFS MAT file.\n"
            f"Expected: {EXPECTED_DAYS}, "
            f"found: {len(data)}."
        )

    print("\nGFS source information:")
    print("GFS records:", len(data))
    print("GFS source date coverage:", START_DATE, "to", END_DATE)

    # --------------------------------------------------------
    # Extract FVCOM and OSTIA SST
    # --------------------------------------------------------

    fvcom = data[:, FVCOM_RAW_CHANNEL, :, :].astype(
        np.float32
    )

    ostia = data[:, OSTIA_RAW_CHANNEL, :, :].astype(
        np.float32
    )

    # --------------------------------------------------------
    # Extract coordinates
    # --------------------------------------------------------

    lon = data[0, 10, :, 0].astype(np.float64)
    lat = data[0, 11, 0, :].astype(np.float64)

    # --------------------------------------------------------
    # Inspect the normalized time channel
    # --------------------------------------------------------

    time_raw = np.asarray(
        data[:, TIME_RAW_CHANNEL, 0, 0],
        dtype=np.float64
    )

    print("\nGFS time-channel inspection:")
    print("Number of time records:", len(time_raw))
    print("First 10 values:", time_raw[:10])
    print("Last 10 values:", time_raw[-10:])

    if len(time_raw) > 1:

        time_diff = np.diff(time_raw)

        print(
            "First 10 time-channel differences:",
            time_diff[:10]
        )

        if not np.all(np.isfinite(time_raw)):
            raise ValueError(
                "GFS time channel contains non-finite values."
            )

        if not np.all(time_diff > 0):
            raise ValueError(
                "GFS time channel is not strictly increasing."
            )

    # --------------------------------------------------------
    # Construct evaluation dates
    # --------------------------------------------------------

    dates = pd.date_range(
        start=START_DATE,
        end=END_DATE,
        freq="D"
    )

    if len(dates) != len(fvcom):
        raise ValueError(
            "Constructed GFS dates do not match data length.\n"
            f"Dates: {len(dates)}, samples: {len(fvcom)}"
        )

    if dates[0] != pd.Timestamp(START_DATE):
        raise ValueError(
            "Unexpected GFS start date."
        )

    if dates[-1] != pd.Timestamp(END_DATE):
        raise ValueError(
            "Unexpected GFS end date."
        )

    if not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError(
            "GFS dates are not strictly chronological."
        )

    # --------------------------------------------------------
    # Valid observation mask
    # --------------------------------------------------------

    mask = np.isfinite(ostia)

    print("\nGFS evaluation data information:")
    print("Samples:", len(fvcom))
    print("FVCOM shape:", fvcom.shape)
    print("OSTIA shape:", ostia.shape)
    print("Longitude length:", len(lon))
    print("Latitude length:", len(lat))
    print("Longitude range:", np.nanmin(lon), "to", np.nanmax(lon))
    print("Latitude range:", np.nanmin(lat), "to", np.nanmax(lat))
    print("Valid OSTIA fraction:", f"{mask.mean():.4f}")
    print("Time coverage:", dates[0], "to", dates[-1])

    # Spatial dimension convention:
    # SST shape = (N, len(lon), len(lat))
    if fvcom.shape[1:] != (len(lon), len(lat)):
        raise ValueError(
            "GFS SST dimensions do not match coordinate dimensions.\n"
            f"SST grid: {fvcom.shape[1:]}\n"
            f"Coordinate dimensions: ({len(lon)}, {len(lat)})"
        )

    return {
        "fvcom": fvcom,
        "ostia": ostia,
        "mask": mask,
        "lon": lon,
        "lat": lat,
        "time": dates
    }


# ============================================================
# 3. ERA5 chronological split
# ============================================================

def split_era5_data(n_samples):

    train_end = int(n_samples * TRAIN_RATIO)

    val_end = (
        train_end
        + int(n_samples * VAL_RATIO)
    )

    train_idx = np.arange(0, train_end)
    val_idx = np.arange(train_end, val_end)
    test_idx = np.arange(val_end, n_samples)

    print("\nERA5 chronological split:")
    print("Training samples:", len(train_idx))
    print("Validation samples:", len(val_idx))
    print("Testing samples:", len(test_idx))

    print(
        "Training period:",
        train_idx[0],
        "to",
        train_idx[-1]
    )

    return train_idx, val_idx, test_idx


# ============================================================
# 4. Grid-cell-wise empirical Quantile Mapping
# ============================================================

class EmpiricalQuantileMapping:

    def __init__(
        self,
        n_quantiles=1001,
        min_samples=30
    ):

        self.n_quantiles = n_quantiles
        self.min_samples = min_samples

        self.source_quantiles = None
        self.target_quantiles = None
        self.valid_grid = None
        self.sample_count = None

        self.height = None
        self.width = None

    def fit(
        self,
        fvcom_train,
        ostia_train,
        train_mask
    ):

        if fvcom_train.shape != ostia_train.shape:
            raise ValueError(
                "ERA5 FVCOM and OSTIA training shapes differ."
            )

        if fvcom_train.shape != train_mask.shape:
            raise ValueError(
                "ERA5 training mask shape mismatch."
            )

        _, self.height, self.width = fvcom_train.shape

        self.source_quantiles = np.full(
            (
                self.n_quantiles,
                self.height,
                self.width
            ),
            np.nan,
            dtype=np.float32
        )

        self.target_quantiles = np.full_like(
            self.source_quantiles,
            np.nan
        )

        self.valid_grid = np.zeros(
            (self.height, self.width),
            dtype=bool
        )

        self.sample_count = np.zeros(
            (self.height, self.width),
            dtype=np.int32
        )

        probabilities = np.linspace(
            0.0,
            1.0,
            self.n_quantiles
        )

        print(
            "\nFitting QM using ERA5 training data only..."
        )

        for iy in range(self.height):

            if iy % 20 == 0:
                print(
                    f"Processing grid row "
                    f"{iy + 1}/{self.height}"
                )

            for ix in range(self.width):

                source = fvcom_train[:, iy, ix]
                target = ostia_train[:, iy, ix]

                valid = (
                    train_mask[:, iy, ix]
                    & np.isfinite(source)
                    & np.isfinite(target)
                )

                n_valid = int(
                    np.count_nonzero(valid)
                )

                self.sample_count[iy, ix] = n_valid

                if n_valid < self.min_samples:
                    continue

                source_valid = source[valid]
                target_valid = target[valid]

                self.source_quantiles[:, iy, ix] = (
                    np.quantile(
                        source_valid,
                        probabilities
                    )
                )

                self.target_quantiles[:, iy, ix] = (
                    np.quantile(
                        target_valid,
                        probabilities
                    )
                )

                self.valid_grid[iy, ix] = True

        n_valid_grid = int(
            self.valid_grid.sum()
        )

        print("\nERA5 QM fitting completed.")

        print(
            f"Valid fitted grid cells: "
            f"{n_valid_grid}/{self.height * self.width}"
        )

        print(
            "Training sample count statistics:",
            "min =", int(self.sample_count.min()),
            "max =", int(self.sample_count.max()),
            "mean =", f"{self.sample_count.mean():.2f}"
        )

        return self

    def predict(self, fvcom_sst):

        if self.source_quantiles is None:
            raise RuntimeError(
                "QM mapping has not been fitted."
            )

        if fvcom_sst.shape[-2:] != (
            self.height,
            self.width
        ):
            raise ValueError(
                "GFS spatial dimensions do not match ERA5 QM grid.\n"
                f"GFS shape: {fvcom_sst.shape[-2:]}\n"
                f"QM shape: {(self.height, self.width)}"
            )

        corrected = np.full(
            fvcom_sst.shape,
            np.nan,
            dtype=np.float32
        )

        print(
            "\nApplying fixed ERA5 QM mapping to GFS FVCOM SST..."
        )

        for iy in range(self.height):

            if iy % 20 == 0:
                print(
                    f"Correcting grid row "
                    f"{iy + 1}/{self.height}"
                )

            for ix in range(self.width):

                if not self.valid_grid[iy, ix]:
                    continue

                source_q = self.source_quantiles[:, iy, ix]
                target_q = self.target_quantiles[:, iy, ix]

                # Remove duplicate source quantiles.
                source_unique, unique_idx = np.unique(
                    source_q,
                    return_index=True
                )

                target_unique = target_q[unique_idx]

                values = fvcom_sst[:, iy, ix]

                finite = np.isfinite(values)

                if not np.any(finite):
                    continue

                if source_unique.size == 1:

                    corrected[finite, iy, ix] = (
                        target_unique[0]
                    )

                    continue

                corrected[finite, iy, ix] = np.interp(
                    values[finite],
                    source_unique,
                    target_unique,
                    left=target_unique[0],
                    right=target_unique[-1]
                )

        return corrected

    def save(self, path):

        np.savez_compressed(
            path,
            source_quantiles=self.source_quantiles,
            target_quantiles=self.target_quantiles,
            valid_grid=self.valid_grid,
            sample_count=self.sample_count,
            n_quantiles=np.array(self.n_quantiles),
            min_samples=np.array(self.min_samples)
        )

        print("\nERA5 QM mapping saved:")
        print(path)


# ============================================================
# 5. Evaluation metrics
# ============================================================

def calculate_metrics(
    pred,
    obs,
    valid,
    name
):

    valid = (
        valid
        & np.isfinite(pred)
        & np.isfinite(obs)
    )

    if not np.any(valid):
        raise ValueError(
            f"No valid samples for {name}."
        )

    error = pred[valid] - obs[valid]

    rmse = np.sqrt(
        np.mean(error ** 2)
    )

    mae = np.mean(
        np.abs(error)
    )

    bias = np.mean(error)

    result = {
        "Method": name,
        "RMSE": float(rmse),
        "MAE": float(mae),
        "Bias": float(bias),
        "N": int(valid.sum())
    }

    print(f"\n{name}:")
    print(f"RMSE: {rmse:.4f} °C")
    print(f"MAE:  {mae:.4f} °C")
    print(f"Bias: {bias:.4f} °C")
    print(f"N:    {valid.sum():,}")

    return result


def calculate_spatial_metrics(
    pred,
    obs,
    valid
):

    valid = (
        valid
        & np.isfinite(pred)
        & np.isfinite(obs)
    )

    error = pred - obs

    count = valid.sum(axis=0)

    sq_sum = np.sum(
        np.where(
            valid,
            error ** 2,
            0.0
        ),
        axis=0
    )

    abs_sum = np.sum(
        np.where(
            valid,
            np.abs(error),
            0.0
        ),
        axis=0
    )

    err_sum = np.sum(
        np.where(
            valid,
            error,
            0.0
        ),
        axis=0
    )

    rmse = np.full(
        count.shape,
        np.nan,
        dtype=np.float64
    )

    mae = np.full_like(
        rmse,
        np.nan
    )

    bias = np.full_like(
        rmse,
        np.nan
    )

    good = count > 0

    rmse[good] = np.sqrt(
        sq_sum[good] / count[good]
    )

    mae[good] = (
        abs_sum[good] / count[good]
    )

    bias[good] = (
        err_sum[good] / count[good]
    )

    return rmse, mae, bias, count


# ============================================================
# 6. Save daily GFS evaluation data
# ============================================================

def save_daily_results(
    corrected,
    fvcom,
    ostia,
    valid,
    dates,
    output_dir
):

    valid = (
        valid
        & np.isfinite(corrected)
        & np.isfinite(fvcom)
        & np.isfinite(ostia)
    )

    corrected_save = np.where(
        valid,
        corrected,
        np.nan
    ).astype(np.float32)

    fvcom_save = np.where(
        valid,
        fvcom,
        np.nan
    ).astype(np.float32)

    ostia_save = np.where(
        valid,
        ostia,
        np.nan
    ).astype(np.float32)

    np.save(
        os.path.join(
            output_dir,
            "QM_GFS_test_predictions.npy"
        ),
        corrected_save
    )

    np.save(
        os.path.join(
            output_dir,
            "QM_GFS_test_observations.npy"
        ),
        ostia_save
    )

    np.save(
        os.path.join(
            output_dir,
            "QM_GFS_test_fvcom.npy"
        ),
        fvcom_save
    )

    np.save(
        os.path.join(
            output_dir,
            "QM_GFS_test_mask.npy"
        ),
        valid.astype(np.uint8)
    )

    pd.DataFrame({
        "Date": pd.to_datetime(dates)
    }).to_csv(
        os.path.join(
            output_dir,
            "QM_GFS_test_dates.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDaily GFS results saved.")
    print("Corrected:", corrected_save.shape)
    print("FVCOM:    ", fvcom_save.shape)
    print("OSTIA:    ", ostia_save.shape)
    print("Valid:    ", int(valid.sum()))

    return valid


# ============================================================
# 7. Geographic plotting
# ============================================================

def plot_spatial_map(
    data,
    lon,
    lat,
    title,
    cbar_label,
    save_path,
    cmap="turbo",
    vmin=None,
    vmax=None,
    symmetric=False
):

    lon_grid, lat_grid = np.meshgrid(
        lon,
        lat
    )

    if symmetric:

        max_abs = float(
            np.nanmax(np.abs(data))
        )

        if not np.isfinite(max_abs) or max_abs == 0:
            max_abs = 1.0

        vmin, vmax = -max_abs, max_abs

    fig = plt.figure(
        figsize=(7, 5)
    )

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

    xticks = np.arange(
        117,
        127.1,
        2
    )

    yticks = np.arange(
        35.5,
        41.6,
        1
    )

    ax.set_xticks(
        xticks,
        crs=ccrs.PlateCarree()
    )

    ax.set_yticks(
        yticks,
        crs=ccrs.PlateCarree()
    )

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
        fontsize=15,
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

    cb = fig.colorbar(
        im,
        cax=cax
    )

    cb.set_label(
        cbar_label,
        fontsize=12
    )

    cb.ax.tick_params(
        labelsize=10
    )

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.005
    )

    plt.close(fig)

    print("Saved:", save_path)


def calculate_valid_mean(
    data,
    valid
):

    count = valid.sum(axis=0)

    total = np.sum(
        np.where(
            valid,
            data,
            0.0
        ),
        axis=0
    )

    result = np.full(
        count.shape,
        np.nan,
        dtype=np.float64
    )

    good = count > 0

    result[good] = (
        total[good] / count[good]
    )

    return result


def plot_mean_sst_maps(
    fvcom,
    corrected,
    ostia,
    valid,
    lon,
    lat,
    output_dir
):

    fvcom_mean = calculate_valid_mean(
        fvcom,
        valid
    )

    qm_mean = calculate_valid_mean(
        corrected,
        valid
    )

    ostia_mean = calculate_valid_mean(
        ostia,
        valid
    )

    all_values = np.concatenate([
        fvcom_mean[np.isfinite(fvcom_mean)],
        qm_mean[np.isfinite(qm_mean)],
        ostia_mean[np.isfinite(ostia_mean)]
    ])

    vmin = max(
        -2,
        float(np.nanmin(all_values)) - 2
    )

    vmax = min(
        35,
        float(np.nanmax(all_values)) + 2
    )

    plot_spatial_map(
        ostia_mean,
        lon,
        lat,
        "GFS-period OSTIA Mean SST",
        "SST (°C)",
        os.path.join(
            output_dir,
            "QM-GFS-OSTIA-SST_mean.png"
        ),
        vmin=vmin,
        vmax=vmax
    )

    plot_spatial_map(
        fvcom_mean,
        lon,
        lat,
        "GFS-forced FVCOM Mean SST",
        "SST (°C)",
        os.path.join(
            output_dir,
            "QM-GFS-FVCOM-SST_mean.png"
        ),
        vmin=vmin,
        vmax=vmax
    )

    plot_spatial_map(
        qm_mean,
        lon,
        lat,
        "ERA5-trained QM-corrected Mean SST",
        "SST (°C)",
        os.path.join(
            output_dir,
            "QM-GFS-corrected-SST_mean.png"
        ),
        vmin=vmin,
        vmax=vmax
    )

    np.save(
        os.path.join(
            output_dir,
            "QM_GFS_mean_SST.npy"
        ),
        qm_mean
    )

    np.save(
        os.path.join(
            output_dir,
            "FVCOM_GFS_mean_SST.npy"
        ),
        fvcom_mean
    )

    np.save(
        os.path.join(
            output_dir,
            "OSTIA_GFS_mean_SST.npy"
        ),
        ostia_mean
    )


# ============================================================
# 8. Main
# ============================================================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    print("=" * 70)
    print(
        "ERA5-trained QM external evaluation "
        "using GFS-forced FVCOM"
    )
    print(
        f"Evaluation period: {START_DATE} to {END_DATE}"
    )
    print(
        f"Expected evaluation days: {EXPECTED_DAYS}"
    )
    print(
        "GFS input file already contains the evaluation period."
    )
    print(
        "No temporal slicing will be performed."
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Step 1. Load ERA5 data
    # --------------------------------------------------------

    era5 = load_era5_training_data(
        ERA5_MAT_PATH
    )

    train_idx, val_idx, test_idx = split_era5_data(
        len(era5["fvcom"])
    )

    # --------------------------------------------------------
    # Step 2. Fit QM using ERA5 training data only
    # --------------------------------------------------------

    qm = EmpiricalQuantileMapping(
        n_quantiles=N_QUANTILES,
        min_samples=MIN_SAMPLES
    )

    qm.fit(
        fvcom_train=era5["fvcom"][train_idx],
        ostia_train=era5["ostia"][train_idx],
        train_mask=era5["mask"][train_idx]
    )

    # Save the fixed ERA5-trained mapping.
    mapping_path = os.path.join(
        OUTPUT_DIR,
        "QM_ERA5_training_mapping.npz"
    )

    qm.save(mapping_path)

    # --------------------------------------------------------
    # Step 3. Save metadata
    # --------------------------------------------------------

    metadata = {
        "ERA5_training_start": str(
            era5["time"][train_idx[0]].date()
        ),
        "ERA5_training_end": str(
            era5["time"][train_idx[-1]].date()
        ),
        "training_samples": len(train_idx),
        "validation_samples": len(val_idx),
        "test_samples": len(test_idx),
        "n_quantiles": N_QUANTILES,
        "min_samples": MIN_SAMPLES,
        "GFS_input_file": GFS_MAT_PATH,
        "GFS_evaluation_start": START_DATE,
        "GFS_evaluation_end": END_DATE,
        "GFS_expected_days": EXPECTED_DAYS,
        "GFS_temporal_slicing": False,
        "method": "Grid-cell-wise empirical Quantile Mapping",
        "GFS_refitting": False,
        "GFS_OSTIA_used_for_fitting": False
    }

    pd.DataFrame(
        [metadata]
    ).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "QM_GFS_evaluation_metadata.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Step 4. Load GFS evaluation data directly
    # --------------------------------------------------------

    gfs = load_gfs_data(
        GFS_MAT_PATH
    )

    # --------------------------------------------------------
    # Step 5. Verify spatial grid consistency
    # --------------------------------------------------------

    if (
        gfs["fvcom"].shape[1:]
        != era5["fvcom"].shape[1:]
    ):

        raise ValueError(
            "ERA5 and GFS spatial dimensions do not match.\n"
            f"ERA5: {era5['fvcom'].shape[1:]}\n"
            f"GFS: {gfs['fvcom'].shape[1:]}"
        )

    if not np.allclose(
        era5["lon"],
        gfs["lon"],
        atol=1e-5,
        equal_nan=True
    ):

        raise ValueError(
            "ERA5 and GFS longitude grids do not match."
        )

    if not np.allclose(
        era5["lat"],
        gfs["lat"],
        atol=1e-5,
        equal_nan=True
    ):

        raise ValueError(
            "ERA5 and GFS latitude grids do not match."
        )

    print(
        "\nERA5 and GFS spatial grids are consistent."
    )

    # --------------------------------------------------------
    # Step 6. Apply fixed ERA5 QM mapping to GFS FVCOM SST
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print(
        "Applying ERA5-trained QM mapping to GFS data"
    )
    print("=" * 65)

    corrected_gfs = qm.predict(
        gfs["fvcom"]
    )

    # --------------------------------------------------------
    # Step 7. Independent GFS-period evaluation
    # --------------------------------------------------------

    # OSTIA is used only to define valid evaluation pixels
    # and calculate evaluation metrics.

    valid = (
        gfs["mask"]
        & np.isfinite(gfs["fvcom"])
        & np.isfinite(gfs["ostia"])
        & np.isfinite(corrected_gfs)
    )

    raw_metrics = calculate_metrics(
        gfs["fvcom"],
        gfs["ostia"],
        valid,
        "Original GFS-forced FVCOM"
    )

    qm_metrics = calculate_metrics(
        corrected_gfs,
        gfs["ostia"],
        valid,
        "ERA5-trained QM-corrected FVCOM"
    )

    rmse_improvement = (
        (
            raw_metrics["RMSE"]
            - qm_metrics["RMSE"]
        )
        / raw_metrics["RMSE"]
        * 100
    )

    mae_improvement = (
        (
            raw_metrics["MAE"]
            - qm_metrics["MAE"]
        )
        / raw_metrics["MAE"]
        * 100
    )

    print(
        "\nImprovement relative to original FVCOM:"
    )

    print(
        f"RMSE improvement: {rmse_improvement:.2f}%"
    )

    print(
        f"MAE improvement:  {mae_improvement:.2f}%"
    )

    results = pd.DataFrame([
        raw_metrics,
        qm_metrics
    ])

    results["RMSE_improvement_percent"] = [
        0.0,
        rmse_improvement
    ]

    results["MAE_improvement_percent"] = [
        0.0,
        mae_improvement
    ]

    results.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "QM_GFS_evaluation_metrics.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Step 8. Save daily results
    # --------------------------------------------------------

    valid = save_daily_results(
        corrected=corrected_gfs,
        fvcom=gfs["fvcom"],
        ostia=gfs["ostia"],
        valid=valid,
        dates=gfs["time"],
        output_dir=OUTPUT_DIR
    )

    # --------------------------------------------------------
    # Step 9. Spatial metrics
    # --------------------------------------------------------

    qm_rmse, qm_mae, qm_bias, count = (
        calculate_spatial_metrics(
            corrected_gfs,
            gfs["ostia"],
            valid
        )
    )

    fv_rmse, fv_mae, fv_bias, _ = (
        calculate_spatial_metrics(
            gfs["fvcom"],
            gfs["ostia"],
            valid
        )
    )

    spatial_arrays = {
        "QM_GFS_rmse.npy": qm_rmse,
        "QM_GFS_mae.npy": qm_mae,
        "QM_GFS_bias.npy": qm_bias,
        "FVCOM_GFS_rmse.npy": fv_rmse,
        "FVCOM_GFS_mae.npy": fv_mae,
        "FVCOM_GFS_bias.npy": fv_bias,
        "GFS_valid_count.npy": count,
        "GFS_rmse_improvement.npy": fv_rmse - qm_rmse,
        "GFS_mae_improvement.npy": fv_mae - qm_mae
    }

    for filename, array in spatial_arrays.items():

        np.save(
            os.path.join(
                OUTPUT_DIR,
                filename
            ),
            array
        )

    # --------------------------------------------------------
    # Step 10. Spatial plots
    # --------------------------------------------------------

    common_vmax = float(
        np.nanmax([
            np.nanmax(qm_rmse),
            np.nanmax(fv_rmse)
        ])
    )

    lon = gfs["lon"]
    lat = gfs["lat"]

    plot_spatial_map(
        fv_rmse,
        lon,
        lat,
        "Original GFS-forced FVCOM RMSE",
        "RMSE (°C)",
        os.path.join(
            OUTPUT_DIR,
            "QM-GFS-FVCOM-RMSE.png"
        ),
        vmin=0,
        vmax=common_vmax
    )

    plot_spatial_map(
        qm_rmse,
        lon,
        lat,
        "ERA5-trained QM-corrected RMSE",
        "RMSE (°C)",
        os.path.join(
            OUTPUT_DIR,
            "QM-GFS-corrected-RMSE.png"
        ),
        vmin=0,
        vmax=common_vmax
    )

    plot_spatial_map(
        fv_bias,
        lon,
        lat,
        "Original GFS-forced FVCOM Bias",
        "Bias (°C)",
        os.path.join(
            OUTPUT_DIR,
            "QM-GFS-FVCOM-Bias.png"
        ),
        cmap="RdBu_r",
        symmetric=True
    )

    plot_spatial_map(
        qm_bias,
        lon,
        lat,
        "ERA5-trained QM-corrected Bias",
        "Bias (°C)",
        os.path.join(
            OUTPUT_DIR,
            "QM-GFS-corrected-Bias.png"
        ),
        cmap="RdBu_r",
        symmetric=True
    )

    # --------------------------------------------------------
    # Step 11. Mean SST maps
    # --------------------------------------------------------

    plot_mean_sst_maps(
        fvcom=gfs["fvcom"],
        corrected=corrected_gfs,
        ostia=gfs["ostia"],
        valid=valid,
        lon=lon,
        lat=lat,
        output_dir=OUTPUT_DIR
    )

    # --------------------------------------------------------
    # Step 12. Summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print(
        "GFS EXTERNAL EVALUATION COMPLETED"
    )
    print("=" * 70)

    print(
        results.to_string(index=False)
    )

    print("\nERA5 QM mapping:")
    print(mapping_path)

    print("\nEvaluation period:")
    print(
        f"{START_DATE} to {END_DATE} "
        f"({EXPECTED_DAYS} days)"
    )

    print("\nGFS input:")
    print(GFS_MAT_PATH)

    print(
        "\nTemporal slicing: None. "
        "All records in the input MAT file were used."
    )

    print("\nOutput directory:")
    print(
        os.path.abspath(OUTPUT_DIR)
    )


if __name__ == "__main__":
    main()
