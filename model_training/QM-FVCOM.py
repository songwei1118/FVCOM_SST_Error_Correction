
import os
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"]
})
plt.rcParams["axes.unicode_minus"] = False


# ==================== 1. Configuration ====================

DATA_PATH = (
    r'D:\CNN\春季数据处理\output_2010_2023_full_year_strict'
    r'\data_with_mask_2010_2023_full_year.mat'
)
OUTPUT_DIR = r'./QM-FVCOM-results_2010_2023'

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

# Zero-based channel index in X after X = data[:, selected_channels, :, :]
FVCOM_SST_X_CHANNEL = 5

# Number of empirical quantiles used to construct the mapping.
# 1001 provides a sufficiently smooth empirical mapping for this dataset.
N_QUANTILES = 1001


# ==================== 2. Data loading ====================

def load_ocean_data(file_path):
    print(f"Loading data: {file_path}")

    with h5py.File(file_path, "r") as f:
        data = f["data"][:]

    print(f"Raw data shape: {data.shape}")
    data = np.transpose(data, (3, 2, 1, 0))
    print(f"Transformed data shape: {data.shape}")

    # Keep the same selected channels as the supplied script.
    X = data[:, [1, 2, 3, 4, 5, 6, 7, 8, 9, 13], :, :].astype(np.float32)
    Y = data[:, 0, :, :].astype(np.float32)

    lon = data[0, 10, :, 0]
    lat = data[0, 11, 0, :]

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
            f"Time length ({len(time)}) does not match "
            f"data length ({data.shape[0]})."
        )

    # Validity mask is defined by the satellite SST target.
    mask = np.isfinite(Y).astype(np.float32)

    print("Dataset loading completed:")
    print(f"X shape: {X.shape}")
    print(f"Y shape: {Y.shape}")
    print(f"Valid ocean-pixel fraction: {mask.mean():.4f}")
    print(f"Time coverage: {time[0]} to {time[-1]}")

    return {
        "X": X,
        "Y": Y,
        "mask": mask,
        "lon": lon,
        "lat": lat,
        "time": time
    }


# ==================== 3. Chronological data split ====================

def split_data_sequential(X, Y, mask, time,
                          train_ratio=TRAIN_RATIO,
                          val_ratio=VAL_RATIO):

    n = len(X)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_idx = np.arange(0, train_end)
    val_idx = np.arange(train_end, val_end)
    test_idx = np.arange(val_end, n)

    print("\nChronological dataset splitting:")
    print(f"Training:   {len(train_idx)} days, "
          f"{time[train_idx[0]]} to {time[train_idx[-1]]}")
    print(f"Validation: {len(val_idx)} days, "
          f"{time[val_idx[0]]} to {time[val_idx[-1]]}")
    print(f"Testing:    {len(test_idx)} days, "
          f"{time[test_idx[0]]} to {time[test_idx[-1]]}")

    return train_idx, val_idx, test_idx


# ==================== 4. Quantile Mapping model ====================

class EmpiricalQuantileMapping:
    """
    Grid-cell-wise empirical quantile mapping.

    At each grid cell:
        p = F_train,FVCOM(x)
        x_corrected = F_train,OSTIA^{-1}(p)

    The empirical distributions are estimated from paired valid training
    samples only. Test observations are never used to fit the mapping.
    """

    def __init__(self, n_quantiles=1001, min_samples=30):
        self.n_quantiles = n_quantiles
        self.min_samples = min_samples
        self.source_quantiles = None
        self.target_quantiles = None
        self.valid_grid = None
        self.height = None
        self.width = None

    def fit(self, fvcom_train, ostia_train, train_mask):
        """
        Parameters
        ----------
        fvcom_train : ndarray, shape (time, height, width)
            Raw FVCOM SST in degrees Celsius.
        ostia_train : ndarray, shape (time, height, width)
            OSTIA SST in degrees Celsius.
        train_mask : ndarray, shape (time, height, width)
            1 for valid satellite SST pixels, 0 otherwise.
        """
        if fvcom_train.shape != ostia_train.shape:
            raise ValueError("FVCOM and OSTIA training arrays must match.")
        if fvcom_train.shape != train_mask.shape:
            raise ValueError("Training mask shape does not match SST arrays.")

        _, self.height, self.width = fvcom_train.shape

        self.source_quantiles = np.full(
            (self.n_quantiles, self.height, self.width),
            np.nan,
            dtype=np.float32
        )
        self.target_quantiles = np.full_like(self.source_quantiles, np.nan)
        self.valid_grid = np.zeros(
            (self.height, self.width), dtype=bool
        )

        probabilities = np.linspace(0.0, 1.0, self.n_quantiles)

        print("\nFitting grid-cell-wise empirical Quantile Mapping...")
        for iy in range(self.height):
            for ix in range(self.width):
                source = fvcom_train[:, iy, ix]
                target = ostia_train[:, iy, ix]
                valid = (
                    (train_mask[:, iy, ix] > 0.5)
                    & np.isfinite(source)
                    & np.isfinite(target)
                )

                if np.count_nonzero(valid) < self.min_samples:
                    continue

                source_valid = source[valid]
                target_valid = target[valid]

                self.source_quantiles[:, iy, ix] = np.quantile(
                    source_valid, probabilities
                )
                self.target_quantiles[:, iy, ix] = np.quantile(
                    target_valid, probabilities
                )
                self.valid_grid[iy, ix] = True

        n_valid = int(self.valid_grid.sum())
        print(
            f"QM fitting completed: {n_valid}/"
            f"{self.height * self.width} grid cells fitted."
        )
        return self

    def predict(self, fvcom_sst):
        """
        Apply the fitted mapping to FVCOM SST.

        Linear interpolation is used between empirical quantiles. Values
        outside the training quantile range are mapped by endpoint
        extrapolation, which is equivalent to clipping their CDF
        probabilities to [0, 1].
        """
        if self.source_quantiles is None:
            raise RuntimeError("Call fit() before predict().")

        if fvcom_sst.shape[-2:] != (self.height, self.width):
            raise ValueError("Input spatial dimensions do not match fitted QM.")

        corrected = np.full(fvcom_sst.shape, np.nan, dtype=np.float32)

        n_time = fvcom_sst.shape[0]
        for iy in range(self.height):
            for ix in range(self.width):
                if not self.valid_grid[iy, ix]:
                    continue

                source_q = self.source_quantiles[:, iy, ix]
                target_q = self.target_quantiles[:, iy, ix]

                # np.interp requires non-decreasing x values. Repeated
                # source quantiles can occur in nearly constant series.
                source_unique, unique_idx = np.unique(
                    source_q, return_index=True
                )
                target_unique = target_q[unique_idx]

                if source_unique.size == 1:
                    valid_values = np.isfinite(fvcom_sst[:, iy, ix])
                    corrected[valid_values, iy, ix] = target_unique[0]
                    continue

                values = fvcom_sst[:, iy, ix]
                finite = np.isfinite(values)
                corrected[finite, iy, ix] = np.interp(
                    values[finite],
                    source_unique,
                    target_unique,
                    left=target_unique[0],
                    right=target_unique[-1]
                )

        return corrected


# ==================== 5. Evaluation ====================

def calculate_metrics(pred, target, mask, name):
    valid = (
        (mask > 0.5)
        & np.isfinite(pred)
        & np.isfinite(target)
    )

    if not np.any(valid):
        raise ValueError(f"No valid pixels available for {name}.")

    error = pred[valid] - target[valid]
    rmse = np.sqrt(np.mean(error ** 2))
    mae = np.mean(np.abs(error))
    bias = np.mean(error)

    print(f"\n{name} evaluation:")
    print(f"Valid samples: {valid.sum():,}")
    print(f"RMSE: {rmse:.4f} °C")
    print(f"MAE:  {mae:.4f} °C")
    print(f"Bias: {bias:.4f} °C")

    return {
        "Model": name,
        "RMSE": float(rmse),
        "MAE": float(mae),
        "Bias": float(bias),
        "N": int(valid.sum())
    }


def plot_rmse_map(pred, target, mask, lon, lat, output_path):
    valid = (
        (mask > 0.5)
        & np.isfinite(pred)
        & np.isfinite(target)
    )

    error2 = np.where(valid, (pred - target) ** 2, 0.0)
    count = valid.sum(axis=0)
    rmse_map = np.full(count.shape, np.nan, dtype=np.float32)

    good = count > 0
    rmse_map[good] = np.sqrt(
        error2.sum(axis=0)[good] / count[good]
    )

    plt.figure(figsize=(9, 6))
    plt.pcolormesh(
        lon, lat, rmse_map.T,
        shading="auto",
        cmap="turbo"
    )
    plt.colorbar(label="RMSE (°C)")
    plt.xlabel("Longitude (°E)")
    plt.ylabel("Latitude (°N)")
    plt.title("Test-period RMSE of QM-corrected FVCOM SST")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ==================== 6. Main ====================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 65)
    print("Grid-cell-wise Quantile Mapping for FVCOM SST bias correction")
    print("=" * 65)

    data = load_ocean_data(DATA_PATH)

    X = data["X"]
    Y = data["Y"]
    mask = data["mask"]

    if not (0 <= FVCOM_SST_X_CHANNEL < X.shape[1]):
        raise IndexError("FVCOM_SST_X_CHANNEL is outside the X channel range.")

    # Use raw SST values (degrees Celsius); do not normalize for QM.
    fvcom_sst = X[:, FVCOM_SST_X_CHANNEL, :, :].astype(np.float32)
    ostia_sst = Y.astype(np.float32)

    train_idx, val_idx, test_idx = split_data_sequential(
        X, Y, mask, data["time"]
    )

    # Fit only on the training period. Validation data are not used to
    # estimate the empirical distributions.
    qm = EmpiricalQuantileMapping(
        n_quantiles=N_QUANTILES,
        min_samples=30
    )

    qm.fit(
        fvcom_train=fvcom_sst[train_idx],
        ostia_train=ostia_sst[train_idx],
        train_mask=mask[train_idx]
    )

    # Test-period correction.
    print("\nApplying QM to the independent test period...")
    corrected_test = qm.predict(fvcom_sst[test_idx])

    raw_test = fvcom_sst[test_idx]
    target_test = ostia_sst[test_idx]
    mask_test = mask[test_idx]

    # Evaluate original FVCOM and QM-corrected FVCOM on exactly the same
    # valid test pixels.
    raw_metrics = calculate_metrics(
        raw_test, target_test, mask_test, "Original FVCOM"
    )
    qm_metrics = calculate_metrics(
        corrected_test, target_test, mask_test, "QM-corrected FVCOM"
    )

    results = pd.DataFrame([raw_metrics, qm_metrics])
    metrics_path = os.path.join(OUTPUT_DIR, "QM_test_metrics.csv")
    results.to_csv(metrics_path, index=False, encoding="utf-8-sig")

    # Save corrected SST and reference data for downstream applications.
    np.save(
        os.path.join(OUTPUT_DIR, "QM_corrected_SST_test.npy"),
        corrected_test
    )
    np.save(
        os.path.join(OUTPUT_DIR, "OSTIA_SST_test.npy"),
        target_test
    )
    np.save(
        os.path.join(OUTPUT_DIR, "FVCOM_SST_test.npy"),
        raw_test
    )
    np.save(
        os.path.join(OUTPUT_DIR, "test_mask.npy"),
        mask_test
    )
    np.save(
        os.path.join(OUTPUT_DIR, "test_indices.npy"),
        test_idx
    )

    plot_rmse_map(
        corrected_test,
        target_test,
        mask_test,
        data["lon"],
        data["lat"],
        os.path.join(OUTPUT_DIR, "QM_test_RMSE_map.png")
    )

    print("\nResults:")
    print(results.to_string(index=False))
    print(f"\nOutputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
