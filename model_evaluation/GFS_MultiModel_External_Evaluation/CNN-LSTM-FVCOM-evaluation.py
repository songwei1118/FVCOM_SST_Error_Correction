import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import random
import warnings
from io import BytesIO

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from PIL import Image

warnings.filterwarnings("ignore")


# ============================================================
# 1. Configuration
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.unicode_minus": False
})

# GFS MAT file directly containing 2026-01-01 to 2026-06-30
DATA_PATH = (
    r"D:\GFS sdp\GFS_FVCOM_2026_0101_0630"
    r"\data_with_mask_GFS_2026_0101_0630.mat"
)

# Original ERA5 data used only to reproduce training normalization
ERA5_NORM_DATA_PATH = (
    r"D:\CNN\春季数据处理\output_2010_2023_full_year_strict"
    r"\data_with_mask_2010_2023_full_year.mat"
)

CHECKPOINT_PATH = (
    r"D:\CNN\convLSTM模型"
    r"\best_CNNLSTM_model_2010_2023.pth"
)

OUTPUT_DIR = (
    r"D:\CNN\CNN-LSTM-FVCOM-GFS-evaluation_2026_0101_0630"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

START_DATE = "2026-01-01"
END_DATE = "2026-06-30"
EXPECTED_SAMPLES = 181

HEIGHT = 200
WIDTH = 120

LON_MIN, LON_MAX = 117, 127
LAT_MIN, LAT_MAX = 35.5, 41.5

IN_CHANNELS = 10
LSTM_HIDDEN = 256
DOWNSCALE = 0.25
BATCH_SIZE = 1

# Original MAT channels:
# 0 OSTIA, 1 U10, 2 V10, 3 shortwave, 4 longwave,
# 5 pressure, 6 FVCOM SST, 7 km, 8 FVCOM u, 9 FVCOM v,
# 10 lon, 11 lat, 12 time, 13 air temperature.
INPUT_CHANNELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 13]
FVCOM_CHANNEL_IN_MAT = 6


# ============================================================
# 2. Reproducibility and device
# ============================================================

def set_seed(seed=46):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"Random seed set to: {seed}")


def get_device():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "GPU memory:",
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

    return device


# ============================================================
# 3. Reproduce original ERA5 normalization
# ============================================================

def load_original_era5_normalization(file_path):

    print("\n" + "=" * 70)
    print("Step 1: Extracting original CNN-LSTM ERA5 normalization")
    print("=" * 70)

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Original ERA5 dataset not found:\n{file_path}"
        )

    means_X = np.zeros(IN_CHANNELS, dtype=np.float64)
    stds_X = np.zeros(IN_CHANNELS, dtype=np.float64)

    with h5py.File(file_path, "r") as f:

        if "data" not in f:
            raise KeyError(
                "Cannot find dataset 'data' in ERA5 MAT file."
            )

        dset = f["data"]

        print("Original HDF5 shape:", dset.shape)

        if dset.ndim != 4 or dset.shape[2] != 14:
            raise ValueError(
                f"Expected HDF5 shape (120, 200, 14, N), "
                f"got {dset.shape}"
            )

        # HDF5 channel 0: (120, 200, N)
        # Convert to Python: (N, 200, 120)
        raw_y = np.transpose(
            dset[:, :, 0, :],
            (2, 1, 0)
        ).astype(np.float32)

        valid_samples = np.any(
            np.isfinite(raw_y),
            axis=(1, 2)
        )

        print("Original total samples:", len(raw_y))
        print("Retained valid samples:", int(valid_samples.sum()))

        if not np.any(valid_samples):
            raise ValueError(
                "No valid OSTIA samples in ERA5 dataset."
            )

        y_valid = raw_y[valid_samples]

        mean_Y = float(np.nanmean(y_valid))
        std_Y = float(np.nanstd(y_valid))

        if (
            not np.isfinite(mean_Y)
            or not np.isfinite(std_Y)
            or std_Y <= 0
        ):
            raise ValueError(
                "Invalid OSTIA normalization statistics."
            )

        print(f"Y_mean = {mean_Y:.10f}")
        print(f"Y_std  = {std_Y:.10f}")

        del raw_y, y_valid

        print("\nCalculating input-channel statistics...")

        for i, mat_channel in enumerate(INPUT_CHANNELS):

            print(
                f"Processing input {i}: MAT channel {mat_channel}"
            )

            channel_data = np.transpose(
                dset[:, :, mat_channel, :],
                (2, 1, 0)
            ).astype(np.float32)

            channel_data = channel_data[valid_samples]

            means_X[i] = np.nanmean(channel_data)
            stds_X[i] = np.nanstd(channel_data)

            if (
                not np.isfinite(means_X[i])
                or not np.isfinite(stds_X[i])
                or stds_X[i] <= 0
            ):
                raise ValueError(
                    f"Invalid normalization statistics "
                    f"for input channel {i}."
                )

            print(
                f"  mean={means_X[i]:.10f}, "
                f"std={stds_X[i]:.10f}"
            )

            del channel_data

    channel_names = [
        "U10",
        "V10",
        "short_wave",
        "long_wave",
        "air_pressure",
        "FVCOM_temp",
        "FVCOM_km",
        "FVCOM_u",
        "FVCOM_v",
        "air_temperature"
    ]

    print("\nOriginal CNN-LSTM ERA5 normalization:")

    for i, name in enumerate(channel_names):
        print(
            f"{i:02d} {name:18s} "
            f"mean={means_X[i]:.10f}, "
            f"std={stds_X[i]:.10f}"
        )

    norm_path = os.path.join(
        OUTPUT_DIR,
        "CNN-LSTM-ERA5-normalization_parameters.npz"
    )

    np.savez(
        norm_path,
        means_X=means_X.astype(np.float32),
        stds_X=stds_X.astype(np.float32),
        mean_Y=np.float32(mean_Y),
        std_Y=np.float32(std_Y)
    )

    print("Normalization parameters saved:", norm_path)

    return (
        means_X.astype(np.float32),
        stds_X.astype(np.float32),
        mean_Y,
        std_Y
    )


# ============================================================
# 4. Load GFS data directly without temporal slicing
# ============================================================

def load_gfs_data(
    file_path,
    means_X,
    stds_X,
    mean_Y,
    std_Y
):

    print("\n" + "=" * 70)
    print("Step 2: Loading GFS-FVCOM data")
    print("=" * 70)

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"GFS data not found:\n{file_path}"
        )

    with h5py.File(file_path, "r") as f:

        if "data" not in f:
            raise KeyError(
                "Cannot find dataset 'data' in GFS MAT file."
            )

        raw_data = f["data"][:]

    print("Original HDF5 data shape:", raw_data.shape)

    if raw_data.ndim != 4 or raw_data.shape[2] != 14:
        raise ValueError(
            f"Expected HDF5 shape (120, 200, 14, N), "
            f"got {raw_data.shape}"
        )

    # HDF5: (120, 200, 14, 181)
    # Python: (181, 14, 200, 120)
    data = np.transpose(
        raw_data,
        (3, 2, 1, 0)
    )

    del raw_data

    print("Transposed data shape:", data.shape)

    # Directly validate the input data.
    # No temporal slicing is performed.
    if data.shape[0] != EXPECTED_SAMPLES:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLES} daily samples, "
            f"but got {data.shape[0]}."
        )

    expected_shape = (
        EXPECTED_SAMPLES,
        14,
        HEIGHT,
        WIDTH
    )

    if data.shape != expected_shape:
        raise ValueError(
            f"Unexpected GFS array shape. "
            f"Expected {expected_shape}, got {data.shape}."
        )

    # Assign dates directly to the 181 input samples.
    dates = pd.date_range(
        start=START_DATE,
        end=END_DATE,
        freq="D"
    )

    if len(dates) != data.shape[0]:
        raise RuntimeError(
            f"Date count ({len(dates)}) does not match "
            f"data sample count ({data.shape[0]})."
        )

    print("Input data period:", dates[0], "to", dates[-1])
    print("Number of daily samples:", len(dates))
    print("No temporal slicing applied.")

    # Coordinates from the first day
    lon = np.asarray(
        data[0, 10, :, 0],
        dtype=np.float64
    ).squeeze()

    lat = np.asarray(
        data[0, 11, 0, :],
        dtype=np.float64
    ).squeeze()

    if lon.size != HEIGHT or lat.size != WIDTH:
        raise ValueError(
            f"Coordinate dimensions mismatch: "
            f"lon={lon.shape}, lat={lat.shape}"
        )

    print(
        f"Longitude: {np.nanmin(lon):.4f} to "
        f"{np.nanmax(lon):.4f}; "
        f"latitude: {np.nanmin(lat):.4f} to "
        f"{np.nanmax(lat):.4f}"
    )

    # Extract predictors and evaluation references
    X_raw = data[:, INPUT_CHANNELS, :, :].astype(np.float32)

    Y_raw = data[:, 0, :, :].astype(np.float32)

    fvcom_raw = data[
        :, FVCOM_CHANNEL_IN_MAT, :, :
    ].astype(np.float32)

    # OSTIA availability defines the evaluation mask
    mask = np.isfinite(Y_raw).astype(np.float32)

    print(
        f"Valid OSTIA pixel ratio: {mask.mean():.6f}"
    )

    # Apply the original ERA5-derived input normalization.
    means = means_X.reshape(
        1, IN_CHANNELS, 1, 1
    )

    stds = stds_X.reshape(
        1, IN_CHANNELS, 1, 1
    )

    # Replace missing predictors with corresponding ERA5 means.
    X_filled = np.where(
        np.isfinite(X_raw),
        X_raw,
        means
    )

    X = (
        (X_filled - means) / (stds + 1e-8)
    ).astype(np.float32)

    # Preserve original target preprocessing:
    # missing SST -> 0 before scaling.
    Y_filled = np.where(
        np.isfinite(Y_raw),
        Y_raw,
        0.0
    )

    Y = (
        (Y_filled - mean_Y) / (std_Y + 1e-8)
    ).astype(np.float32)

    print("\nGFS evaluation arrays:")
    print("X:", X.shape, " expected:", (181, 10, 200, 120))
    print("Y:", Y.shape, " expected:", (181, 200, 120))
    print("Y_raw:", Y_raw.shape)
    print("FVCOM:", fvcom_raw.shape)
    print("Mask:", mask.shape)

    for i in range(IN_CHANNELS):

        vals = X[:, i]
        vals = vals[np.isfinite(vals)]

        print(
            f"Normalized input channel {i}: "
            f"mean={np.mean(vals):.5f}, "
            f"std={np.std(vals):.5f}"
        )

    del X_raw, Y_filled, X_filled, data

    return {
        "X": X,
        "Y": Y,
        "Y_raw": Y_raw,
        "fvcom_raw": fvcom_raw,
        "mask": mask,
        "lon": lon,
        "lat": lat,
        "time": dates
    }


# ============================================================
# 5. Dataset and original CNN-LSTM architecture
# ============================================================

class OceanDataset(Dataset):

    def __init__(self, X, Y, mask):
        self.X = X
        self.Y = Y
        self.mask = mask

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (
            torch.tensor(
                self.X[idx],
                dtype=torch.float32
            ),
            torch.tensor(
                self.Y[idx],
                dtype=torch.float32
            ),
            torch.tensor(
                self.mask[idx],
                dtype=torch.float32
            )
        )


class ResBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1
        )

        self.bn1 = nn.BatchNorm2d(channels)

        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1
        )

        self.bn2 = nn.BatchNorm2d(channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        residual = x

        out = self.relu(
            self.bn1(self.conv1(x))
        )

        out = self.bn2(
            self.conv2(out)
        )

        out += residual

        return self.relu(out)


class CNNResLSTM(nn.Module):

    def __init__(
        self,
        in_channels=10,
        input_height=200,
        input_width=120,
        lstm_hidden=256,
        downscale=0.25
    ):

        super().__init__()

        self.downscale = downscale

        self.orig_height = input_height
        self.orig_width = input_width

        self.height = int(input_height * downscale)
        self.width = int(input_width * downscale)

        self.lstm_hidden = lstm_hidden

        self.encoder = nn.Sequential(
            nn.Conv2d(
                in_channels,
                32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            ResBlock(64),

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            ResBlock(128)
        )

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=lstm_hidden,
            batch_first=True,
            bidirectional=False
        )

        self.lstm_fc = nn.Linear(
            lstm_hidden,
            128
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(
                128,
                64,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            ResBlock(64),

            nn.Conv2d(
                64,
                32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(),

            nn.Conv2d(
                32,
                1,
                kernel_size=1
            )
        )

    def forward(self, x):

        x = nn.functional.interpolate(
            x,
            size=(self.height, self.width),
            mode="bilinear",
            align_corners=False
        )

        batch_size = x.size(0)

        encoded = self.encoder(x)

        # LSTM processes the flattened spatial sequence, not time.
        spatial_seq = encoded.view(
            batch_size,
            128,
            self.height * self.width
        ).permute(0, 2, 1)

        lstm_out, _ = self.lstm(spatial_seq)

        lstm_processed = self.lstm_fc(lstm_out)

        lstm_features = lstm_processed.permute(
            0, 2, 1
        ).view(
            batch_size,
            128,
            self.height,
            self.width
        )

        decoded = self.decoder(lstm_features)

        output = nn.functional.interpolate(
            decoded,
            size=(
                self.orig_height,
                self.orig_width
            ),
            mode="bilinear",
            align_corners=False
        )

        return output.squeeze(1)


# ============================================================
# 6. Load trained checkpoint and run inference
# ============================================================

def load_trained_model(device):

    print("\n" + "=" * 70)
    print("Step 3: Loading original CNN-LSTM checkpoint")
    print("=" * 70)

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found:\n{CHECKPOINT_PATH}"
        )

    model = CNNResLSTM(
        in_channels=IN_CHANNELS,
        input_height=HEIGHT,
        input_width=WIDTH,
        lstm_hidden=LSTM_HIDDEN,
        downscale=DOWNSCALE
    ).to(device)

    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=device
        )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]

    elif (
        isinstance(checkpoint, dict)
        and "state_dict" in checkpoint
    ):
        state_dict = checkpoint["state_dict"]

    else:
        state_dict = checkpoint

    # Remove DataParallel prefix only when present on all keys.
    if state_dict and all(
        k.startswith("module.") for k in state_dict
    ):
        state_dict = {
            k.replace("module.", "", 1): v
            for k, v in state_dict.items()
        }

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.eval()

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("Original CNN-LSTM loaded successfully.")
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Strict loading: PASSED")
    print("Input channels:", IN_CHANNELS)
    print("LSTM hidden:", LSTM_HIDDEN)
    print("Downscale:", DOWNSCALE)
    print(
        "Downscaled grid:",
        model.height,
        "x",
        model.width
    )
    print(f"Total parameters: {total_params:,}")

    return model


def run_daily_inference(model, dataset, device):

    print("\n" + "=" * 70)
    print("Step 4: CNN-LSTM GFS daily inference")
    print("=" * 70)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    predictions = []

    model.eval()

    with torch.no_grad():

        for x, _, _ in tqdm(
            loader,
            desc="CNN-LSTM GFS inference"
        ):

            x = x.to(
                device,
                non_blocking=True
            )

            pred = model(x)

            predictions.append(
                pred.detach().cpu().numpy()
            )

    predictions = np.concatenate(
        predictions,
        axis=0
    ).astype(np.float32)

    expected_shape = (
        len(dataset),
        HEIGHT,
        WIDTH
    )

    if predictions.shape != expected_shape:
        raise ValueError(
            f"Unexpected prediction shape {predictions.shape}; "
            f"expected {expected_shape}"
        )

    print(
        "Inference completed. Prediction shape:",
        predictions.shape
    )

    return predictions


# ============================================================
# 7. Recover SST and calculate evaluation metrics
# ============================================================

def recover_physical_fields(
    predictions_normalized,
    data,
    mean_Y,
    std_Y
):

    print("\nRecovering physical SST values...")

    corrected_sst = (
        predictions_normalized * std_Y + mean_Y
    ).astype(np.float32)

    observations = data["Y_raw"].copy()
    fvcom_sst = data["fvcom_raw"].copy()
    mask = data["mask"].astype(bool)

    corrected_sst[~mask] = np.nan
    observations[~mask] = np.nan
    fvcom_sst[~mask] = np.nan

    return (
        corrected_sst,
        observations,
        fvcom_sst,
        mask
    )


def evaluate_model(
    predictions,
    observations,
    fvcom_sst,
    mask
):

    print("\n" + "=" * 70)
    print("Step 5: Overall evaluation")
    print("=" * 70)

    valid = (
        mask
        & np.isfinite(predictions)
        & np.isfinite(observations)
        & np.isfinite(fvcom_sst)
    )

    if not np.any(valid):
        raise ValueError(
            "No valid samples available for evaluation."
        )

    err_fvcom = (
        fvcom_sst[valid] - observations[valid]
    )

    err_model = (
        predictions[valid] - observations[valid]
    )

    fvcom_rmse = float(
        np.sqrt(np.mean(err_fvcom ** 2))
    )

    fvcom_mae = float(
        np.mean(np.abs(err_fvcom))
    )

    fvcom_bias = float(
        np.mean(err_fvcom)
    )

    model_rmse = float(
        np.sqrt(np.mean(err_model ** 2))
    )

    model_mae = float(
        np.mean(np.abs(err_model))
    )

    model_bias = float(
        np.mean(err_model)
    )

    rmse_improvement = (
        (fvcom_rmse - model_rmse)
        / (fvcom_rmse + 1e-12) * 100
    )

    mae_improvement = (
        (fvcom_mae - model_mae)
        / (fvcom_mae + 1e-12) * 100
    )

    print("Valid pixel count:", int(valid.sum()))

    print("\nOriginal FVCOM:")
    print(f"RMSE: {fvcom_rmse:.4f} °C")
    print(f"MAE : {fvcom_mae:.4f} °C")
    print(f"Bias: {fvcom_bias:.4f} °C")

    print("\nCNN-LSTM-FVCOM:")
    print(f"RMSE: {model_rmse:.4f} °C")
    print(f"MAE : {model_mae:.4f} °C")
    print(f"Bias: {model_bias:.4f} °C")

    print("\nImprovement:")
    print(f"RMSE improvement: {rmse_improvement:.2f}%")
    print(f"MAE improvement: {mae_improvement:.2f}%")

    return {
        "fvcom_rmse": fvcom_rmse,
        "corrected_rmse": model_rmse,
        "rmse_improvement_percent": rmse_improvement,
        "fvcom_mae": fvcom_mae,
        "corrected_mae": model_mae,
        "mae_improvement_percent": mae_improvement,
        "fvcom_bias": fvcom_bias,
        "corrected_bias": model_bias,
        "valid_sample_count": int(valid.sum())
    }


# ============================================================
# 8. Save daily arrays and spatial metrics
# ============================================================

def save_daily_predictions(
    predictions,
    observations,
    fvcom_sst,
    mask,
    dates,
    output_dir
):

    print("\n" + "=" * 70)
    print("Step 6: Saving daily predictions")
    print("=" * 70)

    arrays = {
        "CNN-LSTM_test_predictions.npy": predictions,
        "CNN-LSTM_test_observations.npy": observations,
        "CNN-LSTM_test_fvcom.npy": fvcom_sst,
        "CNN-LSTM_test_mask.npy": mask.astype(np.float32),
        "CNN-LSTM_test_dates.npy": np.asarray(dates.astype(str))
    }

    for filename, array in arrays.items():

        path = os.path.join(
            output_dir,
            filename
        )

        np.save(path, array)

        print(
            f"Saved: {filename}, shape={array.shape}"
        )


def compute_spatial_metrics(
    predictions,
    observations,
    fvcom_sst,
    mask
):

    print("\n" + "=" * 70)
    print("Step 7: Computing spatial metrics")
    print("=" * 70)

    valid = (
        mask
        & np.isfinite(predictions)
        & np.isfinite(observations)
        & np.isfinite(fvcom_sst)
    )

    diff_model = np.where(
        valid,
        predictions - observations,
        0.0
    )

    diff_fvcom = np.where(
        valid,
        fvcom_sst - observations,
        0.0
    )

    count = np.sum(
        valid,
        axis=0
    ).astype(np.float64)

    count_safe = np.where(
        count > 0,
        count,
        np.nan
    )

    rmse_model = np.sqrt(
        np.sum(diff_model ** 2, axis=0) / count_safe
    )

    rmse_fvcom = np.sqrt(
        np.sum(diff_fvcom ** 2, axis=0) / count_safe
    )

    mae_model = (
        np.sum(np.abs(diff_model), axis=0)
        / count_safe
    )

    mae_fvcom = (
        np.sum(np.abs(diff_fvcom), axis=0)
        / count_safe
    )

    bias_model = (
        np.sum(diff_model, axis=0)
        / count_safe
    )

    bias_fvcom = (
        np.sum(diff_fvcom, axis=0)
        / count_safe
    )

    improvement = (
        rmse_fvcom - rmse_model
    )

    improvement_pct = (
        improvement / (rmse_fvcom + 1e-8) * 100
    )

    mae_improvement = (
        mae_fvcom - mae_model
    )

    mae_improvement_pct = (
        mae_improvement / (mae_fvcom + 1e-8) * 100
    )

    fields = {
        "rmse_model": rmse_model,
        "rmse_fvcom": rmse_fvcom,
        "mae_model": mae_model,
        "mae_fvcom": mae_fvcom,
        "bias_model": bias_model,
        "bias_fvcom": bias_fvcom,
        "improvement": improvement,
        "improvement_pct": improvement_pct,
        "mae_improvement": mae_improvement,
        "mae_improvement_pct": mae_improvement_pct,
        "valid_count": count
    }

    empty = count == 0

    for key in fields:

        fields[key] = np.asarray(
            fields[key],
            dtype=np.float32
        )

        fields[key][empty] = np.nan

    print(
        "Spatial field shape:",
        rmse_model.shape
    )

    return fields


def save_spatial_metrics(
    spatial_fields,
    output_dir
):

    print("\nSaving spatial metrics...")

    for key, array in spatial_fields.items():

        filename = (
            f"CNN-LSTM-FVCOM_{key}.npy"
        )

        np.save(
            os.path.join(output_dir, filename),
            array
        )

        print("Saved:", filename)


def save_evaluation_results(
    overall_results,
    spatial_fields,
    predictions,
    observations,
    fvcom_sst,
    mask,
    dates,
    output_dir
):

    print("\nSaving CSV and NPZ results...")

    metrics_path = os.path.join(
        output_dir,
        "CNN-LSTM-FVCOM_overall_metrics.csv"
    )

    pd.DataFrame(
        [overall_results]
    ).to_csv(
        metrics_path,
        index=False,
        encoding="utf-8-sig"
    )

    summary_df = pd.DataFrame({

        "Metric": [
            "RMSE",
            "MAE",
            "Bias"
        ],

        "FVCOM": [
            overall_results["fvcom_rmse"],
            overall_results["fvcom_mae"],
            overall_results["fvcom_bias"]
        ],

        "CNN-LSTM-FVCOM": [
            overall_results["corrected_rmse"],
            overall_results["corrected_mae"],
            overall_results["corrected_bias"]
        ],

        "Improvement (%)": [
            overall_results["rmse_improvement_percent"],
            overall_results["mae_improvement_percent"],
            np.nan
        ]
    })

    summary_path = os.path.join(
        output_dir,
        "CNN-LSTM-FVCOM_improvement_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    npz_path = os.path.join(
        output_dir,
        "CNN-LSTM-FVCOM_GFS_2026_0101_0630_daily_evaluation_results.npz"
    )

    np.savez_compressed(
        npz_path,
        observations=observations,
        fvcom_predictions=fvcom_sst,
        corrected_predictions=predictions,
        mask=mask.astype(np.uint8),
        dates=np.asarray(dates.astype(str)),
        fvcom_rmse=spatial_fields["rmse_fvcom"],
        corrected_rmse=spatial_fields["rmse_model"],
        fvcom_mae=spatial_fields["mae_fvcom"],
        corrected_mae=spatial_fields["mae_model"],
        fvcom_bias=spatial_fields["bias_fvcom"],
        corrected_bias=spatial_fields["bias_model"],
        rmse_improvement=spatial_fields["improvement"],
        rmse_improvement_pct=spatial_fields["improvement_pct"],
        mae_improvement=spatial_fields["mae_improvement"],
        mae_improvement_pct=spatial_fields["mae_improvement_pct"],
        valid_count=spatial_fields["valid_count"]
    )

    print("Saved:", metrics_path)
    print("Saved:", summary_path)
    print("Saved:", npz_path)


# ============================================================
# 9. Plotting utilities and maps
# ============================================================

def get_map_coordinates(lon, lat):

    lon = np.asarray(lon).squeeze()
    lat = np.asarray(lat).squeeze()

    if lon.size != HEIGHT or lat.size != WIDTH:
        raise ValueError(
            "Longitude/latitude dimensions do not match data."
        )

    return np.meshgrid(lon, lat)


def save_cropped_figure(fig, final_path):

    buf = BytesIO()

    fig.savefig(
        buf,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.005
    )

    plt.close(fig)

    buf.seek(0)

    img = Image.open(buf).convert("RGB")

    img_data = np.array(img)

    pixel_mask = np.any(
        img_data < 250,
        axis=2
    )

    coords = np.argwhere(pixel_mask)

    if coords.size == 0:
        img.save(final_path)
        return

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1

    margin = 60

    y0 = max(y0 - margin, 0)
    x0 = max(x0 - margin, 0)

    y1 = min(y1 + margin, img.height)
    x1 = min(x1 + margin, img.width)

    img.crop(
        (x0, y0, x1, y1)
    ).save(final_path)


def decorate_map(ax):

    ax.set_extent(
        [
            LON_MIN,
            LON_MAX,
            LAT_MIN,
            LAT_MAX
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
        LON_MIN,
        LON_MAX + 0.1,
        2
    )

    yticks = np.arange(
        LAT_MIN,
        LAT_MAX + 0.1,
        1
    )

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)

    ax.set_xticklabels(
        [f"{x}E" for x in xticks]
    )

    ax.set_yticklabels(
        [f"{y}N" for y in yticks]
    )

    ax.tick_params(
        axis="both",
        labelsize=16
    )


def _draw_map(
    data,
    lon_grid,
    lat_grid,
    title,
    save_path,
    cmap,
    vmin,
    vmax,
    colorbar_label
):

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

    decorate_map(ax)

    ax.set_title(
        title,
        fontsize=18,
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

    cbar = fig.colorbar(
        im,
        cax=cax
    )

    cbar.set_label(
        colorbar_label,
        fontsize=16
    )

    cbar.ax.tick_params(
        labelsize=13
    )

    save_cropped_figure(
        fig,
        save_path
    )

    print(
        f"{title} saved: {save_path}"
    )


def plot_rmse_maps(
    rmse_model,
    rmse_fvcom,
    lon_grid,
    lat_grid,
    final_path_model,
    final_path_fvcom
):

    print("\nPlotting spatial RMSE maps...")

    vmax = max(
        np.nanmax(rmse_model),
        np.nanmax(rmse_fvcom)
    )

    _draw_map(
        rmse_fvcom,
        lon_grid,
        lat_grid,
        "FVCOM RMSE",
        final_path_fvcom,
        "turbo",
        0,
        vmax,
        "RMSE (°C)"
    )

    _draw_map(
        rmse_model,
        lon_grid,
        lat_grid,
        "CNN-LSTM-FVCOM RMSE",
        final_path_model,
        "turbo",
        0,
        vmax,
        "RMSE (°C)"
    )


def plot_rmse_improvement_map(
    improvement,
    lon_grid,
    lat_grid,
    save_path
):

    vmax = max(
        np.nanmax(np.abs(improvement)),
        1e-6
    )

    _draw_map(
        improvement,
        lon_grid,
        lat_grid,
        "RMSE Improvement",
        save_path,
        "RdYlBu_r",
        -vmax,
        vmax,
        "RMSE Improvement (°C)"
    )


def plot_bias_maps(
    bias_model,
    bias_fvcom,
    lon_grid,
    lat_grid,
    save_path_model,
    save_path_fvcom
):

    vmax = max(
        np.nanmax(np.abs(bias_model)),
        np.nanmax(np.abs(bias_fvcom)),
        1e-6
    )

    _draw_map(
        bias_fvcom,
        lon_grid,
        lat_grid,
        "FVCOM Bias",
        save_path_fvcom,
        "RdBu_r",
        -vmax,
        vmax,
        "Bias (°C)"
    )

    _draw_map(
        bias_model,
        lon_grid,
        lat_grid,
        "CNN-LSTM-FVCOM Bias",
        save_path_model,
        "RdBu_r",
        -vmax,
        vmax,
        "Bias (°C)"
    )


def plot_mean_temperature_map_comparison(
    observations,
    fvcom_sst,
    corrected_sst,
    mask,
    lon,
    lat,
    save_path_sat,
    save_path_fvcom,
    save_path_model
):

    print("\nPlotting mean SST comparison maps...")

    obs_valid = np.where(
        mask,
        observations,
        np.nan
    )

    fvcom_valid = np.where(
        mask,
        fvcom_sst,
        np.nan
    )

    corrected_valid = np.where(
        mask,
        corrected_sst,
        np.nan
    )

    with warnings.catch_warnings():

        warnings.simplefilter(
            "ignore",
            RuntimeWarning
        )

        sst_mean = np.nanmean(
            obs_valid,
            axis=0
        )

        fvcom_mean = np.nanmean(
            fvcom_valid,
            axis=0
        )

        pred_mean = np.nanmean(
            corrected_valid,
            axis=0
        )

    all_values = np.concatenate([
        sst_mean[np.isfinite(sst_mean)],
        fvcom_mean[np.isfinite(fvcom_mean)],
        pred_mean[np.isfinite(pred_mean)]
    ])

    if all_values.size == 0:
        raise ValueError(
            "No valid SST values available for mean maps."
        )

    vmin = max(
        -2,
        float(np.nanmin(all_values)) - 2
    )

    vmax = min(
        30,
        float(np.nanmax(all_values)) + 2
    )

    lon_grid, lat_grid = np.meshgrid(
        lon,
        lat
    )

    _draw_map(
        sst_mean,
        lon_grid,
        lat_grid,
        "OSTIA Mean SST",
        save_path_sat,
        "turbo",
        vmin,
        vmax,
        "SST (°C)"
    )

    _draw_map(
        fvcom_mean,
        lon_grid,
        lat_grid,
        "FVCOM Mean SST",
        save_path_fvcom,
        "turbo",
        vmin,
        vmax,
        "SST (°C)"
    )

    _draw_map(
        pred_mean,
        lon_grid,
        lat_grid,
        "CNN-LSTM-FVCOM Mean SST",
        save_path_model,
        "turbo",
        vmin,
        vmax,
        "SST (°C)"
    )


# ============================================================
# 10. Main workflow
# ============================================================

def main():

    print("=" * 75)
    print(
        "GFS 2026 Cross-dataset Evaluation of CNN-LSTM-FVCOM"
    )
    print("=" * 75)

    print(
        "Evaluation period:",
        START_DATE,
        "to",
        END_DATE
    )

    print(
        "Expected daily samples:",
        EXPECTED_SAMPLES
    )

    print(
        "Input data:",
        DATA_PATH
    )

    print(
        "Output directory:",
        OUTPUT_DIR
    )

    set_seed(46)

    device = get_device()

    # 1. Reproduce original ERA5 training normalization.
    means_X, stds_X, mean_Y, std_Y = (
        load_original_era5_normalization(
            ERA5_NORM_DATA_PATH
        )
    )

    # 2. Load the input GFS data directly.
    # The file already contains the requested 181-day period.
    data = load_gfs_data(
        DATA_PATH,
        means_X,
        stds_X,
        mean_Y,
        std_Y
    )

    # 3. Build inference dataset.
    test_dataset = OceanDataset(
        data["X"],
        data["Y"],
        data["mask"]
    )

    if len(test_dataset) != EXPECTED_SAMPLES:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLES} samples, "
            f"got {len(test_dataset)}"
        )

    print(
        "Evaluation samples:",
        len(test_dataset)
    )

    # 4. Load original checkpoint without retraining.
    model = load_trained_model(device)

    # 5. Daily inference.
    predictions_normalized = run_daily_inference(
        model,
        test_dataset,
        device
    )

    # 6. Recover physical SST.
    (
        corrected_sst,
        observations,
        fvcom_sst,
        mask
    ) = recover_physical_fields(
        predictions_normalized,
        data,
        mean_Y,
        std_Y
    )

    del predictions_normalized

    # 7. Overall evaluation.
    overall_results = evaluate_model(
        corrected_sst,
        observations,
        fvcom_sst,
        mask
    )

    # 8. Save daily fields for later bootstrap analysis.
    save_daily_predictions(
        corrected_sst,
        observations,
        fvcom_sst,
        mask,
        data["time"],
        OUTPUT_DIR
    )

    # 9. Spatial evaluation and saving.
    spatial_fields = compute_spatial_metrics(
        corrected_sst,
        observations,
        fvcom_sst,
        mask
    )

    save_spatial_metrics(
        spatial_fields,
        OUTPUT_DIR
    )

    # 10. Save CSV and compressed NPZ.
    save_evaluation_results(
        overall_results,
        spatial_fields,
        corrected_sst,
        observations,
        fvcom_sst,
        mask,
        data["time"],
        OUTPUT_DIR
    )

    # 11. Plot spatial maps.
    lon_grid, lat_grid = get_map_coordinates(
        data["lon"],
        data["lat"]
    )

    plot_rmse_maps(
        spatial_fields["rmse_model"],
        spatial_fields["rmse_fvcom"],
        lon_grid,
        lat_grid,
        os.path.join(
            OUTPUT_DIR,
            "CNN-LSTM-FVCOM-model_rmse_final.png"
        ),
        os.path.join(
            OUTPUT_DIR,
            "CNN-LSTM-FVCOM-fvcom_rmse_final.png"
        )
    )

    plot_rmse_improvement_map(
        spatial_fields["improvement"],
        lon_grid,
        lat_grid,
        os.path.join(
            OUTPUT_DIR,
            "CNN-LSTM-FVCOM-RMSE-improvement.png"
        )
    )

    plot_bias_maps(
        spatial_fields["bias_model"],
        spatial_fields["bias_fvcom"],
        lon_grid,
        lat_grid,
        os.path.join(
            OUTPUT_DIR,
            "CNN-LSTM-FVCOM-bias_model.png"
        ),
        os.path.join(
            OUTPUT_DIR,
            "CNN-LSTM-FVCOM-bias_fvcom.png"
        )
    )

    plot_mean_temperature_map_comparison(
        observations,
        fvcom_sst,
        corrected_sst,
        mask,
        data["lon"],
        data["lat"],
        os.path.join(
            OUTPUT_DIR,
            "CNN-LSTM-FVCOM-SST_satellite_mean.png"
        ),
        os.path.join(
            OUTPUT_DIR,
            "CNN-LSTM-FVCOM-SST_fvcom_mean.png"
        ),
        os.path.join(
            OUTPUT_DIR,
            "CNN-LSTM-FVCOM-SST_model_mean.png"
        )
    )

    # 12. Final report.
    print("\n" + "=" * 75)
    print(
        "CNN-LSTM-FVCOM GFS 2026 evaluation completed."
    )
    print("=" * 75)

    print(
        "Period:",
        START_DATE,
        "to",
        END_DATE
    )

    print(
        "Number of days:",
        EXPECTED_SAMPLES
    )

    print(
        f"FVCOM RMSE: "
        f"{overall_results['fvcom_rmse']:.4f} °C"
    )

    print(
        f"CNN-LSTM-FVCOM RMSE: "
        f"{overall_results['corrected_rmse']:.4f} °C"
    )

    print(
        f"RMSE improvement: "
        f"{overall_results['rmse_improvement_percent']:.2f}%"
    )

    print(
        f"FVCOM MAE: "
        f"{overall_results['fvcom_mae']:.4f} °C"
    )

    print(
        f"CNN-LSTM-FVCOM MAE: "
        f"{overall_results['corrected_mae']:.4f} °C"
    )

    print(
        f"MAE improvement: "
        f"{overall_results['mae_improvement_percent']:.2f}%"
    )

    print(
        f"FVCOM Bias: "
        f"{overall_results['fvcom_bias']:.4f} °C"
    )

    print(
        f"CNN-LSTM-FVCOM Bias: "
        f"{overall_results['corrected_bias']:.4f} °C"
    )

    print(
        "All results saved to:",
        OUTPUT_DIR
    )

    print("=" * 75)


if __name__ == "__main__":
    main()
