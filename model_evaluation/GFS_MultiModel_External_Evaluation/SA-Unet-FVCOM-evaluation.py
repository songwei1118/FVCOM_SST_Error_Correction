import os
import gc
import random
import warnings

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

import cartopy.crs as ccrs
import cartopy.feature as cfeature


warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "axes.unicode_minus": False
})


# ============================================================
# 1. Configuration
# ============================================================

# Original ERA5 training dataset
ERA5_MAT_PATH = (
    r"D:\CNN\春季数据处理\output_2010_2023_full_year_strict"
    r"\data_with_mask_2010_2023_full_year.mat"
)

# GFS dataset: already contains the complete evaluation period
# 2026-01-01 to 2026-06-30 (181 days)
GFS_MAT_PATH = (
    r"D:\GFS sdp"
    r"\GFS_FVCOM_2026_0101_0630"
    r"\data_with_mask_GFS_2026_0101_0630.mat"
)

# Original SA-Unet best checkpoint
MODEL_PATH = (
    r"D:\CNN\SA_Unet模型\results_UNet_SA_year_2010_2023"
    r"\best_resunet_model_saunet.pth"
)

# Output directory
OUTPUT_DIR = r"./SA-Unet-FVCOM-GFS-external-evaluation_2026_0101_0630"

# Evaluation period
START_DATE = "2026-01-01"
END_DATE = "2026-06-30"

# Expected number of daily samples
EXPECTED_DAYS = 181

# Original MAT channel indices
INPUT_CHANNELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 13]

# FVCOM SST channel in X
FVCOM_CHANNEL_IN_X = 5

# Expected spatial dimensions
EXPECTED_H = 200
EXPECTED_W = 120

# Inference batch size
BATCH_SIZE = 1

# HDF5 statistics chunk size
STATS_CHUNK_SIZE = 128

# DataLoader
NUM_WORKERS = 0

# Device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. Random seed
# ============================================================

def set_seed(seed=46):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"Random seed: {seed}")


# ============================================================
# 3. Original SA-Unet architecture
# ============================================================

class SpatialAttentionBlock(nn.Module):

    def __init__(self):

        super().__init__()

        self.spatial_attention = nn.Sequential(
            nn.Conv2d(
                2, 1,
                kernel_size=7,
                padding=3,
                bias=False
            ),
            nn.Sigmoid()
        )

    def forward(self, x):

        avg_out = torch.mean(
            x,
            dim=1,
            keepdim=True
        )

        max_out, _ = torch.max(
            x,
            dim=1,
            keepdim=True
        )

        spatial_input = torch.cat(
            [avg_out, max_out],
            dim=1
        )

        sa = self.spatial_attention(spatial_input)

        return x * sa


class ResDoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels)
        )

        self.relu = nn.ReLU(inplace=True)

        self.sa = SpatialAttentionBlock()

        self.residual = (
            nn.Conv2d(
                in_channels,
                out_channels,
                1,
                bias=False
            )
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):

        out = self.conv(x)

        out = self.sa(out)

        res = self.residual(x)

        return self.relu(out + res)


class ResUNet(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.enc1 = ResDoubleConv(in_channels, 32)
        self.enc2 = ResDoubleConv(32, 64)
        self.enc3 = ResDoubleConv(64, 128)
        self.enc4 = ResDoubleConv(128, 256)

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ResDoubleConv(256, 512)

        self.up4 = nn.ConvTranspose2d(
            512, 256, 2, stride=2
        )

        self.dec4 = ResDoubleConv(512, 256)

        self.up3 = nn.ConvTranspose2d(
            256, 128, 2, stride=2
        )

        self.dec3 = ResDoubleConv(256, 128)

        self.up2 = nn.ConvTranspose2d(
            128, 64, 2, stride=2
        )

        self.dec2 = ResDoubleConv(128, 64)

        self.up1 = nn.ConvTranspose2d(
            64, 32, 2, stride=2
        )

        self.dec1 = ResDoubleConv(64, 32)

        self.final = nn.Conv2d(
            32,
            out_channels,
            kernel_size=1
        )

    def forward(self, x):

        e1 = self.enc1(x)

        e2 = self.enc2(
            self.pool(e1)
        )

        e3 = self.enc3(
            self.pool(e2)
        )

        e4 = self.enc4(
            self.pool(e3)
        )

        b = self.bottleneck(
            self.pool(e4)
        )

        d4 = self.dec4(
            self._pad_and_concat(
                self.up4(b),
                e4
            )
        )

        d3 = self.dec3(
            self._pad_and_concat(
                self.up3(d4),
                e3
            )
        )

        d2 = self.dec2(
            self._pad_and_concat(
                self.up2(d3),
                e2
            )
        )

        d1 = self.dec1(
            self._pad_and_concat(
                self.up1(d2),
                e1
            )
        )

        return self.final(d1)

    def _pad_and_concat(self, upsampled, bypass):

        diffY = bypass.size()[2] - upsampled.size()[2]

        diffX = bypass.size()[3] - upsampled.size()[3]

        upsampled = nn.functional.pad(
            upsampled,
            [
                diffX // 2,
                diffX - diffX // 2,
                diffY // 2,
                diffY - diffY // 2
            ]
        )

        return torch.cat(
            [upsampled, bypass],
            dim=1
        )


# ============================================================
# 4. Dataset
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


# ============================================================
# 5. ERA5 normalization statistics
# ============================================================

def calculate_channel_statistics(
    dset,
    channel_index,
    valid_indices=None
):
    """
    Calculate global mean and standard deviation.

    The calculation reproduces the original SA-Unet
    normalization procedure:

        X statistics:
            Calculated using valid OSTIA dates only.

        NaN:
            Ignored during mean/std calculation.

    Float64 accumulation is used to reduce numerical
    accumulation errors when processing chunks.
    """

    n_samples = dset.shape[3]

    total_sum = 0.0
    total_count = 0

    # --------------------------------------------------------
    # First pass: mean
    # --------------------------------------------------------

    if valid_indices is None:

        indices = np.arange(n_samples)

    else:

        indices = np.asarray(
            valid_indices,
            dtype=np.int64
        )

    for start in range(
        0,
        len(indices),
        STATS_CHUNK_SIZE
    ):

        selected = indices[
            start:start + STATS_CHUNK_SIZE
        ]

        arr = np.transpose(
            dset[:, :, channel_index, selected],
            (2, 1, 0)
        )

        arr = arr.astype(
            np.float64,
            copy=False
        )

        valid = ~np.isnan(arr)

        if np.any(valid):

            values = arr[valid]

            total_sum += np.sum(
                values,
                dtype=np.float64
            )

            total_count += values.size

        del arr

    if total_count == 0:

        return 0.0, 1.0

    mean = total_sum / total_count

    # --------------------------------------------------------
    # Second pass: population standard deviation
    # --------------------------------------------------------

    squared_sum = 0.0

    for start in range(
        0,
        len(indices),
        STATS_CHUNK_SIZE
    ):

        selected = indices[
            start:start + STATS_CHUNK_SIZE
        ]

        arr = np.transpose(
            dset[:, :, channel_index, selected],
            (2, 1, 0)
        )

        arr = arr.astype(
            np.float64,
            copy=False
        )

        valid = ~np.isnan(arr)

        if np.any(valid):

            diff = arr[valid] - mean

            squared_sum += np.sum(
                diff * diff,
                dtype=np.float64
            )

        del arr

    std = np.sqrt(
        squared_sum / total_count
    )

    return np.float32(mean), np.float32(std)


def calculate_era5_normalization(era5_path):
    """
    Reconstruct the original SA-Unet ERA5 normalization.

    Original training code:

        Y_mean = np.nanmean(Y)
        Y_std = np.nanstd(Y)

        mask = ~np.isnan(Y)
        valid_samples = np.any(mask, axis=(1,2))

        X = X[valid_samples]

        X channel statistics are calculated
        after valid-date filtering.
    """

    print("\n" + "=" * 70)
    print("STEP 1: Reconstructing ERA5 normalization parameters")
    print("=" * 70)

    if not os.path.exists(era5_path):

        raise FileNotFoundError(
            f"ERA5 file not found:\n{era5_path}"
        )

    with h5py.File(era5_path, "r") as f:

        if "data" not in f:

            raise KeyError(
                "'data' dataset not found in ERA5 MAT file."
            )

        dset = f["data"]

        print("ERA5 raw shape:", dset.shape)

        if len(dset.shape) != 4 or dset.shape[:3] != (120, 200, 14):

            raise ValueError(
                "Unexpected ERA5 MAT data shape. "
                "Expected (120, 200, 14, N)."
            )

        n_samples = dset.shape[3]

        # ----------------------------------------------------
        # Y statistics: all original dates BEFORE filtering
        # ----------------------------------------------------

        print("\nCalculating original Y mean/std...")

        Y_mean, Y_std = calculate_channel_statistics(
            dset,
            channel_index=0,
            valid_indices=None
        )

        print(f"ERA5 Y mean: {Y_mean:.8f}")
        print(f"ERA5 Y std : {Y_std:.8f}")

        # ----------------------------------------------------
        # Determine valid OSTIA samples
        # ----------------------------------------------------

        print("\nIdentifying valid OSTIA dates...")

        valid_samples = np.zeros(
            n_samples,
            dtype=bool
        )

        for start in range(
            0,
            n_samples,
            STATS_CHUNK_SIZE
        ):

            end = min(
                start + STATS_CHUNK_SIZE,
                n_samples
            )

            Y_chunk = np.transpose(
                dset[:, :, 0, start:end],
                (2, 1, 0)
            )

            valid_samples[start:end] = np.any(
                ~np.isnan(Y_chunk),
                axis=(1, 2)
            )

            del Y_chunk

        valid_indices = np.where(
            valid_samples
        )[0]

        print(
            f"Valid ERA5 samples: "
            f"{len(valid_indices)} / {n_samples}"
        )

        # ----------------------------------------------------
        # X statistics: valid OSTIA dates only
        # ----------------------------------------------------

        means_X = np.zeros(
            len(INPUT_CHANNELS),
            dtype=np.float32
        )

        stds_X = np.zeros(
            len(INPUT_CHANNELS),
            dtype=np.float32
        )

        print("\nCalculating X channel statistics...")

        for i, channel_index in enumerate(INPUT_CHANNELS):

            mean, std = calculate_channel_statistics(
                dset,
                channel_index=channel_index,
                valid_indices=valid_indices
            )

            means_X[i] = mean
            stds_X[i] = std

            print(
                f"X channel {i + 1:02d} "
                f"(MAT channel {channel_index}): "
                f"mean={mean:.8f}, std={std:.8f}"
            )

            if not np.isfinite(std) or std <= 0:

                raise ValueError(
                    f"Invalid ERA5 standard deviation "
                    f"for input channel {i + 1}."
                )

        lon = np.transpose(
            dset[:, :, 10, 0],
            (1, 0)
        )[:, 0].astype(np.float32)

        lat = np.transpose(
            dset[:, :, 11, 0],
            (1, 0)
        )[0, :].astype(np.float32)

    print("\nERA5 normalization reconstruction completed.")

    return (
        means_X,
        stds_X,
        Y_mean,
        Y_std,
        lon,
        lat
    )


# ============================================================
# 6. Load GFS data
# ============================================================

def load_gfs_data(
    gfs_path,
    means_X,
    stds_X,
    Y_mean,
    Y_std
):
    """
    Load GFS external evaluation data.

    Expected original HDF5 shape:

        (120, 200, 14, 181)

    After transpose:

        (181, 14, 200, 120)

    The input MAT file already contains the complete
    evaluation period (2026-01-01 to 2026-06-30).

    No temporal slicing is applied.

    No GFS normalization statistics are calculated.

    GFS inputs are normalized using ERA5 statistics.
    """

    print("\n" + "=" * 70)
    print("STEP 2: Loading GFS evaluation dataset")
    print("=" * 70)

    if not os.path.exists(gfs_path):

        raise FileNotFoundError(
            f"GFS MAT file not found:\n{gfs_path}\n"
            "Please modify GFS_MAT_PATH."
        )

    # Generate evaluation dates directly from the requested period
    expected_dates = pd.date_range(
        START_DATE,
        END_DATE,
        freq="D"
    )

    if len(expected_dates) != EXPECTED_DAYS:

        raise ValueError(
            f"The requested evaluation period contains "
            f"{len(expected_dates)} days, but EXPECTED_DAYS "
            f"is set to {EXPECTED_DAYS}."
        )

    with h5py.File(gfs_path, "r") as f:

        if "data" not in f:

            raise KeyError(
                "'data' dataset not found in GFS MAT file."
            )

        dset = f["data"]

        raw_shape = dset.shape

        print("GFS raw shape:", raw_shape)

        # ----------------------------------------------------
        # Validate the complete input dataset
        # ----------------------------------------------------

        if (
            len(raw_shape) != 4
            or raw_shape[:3] != (120, 200, 14)
        ):

            raise ValueError(
                "Unexpected GFS MAT data shape. "
                "Expected (120, 200, 14, 181)."
            )

        if raw_shape[3] != EXPECTED_DAYS:

            raise ValueError(
                f"GFS MAT contains {raw_shape[3]} samples, "
                f"but the evaluation period "
                f"{START_DATE} to {END_DATE} requires "
                f"{EXPECTED_DAYS} daily samples. "
                "Please check the input file."
            )

        n_samples = raw_shape[3]

        print(
            f"Evaluation period: {START_DATE} to {END_DATE}"
        )

        print(
            f"Number of GFS samples: {n_samples}"
        )

        print(
            "The input file already contains the complete "
            "evaluation period. No temporal slicing is applied."
        )

        # ----------------------------------------------------
        # Read all GFS input channels directly
        # ----------------------------------------------------

        print("\nReading all GFS input channels...")

        X_raw = np.empty(
            (
                EXPECTED_DAYS,
                len(INPUT_CHANNELS),
                EXPECTED_H,
                EXPECTED_W
            ),
            dtype=np.float32
        )

        for i, channel_index in enumerate(INPUT_CHANNELS):

            channel = np.transpose(
                dset[:, :, channel_index, :],
                (2, 1, 0)
            )

            X_raw[:, i, :, :] = channel.astype(
                np.float32
            )

            print(
                f"Loaded X channel {i + 1:02d}: "
                f"MAT channel {channel_index}"
            )

            del channel

        # ----------------------------------------------------
        # Read OSTIA SST for all 181 days
        # ----------------------------------------------------

        print("\nReading OSTIA SST...")

        Y_raw = np.transpose(
            dset[:, :, 0, :],
            (2, 1, 0)
        ).astype(np.float32)

        # ----------------------------------------------------
        # Read coordinates from the first sample (day 0)
        # ----------------------------------------------------

        lon_2d = np.transpose(
            dset[:, :, 10, 0],
            (1, 0)
        )

        lat_2d = np.transpose(
            dset[:, :, 11, 0],
            (1, 0)
        )

        lon = lon_2d[:, 0].astype(np.float32)

        lat = lat_2d[0, :].astype(np.float32)

    # --------------------------------------------------------
    # Build evaluation mask
    # --------------------------------------------------------

    mask = np.isfinite(Y_raw)

    valid_dates = np.any(
        mask,
        axis=(1, 2)
    )

    print(
        f"\nGFS samples loaded: {n_samples}"
    )

    print(
        f"Evaluation dates with valid OSTIA: "
        f"{np.sum(valid_dates)} / {EXPECTED_DAYS}"
    )

    # --------------------------------------------------------
    # Handle missing X values using ERA5 means
    # --------------------------------------------------------

    print("\nApplying ERA5 normalization to GFS inputs...")

    for i in range(len(INPUT_CHANNELS)):

        channel = X_raw[:, i, :, :]

        invalid = ~np.isfinite(channel)

        if np.any(invalid):

            channel[invalid] = means_X[i]

        X_raw[:, i, :, :] = channel

    # --------------------------------------------------------
    # IMPORTANT:
    # Use ERA5 means and standard deviations.
    # Do NOT calculate GFS means/stds.
    # --------------------------------------------------------

    X_norm = (
        X_raw
        - means_X.reshape(1, -1, 1, 1)
    ) / (
        stds_X.reshape(1, -1, 1, 1) + 1e-8
    )

    # --------------------------------------------------------
    # Normalize Y using original ERA5 Y statistics
    # --------------------------------------------------------

    Y_filled = np.where(
        np.isfinite(Y_raw),
        Y_raw,
        0.0
    )

    Y_norm = (
        Y_filled - Y_mean
    ) / (
        Y_std + 1e-8
    )

    # --------------------------------------------------------
    # Dates
    # --------------------------------------------------------

    dates = expected_dates

    print("\nGFS normalization completed.")

    print("X normalized shape:", X_norm.shape)
    print("Y normalized shape:", Y_norm.shape)
    print("Mask shape:", mask.shape)

    print("Longitude shape:", lon.shape)
    print("Latitude shape:", lat.shape)

    return (
        X_norm.astype(np.float32),
        Y_norm.astype(np.float32),
        X_raw,
        Y_raw,
        mask.astype(np.float32),
        lon,
        lat,
        dates
    )


# ============================================================
# 7. Load original SA-Unet checkpoint
# ============================================================

def load_model(model_path, device):

    print("\n" + "=" * 70)
    print("STEP 3: Loading original SA-Unet checkpoint")
    print("=" * 70)

    if not os.path.exists(model_path):

        raise FileNotFoundError(
            f"Model checkpoint not found:\n{model_path}"
        )

    model = ResUNet(
        in_channels=10,
        out_channels=1
    )

    try:

        checkpoint = torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )

    except TypeError:

        checkpoint = torch.load(
            model_path,
            map_location=device
        )

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:

            state_dict = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:

            state_dict = checkpoint["state_dict"]

        else:

            state_dict = checkpoint

    else:

        state_dict = checkpoint

    # Support DataParallel checkpoints
    if all(
        key.startswith("module.")
        for key in state_dict.keys()
    ):

        state_dict = {
            key.replace("module.", "", 1): value
            for key, value in state_dict.items()
        }

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.to(device)

    model.eval()

    print("Original SA-Unet checkpoint loaded successfully.")

    print("Device:", device)

    return model


# ============================================================
# 8. Model inference
# ============================================================

def run_inference(
    model,
    X,
    Y,
    X_raw,
    Y_raw,
    mask,
    dates,
    means_X,
    stds_X,
    Y_mean,
    Y_std,
    device
):
    """
    Run inference on all 181 GFS samples.

    No training/validation/test split is performed.
    """

    print("\n" + "=" * 70)
    print("STEP 4: Running external GFS inference")
    print("=" * 70)

    dataset = OceanDataset(
        X,
        Y,
        mask
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    predictions = []

    model.eval()

    with torch.no_grad():

        for batch_idx, (batch_x, _, _) in enumerate(loader):

            batch_x = batch_x.to(device)

            pred = model(batch_x)

            # (B, 1, H, W) -> (B, H, W)
            pred = pred.squeeze(1)

            pred_np = pred.cpu().numpy()

            # Convert to physical SST units (°C)
            pred_denorm = (
                pred_np * Y_std + Y_mean
            )

            predictions.append(
                pred_denorm.astype(np.float32)
            )

            if (
                (batch_idx + 1) % 20 == 0
                or batch_idx + 1 == len(loader)
            ):

                print(
                    f"Inference: "
                    f"{batch_idx + 1}/{len(loader)}"
                )

    predictions = np.concatenate(
        predictions,
        axis=0
    )

    # --------------------------------------------------------
    # Reconstruct physical SST fields
    # --------------------------------------------------------

    observations = Y_raw.copy()

    fvcom_sst = X_raw[
        :,
        FVCOM_CHANNEL_IN_X,
        :,
        :
    ].copy()

    # --------------------------------------------------------
    # Mask invalid OSTIA pixels
    # --------------------------------------------------------

    valid_mask = (
        np.isfinite(observations)
        & np.isfinite(predictions)
        & np.isfinite(fvcom_sst)
        & (mask > 0.5)
    )

    predictions[~valid_mask] = np.nan

    observations[~valid_mask] = np.nan

    fvcom_sst[~valid_mask] = np.nan

    print("\nInference completed.")

    print("Prediction shape:", predictions.shape)

    print("Observation shape:", observations.shape)

    print("FVCOM shape:", fvcom_sst.shape)

    print(
        "Valid evaluation pixels:",
        np.sum(valid_mask)
    )

    return (
        predictions,
        observations,
        fvcom_sst,
        valid_mask
    )


# ============================================================
# 9. Overall evaluation metrics
# ============================================================

def calculate_metrics(
    predictions,
    observations,
    fvcom_sst,
    valid_mask
):

    print("\n" + "=" * 70)
    print("STEP 5: Overall evaluation metrics")
    print("=" * 70)

    valid = (
        valid_mask
        & np.isfinite(predictions)
        & np.isfinite(observations)
        & np.isfinite(fvcom_sst)
    )

    pred_values = predictions[valid]

    obs_values = observations[valid]

    fvcom_values = fvcom_sst[valid]

    if len(obs_values) == 0:

        raise ValueError(
            "No valid pixels available for evaluation."
        )

    # FVCOM errors
    fvcom_error = fvcom_values - obs_values

    # Model errors
    model_error = pred_values - obs_values

    # RMSE
    fvcom_rmse = np.sqrt(
        np.mean(fvcom_error ** 2)
    )

    model_rmse = np.sqrt(
        np.mean(model_error ** 2)
    )

    # MAE
    fvcom_mae = np.mean(
        np.abs(fvcom_error)
    )

    model_mae = np.mean(
        np.abs(model_error)
    )

    # Bias
    fvcom_bias = np.mean(
        fvcom_error
    )

    model_bias = np.mean(
        model_error
    )

    rmse_improvement = (
        (fvcom_rmse - model_rmse)
        / (fvcom_rmse + 1e-12)
        * 100
    )

    mae_improvement = (
        (fvcom_mae - model_mae)
        / (fvcom_mae + 1e-12)
        * 100
    )

    results = {

        "Evaluation_start": START_DATE,

        "Evaluation_end": END_DATE,

        "Total_days": len(predictions),

        "Valid_pixels": int(len(obs_values)),

        "FVCOM_RMSE": fvcom_rmse,

        "SA_Unet_RMSE": model_rmse,

        "RMSE_improvement_percent": rmse_improvement,

        "FVCOM_MAE": fvcom_mae,

        "SA_Unet_MAE": model_mae,

        "MAE_improvement_percent": mae_improvement,

        "FVCOM_Bias": fvcom_bias,

        "SA_Unet_Bias": model_bias
    }

    print("\nExternal evaluation results:")

    print("-" * 55)

    print(f"Evaluation period: {START_DATE} to {END_DATE}")

    print(f"Total evaluation days: {len(predictions)}")

    print(f"Valid pixels: {len(obs_values)}")

    print("-" * 55)

    print(f"FVCOM RMSE: {fvcom_rmse:.4f} °C")

    print(f"SA-Unet RMSE: {model_rmse:.4f} °C")

    print(f"RMSE improvement: {rmse_improvement:.2f}%")

    print("-" * 55)

    print(f"FVCOM MAE: {fvcom_mae:.4f} °C")

    print(f"SA-Unet MAE: {model_mae:.4f} °C")

    print(f"MAE improvement: {mae_improvement:.2f}%")

    print("-" * 55)

    print(f"FVCOM Bias: {fvcom_bias:.4f} °C")

    print(f"SA-Unet Bias: {model_bias:.4f} °C")

    print("-" * 55)

    return results


# ============================================================
# 10. Daily predictions and daily metrics
# ============================================================

def save_daily_results(
    predictions,
    observations,
    fvcom_sst,
    valid_mask,
    dates,
    output_dir
):

    print("\n" + "=" * 70)
    print("STEP 6: Saving daily prediction results")
    print("=" * 70)

    # --------------------------------------------------------
    # Daily SST fields
    # --------------------------------------------------------

    np.save(
        os.path.join(
            output_dir,
            "SA-Unet-GFS_predictions.npy"
        ),
        predictions
    )

    np.save(
        os.path.join(
            output_dir,
            "SA-Unet-GFS_observations.npy"
        ),
        observations
    )

    np.save(
        os.path.join(
            output_dir,
            "SA-Unet-GFS_fvcom.npy"
        ),
        fvcom_sst
    )

    np.save(
        os.path.join(
            output_dir,
            "SA-Unet-GFS_mask.npy"
        ),
        valid_mask.astype(np.uint8)
    )

    # --------------------------------------------------------
    # Daily metrics
    # --------------------------------------------------------

    daily_records = []

    for i, date in enumerate(dates):

        valid = (
            valid_mask[i]
            & np.isfinite(predictions[i])
            & np.isfinite(observations[i])
            & np.isfinite(fvcom_sst[i])
        )

        if not np.any(valid):

            continue

        obs = observations[i][valid]

        pred = predictions[i][valid]

        fvcom = fvcom_sst[i][valid]

        err_model = pred - obs

        err_fvcom = fvcom - obs

        daily_records.append({

            "Date": date.strftime("%Y-%m-%d"),

            "Valid_pixels": int(np.sum(valid)),

            "FVCOM_RMSE": np.sqrt(
                np.mean(err_fvcom ** 2)
            ),

            "SA_Unet_RMSE": np.sqrt(
                np.mean(err_model ** 2)
            ),

            "FVCOM_MAE": np.mean(
                np.abs(err_fvcom)
            ),

            "SA_Unet_MAE": np.mean(
                np.abs(err_model)
            ),

            "FVCOM_Bias": np.mean(err_fvcom),

            "SA_Unet_Bias": np.mean(err_model)

        })

    daily_df = pd.DataFrame(
        daily_records
    )

    daily_df.to_csv(
        os.path.join(
            output_dir,
            "SA-Unet-GFS-daily_metrics.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    print("Daily prediction arrays saved.")

    print("Daily metrics CSV saved.")

    print("Prediction shape:", predictions.shape)

    print("Observation shape:", observations.shape)

    print("FVCOM shape:", fvcom_sst.shape)

    return daily_df


# ============================================================
# 11. Spatial statistics
# ============================================================

def compute_spatial_statistics(
    predictions,
    observations,
    fvcom_sst,
    valid_mask
):

    print("\n" + "=" * 70)
    print("STEP 7: Computing spatial statistics")
    print("=" * 70)

    sum_sq_model = np.zeros(
        predictions.shape[1:],
        dtype=np.float64
    )

    sum_sq_fvcom = np.zeros_like(
        sum_sq_model
    )

    sum_err_model = np.zeros_like(
        sum_sq_model
    )

    sum_err_fvcom = np.zeros_like(
        sum_sq_model
    )

    count = np.zeros_like(
        sum_sq_model
    )

    for i in range(len(predictions)):

        valid = (
            valid_mask[i]
            & np.isfinite(predictions[i])
            & np.isfinite(observations[i])
            & np.isfinite(fvcom_sst[i])
        )

        if not np.any(valid):

            continue

        diff_model = (
            predictions[i] - observations[i]
        )

        diff_fvcom = (
            fvcom_sst[i] - observations[i]
        )

        sum_sq_model[valid] += (
            diff_model[valid] ** 2
        )

        sum_sq_fvcom[valid] += (
            diff_fvcom[valid] ** 2
        )

        sum_err_model[valid] += (
            diff_model[valid]
        )

        sum_err_fvcom[valid] += (
            diff_fvcom[valid]
        )

        count[valid] += 1

    rmse_model = np.full_like(
        sum_sq_model,
        np.nan
    )

    rmse_fvcom = np.full_like(
        sum_sq_fvcom,
        np.nan
    )

    bias_model = np.full_like(
        sum_err_model,
        np.nan
    )

    bias_fvcom = np.full_like(
        sum_err_fvcom,
        np.nan
    )

    has_data = count > 0

    rmse_model[has_data] = np.sqrt(
        sum_sq_model[has_data] / count[has_data]
    )

    rmse_fvcom[has_data] = np.sqrt(
        sum_sq_fvcom[has_data] / count[has_data]
    )

    bias_model[has_data] = (
        sum_err_model[has_data] / count[has_data]
    )

    bias_fvcom[has_data] = (
        sum_err_fvcom[has_data] / count[has_data]
    )

    improvement = (
        rmse_fvcom - rmse_model
    )

    improvement_pct = np.full_like(
        improvement,
        np.nan
    )

    valid_improvement = (
        has_data
        & (rmse_fvcom > 0)
    )

    improvement_pct[valid_improvement] = (
        improvement[valid_improvement]
        / rmse_fvcom[valid_improvement]
        * 100
    )

    spatial_count = count.astype(
        np.int16
    )

    return (
        rmse_model,
        rmse_fvcom,
        improvement,
        improvement_pct,
        bias_model,
        bias_fvcom,
        spatial_count
    )


# ============================================================
# 12. Mean SST fields
# ============================================================

def calculate_mean_sst_fields(
    predictions,
    observations,
    fvcom_sst
):

    mean_prediction = np.nanmean(
        predictions,
        axis=0
    )

    mean_observation = np.nanmean(
        observations,
        axis=0
    )

    mean_fvcom = np.nanmean(
        fvcom_sst,
        axis=0
    )

    return (
        mean_prediction,
        mean_observation,
        mean_fvcom
    )


# ============================================================
# 13. Plotting utilities
# ============================================================

def draw_map(
    data,
    lon,
    lat,
    title,
    colorbar_label,
    save_path,
    cmap="turbo",
    vmin=None,
    vmax=None
):

    lon_grid, lat_grid = np.meshgrid(
        lon,
        lat
    )

    fig = plt.figure(
        figsize=(8, 6)
    )

    ax = fig.add_axes(
        [0.08, 0.14, 0.75, 0.78],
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

    ax.set_xticks(
        xticks,
        crs=ccrs.PlateCarree()
    )

    ax.set_yticks(
        yticks,
        crs=ccrs.PlateCarree()
    )

    ax.set_xticklabels(
        [f"{x}E" for x in xticks],
        fontsize=12
    )

    ax.set_yticklabels(
        [f"{y}N" for y in yticks],
        fontsize=12
    )

    ax.set_title(
        title,
        fontsize=16,
        fontweight="bold",
        pad=10
    )

    pos = ax.get_position()

    cax = fig.add_axes(
        [
            pos.x1 + 0.015,
            pos.y0,
            0.025,
            pos.height
        ]
    )

    cbar = fig.colorbar(
        im,
        cax=cax
    )

    cbar.set_label(
        colorbar_label,
        fontsize=13
    )

    cbar.ax.tick_params(
        labelsize=11
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.05
    )

    plt.close(fig)

    print("Figure saved:", save_path)


# ============================================================
# 14. Plot spatial RMSE comparison
# ============================================================

def plot_rmse_comparison(
    rmse_model,
    rmse_fvcom,
    lon,
    lat,
    output_dir
):

    global_vmax = max(
        np.nanmax(rmse_model),
        np.nanmax(rmse_fvcom)
    )

    draw_map(
        rmse_fvcom,
        lon,
        lat,
        "FVCOM RMSE",
        "RMSE (°C)",
        os.path.join(
            output_dir,
            "SA-Unet-GFS-FVCOM-RMSE.png"
        ),
        cmap="turbo",
        vmin=0,
        vmax=global_vmax
    )

    draw_map(
        rmse_model,
        lon,
        lat,
        "SA-Unet-FVCOM RMSE",
        "RMSE (°C)",
        os.path.join(
            output_dir,
            "SA-Unet-GFS-model-RMSE.png"
        ),
        cmap="turbo",
        vmin=0,
        vmax=global_vmax
    )


# ============================================================
# 15. Plot spatial Bias comparison
# ============================================================

def plot_bias_comparison(
    bias_model,
    bias_fvcom,
    lon,
    lat,
    output_dir
):

    vmax = max(
        np.nanmax(np.abs(bias_model)),
        np.nanmax(np.abs(bias_fvcom))
    )

    draw_map(
        bias_fvcom,
        lon,
        lat,
        "FVCOM Bias",
        "Bias (°C)",
        os.path.join(
            output_dir,
            "SA-Unet-GFS-FVCOM-Bias.png"
        ),
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax
    )

    draw_map(
        bias_model,
        lon,
        lat,
        "SA-Unet-FVCOM Bias",
        "Bias (°C)",
        os.path.join(
            output_dir,
            "SA-Unet-GFS-model-Bias.png"
        ),
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax
    )


# ============================================================
# 16. Plot mean SST comparison
# ============================================================

def plot_mean_sst_comparison(
    mean_prediction,
    mean_observation,
    mean_fvcom,
    lon,
    lat,
    output_dir
):

    vmin = min(
        np.nanmin(mean_prediction),
        np.nanmin(mean_observation),
        np.nanmin(mean_fvcom)
    )

    vmax = max(
        np.nanmax(mean_prediction),
        np.nanmax(mean_observation),
        np.nanmax(mean_fvcom)
    )

    draw_map(
        mean_observation,
        lon,
        lat,
        "OSTIA Mean SST",
        "SST (°C)",
        os.path.join(
            output_dir,
            "SA-Unet-GFS-OSTIA-mean-SST.png"
        ),
        cmap="turbo",
        vmin=vmin,
        vmax=vmax
    )

    draw_map(
        mean_fvcom,
        lon,
        lat,
        "FVCOM Mean SST",
        "SST (°C)",
        os.path.join(
            output_dir,
            "SA-Unet-GFS-FVCOM-mean-SST.png"
        ),
        cmap="turbo",
        vmin=vmin,
        vmax=vmax
    )

    draw_map(
        mean_prediction,
        lon,
        lat,
        "SA-Unet-FVCOM Mean SST",
        "SST (°C)",
        os.path.join(
            output_dir,
            "SA-Unet-GFS-model-mean-SST.png"
        ),
        cmap="turbo",
        vmin=vmin,
        vmax=vmax
    )


# ============================================================
# 17. Save spatial statistics
# ============================================================

def save_spatial_statistics(
    results,
    output_dir
):

    names = [
        "rmse_model",
        "rmse_fvcom",
        "improvement",
        "improvement_pct",
        "bias_model",
        "bias_fvcom",
        "count"
    ]

    for name, arr in zip(
        names,
        results
    ):

        np.save(
            os.path.join(
                output_dir,
                f"SA-Unet-GFS-spatial-{name}.npy"
            ),
            arr
        )

    print("Spatial statistics saved.")


# ============================================================
# 18. Main
# ============================================================

def main():

    set_seed(46)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    print("\n" + "=" * 75)

    print("SA-Unet-FVCOM GFS EXTERNAL EVALUATION")

    print("=" * 75)

    print("Evaluation period:", START_DATE, "to", END_DATE)

    print("Expected evaluation days:", EXPECTED_DAYS)

    print("Device:", DEVICE)

    print("ERA5 file:", ERA5_MAT_PATH)

    print("GFS file:", GFS_MAT_PATH)

    print("Model:", MODEL_PATH)

    print("Output:", OUTPUT_DIR)

    print(
        "\nThe GFS input file already contains the complete "
        "evaluation period."
    )

    print("No temporal slicing will be applied.")

    # --------------------------------------------------------
    # STEP 1: ERA5 normalization
    # --------------------------------------------------------

    (
        means_X,
        stds_X,
        Y_mean,
        Y_std,
        lon_era5,
        lat_era5
    ) = calculate_era5_normalization(
        ERA5_MAT_PATH
    )

    # --------------------------------------------------------
    # STEP 2: GFS data
    # --------------------------------------------------------

    (
        X,
        Y,
        X_raw,
        Y_raw,
        mask,
        lon,
        lat,
        dates
    ) = load_gfs_data(
        GFS_MAT_PATH,
        means_X,
        stds_X,
        Y_mean,
        Y_std
    )

    # Coordinate consistency check
    if (
        len(lon) != len(lon_era5)
        or len(lat) != len(lat_era5)
        or not np.allclose(lon, lon_era5, atol=1e-4)
        or not np.allclose(lat, lat_era5, atol=1e-4)
    ):

        raise ValueError(
            "GFS and ERA5 coordinate grids do not match. "
            "Please check interpolation and grid alignment."
        )

    # --------------------------------------------------------
    # Save normalization parameters
    # --------------------------------------------------------

    np.savez(
        os.path.join(
            OUTPUT_DIR,
            "SA-Unet-ERA5-normalization-parameters.npz"
        ),
        means_X=means_X,
        stds_X=stds_X,
        Y_mean=Y_mean,
        Y_std=Y_std
    )

    # --------------------------------------------------------
    # STEP 3: Load model
    # --------------------------------------------------------

    model = load_model(
        MODEL_PATH,
        DEVICE
    )

    # --------------------------------------------------------
    # STEP 4: Inference
    # --------------------------------------------------------

    (
        predictions,
        observations,
        fvcom_sst,
        valid_mask
    ) = run_inference(
        model=model,
        X=X,
        Y=Y,
        X_raw=X_raw,
        Y_raw=Y_raw,
        mask=mask,
        dates=dates,
        means_X=means_X,
        stds_X=stds_X,
        Y_mean=Y_mean,
        Y_std=Y_std,
        device=DEVICE
    )

    # --------------------------------------------------------
    # STEP 5: Overall metrics
    # --------------------------------------------------------

    metrics = calculate_metrics(
        predictions,
        observations,
        fvcom_sst,
        valid_mask
    )

    metrics_df = pd.DataFrame(
        [metrics]
    )

    metrics_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "SA-Unet-GFS-evaluation_metrics.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # STEP 6: Save daily results
    # --------------------------------------------------------

    daily_df = save_daily_results(
        predictions,
        observations,
        fvcom_sst,
        valid_mask,
        dates,
        OUTPUT_DIR
    )

    # --------------------------------------------------------
    # STEP 7: Spatial statistics
    # --------------------------------------------------------

    spatial_results = compute_spatial_statistics(
        predictions,
        observations,
        fvcom_sst,
        valid_mask
    )

    (
        rmse_model,
        rmse_fvcom,
        improvement,
        improvement_pct,
        bias_model,
        bias_fvcom,
        spatial_count
    ) = spatial_results

    save_spatial_statistics(
        spatial_results,
        OUTPUT_DIR
    )

    # --------------------------------------------------------
    # STEP 8: Mean SST fields
    # --------------------------------------------------------

    (
        mean_prediction,
        mean_observation,
        mean_fvcom
    ) = calculate_mean_sst_fields(
        predictions,
        observations,
        fvcom_sst
    )

    np.save(
        os.path.join(
            OUTPUT_DIR,
            "SA-Unet-GFS-mean-prediction.npy"
        ),
        mean_prediction
    )

    np.save(
        os.path.join(
            OUTPUT_DIR,
            "SA-Unet-GFS-mean-observation.npy"
        ),
        mean_observation
    )

    np.save(
        os.path.join(
            OUTPUT_DIR,
            "SA-Unet-GFS-mean-fvcom.npy"
        ),
        mean_fvcom
    )

    # --------------------------------------------------------
    # STEP 9: Plot RMSE maps
    # --------------------------------------------------------

    plot_rmse_comparison(
        rmse_model,
        rmse_fvcom,
        lon,
        lat,
        OUTPUT_DIR
    )

    # --------------------------------------------------------
    # STEP 10: Plot Bias maps
    # --------------------------------------------------------

    plot_bias_comparison(
        bias_model,
        bias_fvcom,
        lon,
        lat,
        OUTPUT_DIR
    )

    # --------------------------------------------------------
    # STEP 11: Plot mean SST maps
    # --------------------------------------------------------

    plot_mean_sst_comparison(
        mean_prediction,
        mean_observation,
        mean_fvcom,
        lon,
        lat,
        OUTPUT_DIR
    )

    # --------------------------------------------------------
    # STEP 12: Save evaluation dates
    # --------------------------------------------------------

    pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d")
    }).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "SA-Unet-GFS-evaluation-dates.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Finish
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("SA-Unet-FVCOM GFS EXTERNAL EVALUATION COMPLETED")

    print("=" * 75)

    print("Evaluation samples:", len(dates))

    print("Evaluation period:", START_DATE, "to", END_DATE)

    print("Output directory:", OUTPUT_DIR)

    print("\nMain output files:")

    print("1. SA-Unet-GFS-evaluation_metrics.csv")

    print("2. SA-Unet-GFS-daily_metrics.csv")

    print("3. SA-Unet-GFS_predictions.npy")

    print("4. SA-Unet-GFS_observations.npy")

    print("5. SA-Unet-GFS_fvcom.npy")

    print("6. SA-Unet-GFS_mask.npy")

    print("7. Spatial RMSE and Bias maps")

    print("8. Mean SST comparison maps")

    print("\nNo model retraining was performed.")

    print(
        f"All {len(dates)} samples in the input GFS MAT file "
        "were used for external evaluation."
    )

    print("No temporal slicing was applied.")

    print("=" * 75)

    # Release memory
    del X, Y, X_raw, Y_raw
    del predictions, observations, fvcom_sst
    del model

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()


if __name__ == "__main__":

    main()
