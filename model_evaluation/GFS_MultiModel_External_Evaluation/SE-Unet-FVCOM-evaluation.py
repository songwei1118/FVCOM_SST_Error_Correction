import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import random
import warnings

import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import cartopy.crs as ccrs
import cartopy.feature as cfeature

warnings.filterwarnings("ignore")


# ============================================================
# 1. GLOBAL CONFIGURATION
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"]
})

plt.rcParams["axes.unicode_minus"] = False


# ------------------------------------------------------------
# File paths
# ------------------------------------------------------------

ERA5_MAT_PATH = (
    r"D:\CNN\春季数据处理"
    r"\output_2010_2023_full_year_strict"
    r"\data_with_mask_2010_2023_full_year.mat"
)

# The input MAT file already contains the complete evaluation
# period from 2026-01-01 to 2026-06-30.
GFS_MAT_PATH = (
    r"D:\GFS sdp"
    r"\GFS_FVCOM_2026_0101_0630"
    r"\data_with_mask_GFS_2026_0101_0630.mat"
)

CHECKPOINT_PATH = (
    r"D:\CNN\SE_Unet模型"
    r"\results_UNet_SE_year_2010_2023"
    r"\best_resunet_model_seunet.pth"
)

OUTPUT_DIR = (
    r"D:\CNN"
    r"\SE-Unet-FVCOM-GFS-evaluation_2026_0101_0630"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ------------------------------------------------------------
# Evaluation period
# ------------------------------------------------------------

START_DATE = "2026-01-01"
END_DATE = "2026-06-30"

EXPECTED_DAYS = len(
    pd.date_range(
        START_DATE,
        END_DATE,
        freq="D"
    )
)

assert EXPECTED_DAYS == 181


# ------------------------------------------------------------
# Spatial dimensions
# ------------------------------------------------------------

HEIGHT = 200
WIDTH = 120

LON_MIN = 117
LON_MAX = 127

LAT_MIN = 35.5
LAT_MAX = 41.5


# ------------------------------------------------------------
# Model configuration
# Must match original SE-Unet training
# ------------------------------------------------------------

IN_CHANNELS = 10
OUT_CHANNELS = 1

BATCH_SIZE = 1
NUM_WORKERS = 0

SEED = 46


# ------------------------------------------------------------
# Input channel definitions
# ------------------------------------------------------------

INPUT_CHANNELS = [
    1, 2, 3, 4, 5,
    6, 7, 8, 9, 13
]

CHANNEL_NAMES = [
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

TARGET_CHANNEL = 0

FVCOM_CHANNEL_IN_MAT = 6
FVCOM_CHANNEL_IN_X = 5


# ------------------------------------------------------------
# ERA5 normalization calculation
# ------------------------------------------------------------

CHUNK_SIZE = 128


# ------------------------------------------------------------
# Device
# ------------------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. RANDOM SEED AND DEVICE
# ============================================================

def set_seed(seed=46):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print("Random seed:", seed)


def get_device():

    print("\nDevice:", DEVICE)

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

        print(
            "GPU memory:",
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

    return DEVICE


# ============================================================
# 3. MAT DATA LOADER
# ============================================================

def read_mat_data(file_path, description):

    print("\n" + "=" * 75)
    print("Loading:", description)
    print("=" * 75)

    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)

    with h5py.File(file_path, "r") as f:

        if "data" not in f:
            raise KeyError(
                f"'data' not found in {file_path}"
            )

        raw = f["data"][:]

    print("Original shape:", raw.shape)

    if raw.ndim != 4:
        raise ValueError(
            f"Expected 4 dimensions, got {raw.ndim}"
        )

    if raw.shape[:3] != (WIDTH, HEIGHT, 14):

        raise ValueError(
            "Unexpected MAT shape. "
            f"Expected (120, 200, 14, N), got {raw.shape}"
        )

    data = np.transpose(
        raw,
        (3, 2, 1, 0)
    ).astype(np.float32)

    del raw

    print("Transposed shape:", data.shape)

    return data


# ============================================================
# 4. ORIGINAL SE-UNET ERA5 NORMALIZATION
# ============================================================

def calculate_era5_normalization():

    print("\n" + "=" * 75)
    print("STAGE 1: RECALCULATE SE-UNET ERA5 NORMALIZATION")
    print("=" * 75)

    with h5py.File(ERA5_MAT_PATH, "r") as f:

        if "data" not in f:
            raise KeyError("ERA5 data dataset not found.")

        dset = f["data"]

        print("ERA5 original shape:", dset.shape)

        if dset.shape[:3] != (WIDTH, HEIGHT, 14):
            raise ValueError(
                f"Unexpected ERA5 shape: {dset.shape}"
            )

        n_samples = dset.shape[3]

        # ----------------------------------------------------
        # Step 1: Read OSTIA target
        # ----------------------------------------------------

        Y_raw = np.transpose(
            dset[:, :, TARGET_CHANNEL, :],
            (2, 1, 0)
        ).astype(np.float32)

        print("ERA5 Y shape:", Y_raw.shape)

        # ----------------------------------------------------
        # Step 2: Original valid OSTIA dates
        # ----------------------------------------------------

        valid_samples = np.any(
            np.isfinite(Y_raw),
            axis=(1, 2)
        )

        print(
            "Original samples:",
            n_samples
        )

        print(
            "Valid OSTIA samples:",
            int(valid_samples.sum())
        )

        # Target statistics:
        # all valid OSTIA pixels, before date filtering.
        valid_Y = Y_raw[np.isfinite(Y_raw)]

        if valid_Y.size == 0:
            raise ValueError("No valid ERA5 OSTIA pixels.")

        mean_Y = np.mean(
            valid_Y,
            dtype=np.float64
        )

        std_Y = np.std(
            valid_Y,
            dtype=np.float64
        )

        del Y_raw, valid_Y

        # ----------------------------------------------------
        # Step 3: Input statistics
        # Use valid OSTIA dates only.
        # ----------------------------------------------------

        means_X = np.zeros(
            IN_CHANNELS,
            dtype=np.float64
        )

        stds_X = np.zeros(
            IN_CHANNELS,
            dtype=np.float64
        )

        missing_counts = np.zeros(
            IN_CHANNELS,
            dtype=np.int64
        )

        total_counts = np.zeros(
            IN_CHANNELS,
            dtype=np.int64
        )

        for i, channel_index in enumerate(INPUT_CHANNELS):

            print(
                f"\nCalculating {CHANNEL_NAMES[i]}"
            )

            parts = []

            for start in range(
                0,
                n_samples,
                CHUNK_SIZE
            ):

                end = min(
                    start + CHUNK_SIZE,
                    n_samples
                )

                block = dset[
                    :,
                    :,
                    channel_index,
                    start:end
                ]

                block = np.transpose(
                    block,
                    (2, 1, 0)
                )

                local_valid = valid_samples[start:end]

                if np.any(local_valid):

                    selected = block[local_valid]

                    parts.append(
                        selected.reshape(-1)
                    )

            if not parts:
                raise ValueError(
                    f"No valid samples for {CHANNEL_NAMES[i]}"
                )

            values = np.concatenate(parts)

            valid_values = values[
                np.isfinite(values)
            ]

            if valid_values.size == 0:
                raise ValueError(
                    f"No finite values for {CHANNEL_NAMES[i]}"
                )

            means_X[i] = np.mean(
                valid_values,
                dtype=np.float64
            )

            stds_X[i] = np.std(
                valid_values,
                dtype=np.float64
            )

            missing_counts[i] = (
                values.size - valid_values.size
            )

            total_counts[i] = values.size

            print(
                f"Mean: {means_X[i]:.12f}"
            )

            print(
                f"Std : {stds_X[i]:.12f}"
            )

            print(
                f"Missing ratio: "
                f"{missing_counts[i] / total_counts[i] * 100:.6f}%"
            )

            if (
                not np.isfinite(stds_X[i])
                or stds_X[i] <= 0
            ):
                raise ValueError(
                    f"Invalid std for {CHANNEL_NAMES[i]}"
                )

            del parts, values, valid_values

    if (
        not np.isfinite(std_Y)
        or std_Y <= 0
    ):
        raise ValueError("Invalid OSTIA target std.")

    means_X = means_X.astype(np.float32)
    stds_X = stds_X.astype(np.float32)

    mean_Y = float(mean_Y)
    std_Y = float(std_Y)

    # --------------------------------------------------------
    # Step 4: Save parameters
    # --------------------------------------------------------

    parameter_path = os.path.join(
        OUTPUT_DIR,
        "SE-Unet-ERA5-normalization-parameters.npz"
    )

    np.savez(
        parameter_path,

        means_X=means_X,

        stds_X=stds_X,

        mean_Y=np.float32(mean_Y),

        std_Y=np.float32(std_Y),

        channel_names=np.asarray(CHANNEL_NAMES),

        input_channels=np.asarray(INPUT_CHANNELS),

        original_sample_count=n_samples,

        valid_sample_count=int(valid_samples.sum()),

        missing_counts_X=missing_counts,

        total_counts_X=total_counts
    )

    print("\nERA5 normalization saved:")
    print(parameter_path)

    # --------------------------------------------------------
    # Step 5: Print parameters
    # --------------------------------------------------------

    print("\nERA5 INPUT MEANS:")

    for name, value in zip(CHANNEL_NAMES, means_X):
        print(f"{name:20s}: {value:.12f}")

    print("\nERA5 INPUT STDS:")

    for name, value in zip(CHANNEL_NAMES, stds_X):
        print(f"{name:20s}: {value:.12f}")

    print("\nOSTIA mean:", mean_Y)
    print("OSTIA std :", std_Y)

    # --------------------------------------------------------
    # Step 6: Save report
    # --------------------------------------------------------

    report_path = os.path.join(
        OUTPUT_DIR,
        "SE-Unet-ERA5-normalization-report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write("SE-Unet ERA5 normalization report\n\n")

        for i, name in enumerate(CHANNEL_NAMES):

            f.write(
                f"{name}: "
                f"mean={means_X[i]:.12f}, "
                f"std={stds_X[i]:.12f}\n"
            )

        f.write(f"\nOSTIA mean={mean_Y:.12f}\n")
        f.write(f"OSTIA std={std_Y:.12f}\n")

        f.write(f"\nOriginal samples={n_samples}\n")

        f.write(
            f"Valid samples={int(valid_samples.sum())}\n"
        )

    return {
        "means_X": means_X,
        "stds_X": stds_X,
        "mean_Y": mean_Y,
        "std_Y": std_Y
    }


# ============================================================
# 5. LOAD SAVED ERA5 NORMALIZATION
# ============================================================

def load_era5_normalization():

    path = os.path.join(
        OUTPUT_DIR,
        "SE-Unet-ERA5-normalization-parameters.npz"
    )

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with np.load(path) as params:

        means_X = params["means_X"].astype(np.float32)
        stds_X = params["stds_X"].astype(np.float32)

        mean_Y = float(params["mean_Y"])
        std_Y = float(params["std_Y"])

    if means_X.shape != (IN_CHANNELS,):
        raise ValueError("Invalid means_X shape.")

    if stds_X.shape != (IN_CHANNELS,):
        raise ValueError("Invalid stds_X shape.")

    if (
        not np.all(np.isfinite(means_X))
        or not np.all(np.isfinite(stds_X))
        or np.any(stds_X <= 0)
    ):
        raise ValueError("Invalid ERA5 normalization parameters.")

    print("\nSaved SE-Unet ERA5 parameters loaded.")

    return {
        "means_X": means_X,
        "stds_X": stds_X,
        "mean_Y": mean_Y,
        "std_Y": std_Y
    }


# ============================================================
# 6. GFS INPUT DISTRIBUTION DIAGNOSTICS
# ============================================================

def print_gfs_diagnostics(X_raw, X_norm, params):

    print("\n" + "=" * 75)
    print("GFS INPUT DISTRIBUTION DIAGNOSTICS")
    print("=" * 75)

    for i, name in enumerate(CHANNEL_NAMES):

        raw = X_raw[:, i]

        norm = X_norm[:, i]

        valid_raw = raw[np.isfinite(raw)]

        valid_norm = norm[np.isfinite(norm)]

        print(f"\n{name}")

        if valid_raw.size == 0:
            print("No valid values.")
            continue

        print(
            f"GFS raw mean: {np.mean(valid_raw):.6f}"
        )

        print(
            f"GFS raw std : {np.std(valid_raw):.6f}"
        )

        print(
            "GFS P01/P50/P99:",
            np.percentile(
                valid_raw,
                [1, 50, 99]
            )
        )

        print(
            f"ERA5 mean: {params['means_X'][i]:.6f}"
        )

        print(
            f"ERA5 std : {params['stds_X'][i]:.6f}"
        )

        print(
            f"Normalized mean: {np.mean(valid_norm):.6f}"
        )

        print(
            f"Normalized std : {np.std(valid_norm):.6f}"
        )

        print(
            f"Missing ratio: "
            f"{np.mean(~np.isfinite(raw)) * 100:.6f}%"
        )


# ============================================================
# 7. LOAD GFS DATA AND NORMALIZE
# ============================================================

def load_gfs_data(params):

    print("\n" + "=" * 75)
    print("STAGE 2: LOAD GFS DATA (NO TEMPORAL SLICING)")
    print("=" * 75)

    data = read_mat_data(
        GFS_MAT_PATH,
        "GFS-driven FVCOM data"
    )

    # --------------------------------------------------------
    # Validate sample count
    # --------------------------------------------------------

    total_samples = data.shape[0]

    print("\nGFS MAT file:")
    print(GFS_MAT_PATH)

    print("Actual MAT samples:", total_samples)
    print("Expected samples:", EXPECTED_DAYS)

    if total_samples != EXPECTED_DAYS:
        raise ValueError(
            f"The GFS MAT file contains {total_samples} samples, "
            f"but {EXPECTED_DAYS} samples are expected for "
            f"{START_DATE} to {END_DATE}. "
            "Please check the MAT file and its time coverage."
        )

    # --------------------------------------------------------
    # Assign evaluation dates
    # --------------------------------------------------------

    # The input MAT file already contains the requested period.
    # All samples are used directly, without temporal slicing.
    dates = pd.date_range(
        START_DATE,
        END_DATE,
        freq="D"
    )

    if len(dates) != total_samples:
        raise RuntimeError(
            f"Date count ({len(dates)}) does not match "
            f"the MAT sample count ({total_samples})."
        )

    print("\nEvaluation period:")
    print("Start:", dates[0].date())
    print("End  :", dates[-1].date())
    print("Number of days:", len(dates))
    print("Temporal slicing: NOT applied")
    print("All MAT samples will be used.")

    # --------------------------------------------------------
    # Coordinates
    # --------------------------------------------------------

    # The transposed data layout is:
    # (N, 14, 200, 120)
    #
    # Longitude is along the 200-point dimension.
    # Latitude is along the 120-point dimension.

    lon = data[0, 10, :, 0].astype(np.float64)
    lat = data[0, 11, 0, :].astype(np.float64)

    print(
        f"\nLongitude: {np.nanmin(lon):.4f} "
        f"to {np.nanmax(lon):.4f}"
    )

    print(
        f"Latitude: {np.nanmin(lat):.4f} "
        f"to {np.nanmax(lat):.4f}"
    )

    # Time-channel values are displayed only for diagnostics.
    # They are not used to select or assign evaluation dates.
    time_raw = data[:, 12, 0, 0].astype(np.float64)

    print("\nMAT time-channel diagnostics:")
    print("First 10 values:", time_raw[:10])
    print("Last 10 values :", time_raw[-10:])

    if len(time_raw) > 1:
        print(
            "Unique time differences:",
            np.unique(np.diff(time_raw))
        )

    # --------------------------------------------------------
    # Extract input data
    # --------------------------------------------------------

    X_raw = data[
        :,
        INPUT_CHANNELS,
        :,
        :
    ].copy()

    # Original FVCOM SST, retained in physical units.
    fvcom_raw = data[
        :,
        FVCOM_CHANNEL_IN_MAT,
        :,
        :
    ].copy()

    # Original OSTIA observations.
    Y_raw = data[
        :,
        TARGET_CHANNEL,
        :,
        :
    ].copy()

    del data

    print("\nRaw data shapes:")
    print("X_raw:", X_raw.shape)
    print("FVCOM:", fvcom_raw.shape)
    print("OSTIA:", Y_raw.shape)

    # --------------------------------------------------------
    # Common evaluation mask
    # --------------------------------------------------------

    mask = (
        np.isfinite(Y_raw)
        &
        np.isfinite(fvcom_raw)
    )

    print(
        "\nCommon valid ratio:",
        f"{np.mean(mask) * 100:.4f}%"
    )

    print(
        "Common valid grid cells:",
        int(mask.sum())
    )

    # --------------------------------------------------------
    # Normalize GFS inputs with ERA5 statistics
    # --------------------------------------------------------

    means = params["means_X"].reshape(
        1, IN_CHANNELS, 1, 1
    )

    stds = params["stds_X"].reshape(
        1, IN_CHANNELS, 1, 1
    )

    # Same mean-filling principle as original training.
    X_filled = np.where(
        np.isfinite(X_raw),
        X_raw,
        means
    )

    X_norm = (
        X_filled - means
    ) / (
        stds + 1e-8
    )

    X_norm = X_norm.astype(np.float32)

    # --------------------------------------------------------
    # Normalize OSTIA target
    # --------------------------------------------------------

    mean_Y = params["mean_Y"]
    std_Y = params["std_Y"]

    Y_filled = np.where(
        np.isfinite(Y_raw),
        Y_raw,
        mean_Y
    )

    Y_norm = (
        Y_filled - mean_Y
    ) / (
        std_Y + 1e-8
    )

    Y_norm = Y_norm.astype(np.float32)

    # --------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------

    print_gfs_diagnostics(
        X_raw,
        X_norm,
        params
    )

    print("\nNormalized data shapes:")
    print("X:", X_norm.shape)
    print("Y:", Y_norm.shape)

    print("\nEvaluation dates:")
    print("Start:", dates[0])
    print("End:", dates[-1])
    print("Days:", len(dates))

    return {
        "X": X_norm,
        "Y": Y_norm,
        "Y_raw": Y_raw,
        "fvcom_raw": fvcom_raw,
        "mask": mask,
        "lon": lon,
        "lat": lat,
        "time": dates
    }


# ============================================================
# 8. DATASET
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
            torch.from_numpy(self.X[idx]),
            torch.from_numpy(self.Y[idx]),
            torch.from_numpy(self.mask[idx])
        )


# ============================================================
# 9. ORIGINAL SE-UNET ARCHITECTURE
# ============================================================

class SEBlock(nn.Module):

    def __init__(self, channels, reduction=16):

        super().__init__()

        mid = max(1, channels // reduction)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(

            nn.Conv2d(
                channels,
                mid,
                kernel_size=1,
                bias=False
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                mid,
                channels,
                kernel_size=1,
                bias=False
            ),

            nn.Sigmoid()
        )

    def forward(self, x):

        weight = self.avg_pool(x)

        weight = self.fc(weight)

        return x * weight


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

        self.se = SEBlock(out_channels)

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

        out = self.se(out)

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

    def _pad_and_concat(self, upsampled, bypass):

        diffY = bypass.size(2) - upsampled.size(2)

        diffX = bypass.size(3) - upsampled.size(3)

        upsampled = F.pad(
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

    def forward(self, x):

        e1 = self.enc1(x)

        e2 = self.enc2(self.pool(e1))

        e3 = self.enc3(self.pool(e2))

        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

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


# ============================================================
# 10. LOAD ORIGINAL SE-UNET CHECKPOINT
# ============================================================

def load_trained_model(device):

    print("\n" + "=" * 75)
    print("STAGE 3: LOAD ORIGINAL SE-UNET CHECKPOINT")
    print("=" * 75)

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(CHECKPOINT_PATH)

    model = ResUNet(
        in_channels=IN_CHANNELS,
        out_channels=OUT_CHANNELS
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):

        state_dict = checkpoint["model_state_dict"]

    else:

        state_dict = checkpoint

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model = model.to(device)

    model.eval()

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
    )

    print("Checkpoint loaded successfully.")

    print("Architecture: Original SE-Unet")

    print("Input channels:", IN_CHANNELS)

    print("Output channels:", OUT_CHANNELS)

    print("Parameters:", f"{parameter_count:,}")

    print("Checkpoint:", CHECKPOINT_PATH)

    print("Device:", device)

    return model


# ============================================================
# 11. DAILY INFERENCE
# ============================================================

def run_daily_inference(model, data, device):

    print("\n" + "=" * 75)
    print("STAGE 4: RUN GFS DAILY INFERENCE")
    print("=" * 75)

    dataset = OceanDataset(
        data["X"],
        data["Y"],
        data["mask"].astype(np.float32)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    predictions_norm = []

    model.eval()

    with torch.no_grad():

        for x, _, _ in tqdm(
            loader,
            desc="SE-Unet GFS inference"
        ):

            x = x.to(device)

            pred = model(x)

            if pred.ndim == 4 and pred.shape[1] == 1:

                pred = pred.squeeze(1)

            predictions_norm.append(
                pred.cpu().numpy()
            )

    predictions_norm = np.concatenate(
        predictions_norm,
        axis=0
    ).astype(np.float32)

    print("\nInference completed.")

    print(
        "Prediction shape:",
        predictions_norm.shape
    )

    print(
        "Normalized prediction min/max:",
        np.nanmin(predictions_norm),
        np.nanmax(predictions_norm)
    )

    print(
        "Normalized prediction mean/std:",
        np.nanmean(predictions_norm),
        np.nanstd(predictions_norm)
    )

    return predictions_norm


# ============================================================
# 12. RECOVER PHYSICAL SST
# ============================================================

def recover_physical_fields(
    predictions_norm,
    data,
    params
):

    print("\n" + "=" * 75)
    print("STAGE 5: RECOVER SST IN DEGREES CELSIUS")
    print("=" * 75)

    # Recover SE-Unet predictions.
    predictions = (
        predictions_norm * params["std_Y"]
        + params["mean_Y"]
    )

    # Original OSTIA SST.
    observations = data["Y_raw"].copy()

    # Original FVCOM SST.
    fvcom = data["fvcom_raw"].copy()

    # Common evaluation mask.
    mask = data["mask"].astype(bool)

    common_valid = (
        mask
        & np.isfinite(predictions)
        & np.isfinite(observations)
        & np.isfinite(fvcom)
    )

    predictions = predictions.astype(np.float32)

    predictions[~common_valid] = np.nan

    observations[~common_valid] = np.nan

    fvcom[~common_valid] = np.nan

    print(
        "Prediction min/max:",
        np.nanmin(predictions),
        np.nanmax(predictions)
    )

    print(
        "Observation min/max:",
        np.nanmin(observations),
        np.nanmax(observations)
    )

    print(
        "FVCOM min/max:",
        np.nanmin(fvcom),
        np.nanmax(fvcom)
    )

    print(
        "Common valid ratio:",
        np.mean(common_valid) * 100,
        "%"
    )

    return (
        predictions,
        observations,
        fvcom,
        common_valid
    )


# ============================================================
# 13. METRIC CALCULATION
# ============================================================

def calculate_metrics(pred, obs):

    error = pred - obs

    return {

        "RMSE": float(
            np.sqrt(np.mean(error ** 2))
        ),

        "MAE": float(
            np.mean(np.abs(error))
        ),

        "Bias": float(
            np.mean(error)
        )
    }


def evaluate_overall(
    predictions,
    observations,
    fvcom,
    mask
):

    print("\n" + "=" * 75)
    print("STAGE 6: OVERALL EVALUATION")
    print("=" * 75)

    valid = (
        mask
        & np.isfinite(predictions)
        & np.isfinite(observations)
        & np.isfinite(fvcom)
    )

    if not np.any(valid):
        raise ValueError("No valid evaluation samples.")

    model_metrics = calculate_metrics(
        predictions[valid],
        observations[valid]
    )

    fvcom_metrics = calculate_metrics(
        fvcom[valid],
        observations[valid]
    )

    rmse_improvement = (
        (
            fvcom_metrics["RMSE"]
            - model_metrics["RMSE"]
        )
        / (fvcom_metrics["RMSE"] + 1e-8)
        * 100
    )

    mae_improvement = (
        (
            fvcom_metrics["MAE"]
            - model_metrics["MAE"]
        )
        / (fvcom_metrics["MAE"] + 1e-8)
        * 100
    )

    results = {

        "evaluation_start": START_DATE,

        "evaluation_end": END_DATE,

        "evaluation_days": EXPECTED_DAYS,

        "valid_grid_cells": int(valid.sum()),

        "FVCOM_RMSE": fvcom_metrics["RMSE"],

        "FVCOM_MAE": fvcom_metrics["MAE"],

        "FVCOM_Bias": fvcom_metrics["Bias"],

        "SE_Unet_RMSE": model_metrics["RMSE"],

        "SE_Unet_MAE": model_metrics["MAE"],

        "SE_Unet_Bias": model_metrics["Bias"],

        "RMSE_improvement_percent": float(rmse_improvement),

        "MAE_improvement_percent": float(mae_improvement)
    }

    print("\nFVCOM metrics:", fvcom_metrics)

    print("\nSE-Unet metrics:", model_metrics)

    print(
        f"\nRMSE improvement: {rmse_improvement:.2f}%"
    )

    print(
        f"MAE improvement: {mae_improvement:.2f}%"
    )

    print(
        "Valid grid cells:",
        valid.sum()
    )

    return results


# ============================================================
# 14. DAILY AND MONTHLY EVALUATION
# ============================================================

def evaluate_daily_monthly(
    predictions,
    observations,
    fvcom,
    mask,
    dates
):

    print("\nCalculating daily and monthly metrics...")

    daily_records = []

    for i, date in enumerate(dates):

        valid = (
            mask[i]
            & np.isfinite(predictions[i])
            & np.isfinite(observations[i])
            & np.isfinite(fvcom[i])
        )

        if not np.any(valid):

            daily_records.append({

                "date": str(date.date()),

                "valid_pixels": 0,

                "FVCOM_RMSE": np.nan,

                "SE_Unet_RMSE": np.nan,

                "FVCOM_MAE": np.nan,

                "SE_Unet_MAE": np.nan,

                "FVCOM_Bias": np.nan,

                "SE_Unet_Bias": np.nan

            })

            continue

        fm = calculate_metrics(
            fvcom[i][valid],
            observations[i][valid]
        )

        mm = calculate_metrics(
            predictions[i][valid],
            observations[i][valid]
        )

        daily_records.append({

            "date": str(date.date()),

            "valid_pixels": int(valid.sum()),

            "FVCOM_RMSE": fm["RMSE"],

            "SE_Unet_RMSE": mm["RMSE"],

            "FVCOM_MAE": fm["MAE"],

            "SE_Unet_MAE": mm["MAE"],

            "FVCOM_Bias": fm["Bias"],

            "SE_Unet_Bias": mm["Bias"]

        })

    daily_df = pd.DataFrame(daily_records)

    daily_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "SE-Unet-GFS-daily_metrics.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Monthly metrics
    # Calculate metrics using all valid pixels in each month.
    # --------------------------------------------------------

    monthly_records = []

    for month, group in daily_df.groupby(
        pd.to_datetime(daily_df["date"]).dt.to_period("M")
    ):

        month_indices = np.array([
            i for i, date in enumerate(dates)
            if date.to_period("M") == month
        ])

        valid = (
            mask[month_indices]
            & np.isfinite(predictions[month_indices])
            & np.isfinite(observations[month_indices])
            & np.isfinite(fvcom[month_indices])
        )

        if not np.any(valid):
            continue

        p = predictions[month_indices][valid]

        o = observations[month_indices][valid]

        f = fvcom[month_indices][valid]

        mm = calculate_metrics(p, o)

        fm = calculate_metrics(f, o)

        monthly_records.append({

            "month": str(month),

            "days": len(month_indices),

            "valid_grid_cells": int(valid.sum()),

            "FVCOM_RMSE": fm["RMSE"],

            "SE_Unet_RMSE": mm["RMSE"],

            "FVCOM_MAE": fm["MAE"],

            "SE_Unet_MAE": mm["MAE"],

            "FVCOM_Bias": fm["Bias"],

            "SE_Unet_Bias": mm["Bias"],

            "RMSE_improvement_percent": (
                (fm["RMSE"] - mm["RMSE"])
                / (fm["RMSE"] + 1e-8)
                * 100
            ),

            "MAE_improvement_percent": (
                (fm["MAE"] - mm["MAE"])
                / (fm["MAE"] + 1e-8)
                * 100
            )

        })

    monthly_df = pd.DataFrame(monthly_records)

    monthly_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "SE-Unet-GFS-monthly_metrics.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDaily metrics saved.")

    print("\nMonthly metrics:")

    print(monthly_df.to_string(index=False))

    return daily_df, monthly_df


# ============================================================
# 15. SPATIAL METRICS
# ============================================================

def compute_spatial_metrics(
    predictions,
    observations,
    fvcom,
    mask
):

    print("\n" + "=" * 75)
    print("STAGE 7: SPATIAL METRICS")
    print("=" * 75)

    valid = (
        mask
        & np.isfinite(predictions)
        & np.isfinite(observations)
        & np.isfinite(fvcom)
    )

    model_error = np.where(
        valid,
        predictions - observations,
        0.0
    )

    fvcom_error = np.where(
        valid,
        fvcom - observations,
        0.0
    )

    count = np.sum(
        valid,
        axis=0
    ).astype(np.float64)

    safe_count = np.where(
        count > 0,
        count,
        np.nan
    )

    def calculate(error):

        rmse = np.sqrt(
            np.sum(error ** 2, axis=0)
            / safe_count
        )

        mae = (
            np.sum(np.abs(error), axis=0)
            / safe_count
        )

        bias = (
            np.sum(error, axis=0)
            / safe_count
        )

        return rmse, mae, bias

    rmse_model, mae_model, bias_model = calculate(
        model_error
    )

    rmse_fvcom, mae_fvcom, bias_fvcom = calculate(
        fvcom_error
    )

    result = {

        "rmse_model": rmse_model,

        "rmse_fvcom": rmse_fvcom,

        "mae_model": mae_model,

        "mae_fvcom": mae_fvcom,

        "bias_model": bias_model,

        "bias_fvcom": bias_fvcom,

        "rmse_improvement": (
            rmse_fvcom - rmse_model
        ),

        "rmse_improvement_pct": (
            (rmse_fvcom - rmse_model)
            / (rmse_fvcom + 1e-8)
            * 100
        ),

        "mae_improvement": (
            mae_fvcom - mae_model
        ),

        "mae_improvement_pct": (
            (mae_fvcom - mae_model)
            / (mae_fvcom + 1e-8)
            * 100
        ),

        "valid_count": count
    }

    for key in result:

        result[key] = np.asarray(
            result[key],
            dtype=np.float32
        )

        result[key][count == 0] = np.nan

    return result


# ============================================================
# 16. SAVE DAILY PREDICTIONS
# ============================================================

def save_daily_predictions(
    predictions,
    observations,
    fvcom,
    mask,
    dates
):

    print("\nSaving daily arrays...")

    arrays = {

        "SE-Unet-GFS-test-predictions.npy":
            predictions,

        "SE-Unet-GFS-test-observations.npy":
            observations,

        "SE-Unet-GFS-test-fvcom.npy":
            fvcom,

        "SE-Unet-GFS-test-mask.npy":
            mask.astype(np.uint8),

        "SE-Unet-GFS-test-dates.npy":
            np.asarray(dates.astype(str))

    }

    for filename, array in arrays.items():

        path = os.path.join(
            OUTPUT_DIR,
            filename
        )

        np.save(path, array)

        print(filename, array.shape)


# ============================================================
# 17. SAVE SPATIAL METRICS
# ============================================================

def save_spatial_metrics(spatial):

    print("\nSaving spatial metrics...")

    for key, value in spatial.items():

        path = os.path.join(
            OUTPUT_DIR,
            f"SE-Unet-GFS-{key}.npy"
        )

        np.save(path, value)

        print("Saved:", path)


# ============================================================
# 18. SAVE CSV AND NPZ
# ============================================================

def save_results(
    overall,
    spatial,
    predictions,
    observations,
    fvcom,
    mask,
    dates
):

    # --------------------------------------------------------
    # Overall CSV
    # --------------------------------------------------------

    pd.DataFrame([
        overall
    ]).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "SE-Unet-GFS-overall_metrics.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Complete evaluation NPZ
    # --------------------------------------------------------

    npz_path = os.path.join(
        OUTPUT_DIR,
        "SE-Unet-GFS-2026-0101-0630-evaluation-results.npz"
    )

    np.savez_compressed(

        npz_path,

        predictions=predictions,

        observations=observations,

        fvcom=fvcom,

        mask=mask.astype(np.uint8),

        dates=np.asarray(dates.astype(str)),

        **spatial
    )

    # --------------------------------------------------------
    # Text report
    # --------------------------------------------------------

    report_path = os.path.join(
        OUTPUT_DIR,
        "SE-Unet-GFS-evaluation-report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write("SE-Unet-FVCOM GFS External Evaluation\n")

        f.write("=" * 60 + "\n\n")

        f.write(
            f"Input MAT file: {GFS_MAT_PATH}\n"
        )

        f.write(
            f"Evaluation period: {START_DATE} to {END_DATE}\n"
        )

        f.write(
            f"Evaluation days: {len(dates)}\n"
        )

        f.write(
            "Temporal slicing: Not applied; "
            "all samples in the input MAT file were used.\n\n"
        )

        for key, value in overall.items():

            f.write(
                f"{key}: {value}\n"
            )

    print("\nOverall CSV saved.")

    print("NPZ:", npz_path)

    print("Report:", report_path)


# ============================================================
# 19. MAP UTILITIES
# ============================================================

def draw_map(
    field,
    lon_grid,
    lat_grid,
    title,
    path,
    cmap,
    vmin,
    vmax,
    colorbar_label
):

    fig = plt.figure(
        figsize=(8, 6)
    )

    ax = fig.add_axes(
        [0.08, 0.14, 0.75, 0.76],
        projection=ccrs.PlateCarree()
    )

    im = ax.pcolormesh(

        lon_grid,

        lat_grid,

        field.T,

        cmap=cmap,

        vmin=vmin,

        vmax=vmax,

        shading="auto",

        transform=ccrs.PlateCarree()
    )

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

    ax.set_xticks(
        xticks,
        crs=ccrs.PlateCarree()
    )

    ax.set_yticks(
        yticks,
        crs=ccrs.PlateCarree()
    )

    ax.set_xticklabels(
        [f"{x}E" for x in xticks]
    )

    ax.set_yticklabels(
        [f"{y}N" for y in yticks]
    )

    ax.tick_params(
        labelsize=12
    )

    ax.set_title(
        title,
        fontsize=16,
        fontweight="bold"
    )

    pos = ax.get_position()

    cax = fig.add_axes([
        pos.x1 + 0.02,
        pos.y0,
        0.025,
        pos.height
    ])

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

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", path)


# ============================================================
# 20. PLOT SPATIAL MAPS
# ============================================================

def plot_all_maps(
    spatial,
    predictions,
    observations,
    fvcom,
    mask,
    lon,
    lat
):

    print("\n" + "=" * 75)
    print("STAGE 8: PLOT SPATIAL MAPS")
    print("=" * 75)

    lon_grid, lat_grid = np.meshgrid(
        lon,
        lat
    )

    # --------------------------------------------------------
    # RMSE
    # --------------------------------------------------------

    rmse_vmax = max(
        np.nanmax(spatial["rmse_model"]),
        np.nanmax(spatial["rmse_fvcom"]),
        1e-6
    )

    draw_map(
        spatial["rmse_fvcom"],
        lon_grid,
        lat_grid,
        "FVCOM RMSE",
        os.path.join(
            OUTPUT_DIR,
            "SE-Unet-GFS-FVCOM-RMSE.png"
        ),
        "turbo",
        0,
        rmse_vmax,
        "RMSE (°C)"
    )

    draw_map(
        spatial["rmse_model"],
        lon_grid,
        lat_grid,
        "SE-Unet-FVCOM RMSE",
        os.path.join(
            OUTPUT_DIR,
            "SE-Unet-GFS-model-RMSE.png"
        ),
        "turbo",
        0,
        rmse_vmax,
        "RMSE (°C)"
    )

    # --------------------------------------------------------
    # RMSE improvement
    # --------------------------------------------------------

    vmax = max(
        np.nanmax(
            np.abs(spatial["rmse_improvement"])
        ),
        1e-6
    )

    draw_map(
        spatial["rmse_improvement"],
        lon_grid,
        lat_grid,
        "RMSE Improvement",
        os.path.join(
            OUTPUT_DIR,
            "SE-Unet-GFS-RMSE-improvement.png"
        ),
        "RdYlBu_r",
        -vmax,
        vmax,
        "FVCOM RMSE - SE-Unet RMSE (°C)"
    )

    # --------------------------------------------------------
    # MAE improvement
    # --------------------------------------------------------

    vmax = max(
        np.nanmax(
            np.abs(spatial["mae_improvement"])
        ),
        1e-6
    )

    draw_map(
        spatial["mae_improvement"],
        lon_grid,
        lat_grid,
        "MAE Improvement",
        os.path.join(
            OUTPUT_DIR,
            "SE-Unet-GFS-MAE-improvement.png"
        ),
        "RdYlBu_r",
        -vmax,
        vmax,
        "FVCOM MAE - SE-Unet MAE (°C)"
    )

    # --------------------------------------------------------
    # Bias
    # --------------------------------------------------------

    bias_vmax = max(
        np.nanmax(
            np.abs(spatial["bias_model"])
        ),
        np.nanmax(
            np.abs(spatial["bias_fvcom"])
        ),
        1e-6
    )

    draw_map(
        spatial["bias_fvcom"],
        lon_grid,
        lat_grid,
        "FVCOM Bias",
        os.path.join(
            OUTPUT_DIR,
            "SE-Unet-GFS-FVCOM-Bias.png"
        ),
        "RdBu_r",
        -bias_vmax,
        bias_vmax,
        "Bias (°C)"
    )

    draw_map(
        spatial["bias_model"],
        lon_grid,
        lat_grid,
        "SE-Unet-FVCOM Bias",
        os.path.join(
            OUTPUT_DIR,
            "SE-Unet-GFS-model-Bias.png"
        ),
        "RdBu_r",
        -bias_vmax,
        bias_vmax,
        "Bias (°C)"
    )

    # --------------------------------------------------------
    # Mean SST
    # --------------------------------------------------------

    obs = np.where(
        mask,
        observations,
        np.nan
    )

    fv = np.where(
        mask,
        fvcom,
        np.nan
    )

    pred = np.where(
        mask,
        predictions,
        np.nan
    )

    with warnings.catch_warnings():

        warnings.simplefilter("ignore")

        obs_mean = np.nanmean(
            obs,
            axis=0
        )

        fv_mean = np.nanmean(
            fv,
            axis=0
        )

        pred_mean = np.nanmean(
            pred,
            axis=0
        )

    all_values = np.concatenate([

        obs_mean[np.isfinite(obs_mean)],

        fv_mean[np.isfinite(fv_mean)],

        pred_mean[np.isfinite(pred_mean)]

    ])

    if all_values.size == 0:
        raise ValueError("No valid mean SST.")

    vmin = np.nanmin(all_values) - 1

    vmax = np.nanmax(all_values) + 1

    draw_map(
        obs_mean,
        lon_grid,
        lat_grid,
        "OSTIA Mean SST",
        os.path.join(
            OUTPUT_DIR,
            "SE-Unet-GFS-OSTIA-mean-SST.png"
        ),
        "turbo",
        vmin,
        vmax,
        "SST (°C)"
    )

    draw_map(
        fv_mean,
        lon_grid,
        lat_grid,
        "FVCOM Mean SST",
        os.path.join(
            OUTPUT_DIR,
            "SE-Unet-GFS-FVCOM-mean-SST.png"
        ),
        "turbo",
        vmin,
        vmax,
        "SST (°C)"
    )

    draw_map(
        pred_mean,
        lon_grid,
        lat_grid,
        "SE-Unet-FVCOM Mean SST",
        os.path.join(
            OUTPUT_DIR,
            "SE-Unet-GFS-model-mean-SST.png"
        ),
        "turbo",
        vmin,
        vmax,
        "SST (°C)"
    )

    # Save mean SST fields.
    np.save(
        os.path.join(
            OUTPUT_DIR,
            "SE-Unet-GFS-mean-SST.npy"
        ),
        pred_mean
    )

    np.save(
        os.path.join(
            OUTPUT_DIR,
            "SE-Unet-GFS-FVCOM-mean-SST.npy"
        ),
        fv_mean
    )

    np.save(
        os.path.join(
            OUTPUT_DIR,
            "SE-Unet-GFS-OSTIA-mean-SST.npy"
        ),
        obs_mean
    )


# ============================================================
# 21. MAIN
# ============================================================

def main():

    print("=" * 80)

    print(
        "COMPLETE SE-UNET-FVCOM GFS EXTERNAL EVALUATION"
    )

    print("=" * 80)

    print("ERA5 source:", ERA5_MAT_PATH)

    print("GFS source:", GFS_MAT_PATH)

    print("Checkpoint:", CHECKPOINT_PATH)

    print("Output:", OUTPUT_DIR)

    print(
        "Evaluation period:",
        START_DATE,
        "to",
        END_DATE
    )

    print("Expected days:", EXPECTED_DAYS)

    print("Temporal slicing: NOT applied")

    set_seed(SEED)

    device = get_device()

    # --------------------------------------------------------
    # STAGE 1: ERA5 normalization
    # --------------------------------------------------------

    params = calculate_era5_normalization()

    params = load_era5_normalization()

    # --------------------------------------------------------
    # STAGE 2: Load GFS data
    # --------------------------------------------------------

    data = load_gfs_data(params)

    # --------------------------------------------------------
    # STAGE 3: Load original model
    # --------------------------------------------------------

    model = load_trained_model(device)

    # --------------------------------------------------------
    # STAGE 4: Daily inference
    # --------------------------------------------------------

    predictions_norm = run_daily_inference(
        model,
        data,
        device
    )

    # --------------------------------------------------------
    # STAGE 5: Recover physical SST
    # --------------------------------------------------------

    predictions, observations, fvcom, mask = (
        recover_physical_fields(
            predictions_norm,
            data,
            params
        )
    )

    # --------------------------------------------------------
    # STAGE 6: Overall evaluation
    # --------------------------------------------------------

    overall = evaluate_overall(
        predictions,
        observations,
        fvcom,
        mask
    )

    # --------------------------------------------------------
    # STAGE 7: Daily and monthly evaluation
    # --------------------------------------------------------

    daily_df, monthly_df = evaluate_daily_monthly(
        predictions,
        observations,
        fvcom,
        mask,
        data["time"]
    )

    # --------------------------------------------------------
    # STAGE 8: Save daily arrays
    # --------------------------------------------------------

    save_daily_predictions(
        predictions,
        observations,
        fvcom,
        mask,
        data["time"]
    )

    # --------------------------------------------------------
    # STAGE 9: Spatial evaluation
    # --------------------------------------------------------

    spatial = compute_spatial_metrics(
        predictions,
        observations,
        fvcom,
        mask
    )

    save_spatial_metrics(spatial)

    # --------------------------------------------------------
    # STAGE 10: Save CSV and NPZ
    # --------------------------------------------------------

    save_results(
        overall,
        spatial,
        predictions,
        observations,
        fvcom,
        mask,
        data["time"]
    )

    # --------------------------------------------------------
    # STAGE 11: Plot maps
    # --------------------------------------------------------

    plot_all_maps(
        spatial,
        predictions,
        observations,
        fvcom,
        mask,
        data["lon"],
        data["lat"]
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 80)

    print("SE-UNET GFS EVALUATION COMPLETED")

    print("=" * 80)

    print("\nEvaluation period:")
    print(START_DATE, "to", END_DATE)

    print("\nFVCOM RMSE:",
          overall["FVCOM_RMSE"])

    print("SE-Unet RMSE:",
          overall["SE_Unet_RMSE"])

    print("RMSE improvement:",
          overall["RMSE_improvement_percent"], "%")

    print("\nFVCOM MAE:",
          overall["FVCOM_MAE"])

    print("SE-Unet MAE:",
          overall["SE_Unet_MAE"])

    print("MAE improvement:",
          overall["MAE_improvement_percent"], "%")

    print("\nFVCOM Bias:",
          overall["FVCOM_Bias"])

    print("SE-Unet Bias:",
          overall["SE_Unet_Bias"])

    print("\nOutput directory:")

    print(os.path.abspath(OUTPUT_DIR))

    print("=" * 80)


if __name__ == "__main__":

    main()
