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
# 1. CONFIGURATION
# ============================================================
# ============================================================
# 1. CONFIGURATION
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"]
})
plt.rcParams["axes.unicode_minus"] = False

ERA5_MAT_PATH = (
    r"D:\CNN\春季数据处理"
    r"\output_2010_2023_full_year_strict"
    r"\data_with_mask_2010_2023_full_year.mat"
)

CHECKPOINT_PATH = (
    r"D:\CNN\convtransformer模型"
    r"\CNN-Transformer-多尺度35绝对位置编码-动态学习率"
    r"2010-2023-有气压_best_model.pth"
)

# Updated GFS MAT file: already contains 2026-01-01 to 2026-06-30
GFS_MAT_PATH = (
    r"D:\GFS sdp"
    r"\GFS_FVCOM_2026_0101_0630"
    r"\data_with_mask_GFS_2026_0101_0630.mat"
)

OUTPUT_DIR = (
    r"D:\CNN"
    r"\MSCT-PE-FVCOM-GFS-evaluation_2026_0101_0630"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Evaluation period
START_DATE = "2026-01-01"
END_DATE = "2026-06-30"

EVALUATION_DATES = pd.date_range(
    START_DATE, END_DATE, freq="D"
)

EXPECTED_DAYS = len(EVALUATION_DATES)

print("\nEvaluation configuration:")
print("Evaluation period:", START_DATE, "to", END_DATE)
print("Expected evaluation days:", EXPECTED_DAYS)

if EXPECTED_DAYS != 181:
    raise ValueError(
        f"Expected 181 evaluation days, got {EXPECTED_DAYS}."
    )

HEIGHT = 200
WIDTH = 120
LON_MIN, LON_MAX = 117, 127
LAT_MIN, LAT_MAX = 35.5, 41.5

IN_CHANNELS = 10
D_MODEL = 64
NHEAD = 4
NUM_LAYERS = 2
DIM_FEEDFORWARD = 256
DOWNSCALE_FACTOR = 2
BATCH_SIZE = 1

INPUT_CHANNELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 13]

CHANNEL_NAMES = [
    "U10", "V10", "short_wave", "long_wave", "air_pressure",
    "FVCOM_temp", "FVCOM_km", "FVCOM_u", "FVCOM_v",
    "air_temperature"
]

FVCOM_CHANNEL_IN_MAT = 6

# ============================================================
# 2. SEED AND DEVICE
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


def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print(
            "GPU memory:",
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )
    return device


# ============================================================
# 3. MAT LOADER
# ============================================================

def read_mat_data(file_path, description):
    print("\n" + "=" * 70)
    print(f"Loading {description}")
    print("=" * 70)

    if not os.path.exists(file_path):
        raise FileNotFoundError(file_path)

    with h5py.File(file_path, "r") as f:
        if "data" not in f:
            raise KeyError(f"{file_path} does not contain dataset 'data'.")
        raw_data = f["data"][:]

    print("Original shape:", raw_data.shape)
    if raw_data.ndim != 4:
        raise ValueError(f"Expected a 4-D MAT data array, got {raw_data.shape}")

    data = np.transpose(raw_data, (3, 2, 1, 0))
    del raw_data

    print("Transposed shape:", data.shape)
    if data.shape[1] != 14:
        raise ValueError(f"Expected 14 channels, got {data.shape[1]}")
    if data.shape[2:] != (HEIGHT, WIDTH):
        raise ValueError(
            f"Expected spatial dimensions {(HEIGHT, WIDTH)}, got {data.shape[2:]}"
        )
    return data


# ============================================================
# 4. RECALCULATE ORIGINAL ERA5 NORMALIZATION
# ============================================================

def calculate_era5_normalization():
    print("\n" + "=" * 70)
    print("STAGE 1: RECALCULATING ERA5 NORMALIZATION")
    print("=" * 70)

    data = read_mat_data(ERA5_MAT_PATH, "Original ERA5 training data")

    X = data[:, INPUT_CHANNELS, :, :].copy()
    Y = data[:, 0, :, :].copy()
    del data

    print("Original X:", X.shape)
    print("Original Y:", Y.shape)

    mask = ~np.isnan(Y)
    valid_samples = np.any(mask, axis=(1, 2))
    original_sample_count = len(valid_samples)
    valid_sample_count = int(np.sum(valid_samples))

    print("Original sample count:", original_sample_count)
    print("Valid sample count:", valid_sample_count)
    print("Removed sample count:", original_sample_count - valid_sample_count)

    X = X[valid_samples]
    Y = Y[valid_samples]
    mask = mask[valid_samples]

    means_X = np.zeros(X.shape[1], dtype=np.float64)
    stds_X = np.zeros(X.shape[1], dtype=np.float64)
    missing_counts = np.zeros(X.shape[1], dtype=np.int64)
    total_counts = np.zeros(X.shape[1], dtype=np.int64)

    print("\nCalculating ERA5 input statistics...")
    for i in range(X.shape[1]):
        print(f"\nChannel {i}: {CHANNEL_NAMES[i]}")
        xi = X[:, i]
        valid = ~np.isnan(xi)
        missing_counts[i] = np.sum(~valid)
        total_counts[i] = xi.size

        # Preserve the original training preprocessing convention.
        means_X[i] = np.nanmean(xi)
        stds_X[i] = np.nanstd(xi)
        xi[~valid] = means_X[i]
        X[:, i] = xi

        print(f"Mean: {means_X[i]:.12f}")
        print(f"Std : {stds_X[i]:.12f}")
        print(f"NaN ratio: {missing_counts[i] / total_counts[i] * 100:.6f}%")

        if not np.isfinite(means_X[i]):
            raise ValueError(f"Invalid mean: {CHANNEL_NAMES[i]}")
        if not np.isfinite(stds_X[i]) or stds_X[i] <= 0:
            raise ValueError(f"Invalid std: {CHANNEL_NAMES[i]}")

    print("\nCalculating OSTIA target statistics...")
    Y = np.where(np.isnan(Y), 0, Y)
    Y_valid = Y[mask == 1]
    mean_Y = np.nanmean(Y_valid)
    std_Y = np.nanstd(Y_valid)
    valid_ostia_pixel_count = Y_valid.size

    print("Valid OSTIA pixel count:", valid_ostia_pixel_count)
    print(f"MEAN_Y: {mean_Y:.12f}")
    print(f"STD_Y : {std_Y:.12f}")

    if not np.isfinite(mean_Y):
        raise ValueError("Invalid MEAN_Y.")
    if not np.isfinite(std_Y) or std_Y <= 0:
        raise ValueError("Invalid STD_Y.")

    npz_path = os.path.join(
        OUTPUT_DIR, "MSCT-PE-FVCOM_ERA5_normalization_parameters.npz"
    )
    np.savez(
        npz_path,
        means_X=means_X.astype(np.float32),
        stds_X=stds_X.astype(np.float32),
        mean_Y=np.float32(mean_Y),
        std_Y=np.float32(std_Y),
        channel_names=np.asarray(CHANNEL_NAMES),
        input_channels=np.asarray(INPUT_CHANNELS),
        valid_sample_count=valid_sample_count,
        original_sample_count=original_sample_count,
        valid_ostia_pixel_count=valid_ostia_pixel_count,
        missing_counts_X=missing_counts,
        total_counts_X=total_counts
    )
    print("\nERA5 normalization parameters saved:", npz_path)

    print("\nMEANS_X = np.array([")
    for value in means_X:
        print(f"    {value:.12f},")
    print("], dtype=np.float32)")

    print("\nSTDS_X = np.array([")
    for value in stds_X:
        print(f"    {value:.12f},")
    print("], dtype=np.float32)")
    print(f"\nMEAN_Y = {mean_Y:.12f}")
    print(f"STD_Y = {std_Y:.12f}")

    report_path = os.path.join(OUTPUT_DIR, "ERA5_normalization_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("MSCT-PE-FVCOM ERA5 normalization report\n\n")
        for i, name in enumerate(CHANNEL_NAMES):
            f.write(
                f"{i} {name}: mean={means_X[i]:.12f}, "
                f"std={stds_X[i]:.12f}\n"
            )
        f.write(f"\nMEAN_Y={mean_Y:.12f}\n")
        f.write(f"STD_Y={std_Y:.12f}\n")
        f.write(f"Original samples={original_sample_count}\n")
        f.write(f"Valid samples={valid_sample_count}\n")
        f.write(f"Valid OSTIA pixels={valid_ostia_pixel_count}\n")
    print("Report saved:", report_path)

    return {
        "means_X": means_X.astype(np.float32),
        "stds_X": stds_X.astype(np.float32),
        "mean_Y": float(mean_Y),
        "std_Y": float(std_Y)
    }


def load_era5_normalization():
    path = os.path.join(
        OUTPUT_DIR, "MSCT-PE-FVCOM_ERA5_normalization_parameters.npz"
    )
    if not os.path.exists(path):
        raise FileNotFoundError("ERA5 normalization parameter file not found.")

    with np.load(path) as params:
        means_X = params["means_X"].astype(np.float32)
        stds_X = params["stds_X"].astype(np.float32)
        mean_Y = float(params["mean_Y"])
        std_Y = float(params["std_Y"])

    if means_X.shape != (IN_CHANNELS,):
        raise ValueError("Invalid means_X shape.")
    if stds_X.shape != (IN_CHANNELS,):
        raise ValueError("Invalid stds_X shape.")
    if not np.all(np.isfinite(means_X)):
        raise ValueError("Non-finite input means.")
    if not np.all(np.isfinite(stds_X)) or np.any(stds_X <= 0):
        raise ValueError("Invalid input standard deviations.")

    print("\nERA5 normalization parameters loaded.")
    return {
        "means_X": means_X, "stds_X": stds_X,
        "mean_Y": mean_Y, "std_Y": std_Y
    }


# ============================================================
# 5. GFS DISTRIBUTION DIAGNOSTICS
# ============================================================

def print_gfs_diagnostics(X_raw, X_norm, params):
    print("\n" + "=" * 70)
    print("GFS INPUT DISTRIBUTION DIAGNOSTICS")
    print("=" * 70)

    for i, name in enumerate(CHANNEL_NAMES):
        raw = X_raw[:, i]
        norm = X_norm[:, i]
        valid_raw = raw[np.isfinite(raw)]
        valid_norm = norm[np.isfinite(norm)]

        print(f"\n{name}")
        if valid_raw.size == 0:
            print("No valid raw values.")
            continue

        print(f"Raw mean: {np.mean(valid_raw):.6f}")
        print(f"Raw std : {np.std(valid_raw):.6f}")
        print("Raw P01/P50/P99:", np.percentile(valid_raw, [1, 50, 99]))
        print(f"ERA5 mean: {params['means_X'][i]:.6f}")
        print(f"ERA5 std : {params['stds_X'][i]:.6f}")
        print(f"Normalized mean: {np.mean(valid_norm):.6f}")
        print(f"Normalized std : {np.std(valid_norm):.6f}")
        print(f"Missing ratio: {np.mean(~np.isfinite(raw)) * 100:.6f}%")


# ============================================================
# 6. LOAD AND NORMALIZE GFS DATA
# ============================================================

def load_gfs_data(params):
    print("\n" + "=" * 70)
    print("STAGE 2: LOADING GFS DATA")
    print("=" * 70)

    # Directly load the 2026-01-01 to 2026-06-30 dataset.
    # No temporal slicing is required.
    data = read_mat_data(
        GFS_MAT_PATH,
        "GFS-driven FVCOM data (2026-01-01 to 2026-06-30)"
    )

    # --------------------------------------------------------
    # 1. Verify the temporal dimension
    # --------------------------------------------------------

    if len(data) != EXPECTED_DAYS:
        raise ValueError(
            f"Expected {EXPECTED_DAYS} daily samples "
            f"for {START_DATE} to {END_DATE}, "
            f"but found {len(data)}."
        )

    print("\nTemporal data verification:")
    print("Number of samples:", len(data))
    print("Expected samples:", EXPECTED_DAYS)

    # --------------------------------------------------------
    # 2. Read spatial coordinates
    # --------------------------------------------------------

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
            f"Invalid coordinate dimensions: "
            f"lon={lon.size}, lat={lat.size}"
        )

    print(
        f"Longitude: {np.nanmin(lon):.4f} "
        f"to {np.nanmax(lon):.4f}"
    )
    print(
        f"Latitude: {np.nanmin(lat):.4f} "
        f"to {np.nanmax(lat):.4f}"
    )

    # --------------------------------------------------------
    # 3. Assign evaluation dates
    # --------------------------------------------------------

    # The MAT file already contains exactly 181 daily records
    # in chronological order from 2026-01-01 to 2026-06-30.
    dates = EVALUATION_DATES

    if len(dates) != len(data):
        raise ValueError(
            "Evaluation dates and data samples do not match."
        )

    print("\nEvaluation date verification:")
    print("First date:", dates[0])
    print("Last date:", dates[-1])
    print("Total samples:", len(data))

    # Print the original time-channel values for reference.
    time_raw = np.asarray(
        data[:, 12, 0, 0],
        dtype=np.float64
    )

    print("\nOriginal MAT time channel:")
    print("First 10 values:", time_raw[:10])
    print("Last 10 values:", time_raw[-10:])

    if len(time_raw) > 1:
        print(
            "Unique time differences:",
            np.unique(np.diff(time_raw))
        )

    # --------------------------------------------------------
    # 4. Extract input, target and FVCOM fields
    # --------------------------------------------------------

    X_raw = data[:, INPUT_CHANNELS, :, :].astype(np.float32)

    fvcom_raw = data[
        :, FVCOM_CHANNEL_IN_MAT, :, :
    ].astype(np.float32)

    Y_raw = data[:, 0, :, :].astype(np.float32)

    # Common valid evaluation mask:
    # OSTIA and original FVCOM must both be available.
    mask = (
        np.isfinite(Y_raw)
        & np.isfinite(fvcom_raw)
    )

    print(
        "\nCommon evaluation valid ratio:",
        np.mean(mask)
    )

    # --------------------------------------------------------
    # 5. Normalize GFS inputs using ERA5 statistics
    # --------------------------------------------------------

    means = params["means_X"].reshape(
        1, IN_CHANNELS, 1, 1
    )

    stds = params["stds_X"].reshape(
        1, IN_CHANNELS, 1, 1
    )

    # Fill missing GFS input values with corresponding
    # ERA5 training means.
    X_filled = np.where(
        np.isfinite(X_raw),
        X_raw,
        means
    )

    X_norm = (
        (X_filled - means)
        / (stds + 1e-8)
    ).astype(np.float32)

    # --------------------------------------------------------
    # 6. Normalize OSTIA target using ERA5 training statistics
    # --------------------------------------------------------

    mean_Y = params["mean_Y"]
    std_Y = params["std_Y"]

    Y_filled = np.where(
        np.isfinite(Y_raw),
        Y_raw,
        mean_Y
    )

    Y_norm = (
        (Y_filled - mean_Y)
        / (std_Y + 1e-8)
    ).astype(np.float32)

    # --------------------------------------------------------
    # 7. Distribution diagnostics
    # --------------------------------------------------------

    print_gfs_diagnostics(
        X_raw,
        X_norm,
        params
    )

    # --------------------------------------------------------
    # 8. Verify data dimensions
    # --------------------------------------------------------

    print("\nGFS data shapes:")
    print("X:", X_norm.shape)
    print("Y:", Y_norm.shape)
    print("Y_raw:", Y_raw.shape)
    print("FVCOM:", fvcom_raw.shape)
    print("Mask:", mask.shape)

    expected_x = (
        EXPECTED_DAYS,
        IN_CHANNELS,
        HEIGHT,
        WIDTH
    )

    expected_y = (
        EXPECTED_DAYS,
        HEIGHT,
        WIDTH
    )

    if X_norm.shape != expected_x:
        raise ValueError(
            f"Unexpected X shape {X_norm.shape}; "
            f"expected {expected_x}"
        )

    if Y_norm.shape != expected_y:
        raise ValueError(
            f"Unexpected Y shape {Y_norm.shape}; "
            f"expected {expected_y}"
        )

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
# 7. DATASET
# ============================================================

class OceanSSTDataset(Dataset):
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
# 8. ORIGINAL MODEL ARCHITECTURE
# ============================================================

class EarthSpecificPositionEncoding(nn.Module):
    def __init__(self, d_model, height, width):
        super().__init__()
        self.pos_embed = nn.Parameter(
            torch.randn(1, d_model, height, width) * 0.02
        )

    def forward(self, x):
        return x + self.pos_embed


class MultiScaleCNNEncoder(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.branch_3x3 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64)
        )
        self.branch_5x5 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm2d(64)
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(128, out_channels, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        x3 = self.branch_3x3(x)
        x5 = self.branch_5x5(x)
        return self.fusion(torch.cat([x3, x5], dim=1))


class MemoryEfficientOceanSSTModel(nn.Module):
    def __init__(
        self,
        in_channels=10,
        spatial_height=200,
        spatial_width=120,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=256,
        downscale_factor=2
    ):
        super().__init__()

        self.residual_alpha = nn.Parameter(torch.tensor(0.1))
        self.orig_height = spatial_height
        self.orig_width = spatial_width
        self.height = spatial_height // downscale_factor
        self.width = spatial_width // downscale_factor
        self.d_model = d_model

        self.input_conv = MultiScaleCNNEncoder(in_channels, 128)

        self.scale_enhance = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(128)
        )

        self.downsample = nn.Sequential(
            nn.Conv2d(
                128, d_model,
                kernel_size=downscale_factor,
                stride=downscale_factor
            ),
            nn.ReLU(),
            nn.BatchNorm2d(d_model)
        )

        self.pos_encoding = EarthSpecificPositionEncoding(
            d_model, self.height, self.width
        )

        self.transformer = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
                norm_first=True
            )
            for _ in range(num_layers)
        ])

        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(
                d_model, 64,
                kernel_size=downscale_factor,
                stride=downscale_factor
            ),
            nn.ReLU(),
            nn.BatchNorm2d(64)
        )

        self.output_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 1, kernel_size=3, padding=1)
        )

        self.residual_conv = nn.Conv2d(in_channels, 1, kernel_size=1)

    def forward(self, x):
        x_in = x
        x = self.input_conv(x)
        x = self.scale_enhance(x)
        x = self.downsample(x)
        x = self.pos_encoding(x)

        batch, channels, height, width = x.shape
        x = x.flatten(2).transpose(1, 2)

        for layer in self.transformer:
            x = layer(x)

        x = x.transpose(1, 2).reshape(batch, channels, height, width)
        x = self.upsample(x)
        out = self.output_conv(x)
        residual = self.residual_conv(x_in)
        out = out + self.residual_alpha * residual
        return out.squeeze(1)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())


# ============================================================
# 9. LOAD ORIGINAL CHECKPOINT
# ============================================================

def load_trained_model(device):
    print("\n" + "=" * 70)
    print("Loading original MSCT-PE-FVCOM checkpoint")
    print("=" * 70)

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(CHECKPOINT_PATH)

    model = MemoryEfficientOceanSSTModel(
        in_channels=IN_CHANNELS,
        spatial_height=HEIGHT,
        spatial_width=WIDTH,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_layers=NUM_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        downscale_factor=DOWNSCALE_FACTOR
    ).to(device)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint does not contain model_state_dict.")

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    print("Checkpoint loaded successfully.")
    print("Best epoch:", checkpoint.get("epoch", "unknown"))
    print("Validation loss:", checkpoint.get("val_loss", "unknown"))
    print("Total parameters:", f"{model.count_parameters():,}")
    return model


# ============================================================
# 10. DAILY INFERENCE
# ============================================================

def run_daily_inference(model, data, device):
    print("\n" + "=" * 70)
    print("Running GFS daily inference")
    print("=" * 70)

    dataset = OceanSSTDataset(data["X"], data["Y"], data["mask"])
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=0
    )

    predictions = []
    with torch.no_grad():
        for x, _y, _mask in tqdm(loader, desc="GFS inference"):
            x = x.to(device)
            pred = model(x)
            predictions.append(pred.cpu().numpy())

    predictions = np.concatenate(predictions, axis=0).astype(np.float32)
    print("Prediction shape:", predictions.shape)
    return predictions


# ============================================================
# 11. RECOVER PHYSICAL SST
# ============================================================

def recover_physical_fields(predictions_norm, data, params):
    corrected = predictions_norm * params["std_Y"] + params["mean_Y"]
    observations = data["Y_raw"].copy()
    fvcom = data["fvcom_raw"].copy()
    mask = data["mask"].astype(bool)

    common_valid = (
        mask & np.isfinite(corrected)
        & np.isfinite(observations) & np.isfinite(fvcom)
    )

    corrected = corrected.astype(np.float32)
    corrected[~common_valid] = np.nan
    observations[~common_valid] = np.nan
    fvcom[~common_valid] = np.nan
    return corrected, observations, fvcom, common_valid


# ============================================================
# 12. OVERALL METRICS
# ============================================================

def calculate_metrics(pred, obs):
    error = pred - obs
    return {
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "MAE": float(np.mean(np.abs(error))),
        "Bias": float(np.mean(error))
    }


def evaluate_overall(predictions, observations, fvcom, mask):
    print("\n" + "=" * 70)
    print("Overall evaluation")
    print("=" * 70)

    valid = (
        mask & np.isfinite(predictions)
        & np.isfinite(observations) & np.isfinite(fvcom)
    )
    if not np.any(valid):
        raise ValueError("No valid evaluation samples.")

    model_metrics = calculate_metrics(predictions[valid], observations[valid])
    fvcom_metrics = calculate_metrics(fvcom[valid], observations[valid])

    rmse_improvement = (
        (fvcom_metrics["RMSE"] - model_metrics["RMSE"])
        / fvcom_metrics["RMSE"] * 100
    )
    mae_improvement = (
        (fvcom_metrics["MAE"] - model_metrics["MAE"])
        / fvcom_metrics["MAE"] * 100
    )

    print("\nFVCOM:", fvcom_metrics)
    print("\nMSCT-PE-FVCOM:", model_metrics)
    print(f"\nRMSE improvement: {rmse_improvement:.2f}%")
    print(f"MAE improvement: {mae_improvement:.2f}%")

    return {
        "fvcom_rmse": fvcom_metrics["RMSE"],
        "fvcom_mae": fvcom_metrics["MAE"],
        "fvcom_bias": fvcom_metrics["Bias"],
        "corrected_rmse": model_metrics["RMSE"],
        "corrected_mae": model_metrics["MAE"],
        "corrected_bias": model_metrics["Bias"],
        "rmse_improvement_percent": float(rmse_improvement),
        "mae_improvement_percent": float(mae_improvement),
        "valid_sample_count": int(valid.sum())
    }


# ============================================================
# 13. SPATIAL METRICS
# ============================================================

def compute_spatial_metrics(predictions, observations, fvcom, mask):
    print("\nComputing spatial metrics...")

    valid = (
        mask & np.isfinite(predictions)
        & np.isfinite(observations) & np.isfinite(fvcom)
    )

    error_model = np.where(valid, predictions - observations, 0.0)
    error_fvcom = np.where(valid, fvcom - observations, 0.0)

    count = np.sum(valid, axis=0).astype(np.float64)
    safe_count = np.where(count > 0, count, np.nan)

    def fields(error):
        rmse = np.sqrt(np.sum(error ** 2, axis=0) / safe_count)
        mae = np.sum(np.abs(error), axis=0) / safe_count
        bias = np.sum(error, axis=0) / safe_count
        return rmse, mae, bias

    rmse_model, mae_model, bias_model = fields(error_model)
    rmse_fvcom, mae_fvcom, bias_fvcom = fields(error_fvcom)

    result = {
        "rmse_model": rmse_model,
        "rmse_fvcom": rmse_fvcom,
        "mae_model": mae_model,
        "mae_fvcom": mae_fvcom,
        "bias_model": bias_model,
        "bias_fvcom": bias_fvcom,
        "improvement": rmse_fvcom - rmse_model,
        "improvement_pct": (
            (rmse_fvcom - rmse_model) / (rmse_fvcom + 1e-8) * 100
        ),
        "mae_improvement": mae_fvcom - mae_model,
        "mae_improvement_pct": (
            (mae_fvcom - mae_model) / (mae_fvcom + 1e-8) * 100
        ),
        "valid_count": count
    }

    empty = count == 0
    for key in result:
        result[key] = np.asarray(result[key], dtype=np.float32)
        result[key][empty] = np.nan
    return result


# ============================================================
# 14. SAVE DAILY ARRAYS AND SPATIAL FIELDS
# ============================================================

def save_daily_predictions(predictions, observations, fvcom, mask, dates):
    print("\nSaving daily predictions...")
    arrays = {
        "MSCT-PE-FVCOM_test_predictions.npy": predictions,
        "MSCT-PE-FVCOM_test_observations.npy": observations,
        "MSCT-PE-FVCOM_test_fvcom.npy": fvcom,
        "MSCT-PE-FVCOM_test_mask.npy": mask.astype(np.uint8),
        "MSCT-PE-FVCOM_test_dates.npy": np.asarray(dates.astype(str))
    }
    for filename, array in arrays.items():
        path = os.path.join(OUTPUT_DIR, filename)
        np.save(path, array)
        print(filename, array.shape)


def save_spatial_metrics(spatial):
    print("\nSaving spatial metrics...")
    for key, value in spatial.items():
        path = os.path.join(OUTPUT_DIR, f"MSCT-PE-FVCOM_{key}.npy")
        np.save(path, value)
        print("Saved:", path)


# ============================================================
# 15. SAVE CSV AND NPZ
# ============================================================

def save_results(
    overall, spatial, predictions, observations,
    fvcom, mask, dates
):
    metrics_path = os.path.join(OUTPUT_DIR, "overall_metrics.csv")
    pd.DataFrame([overall]).to_csv(
        metrics_path, index=False, encoding="utf-8-sig"
    )

    daily_rows = []
    for i, date in enumerate(dates):
        valid = (
            mask[i] & np.isfinite(predictions[i])
            & np.isfinite(observations[i]) & np.isfinite(fvcom[i])
        )
        if not np.any(valid):
            continue

        model_metrics = calculate_metrics(predictions[i][valid], observations[i][valid])
        fvcom_metrics = calculate_metrics(fvcom[i][valid], observations[i][valid])

        daily_rows.append({
            "date": str(date.date()),
            "model_rmse": model_metrics["RMSE"],
            "model_mae": model_metrics["MAE"],
            "model_bias": model_metrics["Bias"],
            "fvcom_rmse": fvcom_metrics["RMSE"],
            "fvcom_mae": fvcom_metrics["MAE"],
            "fvcom_bias": fvcom_metrics["Bias"],
            "valid_pixels": int(valid.sum())
        })

    daily_csv = os.path.join(OUTPUT_DIR, "daily_metrics.csv")
    pd.DataFrame(daily_rows).to_csv(
        daily_csv, index=False, encoding="utf-8-sig"
    )

    npz_path = os.path.join(
        OUTPUT_DIR, "GFS_2026_0101_0630_MSCT_evaluation_results.npz"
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

    print("Overall CSV:", metrics_path)
    print("Daily CSV:", daily_csv)
    print("NPZ:", npz_path)


# ============================================================
# 16. MAP UTILITIES
# ============================================================

def save_cropped_figure(fig, final_path):
    buf = BytesIO()
    fig.savefig(buf, dpi=300, bbox_inches="tight", pad_inches=0.005)
    plt.close(fig)
    buf.seek(0)

    img = Image.open(buf).convert("RGB")
    img_array = np.array(img)
    pixel_mask = np.any(img_array < 250, axis=2)
    coords = np.argwhere(pixel_mask)

    if coords.size == 0:
        img.save(final_path)
        return

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    margin = 60
    y0 = max(0, y0 - margin)
    x0 = max(0, x0 - margin)
    y1 = min(img.height, y1 + margin)
    x1 = min(img.width, x1 + margin)
    img.crop((x0, y0, x1, y1)).save(final_path)


def draw_map(
    field, lon_grid, lat_grid, title, path,
    cmap, vmin, vmax, colorbar_label
):
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_axes(
        [0.08, 0.15, 0.75, 0.75],
        projection=ccrs.PlateCarree()
    )

    im = ax.pcolormesh(
        lon_grid, lat_grid, field.T,
        cmap=cmap, vmin=vmin, vmax=vmax,
        shading="auto", transform=ccrs.PlateCarree()
    )
    ax.set_extent(
        [LON_MIN, LON_MAX, LAT_MIN, LAT_MAX],
        crs=ccrs.PlateCarree()
    )
    ax.add_feature(
        cfeature.LAND.with_scale("10m"),
        facecolor="white", edgecolor="black",
        linewidth=0.3, zorder=3
    )
    ax.add_feature(
        cfeature.COASTLINE.with_scale("10m"),
        linewidth=0.6, edgecolor="black", zorder=4
    )

    xticks = np.arange(LON_MIN, LON_MAX + 0.1, 2)
    yticks = np.arange(LAT_MIN, LAT_MAX + 0.1, 1)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"{x}E" for x in xticks])
    ax.set_yticklabels([f"{y}N" for y in yticks])
    ax.tick_params(labelsize=14)
    ax.set_title(title, fontsize=17, fontweight="bold")

    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.015, pos.y0, 0.02, pos.height])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(colorbar_label, fontsize=14)
    cbar.ax.tick_params(labelsize=12)

    save_cropped_figure(fig, path)
    print("Saved:", path)


# ============================================================
# 17. PLOT SPATIAL RMSE, BIAS AND MEAN SST
# ============================================================

def plot_all_maps(spatial, predictions, observations, fvcom, mask, lon, lat):
    print("\n" + "=" * 70)
    print("Plotting maps")
    print("=" * 70)

    lon_grid, lat_grid = np.meshgrid(lon, lat)

    rmse_vmax = max(
        np.nanmax(spatial["rmse_model"]),
        np.nanmax(spatial["rmse_fvcom"])
    )

    draw_map(
        spatial["rmse_fvcom"], lon_grid, lat_grid,
        "FVCOM RMSE", os.path.join(OUTPUT_DIR, "FVCOM_RMSE.png"),
        "turbo", 0, rmse_vmax, "RMSE (°C)"
    )
    draw_map(
        spatial["rmse_model"], lon_grid, lat_grid,
        "MSCT-PE-FVCOM RMSE",
        os.path.join(OUTPUT_DIR, "MSCT-PE-FVCOM_RMSE.png"),
        "turbo", 0, rmse_vmax, "RMSE (°C)"
    )

    improvement = spatial["improvement"]
    improvement_vmax = max(np.nanmax(np.abs(improvement)), 1e-6)
    draw_map(
        improvement, lon_grid, lat_grid,
        "RMSE Improvement",
        os.path.join(OUTPUT_DIR, "MSCT-PE-FVCOM_RMSE_improvement.png"),
        "RdYlBu_r", -improvement_vmax, improvement_vmax,
        "FVCOM RMSE - MSCT RMSE (°C)"
    )

    bias_vmax = max(
        np.nanmax(np.abs(spatial["bias_model"])),
        np.nanmax(np.abs(spatial["bias_fvcom"])),
        1e-6
    )
    draw_map(
        spatial["bias_fvcom"], lon_grid, lat_grid,
        "FVCOM Bias", os.path.join(OUTPUT_DIR, "FVCOM_Bias.png"),
        "RdBu_r", -bias_vmax, bias_vmax, "Bias (°C)"
    )
    draw_map(
        spatial["bias_model"], lon_grid, lat_grid,
        "MSCT-PE-FVCOM Bias",
        os.path.join(OUTPUT_DIR, "MSCT-PE-FVCOM_Bias.png"),
        "RdBu_r", -bias_vmax, bias_vmax, "Bias (°C)"
    )

    obs = np.where(mask, observations, np.nan)
    fv = np.where(mask, fvcom, np.nan)
    pred = np.where(mask, predictions, np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obs_mean = np.nanmean(obs, axis=0)
        fv_mean = np.nanmean(fv, axis=0)
        pred_mean = np.nanmean(pred, axis=0)

    all_values = np.concatenate([
        obs_mean[np.isfinite(obs_mean)],
        fv_mean[np.isfinite(fv_mean)],
        pred_mean[np.isfinite(pred_mean)]
    ])
    if all_values.size == 0:
        raise ValueError("No valid mean SST values.")

    vmin = np.nanmin(all_values) - 1
    vmax = np.nanmax(all_values) + 1

    draw_map(
        obs_mean, lon_grid, lat_grid,
        "OSTIA Mean SST", os.path.join(OUTPUT_DIR, "OSTIA_mean_SST.png"),
        "turbo", vmin, vmax, "SST (°C)"
    )
    draw_map(
        fv_mean, lon_grid, lat_grid,
        "FVCOM Mean SST", os.path.join(OUTPUT_DIR, "FVCOM_mean_SST.png"),
        "turbo", vmin, vmax, "SST (°C)"
    )
    draw_map(
        pred_mean, lon_grid, lat_grid,
        "MSCT-PE-FVCOM Mean SST",
        os.path.join(OUTPUT_DIR, "MSCT-PE-FVCOM_mean_SST.png"),
        "turbo", vmin, vmax, "SST (°C)"
    )

# ============================================================
# 18. MAIN
# ============================================================

def main():
    print("=" * 80)
    print("COMPLETE MSCT-PE-FVCOM GFS EXTERNAL EVALUATION")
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

    print(
        "Expected evaluation days:",
        EXPECTED_DAYS
    )

    set_seed(46)
    device = get_device()

    # Recalculate normalization statistics from
    # the original ERA5 training data.
    calculate_era5_normalization()

    params = load_era5_normalization()

    # Directly load the 181-day GFS dataset.
    # No temporal slicing is performed.
    data = load_gfs_data(params)

    # Load original trained checkpoint.
    # No retraining or fine-tuning is performed.
    model = load_trained_model(device)

    predictions_norm = run_daily_inference(
        model,
        data,
        device
    )

    print("\nNormalized prediction diagnostics:")
    print("Min:", np.nanmin(predictions_norm))
    print("Max:", np.nanmax(predictions_norm))
    print("Mean:", np.nanmean(predictions_norm))
    print("Std:", np.nanstd(predictions_norm))

    predictions, observations, fvcom, mask = (
        recover_physical_fields(
            predictions_norm,
            data,
            params
        )
    )

    print("\nRecovered SST diagnostics:")
    print(
        "Prediction min/max:",
        np.nanmin(predictions),
        np.nanmax(predictions)
    )
    print(
        "Prediction mean/std:",
        np.nanmean(predictions),
        np.nanstd(predictions)
    )

    overall = evaluate_overall(
        predictions,
        observations,
        fvcom,
        mask
    )

    save_daily_predictions(
        predictions,
        observations,
        fvcom,
        mask,
        data["time"]
    )

    spatial = compute_spatial_metrics(
        predictions,
        observations,
        fvcom,
        mask
    )

    save_spatial_metrics(spatial)

    save_results(
        overall,
        spatial,
        predictions,
        observations,
        fvcom,
        mask,
        data["time"]
    )

    plot_all_maps(
        spatial,
        predictions,
        observations,
        fvcom,
        mask,
        data["lon"],
        data["lat"]
    )

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETED")
    print("=" * 80)

    print("\nFVCOM RMSE:", overall["fvcom_rmse"])
    print("MSCT RMSE:", overall["corrected_rmse"])
    print(
        "RMSE improvement:",
        overall["rmse_improvement_percent"],
        "%"
    )

    print("\nFVCOM MAE:", overall["fvcom_mae"])
    print("MSCT MAE:", overall["corrected_mae"])
    print(
        "MAE improvement:",
        overall["mae_improvement_percent"],
        "%"
    )

    print("\nFVCOM Bias:", overall["fvcom_bias"])
    print("MSCT Bias:", overall["corrected_bias"])

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("=" * 80)


if __name__ == "__main__":
    main()


