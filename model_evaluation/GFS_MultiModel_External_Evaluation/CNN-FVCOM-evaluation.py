import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import warnings
warnings.filterwarnings("ignore")

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from tqdm import tqdm


# ============================================================
# 1. PATHS
# ============================================================

# GFS-FVCOM MAT file:
# The file directly contains 2026-01-01 to 2026-06-30.
DATA_PATH = (
    r"D:\GFS sdp"
    r"\GFS_FVCOM_2026_0101_0630"
    r"\data_with_mask_GFS_2026_0101_0630.mat"
)

# Original ERA5-trained CNN-ResNet-SE checkpoint
CHECKPOINT_PATH = (
    r"D:\CNN\cnn模型"
    r"\best_cnn_resnet_se_model_2010_2023.pth"
)

# CNN-specific ERA5 normalization parameters
NORM_PATH_CANDIDATES = [
    r"D:\CNN\cnn模型\CNN_ERA5_normalization_parameters.npz",
    r"D:\CNN\cnn模型CNN_ERA5_normalization_parameters.npz",
]

# Output directory
OUTPUT_DIR = (
    r"D:\CNN\CNN-ResNet-SE-FVCOM-GFS-evaluation_2026_0101_0630"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

START_DATE = "2026-01-01"
END_DATE = "2026-06-30"

# The input MAT file directly contains the evaluation period.
EXPECTED_SAMPLES = 181

HEIGHT = 200
WIDTH = 120
INPUT_CHANNELS = 10

# Original data channel indices
INPUT_INDICES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 13]

# Original data channel 6 = FVCOM temperature
FVCOM_CHANNEL_INDEX = 6

# Prediction batch size
BATCH_SIZE = 1

RANDOM_SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 75)
print("CNN-ResNet-SE GFS EXTERNAL EVALUATION")
print("=" * 75)

print("Device:", DEVICE)
print("Evaluation period:", START_DATE, "to", END_DATE)
print("Expected evaluation samples:", EXPECTED_SAMPLES)
print("Input data already contains the complete evaluation period.")
print("No time slicing will be performed.")


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(RANDOM_SEED)


# ============================================================
# 4. LOAD CNN-SPECIFIC NORMALIZATION PARAMETERS
# ============================================================

NORM_PATH = None

for path in NORM_PATH_CANDIDATES:

    if os.path.exists(path):
        NORM_PATH = path
        break

if NORM_PATH is None:

    raise FileNotFoundError(
        "CNN normalization NPZ file not found.\n"
        "Please check the following paths:\n"
        + "\n".join(NORM_PATH_CANDIDATES)
    )

print("\nLoading CNN normalization parameters:")
print(NORM_PATH)

norm = np.load(NORM_PATH)

MEANS_X = norm["means_X"].astype(np.float32)
STDS_X = norm["stds_X"].astype(np.float32)

MEAN_Y = float(norm["Y_mean"])
STD_Y = float(norm["Y_std"])

if MEANS_X.shape != (10,):

    raise ValueError(
        f"Expected 10 input means, got {MEANS_X.shape}"
    )

if STDS_X.shape != (10,):

    raise ValueError(
        f"Expected 10 input standard deviations, got {STDS_X.shape}"
    )

if not np.all(np.isfinite(MEANS_X)):

    raise ValueError(
        "CNN input means contain invalid values."
    )

if not np.all(np.isfinite(STDS_X)):

    raise ValueError(
        "CNN input standard deviations contain invalid values."
    )

if np.any(STDS_X <= 0):

    raise ValueError(
        "CNN input standard deviations must be positive."
    )

if (
    not np.isfinite(MEAN_Y)
    or not np.isfinite(STD_Y)
    or STD_Y <= 0
):

    raise ValueError(
        "Invalid CNN target normalization parameters."
    )


print("\nCNN input normalization:")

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
    "air_temperature",
]

for i, name in enumerate(channel_names):

    print(
        f"{name:20s} "
        f"mean={MEANS_X[i]:.10f}, "
        f"std={STDS_X[i]:.10f}"
    )


print("\nCNN target normalization:")
print(f"Y_mean = {MEAN_Y:.10f}")
print(f"Y_std  = {STD_Y:.10f}")


# ============================================================
# 5. ORIGINAL CNN-RESNET-SE MODEL
# Exact architecture from the original training code
# ============================================================

class SEBlock(nn.Module):

    def __init__(self, channels, reduction=16):

        super(SEBlock, self).__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),

            nn.Conv2d(
                channels,
                channels // reduction,
                kernel_size=1,
                bias=True
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels // reduction,
                channels,
                kernel_size=1,
                bias=True
            ),

            nn.Sigmoid()
        )

    def forward(self, x):

        y = self.fc(x)

        return x * y


class ResidualBlock(nn.Module):

    def __init__(self, channels):

        super(ResidualBlock, self).__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(channels)
        )

        self.se = SEBlock(
            channels,
            reduction=16
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        residual = x

        out = self.block(x)

        out = self.se(out)

        out = out + residual

        out = self.relu(out)

        return out


class CNNResNetSE(nn.Module):

    def __init__(self, in_channels=10):

        super(CNNResNetSE, self).__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(
                in_channels,
                64,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(inplace=True)
        )

        self.layer1 = self._make_layer(64, 2)

        self.layer2 = self._make_layer(64, 2)

        self.layer3 = self._make_layer(64, 2)

        self.out = nn.Conv2d(
            64,
            1,
            kernel_size=1
        )

    def _make_layer(self, channels, blocks):

        layers = []

        for _ in range(blocks):

            layers.append(
                ResidualBlock(channels)
            )

        return nn.Sequential(*layers)

    def forward(self, x):

        x = self.stem(x)

        x = self.layer1(x)

        x = self.layer2(x)

        x = self.layer3(x)

        x = self.out(x)

        return x


# ============================================================
# 6. LOAD ORIGINAL CNN CHECKPOINT
# ============================================================

if not os.path.exists(CHECKPOINT_PATH):

    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

print("\nLoading original CNN-ResNet-SE checkpoint:")

model = CNNResNetSE(
    in_channels=10
).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE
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


# Handle DataParallel checkpoints
if len(state_dict) > 0:

    if all(
        key.startswith("module.")
        for key in state_dict.keys()
    ):

        state_dict = {
            key.replace("module.", "", 1): value
            for key, value in state_dict.items()
        }


# Strict loading: all parameters must match.
model.load_state_dict(
    state_dict,
    strict=True
)

model.eval()

print("Original CNN checkpoint loaded successfully.")

total_params = sum(
    p.numel()
    for p in model.parameters()
)

print(f"Model parameter count: {total_params:,}")


# ============================================================
# 7. LOAD GFS-FVCOM MAT DATA
# ============================================================

print("\nLoading GFS-FVCOM data:")

if not os.path.exists(DATA_PATH):

    raise FileNotFoundError(
        f"GFS MAT file not found: {DATA_PATH}"
    )

with h5py.File(DATA_PATH, "r") as f:

    if "data" not in f:

        raise KeyError(
            "Dataset 'data' was not found in the MAT file."
        )

    raw_data = f["data"][:]


print("Original HDF5 shape:", raw_data.shape)

# MATLAB HDF5:
# (120, 200, 14, 181)
#
# Python:
# (181, 14, 200, 120)

data = np.transpose(
    raw_data,
    (3, 2, 1, 0)
).astype(np.float32)

del raw_data

print("Transposed data shape:", data.shape)

if data.ndim != 4:

    raise ValueError(
        "Unexpected data dimensions."
    )

if data.shape[1] != 14:

    raise ValueError(
        f"Expected 14 channels, got {data.shape[1]}"
    )

if data.shape[2:] != (HEIGHT, WIDTH):

    raise ValueError(
        f"Expected grid {(HEIGHT, WIDTH)}, "
        f"got {data.shape[2:]}"
    )

N = data.shape[0]

if N != EXPECTED_SAMPLES:

    raise ValueError(
        f"Expected {EXPECTED_SAMPLES} evaluation days, "
        f"but the MAT file contains {N} samples."
    )

print("\nGFS data loaded successfully.")

print("Evaluation sample count:", N)
print("Evaluation period:", START_DATE, "to", END_DATE)


# ============================================================
# 8. CREATE EVALUATION DATES
# ============================================================

dates = pd.date_range(
    start=START_DATE,
    end=END_DATE,
    freq="D"
)

if len(dates) != N:

    raise ValueError(
        f"Date count ({len(dates)}) does not match "
        f"sample count ({N})."
    )

print("\nEvaluation date range:")
print(dates[0])
print(dates[-1])
print("Number of dates:", len(dates))


# ============================================================
# 9. EXTRACT INPUTS, OSTIA AND FVCOM
# ============================================================

print("\nExtracting variables...")

X = data[:, INPUT_INDICES, :, :].copy()

Y_OSTIA = data[:, 0, :, :].copy()

Y_FVCOM = data[:, FVCOM_CHANNEL_INDEX, :, :].copy()

print("X shape:", X.shape)
print("OSTIA shape:", Y_OSTIA.shape)
print("FVCOM shape:", Y_FVCOM.shape)


# Coordinates
lon = data[0, 10, :, 0].copy()

lat = data[0, 11, 0, :].copy()

if not np.all(np.isfinite(lon)):

    raise ValueError(
        "Longitude contains invalid values."
    )

if not np.all(np.isfinite(lat)):

    raise ValueError(
        "Latitude contains invalid values."
    )


# Spatial dimension convention:
# SST arrays: (200, 120)
# Longitude: 200
# Latitude: 120
#
# meshgrid(lon, lat): (120, 200)
# Therefore field.T is used in pcolormesh.

if Y_FVCOM.shape[1:] != (len(lon), len(lat)):

    raise ValueError(
        "GFS SST dimensions do not match coordinate dimensions.\n"
        f"SST grid: {Y_FVCOM.shape[1:]}\n"
        f"Coordinate dimensions: ({len(lon)}, {len(lat)})"
    )

lon_grid, lat_grid = np.meshgrid(lon, lat)

print("Longitude range:", np.nanmin(lon), np.nanmax(lon))

print("Latitude range:", np.nanmin(lat), np.nanmax(lat))


# ============================================================
# 10. PREPROCESS INPUTS USING CNN ERA5 NORMALIZATION
# ============================================================

print("\nApplying CNN-specific ERA5 normalization...")

# Replace NaN and Inf using the corresponding CNN ERA5
# channel mean, NOT GFS means.

for i in range(INPUT_CHANNELS):

    xi = X[:, i, :, :]

    invalid = ~np.isfinite(xi)

    if np.any(invalid):

        xi[invalid] = MEANS_X[i]

        X[:, i, :, :] = xi


# Z-score normalization using CNN ERA5 parameters.
X = (
    X - MEANS_X.reshape(1, INPUT_CHANNELS, 1, 1)
) / (
    STDS_X.reshape(1, INPUT_CHANNELS, 1, 1) + 1e-8
)

X = X.astype(np.float32)

if not np.all(np.isfinite(X)):

    raise ValueError(
        "Non-finite values remain in normalized GFS inputs."
    )

print("Normalized input shape:", X.shape)

print("Input normalization completed.")


# ============================================================
# 11. MODEL INFERENCE
# ============================================================

print("\nStarting CNN inference...")

predictions = np.full(
    (N, HEIGHT, WIDTH),
    np.nan,
    dtype=np.float32
)

with torch.no_grad():

    for i in tqdm(range(N), desc="CNN prediction"):

        xb = torch.from_numpy(
            X[i:i + 1]
        ).to(DEVICE)

        # Original model output:
        # [1, 1, 200, 120]

        pred_norm = model(xb)

        # Convert to [200, 120]
        pred_norm = pred_norm.squeeze(0).squeeze(0)

        pred_norm = pred_norm.cpu().numpy()

        # Inverse normalization using CNN-specific parameters
        pred_sst = (
            pred_norm * STD_Y + MEAN_Y
        )

        predictions[i] = pred_sst.astype(np.float32)

        del xb, pred_norm


print("CNN inference completed.")


# ============================================================
# 12. BUILD VALID EVALUATION MASK
# ============================================================

print("\nBuilding evaluation mask...")

# Compare only where:
# 1. OSTIA is valid.
# 2. FVCOM is valid.
# 3. CNN prediction is valid.

valid_mask = (
    np.isfinite(Y_OSTIA)
    & np.isfinite(Y_FVCOM)
    & np.isfinite(predictions)
)

valid_count = int(np.sum(valid_mask))

print("Total valid grid-time points:", valid_count)

if valid_count == 0:

    raise RuntimeError(
        "No valid evaluation points were found."
    )


# ============================================================
# 13. OVERALL METRICS
# ============================================================

def calculate_metrics(pred, obs):

    valid = (
        np.isfinite(pred)
        & np.isfinite(obs)
    )

    pred = pred[valid].astype(np.float64)

    obs = obs[valid].astype(np.float64)

    if len(obs) == 0:

        return {
            "N": 0,
            "RMSE": np.nan,
            "MAE": np.nan,
            "Bias": np.nan
        }

    error = pred - obs

    return {
        "N": len(error),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "MAE": float(np.mean(np.abs(error))),
        "Bias": float(np.mean(error))
    }


fvcom_metrics = calculate_metrics(
    Y_FVCOM[valid_mask],
    Y_OSTIA[valid_mask]
)

cnn_metrics = calculate_metrics(
    predictions[valid_mask],
    Y_OSTIA[valid_mask]
)


if (
    np.isfinite(fvcom_metrics["RMSE"])
    and fvcom_metrics["RMSE"] > 0
):

    rmse_improvement = (
        (fvcom_metrics["RMSE"] - cnn_metrics["RMSE"])
        / fvcom_metrics["RMSE"] * 100
    )

else:

    rmse_improvement = np.nan


if (
    np.isfinite(fvcom_metrics["MAE"])
    and fvcom_metrics["MAE"] > 0
):

    mae_improvement = (
        (fvcom_metrics["MAE"] - cnn_metrics["MAE"])
        / fvcom_metrics["MAE"] * 100
    )

else:

    mae_improvement = np.nan


print("\n" + "=" * 75)
print("OVERALL EVALUATION RESULTS")
print("=" * 75)

print("\nFVCOM:")

print(f"N    = {fvcom_metrics['N']:,}")

print(f"RMSE = {fvcom_metrics['RMSE']:.4f} °C")

print(f"MAE  = {fvcom_metrics['MAE']:.4f} °C")

print(f"Bias = {fvcom_metrics['Bias']:.4f} °C")


print("\nCNN-ResNet-SE:")

print(f"N    = {cnn_metrics['N']:,}")

print(f"RMSE = {cnn_metrics['RMSE']:.4f} °C")

print(f"MAE  = {cnn_metrics['MAE']:.4f} °C")

print(f"Bias = {cnn_metrics['Bias']:.4f} °C")


print("\nImprovement:")

print(f"RMSE improvement = {rmse_improvement:.2f}%")

print(f"MAE improvement  = {mae_improvement:.2f}%")


# ============================================================
# 14. SAVE OVERALL METRICS
# ============================================================

overall_df = pd.DataFrame([
    {
        "Model": "FVCOM",
        **fvcom_metrics
    },
    {
        "Model": "CNN-ResNet-SE",
        **cnn_metrics
    }
])

overall_df["RMSE_improvement_percent"] = [
    0.0,
    rmse_improvement
]

overall_df["MAE_improvement_percent"] = [
    0.0,
    mae_improvement
]

overall_csv = os.path.join(
    OUTPUT_DIR,
    "overall_metrics.csv"
)

overall_df.to_csv(
    overall_csv,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 15. DAILY EVALUATION
# ============================================================

print("\nCalculating daily metrics...")

daily_records = []

for i in range(N):

    day_mask = valid_mask[i]

    fvcom_day = calculate_metrics(
        Y_FVCOM[i][day_mask],
        Y_OSTIA[i][day_mask]
    )

    cnn_day = calculate_metrics(
        predictions[i][day_mask],
        Y_OSTIA[i][day_mask]
    )


    if (
        np.isfinite(fvcom_day["RMSE"])
        and fvcom_day["RMSE"] > 0
    ):

        daily_rmse_improvement = (
            (fvcom_day["RMSE"] - cnn_day["RMSE"])
            / fvcom_day["RMSE"] * 100
        )

    else:

        daily_rmse_improvement = np.nan


    if (
        np.isfinite(fvcom_day["MAE"])
        and fvcom_day["MAE"] > 0
    ):

        daily_mae_improvement = (
            (fvcom_day["MAE"] - cnn_day["MAE"])
            / fvcom_day["MAE"] * 100
        )

    else:

        daily_mae_improvement = np.nan


    daily_records.append({

        "Date": dates[i].strftime("%Y-%m-%d"),

        "Valid_points": fvcom_day["N"],

        "FVCOM_RMSE": fvcom_day["RMSE"],

        "FVCOM_MAE": fvcom_day["MAE"],

        "FVCOM_Bias": fvcom_day["Bias"],

        "CNN_RMSE": cnn_day["RMSE"],

        "CNN_MAE": cnn_day["MAE"],

        "CNN_Bias": cnn_day["Bias"],

        "RMSE_improvement_percent": daily_rmse_improvement,

        "MAE_improvement_percent": daily_mae_improvement

    })


daily_df = pd.DataFrame(daily_records)

daily_csv = os.path.join(
    OUTPUT_DIR,
    "daily_metrics.csv"
)

daily_df.to_csv(
    daily_csv,
    index=False,
    encoding="utf-8-sig"
)

print("Daily metrics saved.")


# ============================================================
# 16. SPATIAL METRICS
# ============================================================

print("\nCalculating spatial metrics...")

# Error = model SST - OSTIA SST

error_fvcom = Y_FVCOM - Y_OSTIA

error_cnn = predictions - Y_OSTIA


spatial_count = np.sum(
    valid_mask,
    axis=0
)


spatial_rmse_fvcom = np.full(
    (HEIGHT, WIDTH),
    np.nan,
    dtype=np.float32
)

spatial_mae_fvcom = np.full_like(
    spatial_rmse_fvcom,
    np.nan
)

spatial_bias_fvcom = np.full_like(
    spatial_rmse_fvcom,
    np.nan
)

spatial_rmse_cnn = np.full_like(
    spatial_rmse_fvcom,
    np.nan
)

spatial_mae_cnn = np.full_like(
    spatial_rmse_fvcom,
    np.nan
)

spatial_bias_cnn = np.full_like(
    spatial_rmse_fvcom,
    np.nan
)


for j in range(HEIGHT):

    for k in range(WIDTH):

        m = valid_mask[:, j, k]

        if not np.any(m):

            continue

        ef = error_fvcom[m, j, k].astype(np.float64)

        ec = error_cnn[m, j, k].astype(np.float64)


        spatial_rmse_fvcom[j, k] = np.sqrt(
            np.mean(ef ** 2)
        )

        spatial_mae_fvcom[j, k] = np.mean(
            np.abs(ef)
        )

        spatial_bias_fvcom[j, k] = np.mean(ef)


        spatial_rmse_cnn[j, k] = np.sqrt(
            np.mean(ec ** 2)
        )

        spatial_mae_cnn[j, k] = np.mean(
            np.abs(ec)
        )

        spatial_bias_cnn[j, k] = np.mean(ec)


with np.errstate(divide="ignore", invalid="ignore"):

    spatial_rmse_improvement = (
        (spatial_rmse_fvcom - spatial_rmse_cnn)
        / spatial_rmse_fvcom * 100
    )

    spatial_mae_improvement = (
        (spatial_mae_fvcom - spatial_mae_cnn)
        / spatial_mae_fvcom * 100
    )


spatial_rmse_improvement[
    ~np.isfinite(spatial_rmse_improvement)
] = np.nan

spatial_mae_improvement[
    ~np.isfinite(spatial_mae_improvement)
] = np.nan


# ============================================================
# 17. SAVE NUMERICAL OUTPUTS
# ============================================================

print("\nSaving numerical results...")

np.save(
    os.path.join(OUTPUT_DIR, "CNN_predictions.npy"),
    predictions
)

np.save(
    os.path.join(OUTPUT_DIR, "OSTIA_SST.npy"),
    Y_OSTIA
)

np.save(
    os.path.join(OUTPUT_DIR, "FVCOM_SST.npy"),
    Y_FVCOM
)

np.save(
    os.path.join(OUTPUT_DIR, "valid_mask.npy"),
    valid_mask
)


np.savez_compressed(
    os.path.join(OUTPUT_DIR, "spatial_metrics.npz"),

    spatial_count=spatial_count,

    spatial_rmse_fvcom=spatial_rmse_fvcom,

    spatial_mae_fvcom=spatial_mae_fvcom,

    spatial_bias_fvcom=spatial_bias_fvcom,

    spatial_rmse_cnn=spatial_rmse_cnn,

    spatial_mae_cnn=spatial_mae_cnn,

    spatial_bias_cnn=spatial_bias_cnn,

    spatial_rmse_improvement=spatial_rmse_improvement,

    spatial_mae_improvement=spatial_mae_improvement,

    lon=lon,

    lat=lat
)


# ============================================================
# 18. PLOTTING CONFIGURATION
# ============================================================

plt.rcParams.update({

    "font.family": "serif",

    "font.serif": ["Times New Roman"],

    "font.size": 11,

    "axes.labelsize": 11,

    "axes.titlesize": 12,

    "xtick.labelsize": 9,

    "ytick.labelsize": 9,

    "figure.dpi": 300,

    "savefig.dpi": 300,

    "axes.unicode_minus": False

})


try:

    import cartopy.crs as ccrs

    import cartopy.feature as cfeature

    HAS_CARTOPY = True

except ImportError:

    HAS_CARTOPY = False

    print(
        "\nCartopy is unavailable. "
        "Maps will be plotted without geographic coastlines."
    )


# ============================================================
# 19. SPATIAL PLOTTING FUNCTION
# ============================================================

def plot_spatial_map(
    field,
    title,
    filename,
    cmap="turbo",
    vmin=None,
    vmax=None,
    label="Temperature (°C)"
):

    fig = plt.figure(figsize=(9, 6))

    if HAS_CARTOPY:

        ax = plt.axes(
            projection=ccrs.PlateCarree()
        )

        ax.set_extent(
            [
                np.nanmin(lon),
                np.nanmax(lon),
                np.nanmin(lat),
                np.nanmax(lat)
            ],
            crs=ccrs.PlateCarree()
        )

        ax.add_feature(
            cfeature.LAND,
            facecolor="lightgray",
            zorder=2
        )

        ax.coastlines(
            resolution="10m",
            linewidth=0.6
        )

        mesh = ax.pcolormesh(
            lon_grid,
            lat_grid,
            field.T,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            shading="auto",
            transform=ccrs.PlateCarree()
        )

        gl = ax.gridlines(
            draw_labels=True,
            linewidth=0.3,
            alpha=0.5,
            linestyle="--"
        )

        gl.top_labels = False

        gl.right_labels = False

    else:

        ax = plt.gca()

        mesh = ax.pcolormesh(
            lon_grid,
            lat_grid,
            field.T,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            shading="auto"
        )

        ax.set_xlabel("Longitude (°E)")

        ax.set_ylabel("Latitude (°N)")


    ax.set_title(title)

    cbar = plt.colorbar(
        mesh,
        ax=ax,
        orientation="vertical",
        pad=0.03,
        shrink=0.85
    )

    cbar.set_label(label)

    plt.tight_layout()

    save_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    plt.savefig(
        save_path,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", save_path)


# ============================================================
# 20. SPATIAL RMSE / MAE / BIAS MAPS
# ============================================================

print("\nGenerating spatial maps...")


plot_spatial_map(
    spatial_rmse_fvcom,
    "FVCOM SST RMSE",
    "spatial_RMSE_FVCOM.png",
    cmap="turbo",
    label="RMSE (°C)"
)


plot_spatial_map(
    spatial_rmse_cnn,
    "CNN-ResNet-SE SST RMSE",
    "spatial_RMSE_CNN.png",
    cmap="turbo",
    label="RMSE (°C)"
)


plot_spatial_map(
    spatial_mae_fvcom,
    "FVCOM SST MAE",
    "spatial_MAE_FVCOM.png",
    cmap="turbo",
    label="MAE (°C)"
)


plot_spatial_map(
    spatial_mae_cnn,
    "CNN-ResNet-SE SST MAE",
    "spatial_MAE_CNN.png",
    cmap="turbo",
    label="MAE (°C)"
)


plot_spatial_map(
    spatial_bias_fvcom,
    "FVCOM SST Bias",
    "spatial_Bias_FVCOM.png",
    cmap="RdBu_r",
    label="Bias (°C)"
)


plot_spatial_map(
    spatial_bias_cnn,
    "CNN-ResNet-SE SST Bias",
    "spatial_Bias_CNN.png",
    cmap="RdBu_r",
    label="Bias (°C)"
)


plot_spatial_map(
    spatial_rmse_improvement,
    "CNN RMSE Improvement",
    "spatial_RMSE_improvement.png",
    cmap="RdYlGn",
    label="RMSE improvement (%)"
)


plot_spatial_map(
    spatial_mae_improvement,
    "CNN MAE Improvement",
    "spatial_MAE_improvement.png",
    cmap="RdYlGn",
    label="MAE improvement (%)"
)


# ============================================================
# 21. MEAN SST MAPS
# ============================================================

mean_ostia = np.full(
    (HEIGHT, WIDTH),
    np.nan,
    dtype=np.float32
)

mean_fvcom = np.full_like(
    mean_ostia,
    np.nan
)

mean_cnn = np.full_like(
    mean_ostia,
    np.nan
)


for j in range(HEIGHT):

    for k in range(WIDTH):

        m = valid_mask[:, j, k]

        if not np.any(m):

            continue

        mean_ostia[j, k] = np.mean(
            Y_OSTIA[m, j, k]
        )

        mean_fvcom[j, k] = np.mean(
            Y_FVCOM[m, j, k]
        )

        mean_cnn[j, k] = np.mean(
            predictions[m, j, k]
        )


plot_spatial_map(
    mean_ostia,
    "Mean OSTIA SST",
    "mean_SST_OSTIA.png",
    cmap="turbo",
    label="SST (°C)"
)


plot_spatial_map(
    mean_fvcom,
    "Mean FVCOM SST",
    "mean_SST_FVCOM.png",
    cmap="turbo",
    label="SST (°C)"
)


plot_spatial_map(
    mean_cnn,
    "Mean CNN-ResNet-SE SST",
    "mean_SST_CNN.png",
    cmap="turbo",
    label="SST (°C)"
)


# ============================================================
# 22. DAILY METRIC PLOTS
# ============================================================

print("\nGenerating daily metric plots...")

fig, axes = plt.subplots(
    2,
    1,
    figsize=(12, 8),
    sharex=True
)


axes[0].plot(
    dates,
    daily_df["FVCOM_RMSE"],
    label="FVCOM",
    linewidth=1.2
)

axes[0].plot(
    dates,
    daily_df["CNN_RMSE"],
    label="CNN-ResNet-SE",
    linewidth=1.2
)

axes[0].set_ylabel("RMSE (°C)")

axes[0].legend()

axes[0].grid(alpha=0.3)


axes[1].plot(
    dates,
    daily_df["FVCOM_MAE"],
    label="FVCOM",
    linewidth=1.2
)

axes[1].plot(
    dates,
    daily_df["CNN_MAE"],
    label="CNN-ResNet-SE",
    linewidth=1.2
)

axes[1].set_ylabel("MAE (°C)")

axes[1].set_xlabel("Date")

axes[1].legend()

axes[1].grid(alpha=0.3)


fig.autofmt_xdate()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "daily_RMSE_MAE.png"
    ),
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# 23. SAVE SUMMARY
# ============================================================

summary_path = os.path.join(
    OUTPUT_DIR,
    "evaluation_summary.txt"
)

with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "CNN-ResNet-SE GFS External Evaluation\n"
    )

    f.write("=" * 60 + "\n")

    f.write(
        f"Evaluation period: {START_DATE} to {END_DATE}\n"
    )

    f.write(
        f"Number of evaluation samples: {N}\n"
    )

    f.write(
        f"Valid grid-time points: {valid_count:,}\n"
    )

    f.write(
        f"\nData file: {DATA_PATH}\n"
    )

    f.write(
        f"Checkpoint: {CHECKPOINT_PATH}\n"
    )

    f.write(
        f"Normalization file: {NORM_PATH}\n"
    )

    f.write(
        f"\nCNN Y_mean: {MEAN_Y:.10f}\n"
    )

    f.write(
        f"CNN Y_std: {STD_Y:.10f}\n"
    )


    f.write("\nFVCOM metrics:\n")

    f.write(
        f"RMSE: {fvcom_metrics['RMSE']:.6f}\n"
    )

    f.write(
        f"MAE: {fvcom_metrics['MAE']:.6f}\n"
    )

    f.write(
        f"Bias: {fvcom_metrics['Bias']:.6f}\n"
    )


    f.write("\nCNN-ResNet-SE metrics:\n")

    f.write(
        f"RMSE: {cnn_metrics['RMSE']:.6f}\n"
    )

    f.write(
        f"MAE: {cnn_metrics['MAE']:.6f}\n"
    )

    f.write(
        f"Bias: {cnn_metrics['Bias']:.6f}\n"
    )


    f.write("\nImprovement:\n")

    f.write(
        f"RMSE: {rmse_improvement:.4f}%\n"
    )

    f.write(
        f"MAE: {mae_improvement:.4f}%\n"
    )


# ============================================================
# 24. FINISH
# ============================================================

print("\n" + "=" * 75)

print("CNN-RESNET-SE GFS EVALUATION COMPLETED")

print("=" * 75)


print("\nOverall results:")

print(overall_df.to_string(index=False))


print("\nOutput directory:")

print(OUTPUT_DIR)


print("\nImportant:")

print(
    "1. Original ERA5-trained CNN checkpoint was retained."
)

print(
    "2. CNN-specific ERA5 normalization parameters were used."
)

print(
    "3. No model retraining or fine-tuning was performed."
)

print(
    "4. Predictions were inverse-normalized using CNN Y parameters."
)

print(
    "5. Evaluation was conducted against OSTIA SST."
)

print(
    "6. The input MAT file directly contains the 181-day evaluation period."
)

print(
    "7. No additional time slicing was performed."
)

print("\nAll tasks completed.")
