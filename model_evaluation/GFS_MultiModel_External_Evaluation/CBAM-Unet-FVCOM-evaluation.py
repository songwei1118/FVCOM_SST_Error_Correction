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
from torch.utils.data import Dataset, DataLoader

import cartopy.crs as ccrs
import cartopy.feature as cfeature

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"]
})
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# 1. Configuration
# ============================================================

ERA5_MAT_PATH = (
    r"D:\CNN\春季数据处理\output_2010_2023_full_year_strict"
    r"\data_with_mask_2010_2023_full_year.mat"
)

# GFS MAT file directly contains the evaluation period:
# 2026-01-01 to 2026-06-30 (181 days).
GFS_MAT_PATH = (
    r"D:\GFS sdp"
    r"\GFS_FVCOM_2026_0101_0630"
    r"\data_with_mask_GFS_2026_0101_0630.mat"
)

MODEL_PATH = (
    r"D:\CNN\CBAM_Unet模型\results_UNet_CBAM_year_2010_2023"
    r"\best_resunet_model_cbamunet.pth"
)

OUTPUT_DIR = (
    r".\CBAM-Unet-FVCOM-GFS-external-evaluation_2026_0101_0630"
)

# Target evaluation period.
START_DATE = "2026-01-01"
END_DATE = "2026-06-30"
EXPECTED_DAYS = 181

RANDOM_SEED = 46
BATCH_SIZE = 1
NUM_WORKERS = 0

# MAT channel order:
# 0 SST, 1 U10, 2 V10, 3 short_wave, 4 long_wave,
# 5 air_pressure, 6 FVCOM_temp, 7 FVCOM_km,
# 8 FVCOM_u, 9 FVCOM_v, 10 lon, 11 lat,
# 12 time, 13 air_temperature
INPUT_CHANNELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 13]

# FVCOM SST is the sixth input channel (zero-based position 5).
FVCOM_CHANNEL_IN_X = 5

EXPECTED_HEIGHT = 200
EXPECTED_WIDTH = 120


# ============================================================
# 2. Reproducibility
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
# 3. CBAM modules
#    Original architecture retained.
# ============================================================

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()

        mid = max(1, channels // reduction)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()

        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            2, 1, kernel_size,
            padding=padding,
            bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        x_cat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x_cat))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


# ============================================================
# 4. Residual convolution block
# ============================================================

class ResDoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels, out_channels,
                3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels)
        )

        self.relu = nn.ReLU(inplace=True)
        self.cbam = CBAM(out_channels)

        self.residual = (
            nn.Conv2d(
                in_channels, out_channels,
                1, bias=False
            )
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):
        out = self.conv(x)
        out = self.cbam(out)
        res = self.residual(x)
        return self.relu(out + res)


# ============================================================
# 5. Original ResUNet-CBAM architecture
# ============================================================

class ResUNet(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.enc1 = ResDoubleConv(in_channels, 32)
        self.enc2 = ResDoubleConv(32, 64)
        self.enc3 = ResDoubleConv(64, 128)
        self.enc4 = ResDoubleConv(128, 256)

        self.pool = nn.MaxPool2d(2)
        self.bottleneck = ResDoubleConv(256, 512)

        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec4 = ResDoubleConv(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = ResDoubleConv(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = ResDoubleConv(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = ResDoubleConv(64, 32)

        self.final = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(self._pad_and_concat(self.up4(b), e4))
        d3 = self.dec3(self._pad_and_concat(self.up3(d4), e3))
        d2 = self.dec2(self._pad_and_concat(self.up2(d3), e2))
        d1 = self.dec1(self._pad_and_concat(self.up1(d2), e1))

        return self.final(d1)

    @staticmethod
    def _pad_and_concat(upsampled, bypass):
        diff_y = bypass.size(2) - upsampled.size(2)
        diff_x = bypass.size(3) - upsampled.size(3)

        upsampled = nn.functional.pad(
            upsampled,
            [
                diff_x // 2,
                diff_x - diff_x // 2,
                diff_y // 2,
                diff_y - diff_y // 2
            ]
        )

        return torch.cat([upsampled, bypass], dim=1)


# ============================================================
# 6. Calculate original ERA5 normalization parameters
# ============================================================

def calculate_era5_normalization(file_path):
    print("\n" + "=" * 70)
    print("Calculating original ERA5 normalization parameters")
    print("=" * 70)

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"ERA5 MAT file not found:\n{file_path}"
        )

    with h5py.File(file_path, "r") as f:
        if "data" not in f:
            raise KeyError("'data' dataset not found in ERA5 MAT file.")

        dset = f["data"]
        raw_shape = dset.shape

        print("ERA5 raw shape:", raw_shape)

        if len(raw_shape) != 4 or raw_shape[2] != 14:
            raise ValueError(
                f"Unexpected ERA5 data dimensions: {raw_shape}"
            )

        n_samples = raw_shape[3]
        chunk_size = 128

        # ----------------------------------------------------
        # 6.1 Y statistics: all valid SST values in the
        # original ERA5/OSTIA dataset, matching training code.
        # ----------------------------------------------------
        y_sum = 0.0
        y_sum_sq = 0.0
        y_count = 0

        valid_samples = np.zeros(n_samples, dtype=bool)

        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)

            y_block = dset[:, :, 0, start:end]
            y_block = np.transpose(y_block, (2, 1, 0))

            for j in range(y_block.shape[0]):
                valid_samples[start + j] = np.any(
                    np.isfinite(y_block[j])
                )

            valid_values = y_block[
                np.isfinite(y_block)
            ].astype(np.float64)

            if valid_values.size:
                y_sum += np.sum(valid_values, dtype=np.float64)
                y_sum_sq += np.sum(
                    valid_values ** 2, dtype=np.float64
                )
                y_count += valid_values.size

            del y_block

        if y_count == 0:
            raise ValueError("No valid OSTIA SST values found in ERA5 data.")

        Y_mean = y_sum / y_count
        Y_variance = max(y_sum_sq / y_count - Y_mean ** 2, 0.0)
        Y_std = np.sqrt(Y_variance)

        print(f"Y mean: {Y_mean:.8f}")
        print(f"Y std : {Y_std:.8f}")
        print(
            "Valid ERA5 samples:",
            int(valid_samples.sum()),
            "/",
            n_samples
        )

        # ----------------------------------------------------
        # 6.2 X statistics: use dates with valid OSTIA.
        # NaNs are excluded when calculating channel statistics.
        # ----------------------------------------------------
        means = np.zeros(len(INPUT_CHANNELS), dtype=np.float64)
        stds = np.zeros(len(INPUT_CHANNELS), dtype=np.float64)

        for channel_position, mat_channel in enumerate(INPUT_CHANNELS):
            total_sum = 0.0
            total_sum_sq = 0.0
            total_count = 0

            for start in range(0, n_samples, chunk_size):
                end = min(start + chunk_size, n_samples)

                selected_dates = valid_samples[start:end]
                if not np.any(selected_dates):
                    continue

                block = dset[:, :, mat_channel, start:end]
                block = np.transpose(block, (2, 1, 0))
                block = block[selected_dates]

                values = block[
                    np.isfinite(block)
                ].astype(np.float64)

                if values.size:
                    total_sum += np.sum(values, dtype=np.float64)
                    total_sum_sq += np.sum(
                        values ** 2, dtype=np.float64
                    )
                    total_count += values.size

                del block

            if total_count == 0:
                means[channel_position] = 0.0
                stds[channel_position] = 1.0
            else:
                channel_mean = total_sum / total_count
                channel_variance = max(
                    total_sum_sq / total_count - channel_mean ** 2,
                    0.0
                )
                means[channel_position] = channel_mean
                stds[channel_position] = np.sqrt(channel_variance)

            print(
                f"X channel {channel_position + 1:02d} "
                f"(MAT channel {mat_channel}): "
                f"mean={means[channel_position]:.8f}, "
                f"std={stds[channel_position]:.8f}"
            )

    # Match original training data type.
    means = means.astype(np.float32)
    stds = stds.astype(np.float32)
    Y_mean = np.float32(Y_mean)
    Y_std = np.float32(Y_std)

    print("\nERA5 normalization parameters calculated.")

    return means, stds, Y_mean, Y_std


# ============================================================
# 7. Load GFS external evaluation data
#    No temporal slicing is performed.
# ============================================================

def load_gfs_data(file_path, means, stds, Y_mean, Y_std):
    print("\n" + "=" * 70)
    print("Loading GFS external evaluation data")
    print("=" * 70)

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"GFS MAT file not found:\n{file_path}"
        )

    # Create evaluation dates directly.
    dates = pd.date_range(
        start=START_DATE,
        end=END_DATE,
        freq="D"
    )

    if len(dates) != EXPECTED_DAYS:
        raise ValueError(
            f"Expected {EXPECTED_DAYS} dates, got {len(dates)}."
        )

    print("\nEvaluation period:")
    print("Start:", START_DATE)
    print("End:", END_DATE)
    print("Expected days:", EXPECTED_DAYS)

    with h5py.File(file_path, "r") as f:
        if "data" not in f:
            raise KeyError("'data' dataset not found in GFS MAT file.")

        dset = f["data"]
        raw_shape = dset.shape

        print("\nGFS MAT shape:", raw_shape)

        expected_shape_prefix = (120, 200, 14)

        if len(raw_shape) != 4 or raw_shape[:3] != expected_shape_prefix:
            raise ValueError(
                "Unexpected GFS MAT dimensions.\n"
                f"Expected first three dimensions: {expected_shape_prefix}\n"
                f"Actual dimensions: {raw_shape}"
            )

        # The input MAT file should contain exactly 181 days.
        if raw_shape[3] != EXPECTED_DAYS:
            raise ValueError(
                f"GFS file contains {raw_shape[3]} samples, "
                f"but {EXPECTED_DAYS} samples are required for "
                f"{START_DATE} to {END_DATE}."
            )

        # Use all samples in the input file directly.
        N = raw_shape[3]

        if N != len(dates):
            raise ValueError(
                f"Number of GFS samples ({N}) does not match "
                f"number of evaluation dates ({len(dates)})."
            )

        H = EXPECTED_HEIGHT
        W = EXPECTED_WIDTH
        C = len(INPUT_CHANNELS)

        # ----------------------------------------------------
        # Coordinates are read from the first day.
        # Original spatial convention is retained:
        # data shape = (N, C, 200, 120)
        # lon length = 200
        # lat length = 120
        # ----------------------------------------------------
        lon_2d = np.transpose(
            dset[:, :, 10, 0], (1, 0)
        )
        lat_2d = np.transpose(
            dset[:, :, 11, 0], (1, 0)
        )

        lon = lon_2d[:, 0].astype(np.float32)
        lat = lat_2d[0, :].astype(np.float32)

        if len(lon) != H or len(lat) != W:
            raise ValueError(
                "GFS longitude/latitude dimensions do not match "
                f"expected H={H}, W={W}.\n"
                f"Actual lon length={len(lon)}, "
                f"lat length={len(lat)}."
            )

        # Allocate arrays for all 181 days.
        X = np.empty(
            (N, C, H, W),
            dtype=np.float32
        )
        Y = np.empty(
            (N, H, W),
            dtype=np.float32
        )
        mask = np.empty(
            (N, H, W),
            dtype=np.float32
        )

        # Read all days directly, without time slicing.
        for day in range(N):

            if day % 20 == 0 or day == N - 1:
                print(
                    f"Loading evaluation day {day + 1}/{N}: "
                    f"{dates[day].strftime('%Y-%m-%d')}"
                )

            # Target SST.
            y_day = dset[:, :, 0, day]
            y_day = np.transpose(y_day, (1, 0)).astype(np.float32)

            # Ten model input channels.
            for channel_position, mat_channel in enumerate(INPUT_CHANNELS):
                x_day = dset[:, :, mat_channel, day]
                x_day = np.transpose(x_day, (1, 0)).astype(np.float32)

                # Fill invalid GFS input values using the original
                # ERA5 training mean; do not calculate GFS statistics.
                invalid = ~np.isfinite(x_day)
                if np.any(invalid):
                    x_day[invalid] = means[channel_position]

                X[day, channel_position] = x_day

            # OSTIA valid-data mask.
            valid_mask = np.isfinite(y_day)
            mask[day] = valid_mask.astype(np.float32)

            # Match the original training treatment for target NaNs.
            y_day = np.where(np.isfinite(y_day), y_day, 0.0)
            Y[day] = y_day

    # Apply original ERA5 normalization parameters.
    print("\nApplying original ERA5 normalization parameters to GFS...")

    for i in range(len(INPUT_CHANNELS)):
        X[:, i] = (
            X[:, i] - means[i]
        ) / (
            stds[i] + 1e-8
        )

    Y = (Y - Y_mean) / (Y_std + 1e-8)

    print("\nGFS data loaded successfully.")
    print("X shape:", X.shape)
    print("Y shape:", Y.shape)
    print("Mask shape:", mask.shape)
    print("Evaluation dates:", dates[0], "to", dates[-1])
    print("Number of evaluation days:", N)
    print(f"Valid mask ratio: {mask.mean() * 100:.2f}%")

    print("\nGFS normalized input statistics:")
    for i, mat_channel in enumerate(INPUT_CHANNELS):
        print(
            f"Input {i + 1:02d} (MAT channel {mat_channel}): "
            f"mean={np.mean(X[:, i]):.4f}, "
            f"std={np.std(X[:, i]):.4f}"
        )

    return X, Y, mask, lon, lat, dates


# ============================================================
# 8. Dataset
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
            torch.from_numpy(self.X[idx]).float(),
            torch.from_numpy(self.Y[idx]).float(),
            torch.from_numpy(self.mask[idx]).float()
        )


# ============================================================
# 9. Load trained CBAM-Unet model
# ============================================================

def load_model(model_path, device):
    print("\n" + "=" * 70)
    print("Loading trained CBAM-Unet model")
    print("=" * 70)

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model checkpoint not found:\n{model_path}"
        )

    model = ResUNet(in_channels=10, out_channels=1)

    try:
        state_dict = torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        state_dict = torch.load(
            model_path,
            map_location=device
        )

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    print("Model checkpoint loaded successfully.")
    print("Model:", model_path)
    print("Device:", device)

    return model


# ============================================================
# 10. Inference and restore SST to degrees Celsius
# ============================================================

def predict_daily_fields(
    model, loader, device, means, stds, Y_mean, Y_std
):
    print("\n" + "=" * 70)
    print("Running GFS external inference")
    print("=" * 70)

    model.eval()

    predictions = []
    observations = []
    fvcom_fields = []
    masks = []

    with torch.no_grad():
        for day, (x, y, mask) in enumerate(loader):
            x = x.to(device)

            pred = model(x)

            pred_np = pred.squeeze(1).cpu().numpy()
            y_np = y.numpy()
            x_np = x.cpu().numpy()
            mask_np = mask.numpy()

            # Restore normalized SST to degrees Celsius.
            pred_denorm = pred_np * Y_std + Y_mean
            obs_denorm = y_np * Y_std + Y_mean

            # Restore FVCOM SST from its normalized input channel.
            fvcom_denorm = (
                x_np[:, FVCOM_CHANNEL_IN_X]
                * stds[FVCOM_CHANNEL_IN_X]
                + means[FVCOM_CHANNEL_IN_X]
            )

            predictions.append(pred_denorm)
            observations.append(obs_denorm)
            fvcom_fields.append(fvcom_denorm)
            masks.append(mask_np)

            if day % 20 == 0 or day == len(loader) - 1:
                print(f"Inference: {day + 1}/{len(loader)}")

    predictions = np.concatenate(predictions, axis=0).astype(np.float32)
    observations = np.concatenate(observations, axis=0).astype(np.float32)
    fvcom_fields = np.concatenate(fvcom_fields, axis=0).astype(np.float32)
    masks = np.concatenate(masks, axis=0).astype(np.float32)

    print("\nInference completed.")
    print("Predictions:", predictions.shape)
    print("Observations:", observations.shape)
    print("FVCOM:", fvcom_fields.shape)
    print("Masks:", masks.shape)

    return predictions, observations, fvcom_fields, masks


# ============================================================
# 11. Overall and daily evaluation metrics
# ============================================================

def calculate_metrics(
    predictions, observations, fvcom_fields,
    masks, dates, output_dir
):
    print("\n" + "=" * 70)
    print("Calculating overall and daily evaluation metrics")
    print("=" * 70)

    valid = (
        (masks == 1)
        & np.isfinite(predictions)
        & np.isfinite(observations)
        & np.isfinite(fvcom_fields)
    )

    if not np.any(valid):
        raise ValueError("No valid grid points available for evaluation.")

    model_error = predictions[valid] - observations[valid]
    fvcom_error = fvcom_fields[valid] - observations[valid]

    model_rmse = np.sqrt(np.mean(model_error ** 2))
    fvcom_rmse = np.sqrt(np.mean(fvcom_error ** 2))
    model_mae = np.mean(np.abs(model_error))
    fvcom_mae = np.mean(np.abs(fvcom_error))
    model_bias = np.mean(model_error)
    fvcom_bias = np.mean(fvcom_error)

    rmse_improvement = (
        (fvcom_rmse - model_rmse) / (fvcom_rmse + 1e-12) * 100
    )
    mae_improvement = (
        (fvcom_mae - model_mae) / (fvcom_mae + 1e-12) * 100
    )

    print("\n========== Overall GFS External Evaluation ==========")
    print(f"FVCOM RMSE       : {fvcom_rmse:.4f} °C")
    print(f"CBAM-Unet RMSE   : {model_rmse:.4f} °C")
    print(f"RMSE improvement : {rmse_improvement:.2f}%")
    print(f"FVCOM MAE        : {fvcom_mae:.4f} °C")
    print(f"CBAM-Unet MAE    : {model_mae:.4f} °C")
    print(f"MAE improvement  : {mae_improvement:.2f}%")
    print(f"FVCOM Bias       : {fvcom_bias:.4f} °C")
    print(f"CBAM-Unet Bias   : {model_bias:.4f} °C")
    print(f"Valid grid points: {int(valid.sum())}")

    overall_results = {
        "FVCOM_RMSE": fvcom_rmse,
        "CBAM_Unet_RMSE": model_rmse,
        "RMSE_improvement_percent": rmse_improvement,
        "FVCOM_MAE": fvcom_mae,
        "CBAM_Unet_MAE": model_mae,
        "MAE_improvement_percent": mae_improvement,
        "FVCOM_Bias": fvcom_bias,
        "CBAM_Unet_Bias": model_bias,
        "Valid_grid_points": int(valid.sum())
    }

    pd.DataFrame([overall_results]).to_csv(
        os.path.join(output_dir, "CBAM-Unet-GFS-overall_metrics.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    daily_results = []

    for i, date in enumerate(dates):
        day_valid = (
            (masks[i] == 1)
            & np.isfinite(predictions[i])
            & np.isfinite(observations[i])
            & np.isfinite(fvcom_fields[i])
        )

        if not np.any(day_valid):
            continue

        pred_error = predictions[i][day_valid] - observations[i][day_valid]
        fvcom_error_day = (
            fvcom_fields[i][day_valid] - observations[i][day_valid]
        )

        pred_rmse = np.sqrt(np.mean(pred_error ** 2))
        fvcom_rmse_day = np.sqrt(np.mean(fvcom_error_day ** 2))
        pred_mae = np.mean(np.abs(pred_error))
        fvcom_mae_day = np.mean(np.abs(fvcom_error_day))
        pred_bias = np.mean(pred_error)
        fvcom_bias_day = np.mean(fvcom_error_day)

        daily_results.append({
            "Date": date.strftime("%Y-%m-%d"),
            "FVCOM_RMSE": fvcom_rmse_day,
            "CBAM_Unet_RMSE": pred_rmse,
            "RMSE_improvement_percent": (
                (fvcom_rmse_day - pred_rmse)
                / (fvcom_rmse_day + 1e-12) * 100
            ),
            "FVCOM_MAE": fvcom_mae_day,
            "CBAM_Unet_MAE": pred_mae,
            "MAE_improvement_percent": (
                (fvcom_mae_day - pred_mae)
                / (fvcom_mae_day + 1e-12) * 100
            ),
            "FVCOM_Bias": fvcom_bias_day,
            "CBAM_Unet_Bias": pred_bias,
            "Valid_grid_points": int(day_valid.sum())
        })

    daily_df = pd.DataFrame(daily_results)
    daily_df.to_csv(
        os.path.join(output_dir, "CBAM-Unet-GFS-daily_metrics.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDaily metrics saved:", len(daily_df), "days")

    return overall_results, daily_df


# ============================================================
# 12. Spatial RMSE and Bias statistics
# ============================================================

def calculate_spatial_statistics(
    predictions, observations, fvcom_fields, masks
):
    print("\nCalculating spatial statistics...")

    H, W = predictions.shape[1:]

    sum_sq_model = np.zeros((H, W), dtype=np.float64)
    sum_sq_fvcom = np.zeros((H, W), dtype=np.float64)
    sum_err_model = np.zeros((H, W), dtype=np.float64)
    sum_err_fvcom = np.zeros((H, W), dtype=np.float64)
    count = np.zeros((H, W), dtype=np.int32)

    for i in range(predictions.shape[0]):
        valid = (
            (masks[i] == 1)
            & np.isfinite(predictions[i])
            & np.isfinite(observations[i])
            & np.isfinite(fvcom_fields[i])
        )

        model_error = predictions[i] - observations[i]
        fvcom_error = fvcom_fields[i] - observations[i]

        sum_sq_model[valid] += model_error[valid] ** 2
        sum_sq_fvcom[valid] += fvcom_error[valid] ** 2
        sum_err_model[valid] += model_error[valid]
        sum_err_fvcom[valid] += fvcom_error[valid]
        count[valid] += 1

    valid_cells = count > 0

    rmse_model = np.full((H, W), np.nan, dtype=np.float32)
    rmse_fvcom = np.full((H, W), np.nan, dtype=np.float32)
    bias_model = np.full((H, W), np.nan, dtype=np.float32)
    bias_fvcom = np.full((H, W), np.nan, dtype=np.float32)

    rmse_model[valid_cells] = np.sqrt(
        sum_sq_model[valid_cells] / count[valid_cells]
    )
    rmse_fvcom[valid_cells] = np.sqrt(
        sum_sq_fvcom[valid_cells] / count[valid_cells]
    )
    bias_model[valid_cells] = (
        sum_err_model[valid_cells] / count[valid_cells]
    )
    bias_fvcom[valid_cells] = (
        sum_err_fvcom[valid_cells] / count[valid_cells]
    )

    improvement = rmse_fvcom - rmse_model
    improvement_pct = (
        improvement / (rmse_fvcom + 1e-8) * 100
    )

    improvement[~valid_cells] = np.nan
    improvement_pct[~valid_cells] = np.nan

    return (
        rmse_model, rmse_fvcom,
        bias_model, bias_fvcom,
        improvement, improvement_pct, count
    )


# ============================================================
# 13. Plot spatial maps
# ============================================================

def plot_spatial_map(
    data, lon, lat, title, save_path,
    cmap="turbo", vmin=None, vmax=None,
    colorbar_label="", symmetric=False
):
    lon_grid, lat_grid = np.meshgrid(lon, lat)

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_axes(
        [0.08, 0.15, 0.75, 0.75],
        projection=ccrs.PlateCarree()
    )

    if symmetric:
        finite_values = np.abs(data[np.isfinite(data)])
        abs_max = np.max(finite_values) if finite_values.size else 1.0
        if not np.isfinite(abs_max) or abs_max == 0:
            abs_max = 1.0
        vmin, vmax = -abs_max, abs_max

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
        linewidth=0.5,
        zorder=4
    )

    xticks = np.arange(117, 127.1, 2)
    yticks = np.arange(35.5, 41.6, 1)

    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xticklabels([f"{x}°E" for x in xticks], fontsize=13)
    ax.set_yticklabels([f"{y}°N" for y in yticks], fontsize=13)

    ax.set_title(title, fontsize=17, fontweight="bold", pad=10)

    pos = ax.get_position()
    cax = fig.add_axes([pos.x1 + 0.015, pos.y0, 0.02, pos.height])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(colorbar_label, fontsize=14)
    cbar.ax.tick_params(labelsize=12)

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.005
    )
    plt.close(fig)

    print("Saved:", save_path)


# ============================================================
# 14. Plot mean SST maps
# ============================================================

def plot_mean_sst_maps(
    predictions, observations, fvcom_fields,
    masks, lon, lat, output_dir
):
    print("\nPlotting mean SST maps...")

    pred_masked = np.where(masks == 1, predictions, np.nan)
    obs_masked = np.where(masks == 1, observations, np.nan)
    fvcom_masked = np.where(masks == 1, fvcom_fields, np.nan)

    pred_mean = np.nanmean(pred_masked, axis=0)
    obs_mean = np.nanmean(obs_masked, axis=0)
    fvcom_mean = np.nanmean(fvcom_masked, axis=0)

    all_min = min(
        np.nanmin(pred_mean),
        np.nanmin(obs_mean),
        np.nanmin(fvcom_mean)
    )
    all_max = max(
        np.nanmax(pred_mean),
        np.nanmax(obs_mean),
        np.nanmax(fvcom_mean)
    )

    vmin = max(-2, all_min - 2)
    vmax = min(35, all_max + 2)

    plot_spatial_map(
        obs_mean, lon, lat,
        "Satellite SST",
        os.path.join(output_dir, "CBAM-Unet-GFS-SST_satellite_mean.png"),
        cmap="turbo", vmin=vmin, vmax=vmax,
        colorbar_label="SST (°C)"
    )

    plot_spatial_map(
        fvcom_mean, lon, lat,
        "FVCOM SST",
        os.path.join(output_dir, "CBAM-Unet-GFS-SST_fvcom_mean.png"),
        cmap="turbo", vmin=vmin, vmax=vmax,
        colorbar_label="SST (°C)"
    )

    plot_spatial_map(
        pred_mean, lon, lat,
        "CBAM-Unet-FVCOM SST",
        os.path.join(output_dir, "CBAM-Unet-GFS-SST_model_mean.png"),
        cmap="turbo", vmin=vmin, vmax=vmax,
        colorbar_label="SST (°C)"
    )

    np.save(
        os.path.join(output_dir, "CBAM-Unet-GFS-SST_satellite_mean.npy"),
        obs_mean
    )
    np.save(
        os.path.join(output_dir, "CBAM-Unet-GFS-SST_fvcom_mean.npy"),
        fvcom_mean
    )
    np.save(
        os.path.join(output_dir, "CBAM-Unet-GFS-SST_model_mean.npy"),
        pred_mean
    )


# ============================================================
# 15. Main
# ============================================================

def main():
    set_seed(RANDOM_SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n" + "=" * 75)
    print("CBAM-Unet-FVCOM GFS EXTERNAL EVALUATION")
    print("=" * 75)

    print("Evaluation period:", START_DATE, "to", END_DATE)
    print("Expected evaluation days:", EXPECTED_DAYS)
    print("Temporal slicing: None (all input samples are used)")
    print("ERA5 file:", ERA5_MAT_PATH)
    print("GFS file:", GFS_MAT_PATH)
    print("Model:", MODEL_PATH)
    print("Output:", OUTPUT_DIR)

    # 1. Device.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("\nDevice:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # 2. Calculate original ERA5 normalization parameters.
    means, stds, Y_mean, Y_std = calculate_era5_normalization(
        ERA5_MAT_PATH
    )

    # Save normalization parameters for traceability.
    np.savez(
        os.path.join(
            OUTPUT_DIR,
            "CBAM-Unet-ERA5_normalization_parameters.npz"
        ),
        means=means,
        stds=stds,
        Y_mean=Y_mean,
        Y_std=Y_std,
        input_channels=np.array(INPUT_CHANNELS)
    )

    # 3. Load all 181 GFS days directly and normalize using ERA5 stats.
    X, Y, mask, lon, lat, dates = load_gfs_data(
        GFS_MAT_PATH,
        means,
        stds,
        Y_mean,
        Y_std
    )

    # 4. Dataset and DataLoader.
    dataset = OceanDataset(X, Y, mask)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    print("\nGFS evaluation samples:", len(dataset))

    np.save(
        os.path.join(
            OUTPUT_DIR,
            "CBAM-Unet-GFS-evaluation_dates.npy"
        ),
        np.array(dates.strftime("%Y-%m-%d"))
    )

    # 5. Load original trained CBAM-Unet.
    model = load_model(MODEL_PATH, device)

    # 6. Inference.
    predictions, observations, fvcom_fields, masks = predict_daily_fields(
        model=model,
        loader=loader,
        device=device,
        means=means,
        stds=stds,
        Y_mean=Y_mean,
        Y_std=Y_std
    )

    # 7. Save daily SST fields.
    print("\nSaving daily SST fields...")

    np.save(
        os.path.join(OUTPUT_DIR, "CBAM-Unet-GFS-test_predictions.npy"),
        predictions
    )
    np.save(
        os.path.join(OUTPUT_DIR, "CBAM-Unet-GFS-test_observations.npy"),
        observations
    )
    np.save(
        os.path.join(OUTPUT_DIR, "CBAM-Unet-GFS-test_fvcom.npy"),
        fvcom_fields
    )
    np.save(
        os.path.join(OUTPUT_DIR, "CBAM-Unet-GFS-test_mask.npy"),
        masks
    )

    print("Daily SST fields saved.")

    # 8. Overall and daily metrics.
    overall_results, daily_df = calculate_metrics(
        predictions,
        observations,
        fvcom_fields,
        masks,
        dates,
        OUTPUT_DIR
    )

    # 9. Spatial statistics.
    (
        rmse_model,
        rmse_fvcom,
        bias_model,
        bias_fvcom,
        improvement,
        improvement_pct,
        spatial_count
    ) = calculate_spatial_statistics(
        predictions,
        observations,
        fvcom_fields,
        masks
    )

    spatial_arrays = {
        "rmse_model": rmse_model,
        "rmse_fvcom": rmse_fvcom,
        "bias_model": bias_model,
        "bias_fvcom": bias_fvcom,
        "improvement": improvement,
        "improvement_pct": improvement_pct,
        "count": spatial_count
    }

    for name, array in spatial_arrays.items():
        np.save(
            os.path.join(OUTPUT_DIR, f"CBAM-Unet-GFS-{name}.npy"),
            array
        )

    print("Spatial statistics saved.")

    # 10. Spatial RMSE maps, using a common color scale.
    finite_rmse = np.concatenate([
        rmse_model[np.isfinite(rmse_model)],
        rmse_fvcom[np.isfinite(rmse_fvcom)]
    ])

    if finite_rmse.size == 0:
        raise ValueError("No finite spatial RMSE values to plot.")

    common_rmse_max = float(np.max(finite_rmse))

    plot_spatial_map(
        rmse_fvcom,
        lon,
        lat,
        "FVCOM RMSE",
        os.path.join(OUTPUT_DIR, "CBAM-Unet-GFS-RMSE_fvcom.png"),
        cmap="turbo",
        vmin=0,
        vmax=common_rmse_max,
        colorbar_label="RMSE (°C)"
    )

    plot_spatial_map(
        rmse_model,
        lon,
        lat,
        "CBAM-Unet-FVCOM RMSE",
        os.path.join(OUTPUT_DIR, "CBAM-Unet-GFS-RMSE_model.png"),
        cmap="turbo",
        vmin=0,
        vmax=common_rmse_max,
        colorbar_label="RMSE (°C)"
    )

    # 11. Spatial Bias maps.
    plot_spatial_map(
        bias_fvcom,
        lon,
        lat,
        "FVCOM Bias",
        os.path.join(OUTPUT_DIR, "CBAM-Unet-GFS-Bias_fvcom.png"),
        cmap="RdBu_r",
        colorbar_label="Bias (°C)",
        symmetric=True
    )

    plot_spatial_map(
        bias_model,
        lon,
        lat,
        "CBAM-Unet-FVCOM Bias",
        os.path.join(OUTPUT_DIR, "CBAM-Unet-GFS-Bias_model.png"),
        cmap="RdBu_r",
        colorbar_label="Bias (°C)",
        symmetric=True
    )

    # 12. Mean SST maps.
    plot_mean_sst_maps(
        predictions,
        observations,
        fvcom_fields,
        masks,
        lon,
        lat,
        OUTPUT_DIR
    )

    # 13. Save evaluation summary.
    summary_path = os.path.join(
        OUTPUT_DIR,
        "CBAM-Unet-GFS-evaluation_summary.txt"
    )

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("CBAM-Unet-FVCOM GFS External Evaluation\n")
        f.write("=" * 65 + "\n")
        f.write(f"Evaluation period: {START_DATE} to {END_DATE}\n")
        f.write(f"Evaluation days: {EXPECTED_DAYS}\n")
        f.write("Temporal slicing: None; all input samples were used.\n\n")

        f.write(f"ERA5 normalization file: {ERA5_MAT_PATH}\n")
        f.write(f"GFS input file: {GFS_MAT_PATH}\n")
        f.write(f"Model checkpoint: {MODEL_PATH}\n\n")

        f.write(f"Y mean: {float(Y_mean):.8f}\n")
        f.write(f"Y std: {float(Y_std):.8f}\n\n")

        f.write("Input channel normalization parameters:\n")
        for i, mat_channel in enumerate(INPUT_CHANNELS):
            f.write(
                f"Input {i + 1}: MAT channel {mat_channel}, "
                f"mean={means[i]:.8f}, std={stds[i]:.8f}\n"
            )

        f.write("\nOverall evaluation results:\n")
        for key, value in overall_results.items():
            f.write(f"{key}: {value}\n")

    print("\n" + "=" * 75)
    print("ALL CBAM-Unet GFS EXTERNAL EVALUATION TASKS COMPLETED!")
    print("=" * 75)
    print("Results directory:", os.path.abspath(OUTPUT_DIR))


if __name__ == "__main__":
    main()
