
import os
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Global font settings
# ============================================================

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


# ============================================================
# 1. Configuration
# ============================================================

# ------------------------------------------------------------
# 1.1 Reference files
# ------------------------------------------------------------

REFERENCE_DIR = (
    r"D:\CNN\Linear Regression"
    r"\LinearRegression-FVCOM-evaluation_2010_2023"
)

OBS_PATH = os.path.join(
    REFERENCE_DIR, "LR_test_observations.npy"
)

FVCOM_PATH = os.path.join(
    REFERENCE_DIR, "LR_test_fvcom.npy"
)

MASK_PATH = os.path.join(
    REFERENCE_DIR, "LR_test_mask.npy"
)

REFERENCE_INDEX_PATH = os.path.join(
    REFERENCE_DIR, "LR_test_indices.npy"
)


# ------------------------------------------------------------
# 1.2 Prediction files for all models
# ------------------------------------------------------------

PREDICTION_FILES = {

    # Traditional baseline models
    "LR-FVCOM": (
        r"D:\CNN\Linear Regression"
        r"\LinearRegression-FVCOM-evaluation_2010_2023"
        r"\LR_test_predictions.npy"
    ),

    "QM-FVCOM": (
        r"D:\CNN\QM模型"
        r"\QM-FVCOM-evaluation_2010_2023"
        r"\QM_test_predictions.npy"
    ),

    # CNN-based models
    "CNN-FVCOM": (
        r"D:\CNN\cnn模型"
        r"\CNN-FVCOM-results_2010_2023"
        r"\CNN_test_predictions.npy"
    ),

    "CNN-LSTM-FVCOM": (
        r"D:\CNN\convLSTM模型"
        r"\CNN-LSTM-results_2010_2023"
        r"\CNN-LSTM_test_predictions.npy"
    ),

    # U-Net models
    "SE-Unet-FVCOM": (
        r"D:\CNN\SE_Unet模型"
        r"\SE-Unet-results_2010_2023"
        r"\SE-Unet_test_predictions.npy"
    ),

    "SA-Unet-FVCOM": (
        r"D:\CNN\SA_Unet模型"
        r"\SA-Unet-results_2010_2023"
        r"\SA-Unet_test_predictions.npy"
    ),

    "CBAM-Unet-FVCOM": (
        r"D:\CNN\CBAM_Unet模型"
        r"\CBAM-Unet-results_2010_2023"
        r"\CBAM-Unet_test_predictions.npy"
    ),

    # Proposed model
    "MSCT-PE-FVCOM": (
        r"D:\CNN\convtransformer模型"
        r"\MSCT-PE-FVCOM-results_2010_2023"
        r"\MSCT-PE-FVCOM_test_predictions.npy"
    ),
}


# ------------------------------------------------------------
# 1.3 Optional test-index files
# ------------------------------------------------------------

MODEL_INDEX_FILES = {

    "LR-FVCOM": (
        r"D:\CNN\Linear Regression"
        r"\LinearRegression-FVCOM-evaluation_2010_2023"
        r"\LR_test_indices.npy"
    ),

    "QM-FVCOM": (
        r"D:\CNN\QM模型"
        r"\QM-FVCOM-evaluation_2010_2023"
        r"\QM_test_indices.npy"
    ),

    "CNN-FVCOM": None,
    "CNN-LSTM-FVCOM": None,
    "SE-Unet-FVCOM": None,
    "SA-Unet-FVCOM": None,
    "CBAM-Unet-FVCOM": None,
    "MSCT-PE-FVCOM": None,
}


# ------------------------------------------------------------
# 1.4 Bootstrap settings
# ------------------------------------------------------------

N_BOOTSTRAP = 5000
CONFIDENCE_LEVEL = 0.95
RANDOM_SEED = 46

OUTPUT_DIR = "./Bootstrap_Robustness_Analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. Utility functions
# ============================================================

def load_npy(path, name):
    """Load a NumPy file and check whether it exists."""

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{name} file not found:\n{path}"
        )

    data = np.load(path, allow_pickle=False)

    print(
        f"[Loaded] {name}: "
        f"shape={data.shape}, dtype={data.dtype}"
    )

    return data


def normalize_prediction_shape(data, name):
    """
    Convert prediction arrays to (N, H, W).

    Supported:
        (N, H, W)
        (N, 1, H, W)
    """

    data = np.asarray(data, dtype=np.float64)

    if data.ndim == 4:
        if data.shape[1] == 1:
            data = data[:, 0, :, :]
        else:
            raise ValueError(
                f"{name} has unsupported 4D shape: {data.shape}"
            )

    if data.ndim != 3:
        raise ValueError(
            f"{name} must have shape (N,H,W), "
            f"but received {data.shape}"
        )

    return data


def load_and_check_indices(
    index_path,
    reference_indices,
    model_name,
    prediction_length
):
    """
    Check whether a model uses exactly the same test dates.

    If index_path is None, the prediction sequence must have
    the same chronological order as the reference sequence.
    """

    if index_path is None:
        print(
            f"[Warning] {model_name}: no index file specified. "
            "The prediction date order must be verified manually."
        )
        return

    model_indices = np.load(
        index_path,
        allow_pickle=False
    ).reshape(-1)

    if len(model_indices) != prediction_length:
        raise ValueError(
            f"{model_name}: index length does not match "
            "prediction length."
        )

    if not np.array_equal(
        model_indices,
        reference_indices
    ):
        raise ValueError(
            f"{model_name}: test indices do not match "
            "the reference test indices."
        )

    print(
        f"[Index check passed] {model_name}: "
        f"{len(model_indices)} test dates."
    )


def percentile_ci(values, confidence_level=0.95):
    """Calculate percentile confidence intervals."""

    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan

    alpha = 1.0 - confidence_level

    lower = np.percentile(
        values,
        100.0 * alpha / 2.0
    )

    upper = np.percentile(
        values,
        100.0 * (1.0 - alpha / 2.0)
    )

    return lower, upper


# ============================================================
# 3. Load reference observations and baseline fields
# ============================================================

print("\n" + "=" * 70)
print("Loading reference data")
print("=" * 70)

observations = normalize_prediction_shape(
    load_npy(OBS_PATH, "OSTIA observations"),
    "OSTIA observations"
)

fvcom = normalize_prediction_shape(
    load_npy(FVCOM_PATH, "FVCOM"),
    "FVCOM"
)

mask = normalize_prediction_shape(
    load_npy(MASK_PATH, "Ocean mask"),
    "Ocean mask"
)

reference_indices = load_npy(
    REFERENCE_INDEX_PATH,
    "Reference test indices"
).reshape(-1)


# ============================================================
# 4. Load all model predictions
# ============================================================

print("\n" + "=" * 70)
print("Loading model predictions")
print("=" * 70)

predictions = {}

# FVCOM is included as the original-model baseline.
predictions["FVCOM"] = fvcom

for model_name, prediction_path in PREDICTION_FILES.items():

    pred = normalize_prediction_shape(
        load_npy(
            prediction_path,
            f"{model_name} prediction"
        ),
        f"{model_name} prediction"
    )

    predictions[model_name] = pred

    index_path = MODEL_INDEX_FILES.get(
        model_name,
        None
    )

    load_and_check_indices(
        index_path=index_path,
        reference_indices=reference_indices,
        model_name=model_name,
        prediction_length=pred.shape[0]
    )


# ============================================================
# 5. Check data dimensions and test-date consistency
# ============================================================

print("\n" + "=" * 70)
print("Checking data dimensions")
print("=" * 70)

n_test = observations.shape[0]
spatial_shape = observations.shape[1:]

if len(reference_indices) != n_test:
    raise ValueError(
        "Reference test-index length does not match "
        "the number of observation dates."
    )

if fvcom.shape != observations.shape:
    raise ValueError(
        "FVCOM and OSTIA observation shapes do not match."
    )

if mask.shape != observations.shape:
    raise ValueError(
        "Mask and OSTIA observation shapes do not match."
    )

for model_name, pred in predictions.items():

    if pred.shape != observations.shape:
        raise ValueError(
            f"{model_name} shape mismatch: "
            f"{pred.shape} versus {observations.shape}"
        )

print(f"Number of test dates: {n_test}")
print(f"Spatial dimensions: {spatial_shape}")
print(f"Number of models: {len(predictions)}")
print("Models:", list(predictions.keys()))


# ============================================================
# 6. Construct a common valid ocean mask
# ============================================================

print("\n" + "=" * 70)
print("Constructing common valid mask")
print("=" * 70)

# All models, observations and FVCOM must use the same
# valid ocean pixels.

common_valid = (
    np.isfinite(observations)
    & np.isfinite(fvcom)
    & np.isfinite(mask)
    & (mask > 0)
)

for model_name, pred in predictions.items():
    common_valid &= np.isfinite(pred)


# Check whether every test date has valid ocean pixels.
daily_valid_count = common_valid.reshape(
    n_test, -1
).sum(axis=1)

if np.any(daily_valid_count == 0):

    invalid_dates = np.where(
        daily_valid_count == 0
    )[0]

    raise ValueError(
        "Some test dates have no common valid pixels. "
        f"Date indices: {invalid_dates.tolist()}"
    )

total_valid_pixels = int(
    common_valid.sum()
)

print(f"Total common valid pixels: {total_valid_pixels}")

print(
    f"Mean valid pixels per date: "
    f"{daily_valid_count.mean():.1f}"
)

# Save the common mask for reproducibility.
np.save(
    os.path.join(
        OUTPUT_DIR,
        "common_valid_mask.npy"
    ),
    common_valid.astype(np.uint8)
)


# ============================================================
# 7. Calculate original test-set metrics
# ============================================================

print("\n" + "=" * 70)
print("Calculating original test-set metrics")
print("=" * 70)

original_metrics = {}

# Daily sums for each model.
daily_squared_error = {}
daily_absolute_error = {}
daily_pixel_count = {}

valid_flat = common_valid.reshape(n_test, -1)

for model_name, pred in predictions.items():

    error = (
        pred - observations
    ).reshape(n_test, -1)

    # Use the same common valid mask for all models.
    error = np.where(
        valid_flat,
        error,
        0.0
    )

    daily_squared_error[model_name] = np.sum(
        error ** 2,
        axis=1,
        dtype=np.float64
    )

    daily_absolute_error[model_name] = np.sum(
        np.abs(error),
        axis=1,
        dtype=np.float64
    )

    daily_pixel_count[model_name] = (
        valid_flat.sum(axis=1)
    )

    total_count = daily_pixel_count[model_name].sum()

    rmse = np.sqrt(
        daily_squared_error[model_name].sum()
        / total_count
    )

    mae = (
        daily_absolute_error[model_name].sum()
        / total_count
    )

    original_metrics[model_name] = {
        "RMSE": rmse,
        "MAE": mae
    }

    print(
        f"{model_name:20s} "
        f"RMSE = {rmse:.4f}, "
        f"MAE = {mae:.4f}"
    )


# ============================================================
# 8. Paired daily bootstrap
# ============================================================

print("\n" + "=" * 70)
print("Running paired daily bootstrap")
print("=" * 70)

rng = np.random.default_rng(RANDOM_SEED)

model_names = list(predictions.keys())
n_models = len(model_names)

# Each row represents one bootstrap replicate.
bootstrap_rmse = np.zeros(
    (N_BOOTSTRAP, n_models),
    dtype=np.float64
)

bootstrap_mae = np.zeros(
    (N_BOOTSTRAP, n_models),
    dtype=np.float64
)

# All models share the same sampled dates in each replicate.
for b in range(N_BOOTSTRAP):

    sampled_dates = rng.integers(
        low=0,
        high=n_test,
        size=n_test
    )

    for j, model_name in enumerate(model_names):

        total_count = np.sum(
            daily_pixel_count[model_name][sampled_dates]
        )

        total_squared_error = np.sum(
            daily_squared_error[model_name][sampled_dates]
        )

        total_absolute_error = np.sum(
            daily_absolute_error[model_name][sampled_dates]
        )

        bootstrap_rmse[b, j] = np.sqrt(
            total_squared_error / total_count
        )

        bootstrap_mae[b, j] = (
            total_absolute_error / total_count
        )

    if (b + 1) % 500 == 0:
        print(
            f"Completed {b + 1}/{N_BOOTSTRAP} "
            "bootstrap replicates"
        )


# ============================================================
# 9. Calculate individual model confidence intervals
# ============================================================

print("\n" + "=" * 70)
print("Calculating individual model confidence intervals")
print("=" * 70)

individual_results = []

for j, model_name in enumerate(model_names):

    rmse_distribution = bootstrap_rmse[:, j]
    mae_distribution = bootstrap_mae[:, j]

    rmse_lower, rmse_upper = percentile_ci(
        rmse_distribution,
        CONFIDENCE_LEVEL
    )

    mae_lower, mae_upper = percentile_ci(
        mae_distribution,
        CONFIDENCE_LEVEL
    )

    result = {
        "Model": model_name,

        "RMSE": original_metrics[model_name]["RMSE"],
        "RMSE_CI_lower": rmse_lower,
        "RMSE_CI_upper": rmse_upper,

        "MAE": original_metrics[model_name]["MAE"],
        "MAE_CI_lower": mae_lower,
        "MAE_CI_upper": mae_upper,

        "RMSE_CI_width": rmse_upper - rmse_lower,
        "MAE_CI_width": mae_upper - mae_lower
    }

    individual_results.append(result)

    print(
        f"\n{model_name}"
        f"\n  RMSE: {result['RMSE']:.4f} "
        f"[{rmse_lower:.4f}, {rmse_upper:.4f}]"
        f"\n  MAE : {result['MAE']:.4f} "
        f"[{mae_lower:.4f}, {mae_upper:.4f}]"
    )


# ------------------------------------------------------------
# Save individual model results
# ------------------------------------------------------------

individual_df = pd.DataFrame(
    individual_results
)

individual_csv = os.path.join(
    OUTPUT_DIR,
    "Individual_Model_Bootstrap_CI.csv"
)

individual_df.to_csv(
    individual_csv,
    index=False,
    encoding="utf-8-sig"
)

print(
    "\nSaved individual model results:",
    individual_csv
)


# ============================================================
# 10. Save bootstrap distributions
# ============================================================

print("\n" + "=" * 70)
print("Saving bootstrap distributions")
print("=" * 70)

np.savez_compressed(

    os.path.join(
        OUTPUT_DIR,
        "Bootstrap_Distributions.npz"
    ),

    model_names=np.array(
        model_names,
        dtype=str
    ),

    bootstrap_rmse=bootstrap_rmse,

    bootstrap_mae=bootstrap_mae,

    reference_test_indices=reference_indices,

    common_valid_pixel_count=np.array(
        total_valid_pixels
    )
)

print("Bootstrap distributions saved.")


# ============================================================
# 11. Visualization 1: Individual model RMSE confidence intervals
# ============================================================

print("\nGenerating figures...")

plot_df = individual_df.sort_values(
    by="RMSE",
    ascending=True
).reset_index(drop=True)

fig, ax = plt.subplots(
    figsize=(10, 7)
)

x = np.arange(len(plot_df))

rmse_values = plot_df["RMSE"].values

rmse_lower_error = (
    rmse_values
    - plot_df["RMSE_CI_lower"].values
)

rmse_upper_error = (
    plot_df["RMSE_CI_upper"].values
    - rmse_values
)

ax.errorbar(
    rmse_values,
    x,
    xerr=[
        rmse_lower_error,
        rmse_upper_error
    ],
    fmt="o",
    capsize=4,
    markersize=6
)

ax.set_yticks(x)
ax.set_yticklabels(
    plot_df["Model"].values
)

ax.set_xlabel("RMSE")
ax.set_ylabel("Model")

ax.set_title(
    "Bootstrap 95% Confidence Intervals of RMSE"
)

ax.grid(
    axis="x",
    linestyle="--",
    alpha=0.4
)

ax.invert_yaxis()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "Individual_RMSE_Bootstrap_CI.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 12. Visualization 2: Individual model MAE confidence intervals
# ============================================================

plot_df = individual_df.sort_values(
    by="MAE",
    ascending=True
).reset_index(drop=True)

fig, ax = plt.subplots(
    figsize=(10, 7)
)

x = np.arange(len(plot_df))

mae_values = plot_df["MAE"].values

mae_lower_error = (
    mae_values
    - plot_df["MAE_CI_lower"].values
)

mae_upper_error = (
    plot_df["MAE_CI_upper"].values
    - mae_values
)

ax.errorbar(
    mae_values,
    x,
    xerr=[
        mae_lower_error,
        mae_upper_error
    ],
    fmt="o",
    capsize=4,
    markersize=6
)

ax.set_yticks(x)
ax.set_yticklabels(
    plot_df["Model"].values
)

ax.set_xlabel("MAE")
ax.set_ylabel("Model")

ax.set_title(
    "Bootstrap 95% Confidence Intervals of MAE"
)

ax.grid(
    axis="x",
    linestyle="--",
    alpha=0.4
)

ax.invert_yaxis()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "Individual_MAE_Bootstrap_CI.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 13. Final summary
# ============================================================

print("\n" + "=" * 70)
print("BOOTSTRAP ANALYSIS COMPLETED")
print("=" * 70)

print("\nModels included:")

for model_name in model_names:
    print(" -", model_name)

print("\nAnalysis:")

print(
    "Individual model RMSE and MAE with "
    "95% paired daily bootstrap confidence intervals."
)

print(
    "No pairwise model differences or "
    "pairwise confidence intervals were calculated."
)

print("\nOutput directory:")
print(os.path.abspath(OUTPUT_DIR))

print("\nGenerated files:")

for filename in sorted(
    os.listdir(OUTPUT_DIR)
):
    print(" -", filename)

print("\nDone.")
