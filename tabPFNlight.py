import pandas as pd
import numpy as np
import random
import torch
import lightgbm as lgb
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler, MinMaxScaler, PowerTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor  # Feature splitting
from tabpfn import TabPFNRegressor  # Base Model
from tabpfn_extensions.post_hoc_ensembles.sklearn_interface import AutoTabPFNRegressor  # Post-Hoc Ensembling

# Check if CUDA is available
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🔍 Checking CUDA availability...")
print(f"🚀 Device selected: {device.upper()}")

def set_seed(seed=42):
    """ Ensures reproducibility across Python & NumPy """
    random.seed(seed)
    np.random.seed(seed)

def preprocess_nir(X):
    """ Preprocessing pipeline with smoothing and normalization """
    X_smoothed = savgol_filter(X, window_length=15, polyorder=3, deriv=0)
    X_deriv = savgol_filter(X_smoothed, window_length=11, polyorder=2, deriv=1)
    X_snv = (X_deriv - X_deriv.mean(axis=1, keepdims=True)) / (X_deriv.std(axis=1, keepdims=True) + 1e-8)
    return X_snv

if __name__ == "__main__":
    set_seed(42)

    # Load and preprocess data
    train_data = pd.read_csv('datasets/train.csv')
    X = train_data.drop(columns=['A', 'B', 'C', 'D', 'E', 'Y'])
    y = train_data[['A', 'B', 'C', 'D', 'E', 'Y']].values  # Convert to NumPy

    # Preprocessing
    X_preprocessed = preprocess_nir(X.values)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_preprocessed, y, test_size=0.2, random_state=42
    )

    print(f"Total training samples: {X_train.shape[0]}")
    print(f"Total test samples: {X_test.shape[0]}")
    print(f"Original feature count: {X_train.shape[1]}")

    # Feature scaling
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 🔹 **Step 1: Apply Z-score Normalization to Targets**
    target_scaler = MinMaxScaler()
    y_train_scaled = target_scaler.fit_transform(y_train)
    y_test_scaled = target_scaler.transform(y_test)

    # 🔹 **Step 2: Apply Power Transform to stabilize variance**
    power_transformer = PowerTransformer(method="yeo-johnson", standardize=True)
    X_train_scaled = power_transformer.fit_transform(X_train_scaled)
    X_test_scaled = power_transformer.transform(X_test_scaled)

    # 🔹 **Step 3: Train LightGBM to Identify Important Features**
    print("\n🔹 Training LightGBM for Feature Selection...")
    lgb_model = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.01, random_state=42)
    lgb_model.fit(X_train_scaled, y_train_scaled[:, 0])  # Train on one target for feature importance

    # Get feature importances
    feature_importances = lgb_model.feature_importances_
    feature_indices = np.argsort(feature_importances)[::-1]  # Sort features by importance (Descending)

    # 🔹 **Step 4: Select the Top-k Important Features**
    top_k = 300
    selected_features = feature_indices[:top_k]
    print(f"Selected top {top_k} features based on LightGBM importance.")

    # Transform datasets to keep only selected features
    X_train_selected = X_train_scaled[:, selected_features]
    X_test_selected = X_test_scaled[:, selected_features]

    print(f"New feature count after selection: {X_train_selected.shape[1]}")

    # 🔹 **Step 5: Feature Splitting via Random Forests**
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_train_selected, y_train_scaled[:, 0])  # Train on first target
    cluster_assignments = rf_model.apply(X_train_selected)[:, 0]  # Assign clusters

    # Use cluster information to split data into groups
    cluster_train_sets = {cluster: X_train_selected[cluster_assignments == cluster] for cluster in np.unique(cluster_assignments)}

    print(f"Created {len(cluster_train_sets)} feature partitions using Random Forest.")

    # Initialize predictions container
    base_predictions = np.zeros_like(y_test_scaled)
    ensemble_predictions = np.zeros_like(y_test_scaled)

    for idx in range(y.shape[1]):  # Loop over each target variable (A, B, C, D, E, Y)
        print(f"\nTraining Base TabPFNRegressor for Target {idx + 1}...")

        # Train Base Model (TabPFNRegressor)
        base_model = TabPFNRegressor(device="cuda", ignore_pretraining_limits=True)
        base_model.fit(X_train_selected, y_train_scaled[:, idx])  # Train on selected features
        base_predictions[:, idx] = base_model.predict(X_test_selected)

        print(f"⚡ Base Model for Target {idx + 1}: Using CUDA? {'Yes' if base_model.device == 'cuda' else 'No'}")

        print(f"\nTraining AutoTabPFNRegressor (Post-Hoc Ensembling) for Target {idx + 1}...")

        # Train Post-Hoc Ensemble Model (AutoTabPFNRegressor)
        ensemble_model = AutoTabPFNRegressor(max_time=400, device="cuda", ignore_pretraining_limits=True)
        ensemble_model.fit(X_train_selected, y_train_scaled[:, idx])  # Train with ensembling
        ensemble_predictions[:, idx] = ensemble_model.predict(X_test_selected)

        print(
            f"⚡ Ensemble Model for Target {idx + 1}: Using CUDA? {'Yes' if ensemble_model.device == 'cuda' else 'No'}")

    # Compute the final ensemble prediction (average of base + ensemble)
    final_predictions_scaled = (base_predictions + ensemble_predictions) / 2

    # 🔹 **Step 6: Inverse Transform to Restore Original Target Scale**
    final_predictions = target_scaler.inverse_transform(final_predictions_scaled)

    # Evaluation
    total_within_5_percent_count = 0
    total_predictions_all = 0
    total_error_percentage = []

    for idx in range(y.shape[1]):  # Loop through each target variable
        preds = final_predictions[:, idx]
        true = y_test[:, idx]
        rmse = np.sqrt(mean_squared_error(true, preds))
        mae = mean_absolute_error(true, preds)
        r2 = r2_score(true, preds)

        # Calculate percentage of predictions with error < 5%
        error_percentage = np.abs((true - preds) / true) * 100
        within_5_percent = np.mean(error_percentage < 5) * 100

        # Count number of predictions with error < 5%
        within_5_percent_count = np.sum(error_percentage < 5)
        total_predictions = len(true)
        total_within_5_percent_count += within_5_percent_count
        total_predictions_all += total_predictions
        total_error_percentage.extend(error_percentage)

        print(f"\nTarget {idx + 1} Results:")
        print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"R² Score: {r2:.4f}")
        print(f"Percentage of predictions with error < 5%: {within_5_percent:.2f}%")

        # Scatter plot of predictions vs actual values
        plt.figure(figsize=(8, 5))
        plt.scatter(true, preds, alpha=0.6)
        plt.plot([true.min(), true.max()], [true.min(), true.max()], 'r--')
        plt.title(f"Target {idx + 1} Prediction Performance")
        plt.xlabel("True Values")
        plt.ylabel("Predictions")
        plt.show()


    print("\nOverall Results:")
    print(f"Average error percentage: {np.mean(total_error_percentage):.2f}%")
    print(f"Overall percentage of predictions with error < 5%: {(total_within_5_percent_count / total_predictions_all) * 100:.2f}%")