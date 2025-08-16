import pandas as pd
import numpy as np
import random
import torch
import lightgbm as lgb
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler, PowerTransformer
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

    # Load and preprocess training data
    train_data = pd.read_csv('datasets/train.csv')
    X = train_data.drop(columns=['A', 'B', 'C', 'D', 'E', 'Y'])
    y = train_data[['A', 'B', 'C', 'D', 'E', 'Y']].values  # Convert to NumPy

    # Preprocess training features
    X_preprocessed = preprocess_nir(X.values)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_preprocessed)

    # Z-score normalization for targets
    target_scaler = StandardScaler()
    y_scaled = target_scaler.fit_transform(y)

    # Power Transform
    power_transformer = PowerTransformer(method="yeo-johnson", standardize=True)
    X_scaled = power_transformer.fit_transform(X_scaled)

    # LightGBM for feature importance
    print("\n🔹 Training LightGBM for Feature Selection...")
    lgb_model = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.01, random_state=42)
    lgb_model.fit(X_scaled, y_scaled[:, 0])  # First target for importance
    feature_importances = lgb_model.feature_importances_
    feature_indices = np.argsort(feature_importances)[::-1]

    # Select top-k features
    top_k = 400
    selected_features = feature_indices[:top_k]
    print(f"Selected top {top_k} features based on LightGBM importance.")

    X_selected = X_scaled[:, selected_features]

    # Random Forest for feature splitting
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_model.fit(X_selected, y_scaled[:, 0])
    cluster_assignments = rf_model.apply(X_selected)[:, 0]
    cluster_train_sets = {cluster: X_selected[cluster_assignments == cluster] for cluster in np.unique(cluster_assignments)}
    print(f"Created {len(cluster_train_sets)} feature partitions using Random Forest.")

    # Load external test.csv
    print("\n📦 Loading external test set...")
    test_data = pd.read_csv('datasets/test.csv')
    X_test = test_data.values
    X_test_preprocessed = preprocess_nir(X_test)
    X_test_scaled = scaler.transform(X_test_preprocessed)
    X_test_scaled = power_transformer.transform(X_test_scaled)
    X_test_selected = X_test_scaled[:, selected_features]

    # Prediction storage
    base_predictions = np.zeros((X_test_selected.shape[0], y.shape[1]))
    ensemble_predictions = np.zeros_like(base_predictions)

    for idx in range(y.shape[1]):
        print(f"\nTraining Base TabPFNRegressor for Target {idx + 1}...")
        base_model = TabPFNRegressor(device="cuda", ignore_pretraining_limits=True)
        base_model.fit(X_selected, y_scaled[:, idx])
        base_predictions[:, idx] = base_model.predict(X_test_selected)

        print(f"⚡ Base Model for Target {idx + 1}: Using CUDA? {'Yes' if base_model.device == 'cuda' else 'No'}")

        print(f"\nTraining AutoTabPFNRegressor (Post-Hoc Ensembling) for Target {idx + 1}...")
        ensemble_model = AutoTabPFNRegressor(max_time=300, device="cuda", ignore_pretraining_limits=True)
        ensemble_model.fit(X_selected, y_scaled[:, idx])
        ensemble_predictions[:, idx] = ensemble_model.predict(X_test_selected)

        print(f"⚡ Ensemble Model for Target {idx + 1}: Using CUDA? {'Yes' if ensemble_model.device == 'cuda' else 'No'}")

    # Average predictions
    final_predictions_scaled = (base_predictions + ensemble_predictions) / 2
    final_predictions = target_scaler.inverse_transform(final_predictions_scaled)

    # Save to CSV
    prediction_df = pd.DataFrame(final_predictions, columns=['A', 'B', 'C', 'D', 'E', 'Y'])
    prediction_df.to_csv('predicted_outputs.csv', index=False)
    print("\n✅ Predictions saved to 'predicted_outputs.csv'")
