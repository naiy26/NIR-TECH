import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 🚀 **Check CUDA availability**
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🔍 Checking CUDA availability...")
print(f"🚀 Device selected: {device.upper()}")

# ✅ **Set Seed for Reproducibility**
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ✅ **KAN Model Definition**
class KAN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(KAN, self).__init__()
        self.h_layers = nn.ModuleList([nn.Linear(1, hidden_dim) for _ in range(input_dim)])
        self.g_layer = nn.Linear(input_dim * hidden_dim, output_dim)

    def forward(self, x):
        h_outputs = [torch.relu(layer(x[:, i].unsqueeze(-1))) for i, layer in enumerate(self.h_layers)]
        h_concat = torch.cat(h_outputs, dim=1)
        output = self.g_layer(h_concat)
        return output

if __name__ == "__main__":
    set_seed(42)

    def preprocess_nir(X):
        pls = PLSRegression(n_components=min(5, X.shape[1] - 1))
        pls.fit(X, np.mean(X, axis=1))
        X_msc = pls.transform(X)

        window_length = min(15, X_msc.shape[1])
        if window_length % 2 == 0:
            window_length -= 1
        polyorder = min(3, window_length - 1)

        X_smoothed = savgol_filter(X_msc, window_length=window_length, polyorder=polyorder, deriv=2)
        X_snv = (X_smoothed - X_smoothed.mean(axis=1, keepdims=True)) / (X_smoothed.std(axis=1, keepdims=True) + 1e-8)

        return X_snv

    # ✅ **Load and preprocess training data**
    train_data = pd.read_csv('datasets/train.csv')
    X_train = train_data.drop(columns=['A', 'B', 'C', 'D', 'E', 'Y'])
    y_train = train_data[['A', 'B', 'C', 'D', 'E', 'Y']].values

    X_train_preprocessed = preprocess_nir(X_train.values)

    print(f"✅ Training samples: {X_train_preprocessed.shape[0]}")
    print(f"✅ Feature count: {X_train_preprocessed.shape[1]}")

    # ✅ **Load and preprocess test data**
    test_data = pd.read_csv('datasets/test.csv')
    X_test = test_data.copy()

    X_test_preprocessed = preprocess_nir(X_test.values)

    print(f"✅ Test samples: {X_test_preprocessed.shape[0]}")

    # ✅ **Feature Scaling**
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_preprocessed)
    X_test_scaled = scaler.transform(X_test_preprocessed)

    # ✅ **Target Normalization**
    target_scaler = StandardScaler()
    y_train_scaled = target_scaler.fit_transform(y_train)

    # ✅ **Convert Data to PyTorch Tensors**
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32).to(device)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)

    print(f"✅ Data Processing Completed Successfully!")

    # ✅ **Initialize & Train KAN**
    input_dim = X_train_tensor.shape[1]
    hidden_dim = 16
    output_dim = y_train.shape[1]

    model = KAN(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    print("\n🔹 Training KAN...")
    num_epochs = 300
    early_stopping_patience = 10
    best_loss = float("inf")
    patience = 0

    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        y_pred = model(X_train_tensor)
        loss = criterion(y_pred, y_train_tensor)
        loss.backward()
        optimizer.step()

        # Early stopping
        if loss.item() < best_loss:
            best_loss = loss.item()
            patience = 0
        else:
            patience += 1
            if patience >= early_stopping_patience:
                print(f"🔹 Early stopping at epoch {epoch+1}")
                break

        if epoch % 50 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}")

    # **Make Predictions on Test Data**
    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(X_test_tensor).cpu().numpy()
        y_pred = target_scaler.inverse_transform(y_pred_scaled)  # Convert back to original scale

    # **Ensure Ground Truth Exists in Test Data**
    has_ground_truth = all(col in test_data.columns for col in ['A', 'B', 'C', 'D', 'E', 'Y'])

    if has_ground_truth:
        y_test = test_data[['A', 'B', 'C', 'D', 'E', 'Y']].values
    else:
        y_test = None

    # **Evaluation Metrics**
    total_within_5_percent_count = 0
    total_predictions_all = 0
    total_error_percentage = []

    for idx in range(y_pred.shape[1]):  # Loop through each target variable (A, B, C, D, E, Y)
        preds = y_pred[:, idx]

        if has_ground_truth:
            true = y_test[:, idx]

            # Compute metrics
            rmse = np.sqrt(mean_squared_error(true, preds))
            mae = mean_absolute_error(true, preds)
            r2 = r2_score(true, preds)

            # 🔹 Compute percentage of predictions within 5% error
            error_percentage = np.abs((true - preds) / (true + 1e-8)) * 100  # Avoid division by zero
            within_5_percent = np.mean(error_percentage < 5) * 100

            # 🔹 Count predictions with error < 5%
            within_5_percent_count = np.sum(error_percentage < 5)
            total_predictions = len(true)
            total_within_5_percent_count += within_5_percent_count
            total_predictions_all += total_predictions
            total_error_percentage.extend(error_percentage)

            # ✅ **Print Metrics**
            print(f"\n🔹 Target {idx + 1} Results:")
            print(f"📉 RMSE: {rmse:.4f}")
            print(f"📏 MAE: {mae:.4f}")
            print(f"📊 R² Score: {r2:.4f}")
            print(f"✅ Percentage of predictions with error < 5%: {within_5_percent:.2f}%")

    # ✅ **Overall Metrics Calculation**
    if has_ground_truth:
        avg_error_percentage = np.mean(total_error_percentage)
        overall_within_5_percent = (total_within_5_percent_count / total_predictions_all) * 100

        print("\n📊 Overall Results:")
        print(f"🔹 Average Error Percentage: {avg_error_percentage:.2f}%")
        print(f"✅ Overall % of Predictions within 5% error: {overall_within_5_percent:.2f}%")

    # ✅ **Save Predictions**
    test_data[['A', 'B', 'C', 'D', 'E', 'Y']] = y_pred
    test_data.to_csv('predictions/predictions_KAN.csv', index=False)
    print("\n✅ Predictions saved to `predictions/predictions_KAN.csv`")

