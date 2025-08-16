import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.cross_decomposition import PLSRegression
from torch.utils.data import DataLoader, TensorDataset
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

    # Ensure deterministic behavior in PyTorch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ✅ **KAN Model Definition**
class KAN(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=16, output_dim=6):
        super(KAN, self).__init__()
        # Univariate transformations for each input feature
        self.h_layers = nn.ModuleList([nn.Linear(1, hidden_dim) for _ in range(input_dim)])
        # Summation step
        self.g_layer = nn.Linear(input_dim * hidden_dim, output_dim)

    def forward(self, x):
        # Apply h(x_i) transformation for each feature
        h_outputs = [torch.relu(layer(x[:, i].unsqueeze(-1))) for i, layer in enumerate(self.h_layers)]
        h_concat = torch.cat(h_outputs, dim=1)  # Concatenate transformed features
        output = self.g_layer(h_concat)  # Final transformation
        return output

if __name__ == "__main__":
    set_seed(42)

    # ✅ **Load and preprocess data**
    train_data = pd.read_csv('datasets/train.csv')
    X = train_data.drop(columns=['A', 'B', 'C', 'D', 'E','Y'])
    y = train_data[['A', 'B', 'C', 'D', 'E','Y']].values

    def preprocess_nir(X):
        # Multiplicative Scatter Correction (MSC)
        pls = PLSRegression(n_components=5)
        pls.fit(X, np.mean(X, axis=1))
        X_msc = pls.transform(X)

        # Savitzky-Golay Smoothing and Second Derivative
        # Ensure window_length is less than the number of data points
        window_length = min(15, X_msc.shape[1] - 1)  # Adjust window_length dynamically
        if window_length % 2 == 0:  # Ensure window_length is odd
            window_length -= 1
        polyorder = min(3, window_length - 1)  # Ensure polyorder is less than window_length
        X_smoothed = savgol_filter(X_msc, window_length=window_length, polyorder=polyorder, deriv=2)

        # Standard Normal Variate (SNV)
        X_snv = (X_smoothed - X_smoothed.mean(axis=1, keepdims=True)) / (X_smoothed.std(axis=1, keepdims=True) + 1e-8)

        return X_snv


    X_preprocessed = preprocess_nir(X.values)

    # ✅ **Train-Test Split**
    X_train, X_test, y_train, y_test = train_test_split(
        X_preprocessed, y, test_size=0.3, random_state=42
    )

    print(f"Total training samples: {X_train.shape[0]}")
    print(f"Total test samples: {X_test.shape[0]}")
    print(f"Original feature count: {X_train.shape[1]}")

    # ✅ **Feature Scaling & Target Normalization**
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    target_scaler = StandardScaler()
    y_train_scaled = target_scaler.fit_transform(y_train)
    y_test_scaled = target_scaler.transform(y_test)

    # ✅ **Convert Data to PyTorch Tensors**
    X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
    y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32).to(device)
    X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
    y_test_tensor = torch.tensor(y_test_scaled, dtype=torch.float32).to(device)

    # ✅ **Initialize & Train KAN**
    input_dim = X_train_tensor.shape[1]
    hidden_dim = 16
    output_dim = y_train.shape[1]

    model = KAN(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    print("\n🔹 Training KAN...")
    num_epochs = 300
    batch_size = 32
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

    # ✅ **Predictions & Evaluation**
    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(X_test_tensor).cpu().numpy()
        y_pred = target_scaler.inverse_transform(y_pred_scaled)  # Convert back to original scale

    # ✅ **Evaluation Metrics**
    total_within_5_percent_count = 0
    total_predictions_all = 0
    total_error_percentage = []

    for idx in range(y.shape[1]):  # Loop through each target variable (A, B, C, D, E, Y)
        preds = y_pred[:, idx]
        true = y_test[:, idx]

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
        print(f"🔹 Predictions with error < 5%: {within_5_percent_count} / {total_predictions} "
              f"({within_5_percent_count / total_predictions * 100:.2f}%)")

        # ✅ **Visualization - Scatter Plot**
        plt.figure(figsize=(8, 5))
        plt.scatter(true, preds, alpha=0.6, label="Predictions")
        plt.plot([true.min(), true.max()], [true.min(), true.max()], 'r--', label="Ideal Fit")
        plt.title(f"📊 Prediction Performance for Target {idx + 1}")
        plt.xlabel("True Values")
        plt.ylabel("Predictions")
        plt.legend()
        plt.show()

    # ✅ **Overall Metrics**
    avg_error_percentage = np.mean(total_error_percentage)
    overall_within_5_percent = (total_within_5_percent_count / total_predictions_all) * 100

    print("\n📊 Overall Results:")
    print(f"🔹 Average Error Percentage: {avg_error_percentage:.2f}%")
    print(f"✅ Overall % of Predictions within 5% error: {overall_within_5_percent:.2f}%")
    print(f"🎯 Total Predictions with error < 5%: {total_within_5_percent_count} / {total_predictions_all} "
          f"({overall_within_5_percent:.2f}%)")
