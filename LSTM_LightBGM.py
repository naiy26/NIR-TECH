import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from torch.utils.data import DataLoader, TensorDataset
import lightgbm as lgb


def set_seed(seed=42):
    # Set Python random seed
    random.seed(seed)

    # Set NumPy random seed
    np.random.seed(seed)

    # Set PyTorch random seed
    torch.manual_seed(seed)

    # If using GPU, set CUDA seed
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU

    # Ensure deterministic behavior in PyTorch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def preprocess_nir(X):
    """ Preprocessing pipeline with smoothing and normalization """
    X_smoothed = savgol_filter(X, window_length=15, polyorder=3, deriv=0)
    X_deriv = savgol_filter(X_smoothed, window_length=11, polyorder=2, deriv=1)
    X_snv = (X_deriv - X_deriv.mean(axis=1, keepdims=True)) / (X_deriv.std(axis=1, keepdims=True) + 1e-8)
    return X_snv


class LSTMModel(nn.Module):
    def __init__(self, input_dim, num_targets, hidden_dim=64, num_layers=2):
        super(LSTMModel, self).__init__()

        # LSTM Layer
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)

        # Fully connected layer
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_targets)
        )

    def forward(self, x):
        # LSTM expects input of shape (batch_size, seq_len, input_dim)
        x = x.unsqueeze(1)  # Add dummy sequence length dimension (seq_len = 1)
        lstm_out, (hn, cn) = self.lstm(x)
        # Use the output of the last time step for classification
        last_hidden_state = hn[-1]  # (num_layers, batch_size, hidden_dim) -> we use the last layer
        out = self.fc(last_hidden_state)
        return out


def train_model(model, train_loader, val_data, patience=15, max_epochs=500):
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=1e-3,
        steps_per_epoch=len(train_loader),
        epochs=max_epochs
    )
    best_loss = float('inf')
    counter = 0

    for epoch in range(max_epochs):
        model.train()
        epoch_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = nn.HuberLoss()(outputs, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()

        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(val_data[0])
            val_loss = nn.HuberLoss()(val_outputs, val_data[1])

        # Early stopping
        if val_loss < best_loss:
            best_loss = val_loss
            counter = 0
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            counter += 1
            if counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

        print(f"Epoch {epoch + 1} | Train Loss: {epoch_loss / len(train_loader):.4f} | Val Loss: {val_loss:.4f}")


if __name__ == "__main__":
    # Set the seed for reproducibility
    set_seed(42)

    # Load and preprocess data
    train_data = pd.read_csv('datasets/train.csv')
    X = train_data.drop(columns=['A', 'B', 'C', 'D', 'E', 'Y']).values
    y = train_data[['A', 'B', 'C', 'D', 'E', 'Y']]

    # Preprocessing (without augmentation)
    X_preprocessed = preprocess_nir(X)

    # Train split (without augmentation)
    X_train, X_val, y_train, y_val = train_test_split(
        X_preprocessed, y,
        test_size=0.2,
        random_state=42
    )

    # Display the total data used for training and prediction
    print(f"Total data used for training: {X_train.shape[0]} samples")
    print(f"Total data used for prediction (validation): {X_val.shape[0]} samples")

    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Convert to PyTorch tensors
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset = TensorDataset(
        torch.tensor(X_train_scaled, dtype=torch.float32).to(device),
        torch.tensor(y_train.values, dtype=torch.float32).to(device)
    )
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # Initialize and train the model (LSTM)
    model = LSTMModel(
        input_dim=X_train_scaled.shape[1],  # Number of features
        num_targets=6  # Number of target variables (A, B, C, D, E, Y)
    ).to(device)

    val_data = (
        torch.tensor(X_val_scaled, dtype=torch.float32).to(device),
        torch.tensor(y_val.values, dtype=torch.float32).to(device)
    )

    train_model(model, train_loader, val_data)

    # LightGBM with optimized parameters
    lgb_models = {}
    for target in y.columns:
        lgb_model = lgb.LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.001,
            num_leaves=50,
            min_data_in_leaf=30,
            metric='mae',
            random_state=42  # Ensure reproducibility
        )
        lgb_model.fit(X_train_scaled, y_train[target])
        lgb_models[target] = lgb_model

    # Ensemble predictions using LightGBM
    lgb_preds = np.column_stack([m.predict(X_val_scaled) for m in lgb_models.values()])

    # Evaluation
    total_within_5_percent_count = 0
    total_predictions_all = 0
    total_error_percentage = []

    for idx, target in enumerate(y.columns):
        preds = lgb_preds[:, idx]
        true = y_val[target].values
        mae = mean_absolute_error(true, preds)
        r2 = r2_score(true, preds)

        # Calculate percentage of predictions with error less than 5%
        error_percentage = np.abs((true - preds) / true) * 100
        within_5_percent = np.mean(error_percentage < 5) * 100

        # Count the number of predictions within 5% error
        within_5_percent_count = np.sum(error_percentage < 5)
        total_predictions = len(true)
        total_within_5_percent_count += within_5_percent_count
        total_predictions_all += total_predictions
        total_error_percentage.extend(error_percentage)

        print(f"\n{target} Results:")
        print(f"MAE: {mae:.4f}")
        print(f"R²: {r2:.4f}")
        print(f"Percentage of predictions with error < 5%: {within_5_percent:.2f}%")
        print(f"Number of predictions with error < 5%: {within_5_percent_count} / {total_predictions} "
              f"({within_5_percent_count / total_predictions * 100:.2f}%)")

        # Print first N actual and predicted values along with MAE and error percentage for each
        N = min(50, len(true))  # Ensure that N does not exceed the size of the true/pred array
        print("\nFirst 50 actual values vs predicted values with MAE and error percentage:")
        for i in range(N):
            mae_single = np.abs(true[i] - preds[i])  # MAE for this individual prediction
            error_percentage_single = np.abs(
                (true[i] - preds[i]) / true[i]) * 100  # Error percentage for this prediction
            print(
                f"Actual: {true[i]}, Predicted: {preds[i]}, MAE: {mae_single:.4f}, Error Percentage: {error_percentage_single:.2f}%")

        # Plotting
        plt.figure(figsize=(8, 5))
        plt.scatter(true, preds, alpha=0.6)
        plt.plot([true.min(), true.max()], [true.min(), true.max()], 'r--')
        plt.title(f"{target} Prediction Performance")
        plt.xlabel("True Values")
        plt.ylabel("Predictions")
        plt.show()

    # Calculate overall metrics
    average_error_percentage = np.mean(total_error_percentage)
    overall_within_5_percent_percentage = (total_within_5_percent_count / total_predictions_all) * 100

    print("\nOverall Results:")
    print(f"Average error percentage across all variables: {average_error_percentage:.2f}%")
    print(f"Overall percentage of predictions with error < 5%: {overall_within_5_percent_percentage:.2f}%")
    print(f"Total predictions with error < 5%: {total_within_5_percent_count} / {total_predictions_all} "
          f"({overall_within_5_percent_percentage:.2f}%)")
