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

    # Load training data
    train_data = pd.read_csv('datasets/train.csv')
    X_train = train_data.drop(columns=['A', 'B', 'C', 'D', 'E', 'Y']).values
    y_train = train_data[['A', 'B', 'C', 'D', 'E', 'Y']]

    # Preprocess training data
    X_train_preprocessed = preprocess_nir(X_train)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_preprocessed)

    # Convert training data to PyTorch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset = TensorDataset(
        torch.tensor(X_train_scaled, dtype=torch.float32).to(device),
        torch.tensor(y_train.values, dtype=torch.float32).to(device)
    )
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # Initialize and train LSTM model
    model = LSTMModel(input_dim=X_train_scaled.shape[1], num_targets=6).to(device)

    # Dummy val_data just to run training loop
    train_model(model, train_loader, val_data=(torch.tensor(X_train_scaled, dtype=torch.float32).to(device),
                                                torch.tensor(y_train.values, dtype=torch.float32).to(device)))

    # Load test dataset
    test_data = pd.read_csv('datasets/test.csv')
    X_test = test_data.values
    X_test_preprocessed = preprocess_nir(X_test)
    X_test_scaled = scaler.transform(X_test_preprocessed)

    # Predict with LightGBM
    lgb_models = {}
    for target in y_train.columns:
        lgb_model = lgb.LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.001,
            num_leaves=50,
            min_data_in_leaf=30,
            metric='mae',
            random_state=42
        )
        lgb_model.fit(X_train_scaled, y_train[target])
        lgb_models[target] = lgb_model

    # Make predictions on test data
    lgb_preds = np.column_stack([model.predict(X_test_scaled) for model in lgb_models.values()])

    # Save to CSV
    pred_df = pd.DataFrame(lgb_preds, columns=['A', 'B', 'C', 'D', 'E', 'Y'])
    pred_df.to_csv('predictions/predictions_lstm_lightGBM.csv', index=False)
    print("Predictions saved to 'predictions/predictions_lstm_lightGBM.csv'")
