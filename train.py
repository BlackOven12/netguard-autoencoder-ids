import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
from model import NetGuardAutoencoder


def train_model():
    # creating folders
    os.makedirs("weights", exist_ok=True)

    # 1. Loading and preparing the data
    df = pd.read_csv("train_normal_data.csv")

    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(df)
    joblib.dump(scaler, "weights/scaler.pkl")  # Saving a scaler for app.py

    tensor_data = torch.FloatTensor(data_scaled)
    dataset = torch.utils.data.TensorDataset(tensor_data, tensor_data)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

    # 2. Model initialisation
    model = NetGuardAutoencoder(input_dim=8)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    # 3. Training
    epochs = 50
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for batch_x, _ in dataloader:
            optimizer.zero_grad()
            reconstructed = model(batch_x)
            loss = criterion(reconstructed, batch_x)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(dataloader):.4f}")

    # 4. Searching for a threshold on a validation set
    model.eval()
    with torch.no_grad():
        preds = model(tensor_data)
        mse_errors = torch.mean((tensor_data - preds) ** 2, dim=1).numpy()

    threshold = np.percentile(mse_errors, 95)
    print(f"95th Percentile Threshold calculated: {threshold:.4f}")

    # Saving the threshold and the weights
    with open("weights/threshold.txt", "w") as f:
        f.write(str(threshold))
    torch.save(model.state_dict(), "weights/model.pth")
    print(
        "Model, the scaler and the threshold successfully saved to a folder 'weights/'."
    )


if __name__ == "__main__":
    train_model()
