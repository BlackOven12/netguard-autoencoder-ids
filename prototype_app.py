import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd


# 1. Simple model structure
class SimpleAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(6, 3), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(3, 6))

    def forward(self, x):
        return self.decoder(self.encoder(x))


# 2. Basic data generation
def get_dummy_data(is_attack=False, samples=50):
    # 6 signs: values from 0 to 6
    data = np.random.rand(samples, 6)
    if is_attack:
        # anomalous data: scale up to simulate attack
        data *= 5.0
    return torch.FloatTensor(data)


# 3. Streamlit UI
st.title("IDS Prototype: Autoencoder")

# Initialisation and training of the model
model = SimpleAutoencoder()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.MSELoss()

# Training the model on normal data
normal_train_data = get_dummy_data(is_attack=False, samples=100)
for epoch in range(50):
    optimizer.zero_grad()
    reconstructed = model(normal_train_data)
    loss = loss_fn(reconstructed, normal_train_data)
    loss.backward()
    optimizer.step()

threshold = 0.5  # Strictly defined threshold for anomaly detection

st.sidebar.header("Control Panel")
attack_type = st.sidebar.radio("Graph Type:", ("Normal", "Attack (Anomaly)"))

if st.button("Generate and check data"):
    test_data = get_dummy_data(
        is_attack=(attack_type == "Attack (Anomaly)"), samples=20
    )

    model.eval()
    with torch.no_grad():
        preds = model(test_data)
        # Evaluating MSE for every line
        errors = torch.mean((test_data - preds) ** 2, dim=1).numpy()

    # Visualisation
    df_errors = pd.DataFrame({"Reconstruction Error": errors})
    df_errors["Threshold"] = threshold

    st.line_chart(df_errors)

    if np.any(errors > threshold):
        st.error("ATTENTION: an anomaly detected in data traffic!")
    else:
        st.success("Data traffic is normal.")
