import streamlit as st
import torch
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import joblib
from model import NetGuardAutoencoder
from data_generator import generate_traffic

st.set_page_config(page_title="NetGuard IDS", layout="wide")


# --- Loading model artifacts ---
@st.cache_resource
def load_assets():
    scaler = joblib.load("weights/scaler.pkl")
    model = NetGuardAutoencoder(input_dim=8)
    model.load_state_dict(torch.load("weights/model.pth"))
    model.eval()
    with open("weights/threshold.txt", "r") as f:
        base_threshold = float(f.read())
    return scaler, model, base_threshold


scaler, model, base_threshold = load_assets()
features_list = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "count",
    "serror_rate",
    "dst_port",
    "failed_logins",
    "is_guest",
]

# --- Sidebar ---
st.sidebar.title("NetGuard Autoencoder")
st.sidebar.markdown(
    "The Attacks Detection System (Zero-Day Attacks) based on Unsupervised Learning."
)
user_threshold = st.sidebar.slider(
    "Threshold",
    min_value=0.1,
    max_value=5.0,
    value=base_threshold,
    step=0.1,
)

st.sidebar.subheader("Traffic Simulation")
btn_normal = st.sidebar.button("🟢 Launch a normal traffic")
btn_ddos = st.sidebar.button("🔴 Simulate a DDoS-attack")
btn_leak = st.sidebar.button("🔴 Simulate a data leak")
btn_scan = st.sidebar.button("🔴 Simulate port scanning")

# --- Processing Logic ---
traffic_type = None
if btn_normal:
    traffic_type = "normal"
elif btn_ddos:
    traffic_type = "ddos"
elif btn_leak:
    traffic_type = "leak"
elif btn_scan:
    traffic_type = "scan"

if traffic_type:
    # Generating 50 baseline (normal) context points and 10 points of the selected traffic type
    df_context = generate_traffic(50, "normal")
    df_event = generate_traffic(10, traffic_type)
    df_stream = pd.concat([df_context, df_event]).reset_index(drop=True)

    # Preprocessing and inference
    data_scaled = scaler.transform(df_stream)
    tensor_data = torch.FloatTensor(data_scaled)

    with torch.no_grad():
        preds = model(tensor_data)
        # Reconstruction error per session
        errors = torch.mean((tensor_data - preds) ** 2, dim=1).numpy()

    # --- Visualisation ---
    st.subheader(f"Traffic monitoring: {traffic_type.upper()}")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            y=errors,
            mode="lines+markers",
            name="Reconstruction Error",
            line=dict(color="blue"),
        )
    )
    fig.add_trace(
        go.Scatter(
            y=[user_threshold] * len(errors),
            mode="lines",
            name="Threshold",
            line=dict(color="red", dash="dash"),
        )
    )

    fig.update_layout(
        title="Reconstruction Error over time",
        xaxis_title="Network sessions (time)",
        yaxis_title="MSE Loss",
    )
    st.plotly_chart(fig, use_container_width=True)

    # --- Explainability module (XAI) ---
    max_error_idx = np.argmax(errors)
    if errors[max_error_idx] > user_threshold:
        st.error(
            f"⚠️ ATTENTION: an anomaly detected on a session #{max_error_idx}! Traffic blocked."
        )

        # Computing per-feature differences between original and predicted values
        original_features = tensor_data[max_error_idx].numpy()
        reconstructed_features = preds[max_error_idx].numpy()
        feature_errors = np.abs(original_features - reconstructed_features)

        st.markdown("### Explainable AI: Trigger Reasoning")
        st.markdown("The model highlights which metric deviations triggered the alert:")

        fig_xai = go.Figure(
            go.Bar(x=features_list, y=feature_errors, marker_color="red")
        )
        fig_xai.update_layout(
            title="Feature contribution to the error (Reconstruction Error Break-down)",
            yaxis_title="Absolute error",
        )
        st.plotly_chart(fig_xai, use_container_width=True)
    else:
        st.success("✅ All traffic is within normal limits.")
else:
    st.info("👈 Select a traffic type in the sidebar to start the simulation.")
