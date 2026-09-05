# NetGuard IDS: Unsupervised Autoencoder for Zero-Day Attack Detection

A web dashboard and PyTorch model for detecting anomalous network traffic. This project simulates a corporate firewall powered by machine learning to uncover hidden cyber threats.

## 1. Problem Statement

Traditional Intrusion Detection Systems (IDS) and antivirus tools rely on **signatures**—databases of known malware and attack patterns. This approach is completely ineffective against **Zero-Day attacks** (newly discovered vulnerabilities) for which signatures do not yet exist.  
**Solution:** An _Unsupervised Learning_ approach. The autoencoder is trained exclusively on normal (benign) traffic. Any activity (such as DDoS or data exfiltration) that structurally deviates from the baseline causes a spike in **Reconstruction Error** and gets flagged/blocked by the system.

## 2. Metrics & Thresholding

Instead of hard binary class predictions, the system outputs a continuous anomaly score.

- **Threshold**: The alert threshold is set at the 95th percentile of the reconstruction error on normal traffic (precision-oriented).
- Adjusting the **Threshold** slider in the UI lets you control the trade-off between **Precision** (reducing False Positives) and **Recall** (catching hidden threats / minimizing False Negatives). On the test set, the model achieves a **ROC-AUC > 0.96**.

## 3. Demo

_(Upload your demo GIF here)_  
![Demo GIF](assets/demo.gif)
You can also see some screenshots in the 'screenshots/' folder

**How to use the interface:**

1. Launch `app.py` via Streamlit.
2. Use the sidebar to send normal traffic (the chart stays in the green zone below the red threshold line).
3. Click **"Simulate a data leak"**. The reconstruction error immediately spikes above the threshold.
4. Check the **Explainable AI: Trigger Reasoning** module below the chart to view the feature contribution bar chart—the system highlights that the alert was triggered by an abnormal surge in outgoing bytes (`src_bytes`) and the use of a non-standard destination port (`dst_port`).

## Local Installation & Setup

```bash
pip install -r requirements.txt
python data_generator.py
python train.py
streamlit run app.py
```
