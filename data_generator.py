import numpy as np
import pandas as pd


def generate_traffic(samples=1000, traffic_type="normal"):
    """
    8 signs:
    duration, src_bytes, dst_bytes, count, serror_rate, dst_port, failed_logins, is_guest
    """
    np.random.seed(42 if traffic_type == "train" else None)

    if traffic_type in ["normal", "train"]:
        # Normal web serfing: short sessions, ports 80/443, few errors
        duration = np.random.exponential(scale=2, size=samples)
        src_bytes = np.random.normal(loc=500, scale=100, size=samples).clip(min=40)
        dst_bytes = np.random.normal(loc=3000, scale=1000, size=samples).clip(min=100)
        count = np.random.poisson(lam=5, size=samples)
        serror_rate = np.random.uniform(0, 0.05, size=samples)
        dst_port = np.random.choice([80, 443], size=samples)
        failed_logins = np.zeros(samples)
        is_guest = np.random.choice([0, 1], p=[0.9, 0.1], size=samples)

    elif traffic_type == "ddos":
        # SYN-flood: garbage data, a huge count, 100% errors
        duration = np.random.uniform(0, 0.1, size=samples)
        src_bytes = np.zeros(samples)
        dst_bytes = np.zeros(samples)
        count = np.random.poisson(lam=500, size=samples)
        serror_rate = np.random.uniform(0.9, 1.0, size=samples)
        dst_port = np.full(samples, 80)
        failed_logins = np.zeros(samples)
        is_guest = np.zeros(samples)

    elif traffic_type == "leak":
        # Data exfiltration: a tremendous data traffic coming on an unusual port
        duration = np.random.exponential(scale=50, size=samples)
        src_bytes = np.random.normal(loc=5000000, scale=100000, size=samples)
        dst_bytes = np.random.uniform(0, 100, size=samples)
        count = np.random.poisson(lam=2, size=samples)
        serror_rate = np.random.uniform(0, 0.01, size=samples)
        dst_port = np.full(samples, 4444)
        failed_logins = np.zeros(samples)
        is_guest = np.zeros(samples)

    elif traffic_type == "scan":
        # Port scanning: port enumeration, swift connections
        duration = np.zeros(samples)
        src_bytes = np.full(samples, 40)
        dst_bytes = np.zeros(samples)
        count = np.random.poisson(lam=50, size=samples)
        serror_rate = np.random.uniform(0.5, 0.8, size=samples)
        dst_port = np.arange(1024, 1024 + samples) % 65535
        failed_logins = np.zeros(samples)
        is_guest = np.zeros(samples)

    data = {
        "duration": duration,
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "count": count,
        "serror_rate": serror_rate,
        "dst_port": dst_port,
        "failed_logins": failed_logins,
        "is_guest": is_guest,
    }
    return pd.DataFrame(data)


if __name__ == "__main__":
    # generation of a teaching dataset for saving (only normal traffic)
    train_df = generate_traffic(5000, "train")
    train_df.to_csv("train_normal_data.csv", index=False)
    print("Training data generated: train_normal_data.csv")
