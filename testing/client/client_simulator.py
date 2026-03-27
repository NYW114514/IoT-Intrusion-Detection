import pandas as pd
import numpy as np
import requests
import time
import joblib
import random
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# ==== 配置多个设备 ====
devices = {
    "Fridge": {"csv": "Train_Test_IoT_Fridge.csv", "label": "type"},
    "Thermostat": {"csv": "Train_Test_IoT_Thermostat.csv", "label": "type"},
    "Garage": {"csv": "Train_Test_IoT_Garage_Door.csv", "label": "type"},
    "GPS": {"csv": "Train_Test_IoT_GPS_Tracker.csv", "label": "type"},
    "Modbus": {"csv": "Train_Test_IoT_Modbus.csv", "label": "type"},
    "Motion_Light": {"csv": "Train_Test_IoT_Motion_Light.csv", "label": "type"},
    "Weather": {"csv": "Train_Test_IoT_Weather.csv", "label": "type"},
}

SERVER_PREDICT = "http://127.0.0.1:5000/predict"
SERVER_REPORT = "http://127.0.0.1:5000/report"
WINDOW_SIZE = 20
STANDARD_COLUMNS = [
    "temperature", "status", "motion_status", "sphone_signal",
    "displacement", "bearing_change", "fc1", "fc2", "fc3", "fc4",
    "pressure", "humidity"
]

# ✅ 加载训练时用的 type_encoder
type_encoder = joblib.load("../server/models/type_encoder.pkl")

def prepare_windows(csv_path, device_name, label_col="type"):
    df = pd.read_csv(csv_path)
    df.drop(columns=["date", "time"], inplace=True, errors="ignore")

    device_type_id = {
        "Fridge": 0, "Thermostat": 1, "Garage": 4,
        "GPS": 2, "Modbus": 3, "Motion_Light": 5, "Weather": 6
    }.get(device_name, -1)
    df["device_type"] = device_type_id

    for col in STANDARD_COLUMNS:
        if col not in df.columns:
            df[col] = 0
    df = df[STANDARD_COLUMNS + [label_col]]

    # 保证所有特征为数值型
    for col in STANDARD_COLUMNS:
        if df[col].dtype == object or df[col].dtype.name == 'category':
            try:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
            except Exception:
                df[col] = 0

    # ✅ 修正 scaler 文件名映射
    device_scaler_map = {
        "GPS": "scaler_device_2.pkl",
        "Modbus": "scaler_device_3.pkl",
        "Weather": "scaler_device_6.pkl",
    }
    scaler_file = device_scaler_map.get(device_name, "scaler_others.pkl")
    scaler = joblib.load(f"../server/models/{scaler_file}")

    # ✅ 归一化特征
    X_raw = scaler.transform(df[STANDARD_COLUMNS].values)

    df[label_col] = type_encoder.transform(df[label_col].astype(str))
    y_type = df[label_col].values

    # 数据量不足 WINDOW_SIZE 时直接返回空
    if len(X_raw) < WINDOW_SIZE:
        return []

    windows = []
    for i in range(len(X_raw) - WINDOW_SIZE + 1):
        window = X_raw[i:i + WINDOW_SIZE].astype(float).tolist()
        true_label = y_type[i + WINDOW_SIZE - 1]
        windows.append((window, true_label, device_name))

    return windows

# === 加载每个设备的窗口数据 ===
device_windows = {
    name: prepare_windows(info["csv"], name, info["label"])
    for name, info in devices.items()
}

# === 合并并打乱所有窗口 ===
all_windows = []
for device_name, windows in device_windows.items():
    for i, (window, label, _) in enumerate(windows):
        all_windows.append((device_name, i, window, label))

random.shuffle(all_windows)  # ✅ 训练式打乱，保持特征分布一致

# === 顺序发送推理请求 ===
for device_name, i, window, label in all_windows:
    true_type = type_encoder.inverse_transform([label])[0]
    try:
        response = requests.post(SERVER_PREDICT, json={"window": window, "device": device_name})
        if response.ok:
            result = response.json()
            symbol = "✅" if not result['attack'] else "🛑"
            print(f"[{device_name}][{i}] {symbol} Attack: {result['attack']} | Type: {result['attack_type']}")
            report = {
                "device": device_name,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "attack_type": result["attack_type"],
                "confidence": round(np.random.uniform(0.8, 0.99), 2),
                "location": "Factory Lab",
                "true_type": true_type,
                "stage1_type": result.get("stage1_type", "unknown"),
                "stage2_used": result.get("stage2_used", None)
            }
            requests.post(SERVER_REPORT, json=report)
        else:
            print(f"[{device_name}][{i}] ❌ Error {response.status_code}")
    except Exception as e:
        print(f"[{device_name}][{i}] ❌ Exception: {e}")
