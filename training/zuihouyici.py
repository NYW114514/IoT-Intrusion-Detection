# ==== 标准库 ====  
import os  
from collections import Counter  

# ==== 第三方科学计算库 ====  
import numpy as np  
import pandas as pd  

# ==== 进度条工具 ====  
from tqdm import tqdm  

# ==== Sklearn 工具包 ====  
from sklearn.preprocessing import LabelEncoder, MinMaxScaler  
from sklearn.tree import DecisionTreeClassifier  
from sklearn.metrics import (
    f1_score,
    classification_report,
    accuracy_score,
    confusion_matrix
)
from sklearn.model_selection import StratifiedKFold  
from sklearn.linear_model import LogisticRegression  
from sklearn.utils import resample  

# ==== PyTorch 工具包 ====  
import torch  
import torch.nn as nn  
import torch.nn.functional as F  
import torch.optim as optim  
from torch.utils.data import Dataset, DataLoader, TensorDataset  
from torch.optim.lr_scheduler import LambdaLR

# ==== 持久化工具 ====  
import joblib  

import random
import time
from sklearn.metrics import precision_score, recall_score, f1_score

from tqdm import tqdm 

# ==== 全局增强特征配置 ====
ENHANCED_FEATURES = {
    "temp_delta": True,
    "status_change": True,
    "mean_temp": True,
    "std_temp": True,
    "trend_direction": True,
    "jump_count": True,
    "delta_ratio": True,
    "temp_change_rate": True,          # 新增：温度变化率
    "status_change_density": True      # 新增：状态变化密度
}

def apply_soft_threshold(prob, threshold, margin=0.005):
    if abs(prob - threshold) < margin:
        return -1
    return int(prob > threshold)

def update_accuracy_lists(pred, true, acc_list, full_list):
    if pred != -1:
        acc_list.append((pred, true))
    full_list.append((pred, true))

def compute_stage1_accuracy(acc_list):
    if not acc_list:
        return 0.0
    preds, truths = zip(*acc_list)
    return accuracy_score(truths, preds)

def print_stage1_accuracy_summary(acc_list, full_list):
    acc = compute_stage1_accuracy(acc_list)
    print(f" Stage 1 准确率（不含模糊样本）: {acc:.4f}")
    print(f" 模糊样本数量: {len(full_list) - len(acc_list)}")



class FullDataset(Dataset):
    def __init__(self, X, y_bin, y_type, window_size=20, cache_file=None):
        self.samples = []
        self.window_size = window_size

        if cache_file and os.path.exists(cache_file):
            print(f" 正在加载缓存文件: {cache_file}")
            data = np.load(cache_file)
            self.samples = [(x, yb, yt) for x, yb, yt in zip(
                data["samples"], data["labels_bin"], data["labels_type"]
            )]
            print(f" 缓存加载成功，共 {len(self.samples)} 条滑窗样本")
            return

        print(f" 正在按设备类型分组构造滑窗样本（window_size={window_size}）...")
        start_time = time.time()

        df = pd.DataFrame(X)
        df["label_bin"] = y_bin
        df["label_type"] = y_type
        df["device_type"] = X[:, 12]  # 第13列是 device_type

        grouped = df.groupby("device_type")
        for device_id, group in grouped:
            print(f"\n 正在处理设备类型 {device_id}（共 {len(group)} 行）")
            group = group.reset_index(drop=True)
            X_group = group.iloc[:, :13].values
            yb_group = group["label_bin"].values
            yt_group = group["label_type"].values

            for i in tqdm(range(len(X_group) - window_size), desc=f"设备 {device_id}", ncols=100):
                x_window = X_group[i:i + window_size]
                temp_series = x_window[:, 0]
                status_series = x_window[:, 1]
                device_type_series = x_window[:, 12]

                enhanced_window = []
                for t in range(window_size):
                    raw_features = x_window[t, :12]
                    device_type_val = x_window[t, 12]
                    features = [[v] for v in np.append(raw_features, device_type_val)]

                    if device_type_val in (0, 1):
                        if ENHANCED_FEATURES["temp_delta"]:
                            temp_delta = 0.0 if t == 0 else temp_series[t] - temp_series[t - 1]
                            features.append([temp_delta])
                        if ENHANCED_FEATURES["status_change"]:
                            status_change = 0.0 if t == 0 else float(status_series[t] != status_series[t - 1])
                            features.append([status_change])
                        if ENHANCED_FEATURES["mean_temp"]:
                            mean_temp = np.mean(temp_series[:t + 1])
                            features.append([mean_temp])
                        if ENHANCED_FEATURES["std_temp"]:
                            std_temp = np.std(temp_series[:t + 1])
                            features.append([std_temp])
                        if ENHANCED_FEATURES["trend_direction"]:
                            trend = np.sign(temp_series[t] - temp_series[0])
                            features.append([trend])
                        if ENHANCED_FEATURES["jump_count"]:
                            jumps = np.sum(status_series[:t + 1][1:] != status_series[:t + 1][:-1]) / (t + 1)
                            features.append([jumps])
                        if ENHANCED_FEATURES["delta_ratio"]:
                            mean_temp = np.mean(temp_series[:t + 1]) + 1e-6
                            delta_ratio = abs(temp_series[t] - temp_series[t - 1]) / mean_temp if t > 0 else 0.0
                            features.append([delta_ratio])
                        if ENHANCED_FEATURES["temp_change_rate"]:
                            temp_change_rate = 0.0 if t < 2 else temp_series[t] - temp_series[t - 2]
                            features.append([temp_change_rate])
                        if ENHANCED_FEATURES["status_change_density"]:
                            status_changes = np.sum(status_series[:t + 1][1:] != status_series[:t + 1][:-1])
                            status_density = status_changes / (t + 1)
                            features.append([status_density])
                    else:
                        features += [[0.0] for _ in ENHANCED_FEATURES if ENHANCED_FEATURES[_]]

                    enhanced = np.concatenate(features)
                    enhanced_window.append(enhanced)

                enhanced_window = np.stack(enhanced_window)
                self.samples.append((enhanced_window, yb_group[i + window_size - 1], yt_group[i + window_size - 1]))

        elapsed = time.time() - start_time
        print(f"\n 滑窗样本构造完成，总共 {len(self.samples)} 条，耗时 {elapsed:.2f} 秒")

        if cache_file:
            print(f" 正在保存缓存到: {cache_file}")
            np.savez_compressed(cache_file,
                                samples=np.array([x for x, _, _ in self.samples], dtype=np.float32),
                                labels_bin=np.array([y for _, y, _ in self.samples], dtype=np.float32),
                                labels_type=np.array([y for _, _, y in self.samples], dtype=np.int64))
            print(f" 缓存保存成功")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, yb, yt = self.samples[idx]
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(yb, dtype=torch.float32),
            torch.tensor(yt, dtype=torch.long)
        )


# ==== 滑窗数据集（支持更多特征）====
class TimeSeriesDataset(Dataset):
    def __init__(self, X, y_bin, y_type, window_size, segment_len=500):
        self.samples = []
        df = pd.DataFrame(X)
        df["label"] = y_bin
        df["type"] = y_type

        # 分组：按设备类型 + 攻击类型
        groups = df.groupby([df[12], "type"])  # 第13列是 device_type

        for (device_type, attack_type), group in groups:
            group = group.reset_index(drop=True)
            total_len = len(group)
            if total_len < segment_len:
                continue

            # 计算该组最多能划分多少个不重叠段
            max_segments = total_len // segment_len

            # 采样数量逻辑
            if total_len > 100000000:
                target_segments = min(max_segments, 10000 // segment_len)
            elif total_len > 40000000:
                target_segments = min(max_segments, 4000 // segment_len)
            else:
                target_segments = max_segments  # 保留全部

            for i in range(target_segments):
                start = i * segment_len
                end = start + segment_len
                sub_df = group.iloc[start:end].copy()
                sub_X = sub_df.iloc[:, :13].values
                sub_y_bin = sub_df["label"].values
                sub_y_type = sub_df["type"].values

                for j in range(len(sub_X) - window_size):
                    x_window = sub_X[j:j + window_size]
                    temp_series = x_window[:, 0]
                    status_series = x_window[:, 1]
                    device_type_series = x_window[:, 12]  # 修正为第13列

                    enhanced_window = []
                    for t in range(window_size):
                        raw_features = x_window[t, :12]
                        device_type_val = x_window[t, 12]
                        features = [[v] for v in np.append(raw_features, device_type_val)]

                        if device_type_series[-1] in (0, 1):
                            if ENHANCED_FEATURES["temp_delta"]:
                                temp_delta = 0.0 if t == 0 else temp_series[t] - temp_series[t - 1]
                                features.append([temp_delta])
                            if ENHANCED_FEATURES["status_change"]:
                                status_change = 0.0 if t == 0 else float(status_series[t] != status_series[t - 1])
                                features.append([status_change])
                            if ENHANCED_FEATURES["mean_temp"]:
                                mean_temp = np.mean(temp_series[:t+1])
                                features.append([mean_temp])
                            if ENHANCED_FEATURES["std_temp"]:
                                std_temp = np.std(temp_series[:t+1])
                                features.append([std_temp])
                            if ENHANCED_FEATURES["trend_direction"]:
                                trend = np.sign(temp_series[t] - temp_series[0])
                                features.append([trend])
                            if ENHANCED_FEATURES["jump_count"]:
                                jumps = np.sum(status_series[:t+1][1:] != status_series[:t+1][:-1]) / (t+1)
                                features.append([jumps])
                            if ENHANCED_FEATURES["delta_ratio"]:
                                mean_temp = np.mean(temp_series[:t+1]) + 1e-6
                                delta_ratio = abs(temp_series[t] - temp_series[t-1]) / mean_temp if t > 0 else 0.0
                                features.append([delta_ratio])
                            if ENHANCED_FEATURES["temp_change_rate"]:
                                temp_change_rate = 0.0 if t < 2 else temp_series[t] - temp_series[t-2]
                                features.append([temp_change_rate])
                            if ENHANCED_FEATURES["status_change_density"]:
                                status_changes = np.sum(status_series[:t+1][1:] != status_series[:t+1][:-1])
                                status_density = status_changes / (t+1)
                                features.append([status_density])
                        else:
                            features += [[0.0] for _ in ENHANCED_FEATURES if ENHANCED_FEATURES[_]]

                        enhanced = np.concatenate(features)
                        enhanced_window.append(enhanced)

                    enhanced_window = np.stack(enhanced_window)
                    self.samples.append((
                        enhanced_window,
                        sub_y_bin[j + window_size - 1],
                        sub_y_type[j + window_size - 1]
                    ))

        random.shuffle(self.samples)  # 全局打乱窗口顺序

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, yb, yt = self.samples[idx]
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(yb, dtype=torch.float32),
            torch.tensor(yt, dtype=torch.long)
        )



# ==== 参数 ====
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f" 当前设备: {device}")
if device.type == 'cuda':
    print(" GPU 名称:", torch.cuda.get_device_name(0))

os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
print(f" Using device: {device}")


FRIDGE_PATH = "../testing/client/IoT_Fridge.csv"
THERMO_PATH = "../testing/client/IoT_Thermostat.csv"
GPS_PATH = "../testing/client/IoT_GPS_Tracker.csv"
MODBUS_PATH = "../testing/client/IoT_Modbus.csv"
GARAGE_PATH = "../testing/client/IoT_Garage_Door.csv"
MOTION_LIGHT_PATH = "../testing/client/IoT_Motion_Light.csv"
WEATHER_PATH = "../testing/client/IoT_Weather.csv"



WINDOW_SIZE = 20
BATCH_SIZE = 256
EPOCHS_STAGE1 = 250
EPOCHS_STAGE2 = 1200

# ==== 数据读取与字段清洗 ====
fridge = pd.read_csv(FRIDGE_PATH)
thermo = pd.read_csv(THERMO_PATH)
gps = pd.read_csv(GPS_PATH)
modbus = pd.read_csv(MODBUS_PATH)
garage = pd.read_csv(GARAGE_PATH)
motion_light = pd.read_csv(MOTION_LIGHT_PATH)
weather = pd.read_csv(WEATHER_PATH)

# === 定义标准列 & 默认值 ===
STANDARD_COLUMNS = ["temperature", "status", "motion_status", "sphone_signal",
                    "displacement", "bearing_change", "fc1", "fc2", "fc3", "fc4",
                    "pressure", "humidity",   #  新增两个字段
                    "device_type", "label", "type"]

DEFAULT_VALUES = {col: 0 for col in STANDARD_COLUMNS if col not in ["device_type", "label", "type"]}


# ===== 先删除无用列（date, time） =====
for df in [fridge, thermo, gps, modbus, garage, motion_light, weather]:
    df.drop(columns=["date", "time"], inplace=True, errors="ignore")

# ===== 添加设备类型字段 =====
fridge["device_type"] = 0
thermo["device_type"] = 1
gps["device_type"] = 2
modbus["device_type"] = 3
garage["device_type"] = 4
motion_light["device_type"] = 5
weather["device_type"] = 6

# ===== light_status → status (字符串编码成数字) =====
motion_light["status"] = motion_light["light_status"].str.strip().str.lower().replace({"off": 0, "on": 1})

# motion_status 保留（已经是数字 0/1）
motion_light["motion_status"] = pd.to_numeric(motion_light["motion_status"], errors="coerce")

# ===== door_state → status（closed → 0, open → 1）=====
garage["door_state"] = garage["door_state"].astype(str).str.strip().str.lower().replace({"closed": 0, "open": 1})
garage = garage.rename(columns={"door_state": "status"})

# ===== sphone_signal → 数字 =====
garage["sphone_signal"] = garage["sphone_signal"].astype(str).str.strip().str.lower().replace({"false": 0, "true": 1}).astype(float)

# ===== 清洗 Fridge =====
fridge["temp_condition"] = fridge["temp_condition"].astype(str).str.strip().str.lower().replace({"high": 1, "low": 0})
fridge = fridge.rename(columns={"temp_condition": "status", "fridge_temperature": "temperature"})

# ===== 清洗 Thermostat =====
thermo = thermo.rename(columns={"current_temperature": "temperature", "thermostat_status": "status"})

# ===== 计算 GPS displacement & bearing_change =====
def haversine(lat1, lon1, lat2, lon2):
    R = 6371e3
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)
    a = np.sin(delta_phi/2.0)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(delta_lambda/2.0)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R * c

def bearing(lat1, lon1, lat2, lon2):
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    delta_lambda = np.radians(lon2 - lon1)
    y = np.sin(delta_lambda) * np.cos(phi2)
    x = np.cos(phi1) * np.sin(phi2) - np.sin(phi1) * np.cos(phi2) * np.cos(delta_lambda)
    theta = np.arctan2(y, x)
    return (np.degrees(theta) + 360) % 360

displacements = [0.0]
bearings = [0.0]
for i in range(1, len(gps)):
    lat1, lon1 = gps.iloc[i-1]["latitude"], gps.iloc[i-1]["longitude"]
    lat2, lon2 = gps.iloc[i]["latitude"], gps.iloc[i]["longitude"]  # 修正
    d = haversine(lat1, lon1, lat2, lon2)
    b = bearing(lat1, lon1, lat2, lon2)
    displacements.append(d)
    bearings.append(b)

gps["displacement"] = displacements
gps["bearing_change"] = np.abs(np.diff(bearings, prepend=0))

# === 对齐函数：补缺列 + 按标准顺序选列 ===
def align_dataframe(df):
    for col in STANDARD_COLUMNS:
        if col not in df.columns:
            df[col] = DEFAULT_VALUES.get(col, 0)
    return df[STANDARD_COLUMNS]

# ===== 对齐字段 =====
fridge_aligned = align_dataframe(fridge)
thermo_aligned = align_dataframe(thermo)
garage_aligned = align_dataframe(garage)
motion_light_aligned = align_dataframe(motion_light)
gps_aligned = align_dataframe(gps)
modbus_aligned = align_dataframe(modbus)
weather_aligned = align_dataframe(weather)


# ===== 合并所有数据 =====
combined = pd.concat([
    fridge_aligned, thermo_aligned, gps_aligned,
    modbus_aligned, garage_aligned, motion_light_aligned,
    weather_aligned
], ignore_index=True)

# ===== 填充缺失、类型转换、删除 NA =====
combined.fillna(0.0, inplace=True)
combined["temperature"] = pd.to_numeric(combined["temperature"], errors="coerce")
combined["status"] = pd.to_numeric(combined["status"], errors="coerce")
combined["device_type"] = pd.to_numeric(combined["device_type"], errors="coerce")
combined.dropna(subset=["temperature", "status", "device_type"], inplace=True)


# === 标签编码 ===
type_encoder = LabelEncoder()
combined["type"] = type_encoder.fit_transform(combined["type"].astype(str))

# === 打印标签分布 ===
print(" 标签分布 (label):", Counter(combined["label"]))
print(" 攻击类型分布:", Counter(type_encoder.inverse_transform(combined["type"])))

# === 提取特征矩阵 & 标签 ===
X_raw = combined[[
    "temperature", "status", "motion_status", "sphone_signal",
    "displacement", "bearing_change", "fc1", "fc2", "fc3", "fc4",
    "pressure", "humidity"
]].values
device_type_column = combined["device_type"].values.reshape(-1, 1)  # 保留device_type
y_bin = combined["label"].astype(np.float32).values
y_type = combined["type"].astype(np.int64).values


# === 单独对 特殊数据集 归一化，其余设备一起归一化 ===
special_device_types = [2, 3, 6]  # 要单独归一化的设备类型列表

# 初始化 X_scaled
X_scaled = np.zeros_like(X_raw)

scaler_devices = {}
# 循环每个特殊设备
for device_ID in special_device_types:
    device_indices = combined["device_type"] == device_ID
    X_device = X_raw[device_indices]
    
    if len(X_device) > 0:
        scaler_device = MinMaxScaler().fit(X_device)
        X_scaled_device = scaler_device.transform(X_device)
        X_scaled[device_indices] = X_scaled_device
        scaler_devices[device_ID] = scaler_device  # 保存
        print(f" scaler_device[{device_ID}]: min_={scaler_device.min_}, scale_={scaler_device.scale_}")
    else:
        print(f" 设备 {device_ID} 没有数据，跳过归一化！")

# 获取其他设备索引（不在 special_device_types 里的）
other_indices = ~combined["device_type"].isin(special_device_types).values
X_others = X_raw[other_indices]

if len(X_others) > 0:
    scaler_others = MinMaxScaler().fit(X_others)
    X_scaled_others = scaler_others.transform(X_others)
    X_scaled[other_indices] = X_scaled_others
else:
    print(" 没有其他设备数据！")

print(" 检查 X_scaled 中是否有 NaN：", np.isnan(X_scaled).sum())
print(" 检查 X_scaled 中是否有 Inf：", np.isinf(X_scaled).sum())

# 如果希望直接用整数 device_type
# === 拼回 device_type 到特征矩阵 ===
X_final = np.concatenate([X_scaled, device_type_column], axis=1)


print(f" X_final 形状: {X_final.shape}")


# ==== 模型结构 ====
class CNNLSTMModel(nn.Module):
    def __init__(self, input_dim, num_classes=1, multi_class=False):
        super(CNNLSTMModel, self).__init__()
        self.multi_class = multi_class

        # === 1D-CNN 特征提取模块 ===
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.4)

        # === LSTM 时间建模模块 ===
        self.lstm = nn.LSTM(input_size=64, hidden_size=128, num_layers=2, batch_first=True)

        # === BatchNorm + 全连接分类 ===
        self.bn = nn.BatchNorm1d(128*3)
        self.fc = nn.Linear(128*3, num_classes)

        if not self.multi_class:
            self.out = nn.Sigmoid()

    def forward(self, x, device_type):
        # === 特征屏蔽（保持不变） ===
        valid_enhanced_devices = [0, 1]
        mask = ~torch.isin(device_type, torch.tensor(valid_enhanced_devices, device=device_type.device))
        x[mask, :, 13:] = 0.0

        # === 1D-CNN 部分 ===
        x = x.permute(0, 2, 1)  # [B, F, T]
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.dropout(x)

        # === LSTM 部分 ===
        x = x.permute(0, 2, 1)  # [B, T, F]
        x, _ = self.lstm(x)  # [B, T, H]
        
        x_mean = torch.mean(x, dim=1)       # [B, H]
        x_max = torch.max(x, dim=1)[0]      # [B, H]
        x_last = x[:, -1, :]                # [B, H]
        x = torch.cat([x_mean, x_max, x_last], dim=1)  # [B, 3H]

        # === BN + 全连接 ===
        x = self.bn(x)
        x = self.fc(x)

        return x if self.multi_class else self.out(x).squeeze(1)


# ==== 不进行数据划分 ====
X_train, y_train_bin, y_train_type = X_final, y_bin, y_type  

train_loader = DataLoader(
    TimeSeriesDataset(X_train, y_train_bin, y_train_type, WINDOW_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=True,
    pin_memory=(device.type == 'cuda')  
)

# ==== 训练阶段一（二分类） ====
input_dim = 22
model1 = CNNLSTMModel(input_dim=input_dim, multi_class=False).to(device)
print(" model1 所在设备:", next(model1.parameters()).device)
loss_fn1 = nn.BCELoss()

WARMUP_EPOCHS = 10
MAX_LR = 0.1
MIN_LR = 0.0005
MIN_FACTOR = MIN_LR / MAX_LR  # = 0.005

def lr_lambda_stage1(epoch):
    if epoch < WARMUP_EPOCHS:
        return (epoch + 1) / WARMUP_EPOCHS  # 线性预热：0.1/W → 0.1
    else:
        decay_epoch = epoch - WARMUP_EPOCHS
        decay_factor = 0.95 ** decay_epoch
        return max(decay_factor, MIN_FACTOR)  # 最小为 0.005

opt1 = optim.Adam(model1.parameters(), lr=MAX_LR)
scheduler1 = LambdaLR(opt1, lr_lambda=lr_lambda_stage1)

for ep in range(EPOCHS_STAGE1):
    model1.train()
    total_loss, all_preds, all_labels = 0, [], []
    for xb, yb, _ in train_loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        device_type = xb[:, :, 12][:, 0].to(torch.long).to(device, non_blocking=True)
        pred = model1(xb, device_type).squeeze()
        yb = yb.squeeze()
        loss = loss_fn1(pred, yb)
        opt1.zero_grad(); loss.backward(); opt1.step(); scheduler1.step()
        total_loss += loss.item()
        all_preds += (pred > 0.5).int().tolist()
        all_labels += yb.int().tolist()
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, zero_division=0)
    recall = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)

    print(f"[Stage 1] Epoch {ep+1}/{EPOCHS_STAGE1} - Loss: {total_loss:.2f}, "
          f"Acc: {acc:.4f}, Prec: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")


# ==== 使用模型1筛选攻击样本 ====  
full_loader = DataLoader(FullDataset(X_final, y_bin, y_type),
                         batch_size=BATCH_SIZE, shuffle=False,
                         pin_memory=(device.type == 'cuda'))

# ==== 使用模型1筛选样本（灵活可控机制）====
attack_X, attack_y, attack_probs, sample_weights = [], [], [], []

# === 控制策略开关（你可以修改）===
INCLUDE_ATTACK = True
INCLUDE_MISJUDGED_NORMAL = False     # prob > 0.5 且 label==normal
INCLUDE_STABLE_NORMAL = False        # prob < 0.1 且 label==normal
INCLUDE_EDGE_NORMAL = False          # prob > 0.4 且 label==normal

count_attack = 0
count_mis_normal = 0
count_stable_normal = 0
count_edge_normal = 0


stage1_eval_pairs = []   # 有效预测（不含 -1）
stage1_all_pairs = []    # 所有预测（含模糊）
count_soft_normal = 0    # 模糊 normal 样本计数

model1.eval()
with torch.no_grad():
    for xb, yb_bin, yb_type in full_loader:
        xb = xb.to(device, non_blocking=True)
        yb_bin = yb_bin.to(device, non_blocking=True)
        yb_type = yb_type.to(device, non_blocking=True)
        device_type = xb[:, :, 12][:, 0].to(torch.long).to(device, non_blocking=True)
        pred = model1(xb, device_type)
        probs = pred.squeeze().detach().cpu().numpy()
        true_labels = yb_bin.cpu().numpy()
        types = yb_type.cpu().numpy()

        normal_index = type_encoder.transform(['normal'])[0]

        for i in range(len(probs)):
            prob = probs[i]
            label = types[i]
            is_normal = (label == normal_index)

            # soft threshold 判断
            threshold = 0.5  # 可根据设备定制
            predicted_label = apply_soft_threshold(prob, threshold)

            # 模糊 normal 样本加入 stage2
            if predicted_label == -1 and is_normal:
                attack_X.append(xb[i].cpu().numpy())
                attack_y.append(label)
                attack_probs.append(prob)
                sample_weights.append(0.5)
                count_soft_normal += 1
                continue

            # A. 所有攻击样本
            if not is_normal and INCLUDE_ATTACK:
                attack_X.append(xb[i].cpu().numpy())
                attack_y.append(label)
                attack_probs.append(prob)
                sample_weights.append(1.0)
                count_attack += 1

            # B. 被误判为攻击的 normal（prob > 0.5）
            elif is_normal and prob > 0.5 and INCLUDE_MISJUDGED_NORMAL:
                attack_X.append(xb[i].cpu().numpy())
                attack_y.append(label)
                attack_probs.append(prob)
                sample_weights.append(0.7)
                count_mis_normal += 1

            # C. 高置信度 normal（prob < 0.1）
            elif is_normal and prob < 0.1 and INCLUDE_STABLE_NORMAL:
                attack_X.append(xb[i].cpu().numpy())
                attack_y.append(label)
                attack_probs.append(prob)
                sample_weights.append(0.6)
                count_stable_normal += 1

            # D. 边缘 normal（prob > 0.4）
            elif is_normal and prob > 0.4 and INCLUDE_EDGE_NORMAL:
                attack_X.append(xb[i].cpu().numpy())
                attack_y.append(label)
                attack_probs.append(prob)
                sample_weights.append(0.5)
                count_edge_normal += 1




attack_X = np.stack(attack_X)
attack_y = np.array(attack_y)

print(" 模型1筛选样本分布：")
print(f"   加入攻击样本:             {count_attack}")
print(f"   被误判 normal (>0.5):    {count_mis_normal}")
print(f"   高置信 normal (<0.1):    {count_stable_normal}")
print(f"   边缘 normal (>0.4):       {count_edge_normal}")
print(f" 模糊区 normal 样本加入 Stage2 数量: {count_soft_normal}")
print(f" 模型2训练样本总数: {len(attack_X)}")
print(" 标签分布:", Counter(type_encoder.inverse_transform(attack_y)))



label_counts = Counter(attack_y.tolist())
total = sum(label_counts.values())
class_freqs = [label_counts[i] / total for i in range(len(label_counts))]
class_weights = [1.0 / np.log(1.02 + f) for f in class_freqs]


ransomware_index = type_encoder.transform(['ransomware'])[0]  # 确保拿对索引
class_weights[ransomware_index] *= 0.85  # 下调

scanning_index = type_encoder.transform(['scanning'])[0]
class_weights[scanning_index] *= 0.8  # ↓ 下调 scanning 类别的 alpha 权重

# 处理 normal 类别
normal_index = type_encoder.transform(['normal'])[0]
# 降低 normal 类的 alpha 权重
class_weights[normal_index] *= 0.6  # ← 原来是 1.0，现在变成 0.7


class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)


# ==== 阶段1整体评估 ====
print("\n 阶段1评估报告（混淆 normal 与攻击 的情况）")
all_preds, all_labels = [], []
misclassified_features = []  # 存误判的 normal 特征
correct_normal_features = []  # 存正确预测的 normal 特征
misclassified_sources = []
correct_sources = []

# 获取原始 device_type 序列（未归一化）
device_types_raw = combined["device_type"].values

# ==== 纠错判定函数（设备特异性）====
def should_be_normal_override(window, device_type):
    temp_series = window[:, 0]
    status_series = window[:, 1]

    temp_delta = abs(temp_series[-1] - temp_series[-2])
    std_temp = np.std(temp_series)
    jump_count = np.sum(status_series[1:] != status_series[:-1])
    status_change = float(status_series[-1] != status_series[-2])

    #  Fridge：temp_delta 高 + status_change 高容易被误判
    if device_type == 0:
        if temp_delta > 0.27 and status_change > 0.7:
            return True

    #  Thermostat：std_temp 偏高 + jump_count 稍微提升就容易被误判
    elif device_type == 1:
        if std_temp < 0.1 and jump_count < 1.5:
            return True

    return False

with torch.no_grad():
    for i, (xb, yb, _) in enumerate(DataLoader(FullDataset(X_final, y_bin, y_type), batch_size=1)):
        xb = xb.to(device, non_blocking=True)
        device_type = xb[:, :, 12][:, 0].to(torch.long).to(device, non_blocking=True)
        pred = model1(xb, device_type).item()
        true_label = int(yb.item())

        flat_features = xb.cpu().numpy().squeeze()  # shape: (window_size, feature_dim)
        source_type = device_types_raw[i + WINDOW_SIZE - 1]  # 原始 device_type 来自最后一帧

        #  根据设备类型设定不同的判定阈值
        if source_type == 0:  # Fridge
            threshold = 0.5
        elif source_type == 1:  # Thermostat
            threshold = 0.5
        else:
            threshold = 0.5  # 其他设备暂定默认阈值

        #  应用纠错逻辑（基于设备类型 + 特征）
        predicted_label = apply_soft_threshold(pred, threshold, margin=0.005)

        if predicted_label == 1 and should_be_normal_override(flat_features, source_type):
            predicted_label = 0

        all_preds.append(predicted_label)
        all_labels.append(true_label)
        update_accuracy_lists(predicted_label, true_label, stage1_eval_pairs, stage1_all_pairs)

        # === 记录误判与正确样本 ===
        if true_label == 0 and predicted_label == 1:
            misclassified_features.append(flat_features)
            misclassified_sources.append(source_type)
        elif true_label == 0 and predicted_label == 0:
            correct_normal_features.append(flat_features)
            correct_sources.append(source_type)

print_stage1_accuracy_summary(stage1_eval_pairs, stage1_all_pairs)

cm = confusion_matrix(all_labels, all_preds)
print("混淆矩阵:")
print(cm)

normal_total = sum(np.array(all_labels) == 0)
normal_misclassified = sum((np.array(all_labels) == 0) & (np.array(all_preds) == 1))
print(f" 误判 normal 样本为攻击的数量: {normal_misclassified}/{normal_total} ({normal_misclassified/normal_total:.2%})")

if misclassified_features:
    df_mis = pd.DataFrame(np.vstack(misclassified_features))
    df_mis["device_type"] = np.repeat(misclassified_sources, WINDOW_SIZE)
    df_mis.to_csv("misclassified_normal_windows.csv", index=False)
    print(f" 已保存误判 normal 的滑窗样本 {len(misclassified_features)} 条到 misclassified_normal_windows.csv")

if correct_normal_features:
    df_corr = pd.DataFrame(np.vstack(correct_normal_features))
    df_corr["device_type"] = np.repeat(correct_sources, WINDOW_SIZE)
    df_corr.to_csv("correctly_classified_normal_windows.csv", index=False)
    print(f" 已保存正确 normal 的滑窗样本 {len(correct_normal_features)} 条到 correctly_classified_normal_windows.csv")



# ==== 阶段2训练（多分类）====
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha  # 可以是 None / float / Tensor[num_classes]
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        logp = F.log_softmax(inputs, dim=1)
        ce_loss = F.nll_loss(logp, targets, reduction='none')  # [B]
        pt = torch.exp(-ce_loss)  # [B]

        if self.alpha is not None:
            if isinstance(self.alpha, torch.Tensor):
                at = self.alpha.to(inputs.device).gather(0, targets)  # [B]
            else:
                at = self.alpha
        else:
            at = 1.0

        focal_loss = (at * (1 - pt) ** self.gamma * ce_loss)

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

model2 = CNNLSTMModel(input_dim=input_dim, num_classes=len(type_encoder.classes_), multi_class=True).to(device)
print(" model2 所在设备:", next(model2.parameters()).device)
loss_fn2 = FocalLoss(alpha=class_weights_tensor, gamma=1.3)

WARMUP_EPOCHS = 10
MAX_LR = 0.1
MIN_LR = 0.0005
MIN_FACTOR = MIN_LR / MAX_LR  # = 0.005

def lr_lambda_stage2(epoch):
    if epoch < WARMUP_EPOCHS:
        return (epoch + 1) / WARMUP_EPOCHS  # 线性预热
    else:
        decay_epoch = epoch - WARMUP_EPOCHS
        decay_factor = 0.98 ** decay_epoch
        return max(decay_factor, MIN_FACTOR)  # 不低于最小值

opt2 = optim.Adam(model2.parameters(), lr=MAX_LR)
scheduler2 = LambdaLR(opt2, lr_lambda=lr_lambda_stage2)

loader2 = DataLoader(
    TensorDataset(
        torch.tensor(attack_X, dtype=torch.float32),
        torch.tensor(attack_y, dtype=torch.long),
        torch.tensor(sample_weights, dtype=torch.float32)
    ),
    batch_size=BATCH_SIZE, shuffle=True,
    pin_memory=(device.type == 'cuda'))


for ep in range(EPOCHS_STAGE2):
    model2.train()
    total_loss, all_preds, all_labels = 0, [], []
    for xb, yb, wb in loader2:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        wb = wb.to(device, non_blocking=True)
        device_type = xb[:, :, 12][:, 0].to(torch.long).to(device, non_blocking=True)
        out = model2(xb, device_type)
        loss = loss_fn2(out, yb)
        loss = (loss * wb).mean()
        opt2.zero_grad(); loss.backward(); opt2.step(); scheduler2.step() 
        total_loss += loss.item()
        all_preds += torch.argmax(out, dim=1).tolist()
        all_labels += yb.tolist()
    acc = accuracy_score(all_labels, all_preds)
    if (ep+1) % 10 == 0 or ep == 0 or ep+1 == EPOCHS_STAGE2:
        print(f"[Stage 2] Epoch {ep+1}/{EPOCHS_STAGE2} - Loss: {total_loss:.4f}, Acc: {acc:.4f}")


# 假设 combined 还在
print(" 三类设备样本数量：", Counter(combined["device_type"]))
print(" 攻击 vs 正常分布：", Counter(combined["label"]))
print(" GPS 中的攻击类型分布：")
gps_types = combined[combined["device_type"] == 2]["type"]
print(Counter(gps_types))


print("\n 多分类评估报告:")
print(classification_report(type_encoder.inverse_transform(all_labels), type_encoder.inverse_transform(all_preds), digits=4, zero_division=0))
print(" 预测标签分布:", dict(Counter(type_encoder.inverse_transform(all_preds))))

# ==== 模型与编码器保存区 ====
# 创建模型保存目录（如果不存在）
os.makedirs("saved_models", exist_ok=True)

#  保存一阶段模型权重
torch.save(model1.state_dict(), "saved_models/model_stage1.pth")
print(" 一阶段模型已保存为 saved_models/model_stage1.pth")

#  保存二阶段模型权重
torch.save(model2.state_dict(), "saved_models/model_stage2.pth")
print(" 二阶段模型已保存为 saved_models/model_stage2.pth")

#  保存标签编码器（如有）
try:
    joblib.dump(type_encoder, "saved_models/type_encoder.pkl")
    print(" 标签编码器已保存为 saved_models/type_encoder.pkl")
except Exception as e:
    print(" 未能保存标签编码器，可能未定义 type_encoder:", e)

# 保存通用归一化器
joblib.dump(scaler_others, "saved_models/scaler_others.pkl")
print(" 通用归一化器已保存：saved_models/scaler_others.pkl")

# 保存特殊设备的 scaler（一个设备一个）
for device in special_device_types:  # [2, 3, 6]
    scaler = scaler_devices[device]
    scaler_path = f"saved_models/scaler_device_{device}.pkl"
    joblib.dump(scaler, scaler_path)
    print(f" 特殊设备归一化器已保存：{scaler_path}")






