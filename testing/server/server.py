# ==== 标准库 ====
import os
import json
import csv
import pickle
import io
import joblib
from datetime import datetime

# ==== Flask ====
from flask import Flask, request, jsonify, render_template, Response, send_file

# ==== 第三方数据处理与模型评估 ====
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from collections import Counter
from collections import defaultdict
# ==== PDF 报告与图表生成 ====
import matplotlib.pyplot as plt
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch

from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support



app = Flask(__name__)
os.makedirs("logs", exist_ok=True)  # 🆕 自动创建 logs 文件夹（如果不存在）
# 🧹 每次启动时清空 logs 文件夹下所有 log 文件内容
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)
for fname in os.listdir(log_dir):
    if fname.startswith("log_") and fname.endswith(".txt"):
        open(os.path.join(log_dir, fname), "w").close()



class CNNLSTMModel(nn.Module):
    def __init__(self, input_dim, num_classes=1, multi_class=False):
        super(CNNLSTMModel, self).__init__()
        self.multi_class = multi_class

        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.4)

        self.lstm = nn.LSTM(input_size=64, hidden_size=128, num_layers=2, batch_first=True)

        self.bn = nn.BatchNorm1d(128*3)
        self.fc = nn.Linear(128*3, num_classes)

        if not self.multi_class:
            self.out = nn.Sigmoid()

    def forward(self, x, device_type):
        valid_enhanced_devices = [0, 1]
        # 修复：兼容 device_type 为一维(batch)或标量(单样本)的情况
        if device_type.dim() == 1 and x.shape[0] == device_type.shape[0]:
            mask = ~((device_type == valid_enhanced_devices[0]) | (device_type == valid_enhanced_devices[1]))
            if mask.any():
                x[mask, :, 13:] = 0.0
        elif device_type.dim() == 0 and x.shape[0] == 1:
            if device_type.item() not in valid_enhanced_devices:
                x[:, :, 13:] = 0.0

        x = x.permute(0, 2, 1)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.dropout(x)

        x = x.permute(0, 2, 1)
        x, _ = self.lstm(x)                     # [B, T, 128]
        x_mean = torch.mean(x, dim=1)          # [B, 128]
        x_max = torch.max(x, dim=1)[0]         # [B, 128]
        x_last = x[:, -1, :]                   # [B, 128]
        x = torch.cat([x_mean, x_max, x_last], dim=1)  # [B, 384]
        
        x = self.bn(x)
        x = self.fc(x)

        return x if self.multi_class else self.out(x).squeeze(1)




# ==== 模型缓存 + 自动加载 ====
model_cache = {}

# ==== 模型缓存（统一模型）====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
input_dim = 22  # 请根据你实际输入特征维度调整
num_classes = 8  # 请根据你分类任务类别数调整

# 只加载一次模型和编码器
binary_model = CNNLSTMModel(input_dim=input_dim, num_classes=1, multi_class=False)
binary_model.load_state_dict(torch.load("models/model_stage1.pth", map_location=device))
binary_model.eval()

multi_model  = CNNLSTMModel(input_dim=input_dim, num_classes=num_classes, multi_class=True)
multi_model.load_state_dict(torch.load("models/model_stage2.pth", map_location=device))
multi_model.eval()




type_encoder = joblib.load("models/type_encoder.pkl")  # ✅ 和保存方式一致

# ✅ 对外接口函数：无需再按设备加载，统一返回同一个模型和编码器
def load_models_for_device(device_name=None):
    return {
        "binary": binary_model,
        "multi": multi_model,
        "encoder": type_encoder
    }


@app.route('/predict', methods=['POST'])
def predict_window():
    import joblib

    data = request.get_json()
    device = data.get("device")
    window = data.get("window")

    if window is None or device is None:
        return jsonify({"error": "Missing 'device' or 'window'"}), 400

    device_map = {
        "Fridge": 0,
        "Thermostat": 1,
        "Garage": 4,
        "GPS": 2,
        "Modbus": 3,
        "Motion_Light": 5,
        "Weather": 6
    }
    device_id = device_map.get(device, -1)
    device_type = torch.tensor([device_id])

    if device_id in [2, 3, 6]:
        scaler_path = f"models/scaler_device_{device_id}.pkl"
    else:
        scaler_path = "models/scaler_others.pkl"
    scaler = joblib.load(scaler_path)

    models = load_models_for_device(device)
    model1 = models["binary"]
    model2 = models["multi"]
    type_encoder = models["encoder"]

    x_np = np.array(window)
    x_scaled = scaler.transform(x_np[:, :12])
    device_type_column = np.full((x_scaled.shape[0], 1), device_id)
    x_full = np.concatenate([x_scaled, device_type_column], axis=1)

    temp_series = x_full[:, 0]
    status_series = x_full[:, 1]
    enhanced = []

    for t in range(x_full.shape[0]):
        row = list(x_full[t])
        if device_id in [0, 1]:
            temp_delta = 0.0 if t == 0 else temp_series[t] - temp_series[t - 1]
            status_change = 0.0 if t == 0 else float(status_series[t] != status_series[t - 1])
            mean_temp = np.mean(temp_series[:t + 1])
            std_temp = np.std(temp_series[:t + 1])
            trend = np.sign(temp_series[t] - temp_series[0])
            jumps = np.sum(status_series[:t + 1][1:] != status_series[:t + 1][:-1]) / (t + 1)
            delta_ratio = abs(temp_series[t] - temp_series[t - 1]) / (mean_temp + 1e-6) if t > 0 else 0.0
            temp_change_rate = 0.0 if t < 2 else temp_series[t] - temp_series[t - 2]
            status_changes = np.sum(status_series[:t + 1][1:] != status_series[:t + 1][:-1])
            status_density = status_changes / (t + 1)
            row += [temp_delta, status_change, mean_temp, std_temp, trend, jumps, delta_ratio, temp_change_rate, status_density]
        else:
            row += [0.0] * 9
        enhanced.append(row)

    x_tensor = torch.tensor([enhanced], dtype=torch.float32)

    threshold_map = {
    0: 0.3,   # Fridge
    1: 0.1,   # Thermostat
    2: 0.4,   # GPS 同分不开0.56-0.565
    3: 0.4,   # Modbus 过拟合了，分不开0.56-0.563
    4: 0.16,  # Garage
    5: 0.3,  # Motion_Light
    6: 0.2    # Weather
    }
    threshold = threshold_map.get(device_id, 0.3)


    with torch.no_grad():
        prob = model1(x_tensor, device_type).item()
        predicted_label = int(prob > threshold)

        override_to_normal = False
        if device_id == 0:
            temp_diff = enhanced[-1][0]
            status_prob = enhanced[-1][1]
            if temp_diff > 0.23 and status_prob > 0.5:
                override_to_normal = True
        elif device_id == 1:
            std_temp = enhanced[-1][5]
            jumps = enhanced[-1][6]
            if std_temp < 0.12 and jumps < 1.7:
                override_to_normal = True

        entered_stage2 = False

        if predicted_label == 1 and not override_to_normal:
            entered_stage2 = True
            out = model2(x_tensor, device_type)
            pred_class = torch.argmax(out, dim=1).item()
            attack_type = type_encoder.inverse_transform([pred_class])[0]

            type_threshold = {
                "xss": 0.35,
                "injection": 0.35,
                "ransomware": 0.3,
                "ddos": 0.2,
                "backdoor": 0.2,
                "password": 0.35,
                "scanning": 0.45,
                "normal": 0.1
            }

            if attack_type == "normal":
                return jsonify({
                    "attack": False,
                    "attack_type": "normal",
                    "stage2_used": True,
                    "stage1_type": "attack"  # ✅ 模型一是 attack，但被模型二判断为 normal
                })
            elif attack_type in type_threshold and prob < type_threshold[attack_type]*1:
                attack_type = "unknown"

            return jsonify({
                "attack": True,
                "attack_type": attack_type,
                "stage2_used": True,
                "stage1_type": "attack"
            })

        else:
            return jsonify({
                "attack": False,
                "attack_type": "normal",
                "stage2_used": False,
                "stage1_type": "normal"  # ✅ 模型一直接判定为 normal
            })


# ==== /report 接口 ====
@app.route("/report", methods=['POST'])
def report_attack():
    data = request.get_json()
    correct = data.get("attack_type") == data.get("true_type")
    data["correct"] = correct
    device = data.get("device", "unknown")

    data["stage1_type"] = data.get("stage1_type", "unknown")  # ✅ 记录模型一的判断结果

    # ✅ 用 stage2_used 判断模型阶段归属
    data["stage"] = 2 if data.get("stage2_used") else 1

    print("📦 日志写入字段 keys =", data.keys())
    print("📌 stage1_type =", data.get("stage1_type"), "| stage =", data.get("stage"), "| stage2_used =", data.get("stage2_used"))


    print(f"📥 报告接收 → device={device}, pred={data.get('attack_type')}, true={data.get('true_type')}, correct={correct}")
    with open(os.path.join("logs", f"log_{device}.txt"), "a") as f:
        f.write(json.dumps(data) + "\n")

    return jsonify({"message": "Attack report received.", "status": "success"})


# ==== /logs 页面 ====
@app.route("/logs")
def show_logs():
    page = int(request.args.get("page", 1))
    selected_device = request.args.get("device", "all")
    sort_by = request.args.get("sort", "timestamp")
    selected_attack = request.args.get("attack_type", "all")
    correct_filter = request.args.get("correct_filter", "all")
    reverse = request.args.get("reverse", "false") == "true"
    page_size = 1000
    start = (page - 1) * page_size
    end = start + page_size

    log_dir = "logs"
    all_logs = []

    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    if selected_device == "all":
        log_files = [f for f in os.listdir(log_dir) if f.startswith("log_") and f.endswith(".txt")]
        for fname in log_files:
            with open(os.path.join(log_dir, fname), "r") as f:
                all_logs.extend(json.loads(line.strip()) for line in f.readlines())
    else:
        log_path = os.path.join(log_dir, f"log_{selected_device}.txt")
        if os.path.exists(log_path):
            with open(log_path, "r") as f:
                all_logs = [json.loads(line.strip()) for line in f.readlines()]

    device_list = sorted({log.get("device") for log in all_logs if log.get("device")})

    try:
        all_logs.sort(key=lambda log: log.get(sort_by, ""), reverse=reverse)
    except Exception as e:
        print("❗ 排序失败:", e)

    filtered_logs = [
        log for log in all_logs
        if (selected_device == "all" or log.get("device") == selected_device)
        and (selected_attack == "all" or log.get("attack_type") == selected_attack)
        and (correct_filter == "all" or str(log.get("correct")).lower() == correct_filter.lower())
    ]
    logs = filtered_logs[start:end]
    total = len(filtered_logs)
    attack_logs = [log for log in filtered_logs if log.get("attack_type") != "normal"]
    correct_count = sum(1 for log in filtered_logs if log.get("correct") is True)
    accuracy = round(correct_count / total * 100, 1) if total else 0
    type_counter = Counter([log.get("attack_type") for log in attack_logs])
    # 过滤掉 attack_type 为 unknown 的记录，避免影响评估结果
    filtered_for_metrics = [
        log for log in filtered_logs
        if log.get("attack_type") != "unknown" and log.get("true_type") is not None
    ]

    y_true = [log.get("true_type") for log in filtered_for_metrics]
    y_pred = [log.get("attack_type") for log in filtered_for_metrics]

    # ===== 展示：统计 unknown 降级数 =====
    unknown_logs = [log for log in filtered_logs if log.get("attack_type") == "unknown"]
    unknown_count = len(unknown_logs)

    # 每个来源类型的数量（真实标签）

    unknown_sources = Counter(log.get("true_type") for log in unknown_logs if log.get("true_type") is not None)


    # 分阶段处理
    stage1_logs = [log for log in filtered_logs if log.get("stage1_type") in ["normal", "attack"]]

    stage2_logs = [log for log in filtered_logs if log.get("stage") == 2]

    # 强制将标签映射为 "normal" 或 "attack"
    # ✅ 更稳健版本，确保 y_true 和 y_pred 对齐
    y_true_stage1 = []
    y_pred_stage1 = []
    for log in stage1_logs:
        if log.get("true_type") is None:
            continue
        stage1 = log.get("stage1_type", "unknown")
        if stage1 in ["normal", "attack"]:
            y_true_stage1.append("normal" if log["true_type"] == "normal" else "attack")
            y_pred_stage1.append(stage1)


    y_true_stage2 = [log.get("true_type") for log in stage2_logs if log.get("true_type") is not None]
    y_pred_stage2 = [log.get("attack_type") for log in stage2_logs if log.get("true_type") is not None]


    stage1_accuracy = round(accuracy_score(y_true_stage1, y_pred_stage1) * 100, 1) if y_true_stage1 else 0
    stage2_accuracy = round(accuracy_score(y_true_stage2, y_pred_stage2) * 100, 1) if y_true_stage2 else 0
    # ✅ 新的 stage1_report（覆盖原有逻辑）：基于 true_type 统计 recall(normal)
    # ✅ 新版 stage1_report 生成逻辑，强制包含 normal 和 attack
    stage1_report = {}
    print("📌 Stage 1 label 真实分布：", Counter(y_true_stage1))
    print("📌 Stage 1 label 预测分布：", Counter(y_pred_stage1))
    if y_true_stage1 and y_pred_stage1 and len(stage1_logs) > 0:
        all_labels = ["normal", "attack"]  # ✅ 强制标签顺序
        precision_vals, recall_vals, f1_vals, _ = precision_recall_fscore_support(
            y_true_stage1, y_pred_stage1, labels=all_labels, zero_division=0
        )

        for i, label in enumerate(all_labels):
            stage1_report[label] = {
                "precision": precision_vals[i],
                "recall": recall_vals[i],
                "f1-score": f1_vals[i]
            }


    stage2_report = classification_report(y_true_stage2, y_pred_stage2, output_dict=True, zero_division=0)

    downgraded_unknown_count = sum(1 for log in filtered_logs if log.get("attack_type") == "unknown")
    downgraded_sources = defaultdict(int)
    for log in filtered_logs:
        if log.get("attack_type") == "unknown":
            src = log.get("true_type")
            if src:
                downgraded_sources[src] += 1

    report = classification_report(
        y_true,
        y_pred,
        labels=["normal", "attack", "backdoor", "ddos", "injection", "password", "ransomware", "scanning", "xss"],
        output_dict=True,
        zero_division=0
    )
    labels = sorted(set(y_true + y_pred))
    precision = {label: round(report.get(label, {}).get("precision", 0) * 100, 1) for label in labels}
    recall    = {label: round(report.get(label, {}).get("recall", 0) * 100, 1) for label in labels}
    f1        = {label: round(report.get(label, {}).get("f1-score", 0) * 100, 1) for label in labels}

    chart_labels = sorted(set(y_true + y_pred))
    pred_counts = Counter(y_pred)
    true_counts = Counter(y_true)
    chart_predicted = [pred_counts.get(lbl, 0) for lbl in chart_labels]
    chart_actual = [true_counts.get(lbl, 0) for lbl in chart_labels]
    chart_downgraded = [0 for _ in chart_labels]
    for i, lbl in enumerate(chart_labels):
        if lbl == "unknown":
            chart_downgraded[i] = downgraded_unknown_count

    return render_template("logs.html",
        logs=logs,
        total=total,
        attack_count=len(attack_logs),
        type_counts=type_counter,
        correct_count=correct_count,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        metric_labels=labels,
        page=page,
        end=end,
        chart_labels=chart_labels,
        chart_predicted=chart_predicted,
        chart_actual=chart_actual,
        selected_device=selected_device,
        device_list=device_list,
        sort_by=sort_by,
        reverse=reverse,
        selected_attack=selected_attack,
        correct_filter=correct_filter,
        chart_downgraded=chart_downgraded,
        downgraded_unknown_count=downgraded_unknown_count,
        downgraded_sources=downgraded_sources,
        attack_types=sorted(set(log.get("attack_type") for log in all_logs if log.get("attack_type") != "normal")),
        unknown_count=unknown_count,
        unknown_sources=unknown_sources,
        # ✅ 新增部分传给前端
        stage1_accuracy=stage1_accuracy,
        stage2_accuracy=stage2_accuracy,
        stage1_report=stage1_report,
        stage2_report=stage2_report
    )


@app.route("/export_pdf")
def export_pdf():

    # ==== 日志加载 ====
    log_dir = "logs"
    all_logs = []
    log_files = [f for f in os.listdir(log_dir) if f.startswith("log_") and f.endswith(".txt")]
    for fname in log_files:
        with open(os.path.join(log_dir, fname), "r") as f:
            all_logs.extend(json.loads(line.strip()) for line in f.readlines())

    filtered_logs = [
        log for log in all_logs
        if log.get("true_type") is not None and log.get("attack_type") != "unknown"
    ]

    y_true = [log.get("true_type") for log in filtered_logs]
    y_pred = [log.get("attack_type") for log in filtered_logs]


    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    labels = sorted(set(y_true + y_pred))

    precision = {label: round(report[label]["precision"] * 100, 1) for label in labels}
    recall = {label: round(report[label]["recall"] * 100, 1) for label in labels}
    f1 = {label: round(report[label]["f1-score"] * 100, 1) for label in labels}

    # ==== 图表 1：预测 vs 实际数量 ====
    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    pred_actual_labels = labels

    fig1, ax1 = plt.subplots(figsize=(6, 3))
    ax1.bar(pred_actual_labels, [pred_counts.get(l, 0) for l in pred_actual_labels], label='Predicted', width=0.4, align='edge', color='pink')
    ax1.bar(pred_actual_labels, [true_counts.get(l, 0) for l in pred_actual_labels], label='Actual', width=-0.4, align='edge', color='skyblue')
    ax1.set_ylabel("Count")
    ax1.set_title("预测 vs 实际攻击数量对比 (Predicted vs Actual Count)")
    ax1.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    buf1 = io.BytesIO()
    plt.savefig(buf1, format='PNG')
    plt.close()
    buf1.seek(0)

    # ==== 图表 2：分类指标柱状图 ====
    fig2, ax2 = plt.subplots(figsize=(6, 3))
    x = range(len(labels))
    ax2.bar(x, [precision[l] for l in labels], width=0.25, label='Precision')
    ax2.bar([i + 0.25 for i in x], [recall[l] for l in labels], width=0.25, label='Recall')
    ax2.bar([i + 0.5 for i in x], [f1[l] for l in labels], width=0.25, label='F1')
    ax2.set_xticks([i + 0.25 for i in x])
    ax2.set_xticklabels(labels, rotation=45, ha='right')
    ax2.set_ylabel("Score (%)")
    ax2.set_title("各类型检测评估指标 (Per-Class Metrics)")
    ax2.legend()
    plt.tight_layout()

    buf2 = io.BytesIO()
    plt.savefig(buf2, format='PNG')
    plt.close()
    buf2.seek(0)

    # ==== 生成 PDF ====
    pdf_buffer = io.BytesIO()
    doc = SimpleDocTemplate(pdf_buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("📊 IIoT Attack Detection - Evaluation Report", styles['Title']))
    story.append(Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    story.append(Spacer(1, 12))

    # 插入图表 1
    story.append(Paragraph("📈 图表一：预测 vs 实际攻击数量对比", styles['Heading2']))
    story.append(Image(buf1, width=6.5 * inch, height=3 * inch))
    story.append(Spacer(1, 12))

    # 插入图表 2
    story.append(Paragraph("📊 图表二：分类指标（Precision / Recall / F1）", styles['Heading2']))
    story.append(Image(buf2, width=6.5 * inch, height=3 * inch))
    story.append(Spacer(1, 12))

    # 表格
    story.append(Paragraph("<b>📋 分类评估指标表格：</b>", styles["Heading2"]))
    for label in labels:
        row = f"{label}: Precision = {precision[label]}%, Recall = {recall[label]}%, F1 Score = {f1[label]}%"
        story.append(Paragraph(row, styles["Normal"]))

    doc.build(story)
    pdf_buffer.seek(0)

    return send_file(pdf_buffer, as_attachment=True, download_name="evaluation_report.pdf", mimetype="application/pdf")



# ==== /export 导出 CSV ====
@app.route("/export")
def export_csv():
    selected_device = request.args.get("device", "all")
    log_dir = "logs"
    all_logs = []

    if selected_device == "all":
        log_files = [f for f in os.listdir(log_dir) if f.startswith("log_") and f.endswith(".txt")]
        for fname in log_files:
            with open(os.path.join(log_dir, fname), "r") as f:
                all_logs.extend(json.loads(line.strip()) for line in f.readlines())
    else:
        log_path = os.path.join(log_dir, f"log_{selected_device}.txt")
        if os.path.exists(log_path):
            with open(log_path, "r") as f:
                all_logs = [json.loads(line.strip()) for line in f.readlines()]

    if not all_logs:
        return "No data available to export", 404
    
    print(f"共导出 {len(all_logs)} 条记录")


    def generate():
        header = all_logs[0].keys()
        yield ','.join(header) + '\n'
        for log in all_logs:
            row = [str(log.get(col, "")) for col in header]
            yield ','.join(row) + '\n'

    return Response(generate(), mimetype='text/csv',
                    headers={"Content-Disposition": "attachment;filename=attack_logs.csv"})

# ==== 启动 ====
if __name__ == "__main__":
    app.run(debug=True, threaded=True)  # ✅ 启用多线程

