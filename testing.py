import os
import time
from pathlib import Path
import cv2
import psutil
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
from codecarbon import EmissionsTracker

# =========================
# GLOBAL SETTINGS
# =========================
CARBON_INTENSITY = 0.475 # Adjust based on your local grid
BENCHMARK_SECONDS = 30   # Reduced for faster testing across many variants
VIDEO_SOURCE = 0         # 0 for webcam
LOG_DIR = "./inference_energy_logs"

os.makedirs(LOG_DIR, exist_ok=True)

# =========================
# MODEL PATHS (Ensure these files exist in your folder)
# =========================
MODEL_PATHS = {
    "YOLO11n_Baseline": "yolo11n_baseline.pt",
    "YOLO11n_Green":    "yolo11n_green.pt",
    "YOLO11m_Baseline": "yolo11m_baseline.pt",
    "YOLO11m_Green":    "yolo11m_green.pt",
}

# =========================
# 1. TECHNIQUE: QUANTIZATION (Build Step)
# =========================
def export_openvino_int8(pt_path):
    if not os.path.exists(pt_path):
        print(f"File {pt_path} not found. Skipping export.")
        return None
    model = YOLO(pt_path)
    # Exports to OpenVINO INT8 - Reducer of precision/energy
    path = model.export(format="openvino", int8=True, data="coco8.yaml")
    return path

openvino_paths = {}
for label, pt_path in MODEL_PATHS.items():
    print(f"\n--- Optimizing: {label} ---")
    ov_path = export_openvino_int8(pt_path)
    if ov_path:
        openvino_paths[label] = ov_path

# =========================
# 2. BENCHMARK FUNCTION (Applying Hardware & Process Techniques)
# =========================
def benchmark_model(model_path, device='cpu', imgsz=640, skip_frames=False, label="model"):
    """
    Evaluates Hardware (device), Algorithmic (model_path), 
    and Process (imgsz, skip_frames) techniques.
    """
    # Load model to specific hardware (CPU or GPU)
    model = YOLO(model_path, task='detect')
    
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError("Camera not accessible")

    process = psutil.Process(os.getpid())
    cpu_samples, mem_samples = [], []
    frame_count, processed_frames, total_infer_time = 0, 0, 0
    
    # Tool: Energy Tracking
    tracker = EmissionsTracker(project_name=label, measure_power_secs=2, output_dir=LOG_DIR)
    tracker.start()
    start_time = time.time()

    try:
        while time.time() - start_time < BENCHMARK_SECONDS:
            ret, frame = cap.read()
            if not ret: break

            # TECHNIQUE: Adaptive Frame Skipping (Process Optimization)
            # Simulates Early Exiting by only running AI when necessary
            if skip_frames and frame_count % 2 != 0:
                frame_count += 1
                continue

            t0 = time.perf_counter()
            # TECHNIQUE: Resolution Scaling (imgsz)
            results = model.predict(frame, imgsz=imgsz, device=device, verbose=False)
            t1 = time.perf_counter()

            total_infer_time += (t1 - t0)
            processed_frames += 1
            frame_count += 1

            cpu_samples.append(psutil.cpu_percent())
            mem_samples.append(process.memory_info().rss / (1024 ** 2))

    finally:
        emissions = tracker.stop()
        cap.release()

    # METRICS CALCULATION
    avg_latency = (total_infer_time / processed_frames) * 1000
    fps = processed_frames / total_infer_time
    energy_kwh = emissions / CARBON_INTENSITY
    joules_per_frame = (energy_kwh * 3_600_000) / processed_frames
    
    # Metric: Energy-Delay Product (EDP) - Lower is better
    edp = joules_per_frame * (avg_latency / 1000)

    return {
        "Config": label,
        "Device": device,
        "Res": imgsz,
        "Skip": skip_frames,
        "FPS": round(fps, 2),
        "Latency(ms)": round(avg_latency, 2),
        "Energy(kWh)": round(energy_kwh, 8),
        "Joules/Frame": round(joules_per_frame, 4),
        "EDP": round(edp, 6)
    }

# =========================
# 3. EXECUTION LOOP (The Evaluation Strategy)
# =========================
results_list = []

# We test 3 specific "Scenarios" to evaluate techniques:
# Scenario A: Baseline (CPU, 640px, No Skipping)
# Scenario B: Hardware Shift (GPU, 640px, No Skipping)
# Scenario C: Ultimate Green (GPU, 320px, With Skipping)

for label, path in openvino_paths.items():
    print(f"\n>>> Testing Scenarios for {label}")
    
    # 1. Baseline Test (CPU)
    results_list.append(benchmark_model(path, device='cpu', imgsz=640, skip_frames=False, label=f"{label}_CPU_640"))
    
    # 2. Hardware Technique Test (iGPU)
    # Note: 'gpu' targets your Ryzen integrated graphics via OpenVINO
    try:
        results_list.append(benchmark_model(path, device='gpu', imgsz=640, skip_frames=False, label=f"{label}_iGPU_640"))
    except Exception as e:
        print(f"GPU not available or error: {e}")

    # 3. Full Green Optimization (iGPU + 320px + Skipping)
    try:
        results_list.append(benchmark_model(path, device='gpu', imgsz=320, skip_frames=True, label=f"{label}_ULTRA_GREEN"))
    except:
        pass

# =========================
# 4. DATA ANALYSIS & THE "GREEN SCORE"
# =========================
df = pd.DataFrame(results_list)

# Green Score: Higher is better (Efficiency / Cost)
df["Green Score"] = (df["FPS"] / df["Joules/Frame"]).round(2)

df.to_csv("comprehensive_green_results.csv", index=False)
print("\n--- FINAL BENCHMARKING REPORT ---")
print(df.to_string(index=False))

# =========================
# 5. VISUALIZATION
# =========================
def save_plot(x, y_data, title, y_label, filename):
    plt.figure(figsize=(10, 6))
    plt.bar(x, y_data, color='seagreen')
    plt.xticks(rotation=45, ha='right')
    plt.title(title)
    plt.ylabel(y_label)  # Fixed: Now takes a string label
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()

# Update the calls at the bottom like this:
save_plot(df["Config"], df["Joules/Frame"], "Energy Consumption (Lower is Greener)", "Joules Per Frame", "energy_comparison.png")
save_plot(df["Config"], df["Green Score"], "Green Score Comparison (Higher is Better)", "Green Score", "green_score.png")