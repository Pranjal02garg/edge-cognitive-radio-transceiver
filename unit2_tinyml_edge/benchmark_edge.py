"""
Unit 2: Edge AI & TinyML Benchmarking Suite
Compares:
1. Baseline FP32 Standard Model
2. 40% Pruned Model
3. Knowledge Distilled Student Model
4. INT8 Quantized Model
Measures: Model File Size (KB), Parameter Count, and Inference Latency (ms).
"""

import os
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from unit1_signal_classification.model import Signal1DCNN, TinySignalCNN, count_parameters
from .quantize_prune import apply_weight_pruning, apply_dynamic_int8_quantization

def measure_latency_and_size(model, input_shape=(1, 2, 128), num_runs=100, save_name="temp.pt"):
    # Measure file size
    torch.save(model.state_dict(), save_name)
    size_kb = os.path.getsize(save_name) / 1024.0
    if os.path.exists(save_name):
        os.remove(save_name)
        
    # Measure latency
    model.eval()
    dummy_input = torch.randn(*input_shape)
    
    # Warmup
    for _ in range(15):
        _ = model(dummy_input)
        
    start_time = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(dummy_input)
    end_time = time.perf_counter()
    
    latency_ms = ((end_time - start_time) / num_runs) * 1000.0
    return size_kb, latency_ms

def run_unit2_benchmark(output_dir="artifacts/unit2"):
    os.makedirs(output_dir, exist_ok=True)
    
    # Load or instantiate baseline models
    std_weights = "artifacts/unit1/standard_1d_cnn.pt"
    tiny_weights = "artifacts/unit1/tiny_1d_cnn.pt"
    
    std_model = Signal1DCNN()
    if os.path.exists(std_weights):
        std_model.load_state_dict(torch.load(std_weights, map_location="cpu"))
        
    tiny_model = TinySignalCNN()
    if os.path.exists(tiny_weights):
        tiny_model.load_state_dict(torch.load(tiny_weights, map_location="cpu"))
        
    # Optimization 1: Pruning
    pruned_model = apply_weight_pruning(std_model, amount=0.40)
    
    # Optimization 2: Dynamic INT8 Quantization on TinyML Model
    quantized_tiny = apply_dynamic_int8_quantization(tiny_model)
    
    # Measure all 4 variants
    variants = {
        "1. Standard FP32 (Teacher)": std_model,
        "2. Pruned 40% (Sparse)": pruned_model,
        "3. TinyML Student FP32": tiny_model,
        "4. TinyML INT8 Quantized": quantized_tiny
    }
    
    benchmark_data = {}
    print("\n================== UNIT 2: TINYML EDGE BENCHMARK ==================")
    print(f"{'Model Variant':<28} | {'Params':<10} | {'Size (KB)':<12} | {'Latency (ms)':<12}")
    print("-" * 70)
    
    for name, m in variants.items():
        params = count_parameters(m) if hasattr(m, 'parameters') else 0
        temp_file = os.path.join(output_dir, "temp_model.pt")
        size_kb, latency_ms = measure_latency_and_size(m, save_name=temp_file)
        
        benchmark_data[name] = {
            "params": params,
            "size_kb": size_kb,
            "latency_ms": latency_ms
        }
        print(f"{name:<28} | {params:<10,} | {size_kb:<12.1f} | {latency_ms:<12.3f}")
    print("=" * 70)
    
    # Plotting Memory and Latency comparison
    names = list(benchmark_data.keys())
    sizes = [benchmark_data[k]["size_kb"] for k in names]
    latencies = [benchmark_data[k]["latency_ms"] for k in names]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    short_names = [n.split('.')[1].strip() for n in names]
    
    # Flash / Memory Footprint
    bars1 = ax1.bar(short_names, sizes, color=['#34495e', '#2980b9', '#e67e22', '#27ae60'])
    ax1.set_title('Storage / Flash Memory Footprint (KB)')
    ax1.set_ylabel('Size in KB (Lower is better)')
    ax1.tick_params(axis='x', rotation=20)
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 10, f"{yval:.1f} KB", ha='center', va='bottom', fontsize=8)
        
    # Inference Latency
    bars2 = ax2.bar(short_names, latencies, color=['#34495e', '#2980b9', '#e67e22', '#27ae60'])
    ax2.set_title('Edge Inference Latency (ms)')
    ax2.set_ylabel('Latency in ms (Lower is better)')
    ax2.tick_params(axis='x', rotation=20)
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.3f} ms", ha='center', va='bottom', fontsize=8)
        
    plt.suptitle('Unit 2: Edge AI & TinyML Optimization Benchmark', fontsize=14, y=1.02)
    plt.tight_layout()
    chart_path = os.path.join(output_dir, "tinyml_benchmark_comparison.png")
    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"[Unit 2] Benchmark chart saved to: {chart_path}")
    return benchmark_data

if __name__ == "__main__":
    run_unit2_benchmark()
