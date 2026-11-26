"""
Unit 5 Evaluation & Comparison Plotting
Runs all regression models, plots true vs predicted SNR, and generates performance metrics.
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .snr_predictor import MLRFPredictor

def run_unit5_demo(output_dir="artifacts/unit5"):
    os.makedirs(output_dir, exist_ok=True)
    predictor = MLRFPredictor()
    results = predictor.train_and_evaluate(num_samples=2500)
    
    # Save the trained model
    model_path = os.path.join(output_dir, "rf_snr_predictor.pkl")
    predictor.save_model(model_path)
    
    # Plot comparison bar chart of RMSE & R2
    models = list(results.keys())
    rmse_vals = [results[m]["RMSE"] for m in models]
    r2_vals = [results[m]["R2_Score"] for m in models]
    
    fig, ax1 = plt.subplots(figsize=(10, 5))
    x = np.arange(len(models))
    width = 0.35
    
    rects1 = ax1.bar(x - width/2, rmse_vals, width, label='RMSE (dB) - Lower is better', color='#e74c3c')
    ax1.set_ylabel('RMSE (dB)', color='#e74c3c')
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace('_', '\n') for m in models], fontsize=9)
    
    ax2 = ax1.twinx()
    rects2 = ax2.bar(x + width/2, r2_vals, width, label='R² Score - Higher is better', color='#2ecc71')
    ax2.set_ylabel('R² Score', color='#2ecc71')
    ax2.set_ylim([min(0, min(r2_vals)), 1.05])
    
    plt.title('Unit 5: RF SNR Prediction Model Performance Comparison')
    fig.tight_layout()
    chart_path = os.path.join(output_dir, "rf_models_comparison.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    
    # Test a live sample prediction
    sample_env = {
        "distance_m": 120.0,
        "tx_power_dbm": 17.0,
        "path_loss_exponent": 3.4,
        "humidity_pct": 65.0,
        "temperature_c": 30.0,
        "tx_antenna_gain_dbi": 3.0,
        "rx_antenna_gain_dbi": 2.15,
        "is_los": 0
    }
    pred_snr = predictor.predict_snr(sample_env)
    print(f"\n[Sample Prediction] NLOS at 120m, 17dBm Tx: Predicted SNR = {pred_snr:.2f} dB")
    print(f"[Unit 5] Comparison chart saved to {chart_path}")
    return predictor, results

if __name__ == "__main__":
    run_unit5_demo()
