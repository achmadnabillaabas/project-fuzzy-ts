"""
Utility helpers: metrics, IO, plotting.
"""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np

def safe_mape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0

def save_results(metrics: dict, results_csv_path: Path, output_dir: str = 'outputs'):
    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=True)
    metrics_path = p / 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print('Saved metrics to', metrics_path)

def plot_actual_vs_pred(df, value_col='value', pred_col='Pred_Value', date_col=None, out_png='outputs/actual_vs_pred.png'):
    plt.figure(figsize=(10, 5))
    if date_col and date_col in df.columns:
        x = df[date_col]
    else:
        x = range(len(df))
    plt.plot(x, df[value_col], label='Actual')
    plt.plot(x, df[pred_col], label='Predicted')
    plt.legend()
    plt.xlabel(date_col or 'Index')
    plt.ylabel(value_col)
    plt.title('Actual vs Predicted')
    plt.tight_layout()
    plt.savefig(out_png)
    print('Saved plot to', out_png)
