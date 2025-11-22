"""
Main implementation for Fuzzy Time Series (FTS).
Read README.md for usage examples.
"""

from pathlib import Path
import math
from collections import defaultdict
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from partitions import create_intervals, label_intervals
from utils import safe_mape, save_results

def compute_percentage_change(series: pd.Series) -> pd.Series:
    return series.pct_change() * 100.0

def fuzzify_value(x, intervals, labels):
    for (l, r), lab in zip(intervals, labels):
        if l <= x <= r:
            return lab
    if x < intervals[0][0]:
        return labels[0]
    return labels[-1]

def fuzzify_series(pc_series: pd.Series, intervals, labels):
    return pc_series.apply(lambda x: fuzzify_value(x, intervals, labels) if pd.notna(x) else np.nan)

def build_FLR(fuzz_labels: pd.Series):
    flr = []
    prev = None
    for lab in fuzz_labels:
        if pd.isna(lab):
            prev = None
            continue
        if prev is not None:
            flr.append((prev, lab))
        prev = lab
    return flr

def build_FLRG(flr):
    flrg = defaultdict(list)
    for a, b in flr:
        flrg[a].append(b)
    for k in list(flrg.keys()):
        flrg[k] = list(flrg[k])
    return dict(flrg)

def defuzzify_flrg(flrg, intervals, labels):
    label_to_interval = {lab: inter for lab, inter in zip(labels, intervals)}
    result = {}
    for ant, consequents in flrg.items():
        if len(consequents) == 0:
            lo, hi = label_to_interval[ant]
            result[ant] = (lo + hi) / 2.0
        else:
            mids = []
            for c in consequents:
                lo, hi = label_to_interval[c]
                mids.append((lo + hi) / 2.0)
            result[ant] = float(np.mean(mids))
    return result

def forecast_series(value_series: pd.Series, pc_series: pd.Series, fuzz_labels: pd.Series, flrg_defuzzified: dict, intervals, labels):
    preds_pc = []
    preds_val = []
    for idx in range(len(value_series)):
        if idx == 0:
            preds_pc.append(np.nan)
            preds_val.append(np.nan)
            continue
        ant = fuzz_labels.iloc[idx - 1]
        if pd.isna(ant):
            pred_pc = np.nan
        else:
            pred_pc = flrg_defuzzified.get(ant, None)
            if pred_pc is None:
                i = labels.index(ant)
                lo, hi = intervals[i]
                pred_pc = (lo + hi) / 2.0
        preds_pc.append(pred_pc)
        prev_val = value_series.iloc[idx - 1]
        if pd.isna(prev_val) or pd.isna(pred_pc):
            preds_val.append(np.nan)
        else:
            preds_val.append(prev_val * (1.0 + pred_pc / 100.0))
    return pd.Series(preds_pc, index=value_series.index), pd.Series(preds_val, index=value_series.index)

def evaluate(y_true, y_pred):
    mask = (~y_true.isna()) & (~y_pred.isna())
    if mask.sum() == 0:
        return {'MAE': np.nan, 'MAPE': np.nan, 'RMSE': np.nan}
    y_t = y_true[mask]
    y_p = y_pred[mask]
    mae = mean_absolute_error(y_t, y_p)
    denom = y_t != 0
    if denom.sum() == 0:
        mape = np.nan
    else:
        mape = np.mean(np.abs((y_t[denom] - y_p[denom]) / y_t[denom])) * 100.0
    rmse = np.sqrt(np.mean((y_t - y_p) ** 2))
    return {'MAE': float(mae), 'MAPE': float(mape) if not np.isnan(mape) else np.nan, 'RMSE': float(rmse)}

def run(file_path: str, value_col: str, date_col: str = None, partition='equal', output_dir: str = 'outputs'):
    df = pd.read_csv(file_path)
    if date_col and date_col in df.columns:
        df = df.sort_values(by=date_col).reset_index(drop=True)
    if value_col not in df.columns:
        raise ValueError('value_col not found in file')

    values = df[value_col].astype(float).reset_index(drop=True)
    pc = compute_percentage_change(values)
    n = pc.dropna().shape[0]
    M = max(1, int(round(1 + 3.33 * math.log10(max(2, n)))))

    intervals = create_intervals(pc.dropna(), M, method=partition)
    labels = label_intervals(intervals)

    fuzz_labels = fuzzify_series(pc, intervals, labels)
    flr = build_FLR(fuzz_labels)
    flrg = build_FLRG(flr)
    flrg_def = defuzzify_flrg(flrg, intervals, labels)
    preds_pc, preds_val = forecast_series(values, pc, fuzz_labels, flrg_def, intervals, labels)

    metrics = evaluate(values, preds_val)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out = df.copy()
    out = out.assign(PC=pc.values, Fuzzy=fuzz_labels.values, Pred_PC=preds_pc.values, Pred_Value=preds_val.values)
    out_path = Path(output_dir) / 'fts_results.csv'
    out.to_csv(out_path, index=False)

    save_results(metrics, out_path)

    return metrics, out_path

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--file', required=True)
    parser.add_argument('--value_col', required=True)
    parser.add_argument('--date_col', default=None)
    parser.add_argument('--partition', choices=['equal', 'frequency'], default='equal')
    parser.add_argument('--output_dir', default='outputs')
    args = parser.parse_args()

    metrics, out_path = run(args.file, args.value_col, args.date_col, args.partition, args.output_dir)
    print('Metrics:', metrics)
    print('Results saved to:', out_path)
