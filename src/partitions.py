"""
Partitioning strategies for FTS.
- equal: equal-width partitions over PC universe
- frequency: try to partition by frequency (approx equal counts)
"""
from typing import List, Tuple
import numpy as np
import pandas as pd

def create_intervals(pc_series: pd.Series, M: int, method: str = 'equal') -> List[Tuple[float, float]]:
    lo = float(np.nanmin(pc_series))
    hi = float(np.nanmax(pc_series))
    if lo == hi or M == 1:
        return [(lo, hi)]

    if method == 'equal':
        width = (hi - lo) / M
        intervals = []
        for i in range(M):
            left = lo + i * width
            right = lo + (i + 1) * width if i < M - 1 else hi
            intervals.append((left, right))
        return intervals

    # frequency-based: quantile-based boundaries as a simple implementation
    qs = [i / M for i in range(M + 1)]
    edges = list(pd.Series(pc_series.dropna()).quantile(qs).values)
    intervals = []
    for i in range(M):
        left = float(edges[i])
        right = float(edges[i + 1])
        intervals.append((left, right))
    return intervals

def label_intervals(intervals: List[tuple]) -> List[str]:
    return [f'A{i+1}' for i in range(len(intervals))]
