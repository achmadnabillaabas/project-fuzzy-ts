"""
Run a few experiments and compare partition methods.
"""
from fuzzy_time_series import run

def experiment_compare(file, value_col, date_col=None):
    res = {}
    for method in ['equal', 'frequency']:
        metrics, out = run(file, value_col, date_col, partition=method, output_dir=f'outputs_{method}')
        res[method] = metrics
    return res

if __name__ == '__main__':
    # Example usage (change file path):
    file = 'data/Data Penjualan Toko Buku.csv'
    value_col = 'Penjualan'
    print(experiment_compare(file, value_col, date_col=None))
