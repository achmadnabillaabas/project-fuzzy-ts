# project_fuzzy_ts

Sederhana implementasi Fuzzy Time Series (FTS) untuk prediksi deret waktu dan evaluasi (MAE, MAPE, RMSE).

## Struktur
Lihat struktur yang sudah ditentukan.

## Cara pakai
1. Letakkan file CSV di `data/`.
2. Pastikan `requirements.txt` terpasang: `pip install -r requirements.txt`.
3. Jalankan contoh:

```bash
python src/fuzzy_time_series.py --file data/Data\ Penjualan\ Toko\ Buku.csv --value_col Penjualan --date_col Tahun --partition equal
```

4. Hasil disimpan di folder `outputs/`.

## Catatan
- Partition method `frequency` menggunakan quantile-based partitioning (mendekati pembagian frekuensi).
- Anda bisa menambahkan varian fuzzifikasi, jumlah membership, defuzzification lain, atau integrasi dengan model ML lain.
# project-fuzzy-ts
