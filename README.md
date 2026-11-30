# Prediksi Risiko Kegagalan Akademik Mahasiswa Menggunakan Heterogeneous Graph Neural Network Berbasis Relasi Mahasiswa, Mata Kuliah, dan Aktivitas Akademik

Proyek mata kuliah **Graf Sains Data** — S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya.

**Kelas:** 2024-B

| Nama | NIM |
|---|---|
| Ayda' Nur Salzabillah (Ketua) | 24031554017 |
| Gresya Maranatha Sihaloho | 24031554027 |
| M. Zikri Widiandra | 24031554088 |
| Darista Wardhani | 24031554146 |

## Deskripsi

Proyek ini memodelkan data akademik sebagai **graf heterogen** dan memprediksi mahasiswa berisiko gagal secara akademik (**node prediction**, klasifikasi biner pada node Mahasiswa) menggunakan Relational Heterogeneous GNN. Hasilnya dibandingkan dengan model tabular (Logistic Regression dan Random Forest) serta baseline berbasis aturan.

**Pertanyaan penelitian:** apakah memodelkan data akademik sebagai graf heterogen dengan HGNN dapat mengidentifikasi mahasiswa berisiko gagal lebih baik daripada model machine learning tabular?

## Dataset

*Student and Course Performance for Heterogeneous Institutional Monitoring* (Universiti Teknikal Malaysia Melaka), Mendeley Data, 03 September 2025.
DOI: [10.17632/ct3ps2pjhz.1](https://doi.org/10.17632/ct3ps2pjhz.1)

File `data.xlsx` terdiri atas delapan sheet: Coursegroup, Prerequisite, Courseperformance, Studentperformance, Attendance, Classactivity, MOOCstudentprofile, dan MOOCstudentperformance.

## Topologi graf

- **5 jenis node (804 node):** Mahasiswa (754), Kelompok Kuliah (28), Mata Kuliah (4), Dosen (8), Program (10).
- **5 relasi utama (1.655 edge)** beserta arah baliknya: Mahasiswa→Kelompok Kuliah (803), Kelompok Kuliah→Mata Kuliah (28), Dosen→Kelompok Kuliah (32), Mahasiswa→Program (779), Program→Mata Kuliah (13).
- **Fitur node:** Mahasiswa 1, Kelompok Kuliah 3, Mata Kuliah 3, Dosen 2, Program 1.
- **Fitur edge** (Mahasiswa→Kelompok Kuliah): indikator aktivitas diskusi dan log(1 + jumlah posting) dari Classactivity.
- **Label:** mahasiswa berisiko = memiliki nilai D+, D, E, atau F (11 dari 754 mahasiswa).
- Attendance tidak dipakai karena tidak ada kunci yang cocok dengan Coursegroup. Weightage, Total, dan Grade tidak dipakai sebagai fitur untuk menghindari kebocoran label.

## Metode

Input projection `Linear(in_dim, 16) + ReLU` per jenis node → 2 lapisan relational message passing (Linear per relasi, mean aggregation, edge feature, self-loop, residual, LayerNorm, ReLU, dropout 0,35) → `Linear(16, 1)` → sigmoid (threshold 0,5). Pelatihan memakai Adam dan BCE with logits berbobot, dengan pendekatan **transductive**. Evaluasi memakai Repeated Stratified 5-Fold CV (seed 42, 21, 7).

## Hasil ringkas

Rata-rata ± simpangan baku dari 3 seed:

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| Heterogeneous GNN | 0,096 ± 0,003 | 1,000 | 0,175 ± 0,005 | 0,106 ± 0,002 | 0,929 ± 0,004 |
| Logistic Regression | 0,089 | 1,000 | 0,163 | 0,106 ± 0,007 | 0,931 ± 0,002 |
| Random Forest | 0,119 | 0,909 | 0,211 | 0,087 ± 0,001 | 0,923 ± 0,002 |

Temuan utama:

- HGNN **sebanding** dengan model tabular pada data ini, bukan lebih baik.
- Relasi Mahasiswa–Program paling berpengaruh pada hasil ablasi.
- Edge feature aktivitas diskusi hampir tidak berpengaruh, karena hanya sekitar 8,5% edge yang memiliki data aktivitas.
- Relasi arah balik wajib ada agar informasi sampai ke node Mahasiswa.
- Kelas positif hanya 11 mahasiswa, sehingga metrik sangat sensitif dan perbedaan kecil antar model tidak dapat dianggap bermakna.

## Struktur repositori

```
├── README.md
├── requirements.txt
├── data.xlsx
├── Notebook_EDA_HGNN_Gabungan.ipynb   # EDA + implementasi HGNN
├── eda_outputs/                       # gambar hasil EDA
├── results/                           # hasil perbandingan, repeated CV, ablasi (CSV)
├── Ilustrasi_Arsitektur_HGNN_Proposal.png
└── docs/
    └── GSD_Template-Proposal_6.pdf
```

## Cara menjalankan

1. Pastikan `data.xlsx` berada di folder yang sama dengan notebook.
2. Pasang dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Buka `Notebook_EDA_HGNN_Gabungan.ipynb` lalu jalankan semua sel secara berurutan (Restart & Run All).

Notebook akan menghasilkan gambar di `eda_outputs/` serta berkas CSV hasil evaluasi.
