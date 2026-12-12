# Prediksi Risiko Kegagalan Akademik Mahasiswa Menggunakan Heterogeneous Graph Neural Network (HGNN)

Proyek mata kuliah **Graf Sains Data** — S1 Sains Data, Fakultas Matematika dan Ilmu Pengetahuan Alam, Universitas Negeri Surabaya.

**Kelas:** 2024-B

## Anggota Kelompok

| Nama | Peran |
|---|---|
| Ayda' Nur Salzabillah | Ketua |
| Gresya Maranatha Sihaloho | Anggota 1 |
| M. Zikri Widiandra | Anggota 2 |
| Darista Wardhani | Anggota 3 |

## Deskripsi Proyek

Proyek ini bertujuan mengembangkan model prediksi risiko kegagalan akademik mahasiswa dengan memanfaatkan **Heterogeneous Graph Neural Network (HGNN)**. Data akademik direpresentasikan sebagai graf heterogen yang terdiri atas beberapa jenis entitas dan hubungan antarentitas.

Permasalahan yang diselesaikan merupakan *node classification*, yaitu klasifikasi biner pada node Mahasiswa untuk menentukan apakah seorang mahasiswa termasuk kategori berisiko atau tidak berisiko secara akademik.

Model HGNN kemudian dibandingkan dengan model Machine Learning berbasis data tabular, yaitu Logistic Regression dan Random Forest.

**Pertanyaan penelitian:**

Apakah representasi data akademik sebagai graf heterogen menggunakan HGNN dapat mengidentifikasi mahasiswa berisiko gagal lebih baik dibandingkan model Machine Learning tabular?

## Dataset

Dataset yang digunakan adalah **Student and Course Performance for Heterogeneous Institutional Monitoring** dari Mendeley Data.

- Sumber: [Mendeley Data](https://data.mendeley.com/datasets/ct3ps2pjhz/1)
- DOI: [10.17632/ct3ps2pjhz.1](https://doi.org/10.17632/ct3ps2pjhz.1)
- Publikasi: 3 September 2025.

Dataset terdiri atas delapan sheet:
1. Coursegroup
2. Prerequisite
3. Courseperformance
4. Studentperformance
5. Attendance
6. Classactivity
7. MOOCstudentprofile
8. MOOCstudentperformance

Data diintegrasikan dan diproses menjadi tabel node, edge, fitur, dan label sebelum digunakan dalam pemodelan HGNN.

## Preprocessing dan Pembentukan Graf

Tahapan preprocessing meliputi:
1. Mengintegrasikan data mahasiswa, kelompok kuliah, mata kuliah, dosen, dan program studi.
2. Membentuk identitas node dan relasi antarentitas.
3. Menyusun fitur numerik untuk setiap jenis node.
4. Mengintegrasikan informasi aktivitas diskusi pada relasi mahasiswa–kelompok kuliah.
5. Menentukan label risiko berdasarkan nilai akademik.
6. Menyusun pembagian data menggunakan Repeated Stratified 5-Fold Cross Validation.

Mahasiswa dikategorikan berisiko apabila memiliki minimal satu mata kuliah dengan nilai D+, D, E, atau F.

**Distribusi label:**
- Mahasiswa: 754
- Mahasiswa berisiko: 11
- Mahasiswa tidak berisiko: 743

Kelas positif hanya sekitar 1,46% dari keseluruhan mahasiswa sehingga dataset memiliki ketidakseimbangan kelas yang tinggi.

### Topologi Graf

Graf heterogen terdiri atas lima jenis node dengan total 804 node.

| Jenis Node | Jumlah |
|---|---:|
| Student | 754 |
| Group | 28 |
| Course | 4 |
| Lecturer | 8 |
| Programme | 10 |
| **Total** | **804** |

Terdapat lima relasi utama dengan total 1.655 edge.

| Relasi | Jumlah Edge |
|---|---:|
| Student → Group | 803 |
| Group → Course | 28 |
| Lecturer → Group | 32 |
| Student → Programme | 779 |
| Programme → Course | 13 |
| **Total** | **1.655** |

Setiap relasi juga memiliki relasi arah balik (*reverse relation*) agar informasi dapat mengalir ke kedua arah selama proses message passing.

### Fitur Graf

Fitur node disusun berdasarkan karakteristik setiap entitas:

| Jenis Node | Jumlah Fitur |
|---|---:|
| Student | 1 |
| Group | 3 |
| Course | 3 |
| Lecturer | 2 |
| Programme | 1 |

Selain fitur node, relasi Student–Group memiliki dua fitur tambahan:
- `activity_observed`: indikator ketersediaan aktivitas diskusi.
- `log_message_post`: logaritma jumlah posting diskusi.

Fitur nilai akhir seperti Weightage, Total, dan Grade tidak digunakan sebagai fitur prediktor untuk menghindari kebocoran label (*data leakage*). Attendance juga tidak digunakan karena tidak ditemukan kunci relasi yang sesuai dengan Coursegroup.

## Metode dan Arsitektur HGNN

Model yang digunakan adalah Relational Heterogeneous Graph Neural Network dengan pendekatan *transductive learning*.

Arsitektur model terdiri atas:

1. **Input Projection:** mengubah dimensi fitur setiap jenis node menjadi 16 dimensi menggunakan Linear dan ReLU.
2. **HGNN Layer 1:** melakukan relational message passing berdasarkan jenis hubungan antar-node.
3. **HGNN Layer 2:** memperbarui representasi node berdasarkan informasi tetangga.
4. **Classifier:** menghasilkan satu nilai logit untuk setiap node Mahasiswa.
5. **Sigmoid:** mengubah nilai logit menjadi probabilitas risiko akademik.

Mekanisme message passing menggunakan:
- Linear transformation berdasarkan relasi.
- Mean aggregation.
- Edge feature pada relasi Student–Group.
- Self-loop dan residual connection.
- Layer Normalization.
- ReLU dan Dropout.

### Konfigurasi Model

| Parameter | Nilai |
|---|---|
| Hidden Dimension | 16 |
| Jumlah HGNN Layer | 2 |
| Dropout | 0.35 |
| Optimizer | Adam |
| Learning Rate | 0.003 |
| Weight Decay | 0.0001 |
| Epoch | 100 |
| Loss Function | Weighted Binary Cross Entropy with Logits |
| Threshold | 0.50 |

## Evaluasi Model

Evaluasi dilakukan menggunakan **Repeated Stratified 5-Fold Cross Validation dengan 5 kali pengulangan**.

Protokol evaluasi menggunakan pembagian fold yang sama untuk model HGNN dan model baseline agar hasil perbandingan lebih konsisten.

Model yang dibandingkan:
1. Heterogeneous Graph Neural Network (HGNN).
2. Logistic Regression.
3. Random Forest.

Metrik evaluasi yang digunakan:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC (Average Precision)

Karena jumlah mahasiswa berisiko sangat sedikit, evaluasi tidak hanya berfokus pada Accuracy, tetapi juga mempertimbangkan Precision, Recall, F1-score, ROC-AUC, dan PR-AUC.

### Hasil dan Visualisasi

Hasil eksperimen disimpan dalam folder `hasil_baseline/` dan `hasil_hgnn/`.

**Hasil evaluasi baseline:**
- `perbandingan_model.png`: perbandingan performa model.
- `confusion_matrix_perbandingan.png`: perbandingan confusion matrix.
- `kurva_roc_pr.png`: kurva ROC dan Precision-Recall.
- `pengaruh_fitur_baseline.png`: analisis pengaruh fitur pada model baseline.

**Hasil evaluasi HGNN:**
- `hgnn_metrics_per_fold.csv`: metrik evaluasi setiap fold.
- `hgnn_metrics_per_repeat.csv`: metrik evaluasi setiap pengulangan.
- `hgnn_metrics_summary.csv`: ringkasan rata-rata dan simpangan baku metrik.
- `hgnn_oof_predictions.csv`: hasil prediksi Out-of-Fold.
- `hgnn_training_validation_loss.csv`: nilai training loss dan validation loss.
- `hgnn_training_validation_loss.png`: visualisasi perkembangan loss selama pelatihan.
- `arsitektur_hgnn_anggota3.png`: visualisasi arsitektur model HGNN.

Hasil evaluasi tersebut digunakan untuk menganalisis kemampuan HGNN dalam mengidentifikasi mahasiswa berisiko serta membandingkannya dengan model Machine Learning tabular.

**Catatan:** hasil numerik akhir mengacu pada file evaluasi terbaru yang tersimpan dalam repository, bukan angka dari eksperimen sebelumnya.

## Struktur Repository

```text
Projek-GSD_HGNN-Risiko-Akademik/
│
├── README.md
├── requirements.txt
│
├── Kemajuan_Projek_GSD_KEL_2_2024B.ipynb
│
├── data_graf/
│   ├── node_student.csv
│   ├── node_group.csv
│   ├── node_course.csv
│   ├── node_lecturer.csv
│   ├── node_programme.csv
│   ├── edge_student__enrolls__group.csv
│   ├── edge_group__instance_of__course.csv
│   ├── edge_lecturer__teaches__group.csv
│   ├── edge_student__registered_in__programme.csv
│   ├── edge_programme__offers__course.csv
│   ├── student_labels_folds.csv
│   └── feature_config.json
│
├── hasil_baseline/
│   ├── confusion_matrix_perbandingan.png
│   ├── kurva_roc_pr.png
│   ├── pengaruh_fitur_baseline.png
│   └── perbandingan_model.png
│
├── hasil_hgnn/
│   ├── hgnn_metrics_per_fold.csv
│   ├── hgnn_metrics_per_repeat.csv
│   ├── hgnn_metrics_summary.csv
│   ├── hgnn_oof_predictions.csv
│   ├── hgnn_training_validation_loss.csv
│   ├── hgnn_training_validation_loss.png
│   └── arsitektur_hgnn_anggota3.png
│
├── ontologi_graf_heterogen.png
└── visualisasi_graf_heterogen.png
```

*Catatan: file yang memuat identitas mahasiswa harus dianonimkan sebelum dimasukkan ke repository publik. Struktur di atas menggambarkan file pendukung yang digunakan dalam pengerjaan proyek.*

## Cara Menjalankan Proyek

**1. Clone repository**

```bash
git clone https://github.com/AydaSalza/Projek-GSD_HGNN-Risiko-Akademik.git
cd Projek-GSD_HGNN-Risiko-Akademik
```

**2. Instal dependensi**

Jika `requirements.txt` tersedia:

```bash
pip install -r requirements.txt
```

Atau instal library utama:

```bash
pip install numpy pandas matplotlib scikit-learn networkx torch
```

**3. Siapkan data**

Pastikan folder `data_graf/` berisi seluruh file CSV dan JSON hasil preprocessing yang diperlukan notebook.

**4. Jalankan notebook**

Buka file:

`Kemajuan_Projek_GSD_KEL_2_2024B.ipynb`

Jalankan seluruh cell secara berurutan menggunakan Jupyter Notebook atau VS Code.

Notebook menggunakan folder `data_graf/` sebagai sumber data masukan dan menyimpan hasil evaluasi ke folder `hasil_hgnn/`.

## Keterbatasan Penelitian

Beberapa keterbatasan dalam penelitian ini meliputi:

1. Jumlah mahasiswa berisiko hanya 11 dari 754 mahasiswa sehingga evaluasi model cukup sensitif terhadap perubahan pembagian data.
2. Distribusi kelas yang tidak seimbang dapat memengaruhi hasil klasifikasi.
3. Informasi aktivitas diskusi pada relasi Student–Group masih terbatas dan tidak merata.
4. Ukuran dataset relatif kecil sehingga kemampuan generalisasi model masih perlu diuji pada dataset yang lebih besar.
5. Pendekatan transductive menggunakan struktur graf yang telah tersedia sehingga penerapan pada mahasiswa atau relasi baru memerlukan pembaruan graf dan evaluasi lebih lanjut.

## Kesimpulan Sementara

Proyek ini telah mencakup pembentukan graf heterogen, preprocessing fitur, implementasi model HGNN, serta evaluasi menggunakan Repeated Stratified 5-Fold Cross Validation. Perbandingan dengan Logistic Regression dan Random Forest dilakukan untuk mengetahui apakah informasi relasional dalam graf memberikan kontribusi terhadap prediksi risiko akademik.

Hasil eksperimen menjadi dasar untuk menganalisis kelebihan dan keterbatasan HGNN, terutama dalam menghadapi ketidakseimbangan kelas dan keterbatasan jumlah mahasiswa berisiko.

## Referensi

1. Student and Course Performance for Heterogeneous Institutional Monitoring. Mendeley Data (2025). https://doi.org/10.17632/ct3ps2pjhz.1
2. Extracting topological features to identify at-risk students using machine learning and graph convolutional network models. International Journal of Educational Technology in Higher Education (2023). https://doi.org/10.1186/s41239-023-00389-3
3. Huang, Q., & Zeng, Y. (2024). Improving academic performance predictions with dual graph neural networks. https://doi.org/10.1007/s40747-024-01344-z
4. Modeling students' performance using graph convolutional networks. Complex & Intelligent Systems (2022). https://doi.org/10.1007/s40747-022-00647-3