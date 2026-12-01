# EduPredict — Web Prediksi Kesiapan Penempatan Kerja

Aplikasi web edukasi untuk memperkirakan probabilitas mahasiswa mendapatkan placement berdasarkan data akademik, magang, proyek, sertifikasi, aptitude, dan soft skills.

## Dataset (Kaggle)
Dataset yang disarankan: **Campus Recruitment / Placement Status** dengan fitur CGPA, Internships, Projects, Workshops/Certifications, AptitudeTestScore, SoftSkillsRating, ExtracurricularActivities, PlacementTraining, SSC_Marks, HSC_Marks dan target PlacementStatus.

Referensi dataset yang memuat fitur tersebut:
- Dataset mirror berisi 10.000 baris dan mencantumkan sumber Kaggle: https://huggingface.co/datasets/Krooz/Campus_Recruitment_CSV
- Kaggle search (pilih dataset Campus Recruitment yang memiliki kolom di atas): https://www.kaggle.com/datasets?search=campus+recruitment+placement+internships

**Catatan:** file data Kaggle tidak disertakan di ZIP karena perlu diunduh sesuai ketentuan/akun Kaggle. Letakkan CSV di `data/Placement.csv`. Kolom target harus `PlacementStatus` dengan nilai `Placed`/`NotPlaced` (atau `Placed`/`Not Placed`). Dataset dari mirror menyatakan lisensi CC0-1.0; tetap cek lisensi/aturan dataset yang dipilih di Kaggle sebelum digunakan untuk publikasi.

## Menjalankan di Windows
1. Ekstrak ZIP.
2. Buka folder `WebPredict_Pendidikan` di VS Code.
3. Download dataset CSV dari Kaggle, lalu simpan sebagai `data/Placement.csv`.
4. Jalankan `setup.bat` (membuat virtual environment dan memasang library).
5. Jalankan `train.bat` untuk melatih model.
6. Jalankan `run.bat`.
7. Buka `http://127.0.0.1:8000`.

Atau lewat terminal PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
python app.py
```

## Fitur
- Form prediksi placement dengan input akademik, magang, proyek, sertifikasi, aptitude, soft skills, kegiatan, dan pelatihan.
- Probabilitas hasil (0–100%), kategori kesiapan, dan saran peningkatan.
- Model Random Forest; preprocessing numerik/kategorikal dan split stratified.
- Evaluasi model (accuracy, precision, recall, F1, ROC-AUC) tersimpan di `model/metrics.json`.

## Batasan
Ini adalah alat pembelajaran/pendukung perencanaan karier, bukan jaminan diterima di perusahaan. Hasil mengikuti pola dataset kampus yang digunakan, bukan peluang aktual perusahaan tertentu. Dataset kecil/berbias dapat membuat estimasi tidak stabil.
