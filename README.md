# Analisis Sentimen Ulasan Aplikasi

Repositori ini berisi Jupyter Notebook (`Sentimen Analisis MCGG.ipynb`) yang melakukan proses pembersihan data (preprocessing) dan analisis sentimen pada ulasan pengguna aplikasi dari dataset `ulasan_aplikasi.csv`. 

## Deskripsi Proyek
Proyek ini mengambil 20.000 sampel unik dari populasi ulasan, memproses teks agar lebih bersih dan terstandarisasi, kemudian melabelinya secara otomatis ke dalam tiga kelas sentimen (Positif, Negatif, Netral) menggunakan model kecerdasan buatan berbasis **IndoBERT**. Hasil dari analisis ini kemudian divisualisasikan menggunakan representasi *Word Cloud* dan diuji menggunakan beberapa skema pemodelan *Deep Learning*.

## Alur Kerja (Pipeline)
1. **Pemuatan Data & Sampling**: Membaca dataset mentah, menghapus duplikat, dan mengambil 20.000 sampel acak.
2. **Preprocessing Teks**: Meliputi *Cleaning*, *Casefolding*, *Normalisasi Slangword*, *Stemming* (Sastrawi), dan *Stopword Removal* (NLTK).
3. **Pelabelan Sentimen (IndoBERT)**: Melabeli data secara otomatis menjadi kelas (Positif, Negatif, Netral) menggunakan `w11wo/indonesian-roberta-base-sentiment-classifier`.
4. **Pemodelan & Evaluasi**: Menguji tiga arsitektur *Deep Learning* (BiLSTM dan TextCNN) dengan berbagai ekstraksi fitur (IndoBERT, Word2Vec, Word Embedding).
5. **Post-processing & Visualisasi**: Membersihkan sisa *noise* dan membuat *Word Cloud* dari tiap sentimen.

## Hasil Pemodelan dan Evaluasi
Proyek ini membandingkan 3 skema pemodelan untuk mencari arsitektur dengan performa terbaik. Berikut adalah ringkasan hasil pelatihannya:

### 1. Skema 1: BiLSTM + IndoBERT (Dropout 0.1) 🏆
- **Split Data**: 80/20
- **Train Accuracy**: 86.19%
- **Best Test Accuracy**: **90.82%**
- **Catatan**: Ini adalah model dengan performa terbaik. Kurva pelatihan menunjukkan model tidak mengalami *overfitting* dan sangat stabil dengan metrik *Precision, Recall,* dan *F1-Score* yang sangat baik, yaitu berada di kisaran rata-rata **0.91** untuk semua kelas sentimen.

### 2. Skema 2: Word2Vec + BiLSTM
- **Split Data**: 80/20
- **Train Accuracy**: 94.76%
- **Best Test Accuracy**: 77.57%
- **Catatan**: Terjadi *overfitting* yang cukup signifikan di mana akurasi pelatihan terus meningkat hingga ~95%, namun akurasi pengujian tertahan di angka ~77%.

### 3. Skema 3: TextCNN (Word-Level) + Embedding
- **Split Data**: 70/30
- **Train Accuracy**: 95.28%
- **Best Test Accuracy**: 78.69%
- **Catatan**: Mirip dengan Skema 2, model TextCNN ini juga menunjukkan indikasi *overfitting* dengan *Test Accuracy* yang stagnan di kisaran ~78%.

### Rekap Perbandingan Skema
| Skema | Algoritma | Fitur & Split Data | Train Acc (%) | Best Test Acc (%) |
|---|---|---|---|---|
| **Skema 1** | BiLSTM + IndoBERT | Embedding 80/20 | 86.19 | **90.82** |
| **Skema 2** | Word2Vec + BiLSTM | Word2Vec 80/20 | 94.76 | 77.57 |
| **Skema 3** | TextCNN | Word Embedding 70/30 | 95.28 | 78.69 |

**Kesimpulan**: Penggunaan *pre-trained word embedding* dari **IndoBERT** yang dipadukan dengan **BiLSTM** (Skema 1) terbukti memberikan hasil ekstraksi konteks teks yang jauh lebih baik dan tahan terhadap *overfitting* dibandingkan metode tradisional seperti Word2Vec atau *embedding layer* biasa.

## Teknologi dan Pustaka (Libraries) yang Digunakan
- **Manipulasi Data**: `pandas`, `numpy`, `re`, `emoji`
- **NLP & Feature Extraction**: `nltk`, `Sastrawi`, `transformers` (IndoBERT), `gensim` (Word2Vec)
- **Deep Learning**: `torch` (PyTorch), `tensorflow`/`keras` (TextCNN, BiLSTM)
- **Evaluasi & Visualisasi**: `scikit-learn` (classification report), `matplotlib`, `seaborn`, `wordcloud`
