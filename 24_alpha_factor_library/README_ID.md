# Lampiran - Perpustakaan Alpha Factor

Di seluruh buku ini, kita menekankan bagaimana desain fitur yang cerdas, termasuk pemrosesan awal dan penghilangan derau (*denoising*) yang tepat, biasanya mengarah pada strategi yang efektif.
Lampiran ini merangkum beberapa pelajaran yang dipetik tentang rekayasa fitur dan memberikan informasi tambahan tentang topik vital ini.

Bab 4 mengategorikan faktor-faktor berdasarkan risiko mendasar yang mereka representasikan dan di mana investor akan mendapatkan imbalan di atas dan di luar imbal hasil pasar.
Kategori-kategori ini meliputi nilai vs pertumbuhan (*value vs growth*), kualitas, dan sentimen, serta volatilitas, momentum, dan likuiditas.
Di seluruh buku ini, kita telah menggunakan banyak metrik untuk menangkap faktor-faktor risiko ini.
Lampiran ini memperluas contoh-contoh tersebut dan mengumpulkan indikator populer sehingga Anda dapat menggunakannya sebagai referensi atau inspirasi untuk pengembangan strategi Anda sendiri.
Ia juga menunjukkan cara menghitungnya dan mencakup beberapa langkah untuk mengevaluasi indikator-indikator tersebut.

Untuk tujuan ini, kita fokus pada berbagai indikator yang diimplementasikan oleh TA-Lib (lihat [Bab 4](04_alpha_factor_research)) dan makalah WorldQuant [*101 Formulaic Alphas*](https://arxiv.org/pdf/1601.00991.pdf) (Kakushadze 2016), yang menyajikan faktor perdagangan kuantitatif nyata yang digunakan dalam produksi dengan periode penahanan rata-rata 0,6-6,4 hari.

Bab ini mencakup:
- Cara menghitung puluhan indikator teknis menggunakan TA-Lib dan NumPy/pandas.
- Membuat *formulaic alphas* yang dijelaskan dalam makalah di atas.
- Mengevaluasi kualitas prediktif dari hasilnya menggunakan berbagai metrik mulai dari korelasi peringkat (*rank correlation*) dan informasi bersama (*mutual information*) hingga pentingnya fitur, nilai SHAP, dan Alphalens.

## Konten

1. ['Kebun Binatang' Indikator](#the-indicator-zoo)
2. [Contoh kode: alpha factors umum yang diimplementasikan dalam TA-Lib](#code-example-common-alpha-factors-implemented-in-ta-lib)
3. [Contoh kode: Pencarian WorldQuant untuk formulaic alphas](#code-example-worldquants-quest-for-formulaic-alphas)
4. [Contoh kode: Evaluasi faktor bivariat dan multivariat](#code-example-bivariate-and-multivariate-factor-evaluation)

## 'Kebun Binatang' Indikator

Bab 4, [Rekayasa Fitur Keuangan: Cara Meneliti Alpha Factors](../04_alpha_factor_research), merangkum upaya jangka panjang dari akademisi dan praktisi untuk mengidentifikasi informasi atau variabel yang membantu memprediksi imbal hasil aset secara andal.
Penelitian ini mengarah dari model penetapan harga aset modal faktor tunggal ke "['kebun binatang' faktor baru](http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.407.3913&rep=rep1&type=pdf)" (Cochrane 2011).

'Kebun binatang' faktor ini berisi ratusan karakteristik perusahaan dan metrik harga sekuritas yang disajikan sebagai prediktor yang signifikan secara statistik dari imbal hasil ekuitas dalam literatur anomali sejak tahun 1970 (lihat rangkuman dalam [Green, Hand, dan Zhang](https://academic.oup.com/rfs/article-abstract/30/12/4389/3091648), 2017).
- Notebook [*indicator_zoo*](00_indicator_zoo.ipynb) mencantumkan banyak contoh.

## Contoh kode: alpha factors umum yang diimplementasikan dalam TA-Lib

Pustaka TA-Lib digunakan secara luas untuk melakukan analisis teknis data pasar keuangan oleh pengembang perangkat lunak perdagangan. Pustaka ini mencakup lebih dari 150 indikator populer dari berbagai kategori yang berkisar dari Studi Tumpang Tindih (*Overlap Studies*), termasuk rata-rata bergerak (*moving averages*) dan *Bollinger Bands*, hingga Fungsi Statistik seperti regresi linear.

**Grup Fungsi**|**# Indikator**
:-----:|:-----:
*Overlap Studies*|17
Indikator Momentum|30
Indikator Volume|3
Indikator Volatilitas|3
Transformasi Harga|4
Indikator Siklus|5
Operator Matematika|11
Transformasi Matematika|15
Fungsi Statistik|9

Notebook [*common_alpha_factors*](02_common_alpha_factors.ipynb) berisi contoh kode yang relevan.

## Contoh kode: Pencarian WorldQuant untuk formulaic alphas

Kita memperkenalkan [WorldQuant](https://www.worldquant.com/home/) di Bab 1, [*Machine Learning untuk Trading: Dari Ide ke Eksekusi*](../01_machine_learning_for_trading), sebagai bagian dari tren menuju strategi investasi urun daya (*crowd-sourcing*).
WorldQuant mengelola pusat penelitian virtual di mana para *quants* di seluruh dunia bersaing untuk mengidentifikasi *alphas*.
*Alphas* ini adalah sinyal perdagangan dalam bentuk ekspresi komputasi yang membantu memprediksi pergerakan harga persis seperti faktor umum yang dijelaskan di bagian sebelumnya.

*Formulaic alphas* ini menerjemahkan mekanisme untuk mengekstrak sinyal dari data ke dalam kode dan dapat dikembangkan serta diuji secara individual dengan tujuan untuk mengintegrasikan informasi mereka ke dalam strategi otomatis yang lebih luas ([Tulchinsky 2019](https://onlinelibrary.wiley.com/doi/abs/10.1002/9781119571278.ch1)).
Seperti yang dinyatakan berulang kali di seluruh buku ini, penambangan sinyal dalam kumpulan data besar rentan terhadap bias pengujian berulang dan penemuan palsu.
Terlepas dari peringatan penting ini, pendekatan tersebut mewakili alternatif modern untuk fitur yang lebih konvensional yang disajikan di bagian sebelumnya.

[Kakushadze (2016) menyajikan [101 contoh](https://arxiv.org/pdf/1601.00991.pdf) *alphas* semacam itu, 80 persen di antaranya digunakan dalam sistem perdagangan dunia nyata pada saat itu. Makalah tersebut mendefinisikan berbagai fungsi yang beroperasi pada data lintas penampang atau deret waktu dan dapat digabungkan, misalnya dalam bentuk bersarang (*nested*).

Notebook [*101_formulaic_alphas*](03_101_formulaic_alphas.ipynb) berisi kode yang relevan.

## Contoh kode: Evaluasi faktor bivariat dan multivariat

Untuk mengevaluasi berbagai faktor, kita mengandalkan berbagai ukuran kinerja yang diperkenalkan dalam buku ini, termasuk yang berikut:
- Ukuran bivariat dari konten sinyal suatu faktor sehubungan dengan imbal hasil ke depan satu hari (*one-day forward returns*).
- Ukuran multivariat dari pentingnya fitur untuk model *gradient boosting* yang dilatih untuk memprediksi imbal hasil ke depan satu hari menggunakan semua faktor.
- Kinerja keuangan dari portofolio yang diinvestasikan menurut kuintil faktor menggunakan Alphalens.

Notebook [*factor_evaluation*](04_factor_evaluation.ipynb) dan [*alphalens_analysis*](05_alphalens_analysis.ipynb) berisi contoh kode yang relevan.
