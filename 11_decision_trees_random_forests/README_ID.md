# Random Forest - Strategi Long-Short untuk Saham Jepang

Dalam bab ini, kita akan mempelajari cara menggunakan dua kelas baru model *Machine Learning* untuk trading: pohon keputusan (*decision trees*) dan *Random Forest*. Kita akan melihat bagaimana pohon keputusan mempelajari aturan dari data yang menyandikan hubungan non-linear antara variabel input dan output. Kita akan mengilustrasikan cara melatih pohon keputusan dan menggunakannya untuk prediksi pada masalah regresi dan klasifikasi seperti imbal hasil aset dan pergerakan harga. Kita juga akan memvisualisasikan dan menginterpretasikan aturan yang dipelajari oleh model, serta menyelaraskan hiperparameter model untuk mengoptimalkan pertukaran bias-variansi (*bias-variance tradeoff*) dan mencegah *Overfitting*.

Pohon keputusan tidak hanya merupakan model mandiri yang penting tetapi juga sering digunakan sebagai komponen dalam model lain. Di bagian kedua bab ini, kita akan memperkenalkan model ensembel yang menggabungkan beberapa model individu untuk menghasilkan satu prediksi agregat dengan variansi kesalahan prediksi yang lebih rendah.

Kita akan mengilustrasikan agregasi *bootstrap*, sering disebut *bagging*, sebagai salah satu dari beberapa metode untuk mengacak konstruksi model individu dan mengurangi korelasi kesalahan prediksi yang dibuat oleh komponen-komponen ensembel. Kita akan mengilustrasikan bagaimana *bagging* secara efektif mengurangi variansi, dan mempelajari cara mengonfigurasi, melatih, serta menyelaraskan *Random Forest*. Kita akan melihat bagaimana *Random Forest* sebagai ensembel dari sejumlah besar pohon keputusan, dapat secara drastis mengurangi kesalahan prediksi, dengan mengorbankan sedikit kehilangan dalam interpretasi.

Kemudian kita akan melanjutkan dan membangun strategi trading *Long-Short* yang menggunakan ensembel *Random Forest* untuk menghasilkan sinyal yang menguntungkan bagi saham kapitalisasi besar Jepang selama tiga tahun terakhir. Kita akan mencari dan menyiapkan data harga saham, menyelaraskan hiperparameter model *Random Forest*, dan melakukan *Backtesting* aturan trading berdasarkan sinyal model. Strategi *Long-Short* yang dihasilkan menggunakan *Machine Learning* daripada hubungan kointegrasi yang kita lihat di Bab 9 tentang model Deret Waktu untuk mengidentifikasi dan memperdagangkan keranjang sekuritas yang harganya kemungkinan besar akan bergerak ke arah yang berlawanan selama cakrawala investasi tertentu.

## Konten

1. [Pohon keputusan: Mempelajari aturan dari data](#decision-trees-learning-rules-from-data)
2. [Contoh Kode: Pohon keputusan dalam praktik](#code-example-decision-trees-in-practice)
    * [Data: imbal hasil saham bulanan dan fitur-fiturnya](#the-data-monthly-stock-returns-and-features)
    * [Membangun pohon regresi dengan data deret waktu](#building-a-regression-tree-with-time-series-data)
    * [Membangun pohon klasifikasi](#building-a-classification-tree)
    * [Memvisualisasikan pohon keputusan](#visualizing-a-decision-tree)
    * [Overfitting dan regularisasi](#overfitting-and-regularization)
    * [Cara menyelaraskan hiperparameter](#how-to-tune-the-hyperparameters)
3. [Random Forest: Prediksi yang lebih baik dengan ensembel](#random-forests-better-predictions-with-ensembles)
    * [Mengapa model ensembel berkinerja lebih baik](#why-ensemble-models-perform-better)
    * [Contoh Kode: Bagaimana bagging menurunkan variansi model](#code-example-how-bagging-lowers-model-variance)
    * [Contoh Kode: Cara melatih dan menyelaraskan random forest](#code-example-how-to-train-and-tune-a-random-forest)
4. [Contoh Kode: Sinyal Long-Short untuk saham Jepang dengan LightGBM](#code-example-long-short-signals-for-japanese-stocks-with-lightgbm)
    * [Bundel Zipline Kustom](#custom-zipline-bundle)
    * [Rekayasa Fitur](#feature-engineering)
    * [Penyelarasan Model Random Forest LightGBM](#lightgbm-random-forest-model-tuning)
    * [Evaluasi Sinyal dengan Alphalens](#signal-evaluation-with-alphalens)
    * [Backtesting dengan Zipline](#backtest-with-zipline)

## Pohon keputusan: Mempelajari aturan dari data

Pohon keputusan adalah algoritma *Machine Learning* yang memprediksi nilai variabel target berdasarkan aturan keputusan yang dipelajari dari data. Algoritma ini dapat diterapkan pada masalah regresi dan klasifikasi dengan mengubah tujuan yang mengatur bagaimana algoritma mempelajari aturan tersebut.

Kita akan membahas bagaimana pohon keputusan menggunakan aturan untuk membuat prediksi, cara melatihnya untuk memprediksi imbal hasil (kontinu) serta arah pergerakan harga (kategoris), dan cara menginterpretasikan, memvisualisasikan, serta menyelaraskannya secara efektif.

## Contoh Kode: Pohon keputusan dalam praktik

Notebook [*decision_trees*](01_decision_trees.ipynb) mengilustrasikan cara menggunakan model berbasis pohon untuk mendapatkan wawasan dan membuat prediksi. Kita akan memprediksi imbal hasil untuk mendemonstrasikan cara menggunakan pohon regresi, serta pergerakan harga aset positif atau negatif untuk kasus klasifikasi.

### Data: imbal hasil saham bulanan dan fitur-fiturnya

Kita menggunakan variasi dari kumpulan data yang dibuat dalam [Bab 4, Riset Alpha Factor](../04_alpha_factor_research). Ini terdiri dari harga saham harian yang disediakan oleh Quandl untuk periode 2010-2017 dan berbagai fitur yang direkayasa.
- Detailnya dapat ditemukan di notebook [*data_prep*](00_data_prep.ipynb).

### Membangun pohon regresi dengan data deret waktu

Pohon regresi membuat prediksi berdasarkan nilai hasil rata-rata untuk sampel pelatihan yang ditetapkan pada *node* tertentu dan biasanya mengandalkan kesalahan kuadrat rata-rata (*mean-squared error*) untuk memilih aturan optimal selama pembagian biner rekursif.

### Membangun pohon klasifikasi

Pohon klasifikasi bekerja persis seperti versi regresi, kecuali bahwa sifat kategoris dari hasilnya memerlukan pendekatan yang berbeda untuk membuat prediksi dan mengukur kerugian (*loss*). Sementara pohon regresi memprediksi respons untuk observasi yang ditetapkan ke *node* daun menggunakan hasil rata-rata dari sampel pelatihan terkait, pohon klasifikasi malah menggunakan modus, yaitu kelas yang paling umum di antara sampel pelatihan di wilayah yang relevan. Pohon klasifikasi juga dapat menghasilkan prediksi probabilistik berdasarkan frekuensi kelas relatif.

### Memvisualisasikan pohon keputusan

Anda dapat memvisualisasikan pohon menggunakan pustaka [graphviz](https://graphviz.gitlab.io/download/) karena `sklearn` dapat mengeluarkan deskripsi pohon menggunakan bahasa `.dot` yang digunakan oleh pustaka tersebut. Anda dapat mengonfigurasi output untuk menyertakan label fitur dan kelas serta membatasi jumlah level agar grafik tetap terbaca, sebagai berikut:

### Overfitting dan regularisasi

Pohon keputusan memiliki kecenderungan kuat untuk mengalami *Overfitting*, terutama ketika kumpulan data memiliki jumlah fitur yang besar relatif terhadap jumlah sampel. Notebook [*decision_trees*](01_decision_trees.ipynb) menjelaskan hiperparameter regularisasi yang relevan dan mengilustrasikan penggunaannya.

### Cara menyelaraskan hiperparameter

Notebook ini juga mendemonstrasikan penggunaan validasi silang termasuk kelas `GridSearchCV` milik `sklearn` untuk pencarian mendalam atas kombinasi hiperparameter.

## Random Forest: Prediksi yang lebih baik dengan ensembel

Pohon keputusan tidak hanya berguna karena transparansi dan interpretabilitasnya tetapi juga merupakan blok bangunan fundamental untuk model ensembel yang jauh lebih kuat yang menggabungkan banyak pohon individu dengan strategi untuk memvariasikan desain mereka secara acak guna mengatasi masalah *Overfitting* dan variansi tinggi yang dibahas di bagian sebelumnya.

### Mengapa model ensembel berkinerja lebih baik

Pembelajaran ensembel melibatkan penggabungkan beberapa model *Machine Learning* menjadi satu model baru yang bertujuan untuk membuat prediksi yang lebih baik daripada model individu mana pun. Lebih spesifik lagi, sebuah ensembel mengintegrasikan prediksi dari beberapa estimator dasar yang dilatih menggunakan satu atau lebih algoritma pembelajaran yang diberikan untuk mengurangi kesalahan generalisasi yang mungkin dihasilkan oleh model-model tersebut secara mandiri.

### Contoh Kode: Bagaimana bagging menurunkan variansi model

*Bagging* mengacu pada agregasi sampel *bootstrap*, yang merupakan sampel acak dengan penggantian (*replacement*). Sampel acak semacam itu memiliki jumlah observasi yang sama dengan kumpulan data asli tetapi mungkin berisi duplikat karena adanya penggantian.

*Bagging* mengurangi variansi estimator dasar dengan mengacak bagaimana, misalnya, setiap pohon ditumbuhkan dan kemudian merata-ratakan prediksi untuk mengurangi kesalahan generalisasi mereka. Ini sering kali merupakan pendekatan langsung untuk meningkatkan model tertentu tanpa perlu mengubah algoritma yang mendasarinya. Ini bekerja paling baik dengan model kompleks yang memiliki bias rendah dan variansi tinggi, seperti pohon keputusan yang dalam, karena tujuannya adalah untuk membatasi *Overfitting*. Metode *Boosting*, sebaliknya, bekerja paling baik dengan model yang lemah, seperti pohon keputusan yang dangkal.

Notebook [*bagged_decision_trees*](02_bagged_decision_trees.ipynb) mendemonstrasikan pertukaran bias-variansi dan bagaimana *bagging* mengurangi variansi dibandingkan dengan pohon keputusan individu.

### Contoh Kode: Cara melatih dan menyelaraskan random forest

Algoritma *Random Forest* memperluas pengacakan yang diperkenalkan oleh sampel *bootstrap* yang dihasilkan oleh *bagging* untuk mengurangi variansi lebih lanjut dan meningkatkan kinerja prediktif.

Selain melatih setiap anggota ensembel pada data pelatihan yang di-*bootstrap*, *Random Forest* juga mengambil sampel secara acak dari fitur-fitur yang digunakan dalam model (tanpa penggantian). Tergantung pada implementasinya, sampel acak dapat diambil untuk setiap pohon atau setiap pembelahan (*split*). Akibatnya, algoritma menghadapi pilihan yang berbeda saat mempelajari aturan baru, baik pada tingkat pohon atau untuk setiap pembelahan.

Notebook [*random_forest_tuning*](03_random_forest_tuning.ipynb) berisi detail implementasi untuk bagian ini.

## Contoh Kode: Sinyal Long-Short untuk saham Jepang dengan LightGBM

Di [Bab 9](../09_time_series_models), kita menggunakan uji kointegrasi untuk mengidentifikasi pasangan saham dengan hubungan keseimbangan jangka panjang dalam bentuk tren umum yang harganya akan kembali.

Dalam bab ini, kita akan menggunakan prediksi model *Machine Learning* untuk mengidentifikasi aset yang kemungkinan besar akan naik atau turun sehingga kita dapat mengambil posisi *Long* dan *Short* yang netral terhadap pasar sesuai dengan itu. Pendekatan ini mirip dengan strategi trading awal kita yang menggunakan regresi linear di Bab 7, Model Linear, dan Bab 8, Alur Kerja Strategi: Algo Trading End-to-End.

Alih-alih implementasi *Random Forest* `scikit-learn`, kita akan menggunakan paket [LightGBM](https://lightgbm.readthedocs.io/en/latest/) yang telah dirancang utamanya untuk mesin *Gradient Boosting*. Salah satu dari beberapa keuntungannya adalah kemampuan LightGBM untuk menyandikan variabel kategoris secara efisien sebagai fitur numerik daripada menggunakan penyandian dummy *one-hot* (Fisher 1958). Kami akan memberikan pengenalan yang lebih rinci di bab berikutnya, tetapi contoh kodenya harus mudah diikuti karena logikanya mirip dengan versi `scikit-learn`.

### Bundel Zipline Kustom

- Direktori [*custom_bundle*](00_custom_bundle) berisi instruksi tentang cara mendapatkan data dan membuat bundel Zipline kustom.

### Rekayasa Fitur

- Notebook [*japanese_equity_features*](04_japanese_equity_features.ipynb) menunjukkan cara menghasilkan fitur model.

### Penyelarasan Model Random Forest LightGBM

- Notebook [*random_forest_return_signals*](05_random_forest_return_signals.ipynb) berisi kode untuk melatih dan menyelaraskan model *Random Forest* [LightGBM](https://lightgbm.readthedocs.io/en/latest/).

### Evaluasi Sinyal dengan Alphalens

- Notebook [*alphalens_signals_quality*](06_alphalens_signals_quality.ipynb) menunjukkan cara mengevaluasi prediksi model menggunakan [Alphalens](https://github.com/quantopian/alphalens).

### Backtesting dengan Zipline

- Notebook [*backtesting_with_zipline*](07_backtesting_with_zipline.ipynb) mengevaluasi prediksi model menggunakan strategi *Long-Short* yang disimulasikan menggunakan [Zipline](https://zipline.ml4trading.io/).
