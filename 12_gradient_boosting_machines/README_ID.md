# Meningkatkan Strategi Trading Anda

Bab ini mengeksplorasi *boosting*, algoritma pembelajaran ensembel lainnya yang biasanya didasarkan pada pohon keputusan yang sering kali menghasilkan hasil yang bahkan lebih baik daripada [*Random Forest*](../10_decision_trees_random_forests).

Perbedaan utamanya adalah *boosting*, dalam versi aslinya AdaBoost, memodifikasi data pelatihan untuk setiap pohon berdasarkan kesalahan kumulatif yang dibuat oleh model sebelum menambahkan pohon baru. *Random Forest*, sebaliknya, menggunakan *bagging* untuk melatih banyak pohon secara independen satu sama lain menggunakan versi acak dari set pelatihan. Sementara *Random Forest* dapat dilatih secara paralel, *boosting* berjalan secara sekuensial menggunakan versi data yang dibobot ulang. Implementasi *boosting* yang mutakhir juga mengadopsi strategi pengacakan dari *Random Forest*.

Dalam bab ini, kita akan melihat bagaimana *boosting* telah berevolusi menjadi salah satu algoritma *Machine Learning* yang paling sukses selama tiga dekade terakhir. Pada saat penulisan, algoritma ini telah mendominasi kompetisi *Machine Learning* untuk data terstruktur (sebagai kebalikan dari gambar atau ucapan berdimensi tinggi, misalnya, di mana hubungan antara input dan output lebih kompleks, dan *Deep Learning* unggul di sana). Lebih spesifik lagi, dalam bab ini kita akan membahas topik-topik berikut:

## Konten

1. [Memulai: adaptive boosting](#getting-started-adaptive-boosting)
    * [Algoritma AdaBoost](#the-adaboost-algorithm)
    * [Contoh Kode: AdaBoost dengan sklearn](#code-example-adaboost-with-sklearn)
2. [Gradient boosting - ensembel untuk sebagian besar tugas](#gradient-boosting---ensembles-for-most-tasks-)
    * [Cara melatih dan menyelaraskan model GBM](#how-to-train-and-tune-gbm-models)
    * [Contoh Kode: Gradient boosting dengan scikit-learn](#code-example-gradient-boosting-with-scikit-learn)
3. [Menggunakan XGBoost, LightGBM dan CatBoost](#using-xgboost-lightgbm-and-catboost)
4. [Contoh Kode: Strategi trading long-short dengan gradient boosting](#code-example-a-long-short-trading-strategy-with-gradient-boosting)
    * [Menyiapkan data](#preparing-the-data)
    * [Cara menghasilkan sinyal dengan model LightGBM dan CatBoost](#how-to-generate-signals-with-lightgbm-and-catboost-models)
    * [Mengevaluasi sinyal perdagangan](#evaluating-the-trading-signals)
    * [Membuat prediksi luar sampel (out-of-sample)](#creating-out-of-sample-predictions)
    * [Mendefinisikan dan melakukan Backtesting strategi long-short](#defining-and-backtesting-the-long-short-strategy)
5. [Mengintip ke dalam kotak hitam: Cara menginterpretasikan hasil GBM](#a-peek-into-the-black-box-how-to-interpret-gbm-results)
    * [Contoh kode: menghubungkan kepentingan fitur dengan LightGBM](#code-example-attributing-feature-importance-with-lightgbm)
        - [Kepentingan fitur (Feature importance)](#feature-importance)
        - [Plot ketergantungan parsial (Partial dependence plots)](#partial-dependence-plots)
        - [SHapley Additive exPlanations (Nilai SHAP)](#shapley-additive-explanations-shap-values)
6. [Strategi intraday dengan Algoseek dan LightGBM](#an-intraday-strategy-with-algoseek-and-lightgbm)
    * [Contoh kode: merekayasa fitur intraday](#code-example-engineering-intraday-features)
    * [Contoh kode: menyelaraskan model LightGBM dan mengevaluasi prakiraan](#code-example-tuning-a-lightgbm-model-and-evaluating-the-forecasts)
7. [Sumber Daya](#resources)
    * [XGBoost](#xgboost)
    * [LightGBM](#lightgbm)
    * [CatBoost](#catboost)

## Memulai: adaptive boosting

Seperti *bagging*, *boosting* menggabungkan pembelajar dasar (*base learners*) menjadi sebuah ensembel. *Boosting* awalnya dikembangkan untuk masalah klasifikasi, tetapi juga dapat digunakan untuk regresi, dan telah disebut sebagai salah satu ide pembelajaran paling ampuh yang diperkenalkan dalam 20 tahun terakhir (seperti yang dijelaskan dalam [*Elements of Statistical Learning*](http://web.stanford.edu/~hastie/ElemStatLearn/) oleh Trevor Hastie, dkk). Seperti *bagging*, ini adalah metode umum atau metametode yang dapat diterapkan pada banyak model pembelajaran statistik.

Bagian berikut memperkenalkan AdaBoost secara singkat dan kemudian fokus pada model *gradient boosting*, serta beberapa implementasi mutakhir dari algoritma ini.

### Algoritma AdaBoost

AdaBoost adalah perpindahan yang signifikan dari *bagging*, yang membangun ensembel pada pohon yang sangat dalam untuk mengurangi bias. AdaBoost, sebaliknya, menumbuhkan pohon yang dangkal sebagai pembelajar yang lemah, seringkali menghasilkan akurasi yang lebih unggul dengan *stumps*—yaitu, pohon yang dibentuk oleh satu pembelahan (*split*). Algoritma dimulai dengan set pelatihan berbobot sama dan kemudian secara berturut-turut mengubah distribusi sampel. Setelah setiap iterasi, AdaBoost meningkatkan bobot observasi yang salah diklasifikasikan dan mengurangi bobot sampel yang diprediksi dengan benar sehingga pembelajar lemah berikutnya lebih fokus pada kasus yang sangat sulit. Setelah dilatih, pohon keputusan baru dimasukkan ke dalam ensembel dengan bobot yang mencerminkan kontribusinya dalam mengurangi kesalahan pelatihan.

- [*A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting*](http://www.face-rec.org/algorithms/Boosting-Ensemble/decision-theoretic_generalization.pdf), Y. Freund, R. Schapire, 1997.

### Contoh Kode: AdaBoost dengan sklearn

Sebagai bagian dari modul ensembelnya, `sklearn` menyediakan implementasi `AdaBoostClassifier` yang mendukung dua atau lebih kelas.

Contoh kode untuk bagian ini ada di notebook [*gbm_baseline*](01_gbm_baseline.ipynb) yang membandingkan kinerja berbagai algoritma dengan pengklasifikasi tiruan (*dummy classifier*) yang selalu memprediksi kelas yang paling sering muncul.

Algoritma dalam bab ini menggunakan kumpulan data yang dihasilkan oleh notebook [*feature-engineering*](../04_alpha_factor_research/00_data/feature_engineering.ipynb) dari [Bab 4 tentang Riset Alpha Factor](../04_alpha_factor_research) yang perlu dieksekusi terlebih dahulu.

- Dokumentasi `sklearn` AdaBoost [docs](https://scikit-learn.org/stable/modules/ensemble.html#adaboost)

## Gradient boosting - ensembel untuk sebagian besar tugas

Ide utama di balik algoritma *Gradient Boosting Machines* (GBM) yang dihasilkan adalah pelatihan pembelajar dasar untuk mempelajari gradien negatif dari fungsi kerugian saat ini dari ensembel. Akibatnya, setiap penambahan pada ensembel secara langsung berkontribusi dalam mengurangi keseluruhan kesalahan pelatihan mendapati kesalahan yang dibuat oleh anggota ensembel sebelumnya. Karena setiap anggota baru mewakili fungsi baru dari data, *gradient boosting* juga dikatakan mengoptimalkan fungsi-fungsi hm secara aditif.

- [*Greedy function approximation: A gradient boosting machine*](https://statweb.stanford.edu/~jhf/ftp/trebst.pdf), Jerome H. Friedman, 1999.

### Cara melatih dan menyelaraskan model GBM

Dua pendorong utama kinerja *gradient boosting* adalah ukuran ensembel dan kompleksitas pohon keputusan penyusunnya. Kontrol kompleksitas untuk pohon keputusan bertujuan untuk menghindari mempelajari aturan yang sangat spesifik yang biasanya menyiratkan jumlah sampel yang sangat sedikit dalam *node* daun. Kami membahas batasan paling efektif yang digunakan untuk membatasi kemampuan pohon keputusan untuk mengalami *Overfitting* pada data pelatihan di [Bab 4 tentang Decision Trees dan Random Forests](../10_decision_trees_random_forests).

Selain secara langsung mengontrol ukuran ensembel, ada berbagai teknik regularisasi, seperti penyusutan (*shrinkage*), yang kita temui dalam konteks model regresi linear *Ridge* dan *Lasso* di [Bab 7, Model Linear – Regresi dan Klasifikasi](../07_linear_models). Selain itu, teknik pengacakan yang digunakan dalam konteks *Random Forest* juga umum diterapkan pada *gradient boosting machines*.

### Contoh Kode: Gradient boosting dengan scikit-learn

Modul ensembel `sklearn` berisi implementasi pohon *gradient boosting* untuk regresi dan klasifikasi, baik biner maupun multikelas.

Notebook [*boosting_baseline*](./01_boosting_baseline.ipynb) mendemonstrasikan cara menjalankan validasi silang untuk `GradientBoostingClassifier`.

Notebook [*sklearn_gbm_tuning*](02_sklearn_gbm_tuning.ipynb) menunjukkan cara menggunakan `GridSearchCV` untuk mencari set parameter terbaik. Ini bisa memakan waktu sangat lama untuk dijalankan.

Notebook [*sklearn_gbm_tuning_results*](03_sklearn_gbm_tuning_results.ipynb) menampilkan beberapa hasil yang dapat diperoleh.

- Dokumentasi `scikit-learn` Gradient Boosting [docs](https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosting)

## Menggunakan XGBoost, LightGBM dan CatBoost

Selama beberapa tahun terakhir, beberapa implementasi *gradient boosting* baru telah menggunakan berbagai inovasi yang mempercepat pelatihan, meningkatkan efisiensi sumber daya, dan memungkinkan algoritma untuk berskala ke kumpulan data yang sangat besar. Implementasi baru dan sumbernya adalah sebagai berikut:
- [XGBoost](https://github.com/dmlc/xgboost) (extreme gradient boosting), dimulai pada tahun 2014 oleh Tianqi Chen di University of Washington.
- [LightGBM](https://github.com/Microsoft/LightGBM), pertama kali dirilis pada Januari 2017, oleh Microsoft.
- [CatBoost](https://tech.yandex.com/catboost/), pertama kali dirilis pada April 2017 oleh Yandex.

Buku ini meninjau berbagai inovasi algoritma yang telah muncul dari waktu ke waktu dan kemudian menyatu (sehingga sebagian besar fitur tersedia untuk semua implementasi) sebelum mengilustrasikan implementasinya.

## Contoh Kode: Strategi trading long-short dengan gradient boosting

Dalam bagian ini, kita akan merancang, mengimplementasikan, dan mengevaluasi strategi trading untuk saham AS yang didorong oleh prakiraan imbal hasil harian yang dihasilkan oleh model *gradient boosting*.

Seperti pada contoh sebelumnya, kita akan memaparkan kerangka kerja dan membangun contoh spesifik yang dapat Anda adaptasi untuk menjalankan eksperimen Anda sendiri. Ada banyak aspek yang dapat Anda ubah, mulai dari kelas aset dan semesta investasi hingga aspek yang lebih granular seperti fitur, periode kepemilikan, atau aturan perdagangan. Lihat, misalnya, Perpustakaan Alpha Factor di Lampiran untuk berbagai fitur tambahan.

### Menyiapkan data

Kita menggunakan data Quandl Wiki untuk merekayasa beberapa fitur sederhana (lihat notebook [*preparing_the_model_data*](04_preparing_the_model_data.ipynb) untuk detailnya) dan memilih model menggunakan 2015/16 sebagai periode validasi dan menjalankan pengujian luar sampel (*out-of-sample*) untuk 2017.

### Cara menghasilkan sinyal dengan model LightGBM dan CatBoost

Kita akan menjaga strategi trading tetap sederhana dan hanya menggunakan satu sinyal *Machine Learning* (*ML*); aplikasi di dunia nyata kemungkinan besar akan menggunakan banyak sinyal dari sumber yang berbeda, seperti model *ML* pelengkap yang dilatih pada kumpulan data yang berbeda atau dengan periode tinjauan ke depan (*lookahead*) atau tinjauan ke belakang (*lookback*) yang berbeda. Aplikasi tersebut juga akan menggunakan manajemen risiko yang canggih dari *stop-loss* sederhana hingga analisis *value-at-risk*.

XGBoost, LightGBM, dan CatBoost menawarkan antarmuka untuk berbagai bahasa, termasuk Python, dan memiliki antarmuka `sklearn` yang kompatibel dengan fitur `sklearn` lainnya, seperti `GridSearchCV` serta metode mereka sendiri untuk melatih dan memprediksi model *gradient boosting*. Notebook [*gbm_baseline*](01_gbm_baseline.ipynb) mengilustrasikan penggunaan antarmuka `sklearn` untuk setiap implementasi. Metode pustaka seringkali didokumentasikan lebih baik dan juga mudah digunakan, jadi kita akan menggunakannya untuk mengilustrasikan penggunaan model-model ini.

Prosesnya memerlukan pembuatan format data khusus pustaka, penyetelan berbagai hiperparameter, dan evaluasi hasil yang akan kita jelaskan di bagian berikut.

- Notebook [*trading_signals_with_lightgbm_and_catboost*](05_trading_signals_with_lightgbm_and_catboost.ipynb) memvalidasi silang berbagai opsi hiperparameter untuk mengoptimalkan kinerja prediktif model.

### Mengevaluasi sinyal perdagangan

Notebook [*evaluate_trading_signals*](06_evaluate_trading_signals.ipynb) mendemonstrasikan cara mengevaluasi sinyal perdagangan.

### Membuat prediksi luar sampel (out-of-sample)

Notebook [*making_out_of_sample_predictions*](08_making_out_of_sample_predictions.ipynb) menunjukkan cara membuat prediksi untuk model berkinerja terbaik.

### Mendefinisikan dan melakukan Backtesting strategi long-short

Notebook [*backtesting_with_zipline*](09_backtesting_with_zipline.ipynb) membuat strategi berdasarkan prediksi model, mensimulasikan kinerja historisnya menggunakan [Zipline](https://zipline.ml4trading.io/), dan mengevaluasi hasilnya menggunakan [Pyfolio](https://github.com/quantopian/pyfolio).

## Mengintip ke dalam kotak hitam: Cara menginterpretasikan hasil GBM

Memahami mengapa model memprediksi hasil tertentu sangat penting karena beberapa alasan, termasuk kepercayaan, kemampuan bertindak (*actionability*), akuntabilitas, dan debugging. Wawasan tentang hubungan non-linear antara fitur dan hasil yang ditemukan oleh model, serta interaksi antar fitur, juga berharga ketika tujuannya adalah untuk mempelajari lebih lanjut tentang pendorong yang mendasari fenomena yang sedang dipelajari.

### Contoh kode: menghubungkan kepentingan fitur dengan LightGBM

Notebook [*model_interpretation*](06_model_interpretation.ipynb) mengilustrasikan metode berikut.

#### Kepentingan fitur (Feature importance)

Ada tiga cara utama untuk menghitung nilai kepentingan fitur global:
- *Gain*: Pendekatan klasik yang diperkenalkan oleh Leo Breiman pada tahun 1984 ini menggunakan total pengurangan kerugian atau ketidakmurnian yang dikontribusikan oleh semua pembelahan untuk fitur tertentu. Motivasinya sebagian besar bersifat heuristik, tetapi ini adalah metode yang umum digunakan untuk memilih fitur.
- Jumlah Pembelahan (*Split count*): Ini adalah pendekatan alternatif yang menghitung seberapa sering fitur digunakan untuk membuat keputusan pembelahan, berdasarkan pemilihan fitur untuk tujuan ini berdasarkan perolehan informasi yang dihasilkan.
- Permutasi (*Permutation*): Pendekatan ini secara acak mengubah nilai fitur dalam set pengujian dan mengukur seberapa besar perubahan kesalahan model, dengan asumsi bahwa fitur penting harus menciptakan peningkatan besar dalam kesalahan prediksi. Berbagai pilihan permutasi menghasilkan implementasi alternatif dari pendekatan dasar ini.

#### Plot ketergantungan parsial (Partial dependence plots)

Selain kontribusi ringkasan fitur individu terhadap prediksi model, plot ketergantungan parsial memvisualisasikan hubungan antara variabel target dan sekumpulan fitur. Sifat non-linear dari pohon *gradient boosting* menyebabkan hubungan ini bergantung pada nilai-nilai dari semua fitur lainnya.

#### SHapley Additive exPlanations (Nilai SHAP)

Pada konferensi NIPS 2017, Scott Lundberg dan Su-In Lee dari University of Washington mempresentasikan pendekatan baru dan lebih akurat untuk menjelaskan kontribusi fitur individu terhadap output model ensembel pohon yang disebut [SHapley Additive exPlanations](https://github.com/slundberg/shap), atau nilai SHAP.

Algoritma baru ini beranjak dari pengamatan bahwa metode atribusi fitur untuk ensembel pohon, seperti yang kita lihat sebelumnya, tidak konsisten — artinya, perubahan dalam model yang meningkatkan dampak fitur pada output dapat menurunkan nilai kepentingan untuk fitur ini.

Nilai SHAP menyatukan ide-ide dari teori permainan kolaboratif dan penjelasan lokal, dan telah terbukti optimal secara teoritis, konsisten, dan akurat secara lokal berdasarkan ekspektasi. Yang terpenting, Lundberg dan Lee telah mengembangkan algoritma yang berhasil mengurangi kompleksitas penghitungan metode atribusi fitur aditif yang agnostik terhadap model ini dari O(TLDM) menjadi O(TLD2), di mana T dan M masing-masing adalah jumlah pohon dan fitur, serta D dan L adalah kedalaman maksimum dan jumlah daun di seluruh pohon.

Inovasi penting ini memungkinkan penjelasan prediksi dari model yang sebelumnya tidak dapat ditangani dengan ribuan pohon dan fitur dalam sepersekian detik. Implementasi sumber terbuka tersedia pada akhir 2017 dan kompetibel dengan model pohon XGBoost, LightGBM, CatBoost, dan `sklearn`.

Nilai Shapley berasal dari teori permainan sebagai teknik untuk menetapkan nilai kepada setiap pemain dalam permainan kolaboratif yang mencerminkan kontribusi mereka terhadap keberhasilan tim. Nilai SHAP adalah adaptasi dari konsep teori permainan ke model berbasis pohon dan dihitung untuk setiap fitur dan setiap sampel. Mereka mengukur bagaimana sebuah fitur berkontribusi pada output model untuk observasi tertentu. Karena alasan ini, nilai SHAP memberikan wawasan yang terdiferensiasi tentang bagaimana dampak fitur bervariasi di seluruh sampel, yang penting mengingat peran efek interaksi dalam model non-linear ini.

Nilai SHAP menyediakan atribusi fitur granular pada tingkat setiap prediksi individu, dan memungkinkan inspeksi model kompleks yang jauh lebih kaya melalui visualisasi (interaktif). Plot sebar ringkasan SHAP yang ditampilkan di awal bagian ini menawarkan wawasan yang jauh lebih terdiferensiasi daripada diagram batang kepentingan fitur global. Plot gaya dorong (*force plots*) dari prediksi klaster individu memungkinkan analisis yang lebih rinci, sementara plot ketergantungan SHAP menangkap efek interaksi dan, akibatnya, memberikan hasil yang lebih akurat dan terperinci daripada plot ketergantungan parsial.

## Strategi intraday dengan Algoseek dan LightGBM

Bagian ini dan notebook akan diperbarui setelah Algoseek menyediakan data sampel.

### Contoh kode: merekayasa fitur intraday

Notebook [*intraday_features*](10_intraday_features.ipynb) membuat fitur-fitur dari data perdagangan bar-menit dan kutipan (*quote*).

### Contoh kode: menyelaraskan model LightGBM dan mengevaluasi prakiraan

Notebook [*intraday_model*](11_intraday_model.ipynb) mengoptimalkan model *boosting* LightGBM, menghasilkan prediksi luar sampel, dan mengevaluasi hasilnya.

## Sumber Daya

- [Perbandingan Parameter xgboost - LightGBM](https://sites.google.com/view/lauraepp/parameters)
- [Tolok Ukur xgboost vs LightGBM](https://sites.google.com/view/lauraepp/new-benchmarks)
- [Pertumbuhan berdasarkan Kedalaman vs Daun](https://datascience.stackexchange.com/questions/26699/decision-trees-leaf-wise-best-first-and-level-wise-tree-traverse)
- [Rashmi Korlakai Vinayak, Ran Gilad-Bachrach. “DART: Dropouts meet Multiple Additive Regression Trees.”](http://www.jmlr.org/proceedings/papers/v38/korlakaivinayak15.pdf)

### XGBoost

- [Repositori GitHub](https://github.com/dmlc/xgboost)
- [Dokumentasi](https://xgboost.readthedocs.io)
- [Parameter](https://xgboost.readthedocs.io/en/latest/parameter.html)
- [*XGBoost: A Scalable Tree Boosting System*](https://arxiv.org/abs/1603.02754)
- [*Accelerating the XGBoost algorithm using GPU computing. Mitchell R, Frank E., 2017, PeerJ Computer Science 3:e127*](https://peerj.com/articles/cs-127/)
- [*XGBoost: Scalable GPU Accelerated Learning, Rory Mitchell, Andrey Adinets, Thejaswi Rao, 2018*](http://arxiv.org/abs/1806.11248)
- [*Nvidia Parallel Forall: Gradient Boosting, Decision Trees and XGBoost with CUDA, Rory Mitchell, 2017*](https://devblogs.nvidia.com/parallelforall/gradient-boosting-decision-trees-xgboost-cuda/)
- [Demo XGBoost](https://github.com/dmlc/xgboost/tree/master/demo)

### LightGBM

- [Repositori GitHub](https://github.com/Microsoft/LightGBM)
- [Dokumentasi](https://lightgbm.readthedocs.io/en/latest/index.html)
- [Parameter](https://lightgbm.readthedocs.io/en/latest/Parameters.html)
- [Python API](https://lightgbm.readthedocs.io/en/latest/Python-API.html)
- [*LightGBM: A Highly Efficient Gradient Boosting Decision Tree*](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree.pdf)
- [*On Grouping for Maximum Homogeneity*](https://amstat.tandfonline.com/doi/abs/10.1080/01621459.1958.10501479#.W8_3pXX24UE)

### CatBoost

- [Python API](https://tech.yandex.com/catboost/doc/dg/concepts/python-quickstart-docpage/)
- [*CatBoost: unbiased boosting with categorical features*](https://arxiv.org/abs/1706.09516)
- [*CatBoost: gradient boosting with categorical features*](http://learningsys.org/nips17/assets/papers/paper_11.pdf)
