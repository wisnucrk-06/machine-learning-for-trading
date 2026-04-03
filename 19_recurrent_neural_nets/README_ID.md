# RNN untuk Trading: Deret Waktu Multivariat dan Data Teks

Inovasi utama dari RNN adalah bahwa setiap output merupakan fungsi dari output sebelumnya dan data baru. Akibatnya, RNN memperoleh kemampuan untuk memasukkan informasi tentang pengamatan sebelumnya ke dalam penghitungan yang dilakukannya pada vektor fitur baru, secara efektif menciptakan model dengan memori. Formulasi rekuren ini memungkinkan pembagian parameter di seluruh grafik komputasi yang jauh lebih dalam yang mencakup siklus. Arsitektur yang menonjol meliputi *Long Short-Term Memory* (LSTM) dan *Gated Recurrent Units* (GRU) yang bertujuan untuk mengatasi tantangan hilangnya gradien (*vanishing gradients*) yang terkait dengan pembelajaran dependensi jangka panjang, di mana kesalahan perlu dipropagasikan melalui banyak koneksi.

RNN telah berhasil diterapkan pada berbagai tugas yang memerlukan pemetaan satu atau lebih urutan input ke satu atau lebih urutan output dan sangat cocok untuk bahasa alami. RNN juga dapat diterapkan pada deret waktu univariat dan multivariat untuk memprediksi data pasar atau fundamental. Bab ini membahas bagaimana RNN dapat memodelkan data teks alternatif menggunakan *word embeddings* yang kita bahas di [Bab 16](16_word_embeddings) untuk mengklasifikasikan sentimen yang diekspresikan dalam dokumen.

## Konten

1. [Cara kerja jaringan saraf rekuren (RNN)](#how-recurrent-neural-nets-work)
    * [Propagasi Balik Melalui Waktu (Backpropagation through Time)](#backpropagation-through-time)
    * [Arsitektur RNN Alternatif](#alternative-rnn-architectures)
        - [*Long-Short Term Memory*](#long-short-term-memory)
        - [*Gated Recurrent Units*](#gated-recurrent-units)
2. [RNN untuk deret waktu keuangan dengan TensorFlow 2](#rnn-for-financial-time-series-with-tensorflow-2)
    * [Contoh kode: Regresi deret waktu univariat: memprediksi S&P 500](#code-example-univariate-time-series-regression-predicting-the-sp-500)
    * [Contoh kode: Stacked LSTM untuk memprediksi pergerakan harga saham mingguan dan imbal hasil](#code-example-stacked-lstm-for-predicting-weekly-stock-price-moves-and-returns)
    * [Contoh kode: Memprediksi imbal hasil alih-alih pergerakan harga terarah](#code-example-predicting-returns-instead-of-directional-price-moves)
    * [Contoh kode: Regresi deret waktu multivariat untuk data makro](#code-example-multivariate-time-series-regression-for-macro-data)
3. [RNN untuk data teks: analisis sentimen dan prediksi imbal hasil](#rnn-for-text-data-sentiment-analysis-and-return-prediction)
    * [Contoh kode: LSTM dengan custom word embeddings untuk klasifikasi sentimen](#code-example-lstm-with-custom-word-embeddings-for-sentiment-classification)
    * [Contoh kode: Analisis sentimen dengan vektor kata pra-pelatihan](#code-example-sentiment-analysis-with-pretrained-word-vectors)
    * [Contoh kode: Pengarsipan SEC untuk RNN GRU dua arah guna memprediksi imbal hasil mingguan](#code-example-sec-filings-for-a-bidirectional-rnn-gru-to-predict-weekly-returns)

## Cara kerja jaringan saraf rekuren (RNN)

RNN mengasumsikan bahwa data input telah dihasilkan sebagai sebuah urutan sehingga titik-titik data sebelumnya berdampak pada pengamatan saat ini dan relevan untuk memprediksi nilai-nilai berikutnya. Oleh karena itu, mereka memungkinkan hubungan input-output yang lebih kompleks daripada FFNN dan CNN, yang dirancang untuk memetakan satu vektor input ke satu vektor output menggunakan sejumlah langkah komputasi tertentu.
Sebaliknya, RNN dapat memodelkan data untuk tugas-tugas di mana input, output, atau keduanya, paling baik direpresentasikan sebagai urutan vektor.

Untuk tinjauan mendalam, lihat [bab 10](https://www.deeplearningbook.org/contents/rnn.html) dalam [*Deep Learning*](https://www.deeplearningbook.org/) oleh Goodfellow, Bengio, dan Courville (2016).

### Propagasi Balik Melalui Waktu (Backpropagation through Time)

RNN disebut rekuren karena mereka menerapkan transformasi yang sama ke setiap elemen dari suatu urutan sedemikian rupa sehingga output bergantung pada hasil iterasi sebelumnya. Akibatnya, RNN mempertahankan status internal yang menangkap informasi tentang elemen sebelumnya dalam urutan yang mirip dengan memori.

Algoritma propagasi balik (*backpropagation*) yang memperbarui parameter bobot berdasarkan gradien fungsi kerugian terhadap parameter melibatkan lintasan maju dari kiri ke kanan sepanjang grafik komputasi yang tidak tergulung (*unrolled*), diikuti oleh lintasan mundur ke arah yang berlawanan.

- [*Sequence Modeling: Recurrent and Recursive Nets*](http://www.deeplearningbook.org/contents/rnn.html), Deep Learning Book, Bab 10, Ian Goodfellow, Yoshua Bengio dan Aaron Courville, MIT Press, 2016.
- [*Supervised Sequence Labelling with Recurrent Neural Networks*](https://www.cs.toronto.edu/~graves/preprint.pdf), Alex Graves, 2013.
- [Tutorial Jaringan Rekuren LSTM](http://people.idsia.ch/~juergen/lstm/sld001.htm), Juergen Schmidhuber, 2003.
- [*The Unreasonable Effectiveness of Recurrent Neural Networks*](http://karpathy.github.io/2015/05/21/rnn-effectiveness/).

### Arsitektur RNN Alternatif

RNN dapat dirancang dengan berbagai cara untuk menangkap hubungan fungsional dan dinamika antara data input dan output dengan sebaik-baiknya. Selain koneksi rekuren antara status tersembunyi (*hidden states*), ada beberapa pendekatan alternatif, termasuk hubungan output rekuren, RNN dua arah (*bidirectional*), dan arsitektur *encoder-decoder*.

#### Long-Short Term Memory

RNN dengan arsitektur LSTM memiliki unit yang lebih kompleks yang mempertahankan status internal dan berisi gerbang (*gates*) untuk melacak dependensi antara elemen-elemen dari urutan input dan mengatur status sel sebagaimana mestinya. Gerbang ini terhubung secara rekuren satu sama lain alih-alih unit tersembunyi biasa yang kita temui di atas. Mereka bertujuan untuk mengatasi masalah gradien yang hilang dan meledak dengan membiarkan gradien lewat tanpa perubahan.

Unit LSTM yang khas menggabungkan empat lapisan berparameter yang berinteraksi satu sama lain dan status sel dengan mentransformasikan serta meneruskan vektor. Lapisan-lapisan ini biasanya melibatkan gerbang input, gerbang output, dan gerbang luput (*forget gate*), tetapi ada variasi yang mungkin memiliki gerbang tambahan atau kekurangan beberapa mekanisme ini.

- [*Understanding LSTM Networks*](http://colah.github.io/posts/2015-08-Understanding-LSTMs/), Christopher Olah, 2015.
- [*An Empirical Exploration of Recurrent Network Architectures*](http://proceedings.mlr.press/v37/jozefowicz15.pdf), Rafal Jozefowicz, Ilya Sutskever, dkk, 2015.

#### Gated Recurrent Units

*Gated Recurrent Units* (GRU) menyederhanakan unit LSTM dengan meniadakan gerbang output. Mereka telah terbukti mencapai kinerja yang serupa pada tugas pemodelan bahasa tertentu tetapi bekerja lebih baik pada kumpulan data yang lebih kecil.

- [*Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*](https://arxiv.org/pdf/1406.1078.pdf), Kyunghyun Cho, Yoshua Bengio, dkk 2014.
- [*Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling*](https://arxiv.org/abs/1412.3555), Junyoung Chung, Caglar Gulcehre, KyungHyun Cho, Yoshua Bengio, 2014.

## RNN untuk deret waktu keuangan dengan TensorFlow 2

Kita mengilustrasikan cara membangun RNN menggunakan pustaka Keras untuk berbagai skenario. Kumpulan model pertama mencakup regresi dan klasifikasi deret waktu univariat dan multivariat. Kumpulan tugas kedua berfokus pada data teks untuk analisis sentimen menggunakan data teks yang dikonversi ke *word embeddings* (lihat [Bab 15](../15_word_embeddings)).

- [*Recurrent Neural Networks (RNN) with Keras*](https://www.tensorflow.org/guide/keras/rnn).
- [*Time series forecasting*](https://www.tensorflow.org/tutorials/structured_data/time_series).
- [Dokumentasi Keras](https://keras.io/getting-started/sequential-model-guide/).
- [Dokumentasi LSTM](https://www.tensorflow.org/api_docs/python/tf/keras/layers/LSTM).
- [*Working with RNNs*](https://keras.io/guides/working_with_rnns/) oleh Scott Zhu dan Francois Chollet.

### Contoh kode: Regresi deret waktu univariat: memprediksi S&P 500

Notebook [*univariate_time_series_regression*](01_univariate_time_series_regression.ipynb) mendemonstrasikan cara membentuk data ke dalam format yang diperlukan dan cara meramalkan nilai indeks S&P 500 menggunakan Jaringan Saraf Rekuren.

### Contoh kode: Stacked LSTM untuk memprediksi pergerakan harga saham mingguan dan imbal hasil

Kita sekarang akan membangun model yang sedikit lebih dalam dengan menumpuk (*stacking*) dua lapisan LSTM menggunakan data harga saham Quandl. Selain itu, kita akan menyertakan fitur yang bersifat tidak sekuensial, yaitu variabel indikator yang mengidentifikasi *ticker* dan periode waktu seperti bulan dan tahun.
- Lihat notebook [*stacked_lstm_with_feature_embeddings*](02_stacked_lstm_with_feature_embeddings.ipynb) untuk detail implementasi.

### Contoh kode: Memprediksi imbal hasil alih-alih pergerakan harga terarah

Notebook [*stacked_lstm_with_feature_embeddings_regression*](03_stacked_lstm_with_feature_embeddings_regression.ipynb) mengilustrasikan cara menyesuaikan model untuk tugas regresi memprediksi imbal hasil daripada perubahan harga biner.

### Contoh kode: Regresi deret waktu multivariat untuk data makro

Sejauh ini, kita telah membatasi upaya pemodelan kita pada deret waktu tunggal. RNN secara alami cocok untuk deret waktu multivariat dan mewakili alternatif non-linear untuk model *Vector Autoregressive* (VAR) yang kita bahas di [Bab 9, Model Deret Waktu](../09_time_series_models).

Notebook [*multivariate_timeseries*](04_multivariate_timeseries.ipynb) mendemonstrasikan penerapan RNN untuk pemodelan dan peramalan beberapa deret waktu menggunakan kumpulan data yang sama dengan yang kita gunakan untuk [contoh VAR](../09_time_series_models/04_vector_autoregressive_model.ipynb), yaitu data bulanan tentang sentimen konsumen, dan produksi industri dari layanan FRED Federal Reserve.

## RNN untuk data teks: analisis sentimen dan prediksi imbal hasil

### Contoh kode: LSTM dengan custom word embeddings untuk klasifikasi sentimen

RNN umumnya diterapkan pada berbagai tugas pemrosesan bahasa alami. Kita telah menemui analisis sentimen menggunakan data teks di bagian ketiga dari [buku ini](https://www.amazon.com/Machine-Learning-Algorithmic-Trading-alternative/dp/1839217715?pf_rd_r=VMKJPZC4N36TTZZCWATP&pf_rd_p=c5b6893a-24f2-4a59-9d4b-aff5065c90ec&pd_rd_r=8f331266-0d21-4c76-a3eb-d2e61d23bb31&pd_rd_w=kVGNF&pd_rd_wg=LYLKH&ref_=pd_gw_ci_mcx_mr_hp_d).

Contoh ini menunjukkan cara mempelajari vektor *embedding* kustom sambil melatih RNN pada tugas klasifikasi. Ini berbeda dari model `word2vec` yang mempelajari vektor sambil mengoptimalkan prediksi token tetangga, menghasilkan kemampuan mereka untuk menangkap hubungan semantik tertentu antar kata (lihat Bab 16). Mempelajari vektor kata dengan tujuan memprediksi sentimen menyiratkan bahwa *embeddings* akan mencerminkan bagaimana sebuah token berhubungan dengan hasil yang diatribusikan kepadanya.

Notebook [*sentiment_analysis_imdb*](05_sentiment_analysis_imdb.ipynb) mengilustrasikan cara menerapkan model RNN pada data teks untuk mendeteksi sentimen positif atau negatif (yang dapat dengan mudah diperluas ke skala sentimen yang lebih halus). Kita akan menggunakan *word embeddings* untuk merepresentasikan token dalam dokumen. Kita telah membahas *word embeddings* di [Bab 15, Word Embeddings](../15_word_embeddings). Mereka adalah teknik yang sangat baik untuk mengubah teks menjadi representasi vektor kontinu sedemikian rupa sehingga lokasi relatif kata dalam ruang laten menyandikan aspek semantik yang berguna berdasarkan penggunaan kata dalam konteks.

### Contoh kode: Analisis sentimen dengan vektor kata pra-pelatihan

Dalam [Bab 15, Word Embeddings](../15_word_embeddings), kita menunjukkan cara mempelajari *word embeddings* spesifik ranah. `Word2vec`, dan algoritma pembelajaran terkait, menghasilkan vektor kata berkualitas tinggi, tetapi membutuhkan kumpulan data yang besar. Oleh karena itu, umum bagi kelompok riset untuk berbagi vektor kata yang dilatih pada kumpulan data besar, mirip dengan bobot untuk model *Deep Learning* pra-pelatihan yang kita temui di bagian pembelajaran transfer di [bab sebelumnya](../17_convolutional_neural_nets).

Notebook [*sentiment_analysis_pretrained_embeddings*](06_sentiment_analysis_pretrained_embeddings.ipynb) mengilustrasikan cara menggunakan *Global Vectors for Word Representation* (GloVe) pra-pelatihan yang disediakan oleh kelompok Stanford NLP dengan kumpulan data ulasan IMDB.

- [*Large Movie Review Dataset*](http://ai.stanford.edu/~amaas/data/sentiment/), Stanford AI Group.
- [*GloVe: Global Vectors for Word Representation*](https://nlp.stanford.edu/projects/glove/), Stanford NLP.

### Contoh kode: Pengarsipan SEC untuk RNN GRU dua arah guna memprediksi imbal hasil mingguan

Dalam Bab 16, kita membahas perbedaan penting antara ulasan produk dan data teks keuangan. Meskipun ulasan produk berguna untuk mengilustrasikan alur kerja penting, di bagian ini, kita akan menangani dokumen keuangan yang lebih menantang tetapi juga lebih relevan.

Lebih spesifik lagi, kita akan menggunakan data pengarsipan SEC yang diperkenalkan di [Bab 16](../16_word_embeddings) untuk mempelajari *word embeddings* yang disesuaikan untuk memprediksi imbal hasil dari *ticker* yang terkait dengan pengungkapan dari sebelum publikasi hingga satu minggu setelahnya.

Notebook [*sec_filings_return_prediction*](07_sec_filings_return_prediction.ipynb) berisi contoh kode untuk aplikasi ini.

Lihat notebook [*sec_preprocessing*](../16_word_embeddings/06_sec_preprocessing.ipynb) di Bab 16 dan instruksi di folder data di GitHub tentang cara mendapatkan data.
