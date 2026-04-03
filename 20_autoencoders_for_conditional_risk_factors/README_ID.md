# Autoencoders untuk Faktor Risiko Bersyarat dan Penetapan Harga Aset

Bab ini menunjukkan bagaimana *Unsupervised Learning* dapat memanfaatkan *Deep Learning* untuk trading. Lebih spesifik lagi, kita akan membahas *autoencoders* yang telah ada selama beberapa dekade tetapi baru-baru ini menarik minat baru.

*Autoencoder* adalah jaringan saraf yang dilatih untuk mereproduksi input sambil mempelajari representasi baru dari data, yang disandikan oleh parameter lapisan tersembunyi.
*Autoencoders* telah lama digunakan untuk pengurangan dimensi non-linear dan pembelajaran manifold (lihat [Bab 13](../13_unsupervised_learning)).
Berbagai desain memanfaatkan arsitektur jaringan maju (*feedforward*), konvolusional, dan rekuren yang kita bahas dalam tiga bab terakhir.

Kita juga akan melihat bagaimana *autoencoders* dapat mendukung strategi trading dengan membangun jaringan saraf dalam yang menggunakan [*autoencoder* untuk mengekstrak faktor risiko](https://www.aqr.com/Insights/Research/Working-Paper/Autoencoder-Asset-Pricing-Models) dan memprediksi imbal hasil ekuitas, yang dikondisikan pada berbagai atribut ekuitas (Gu, Kelly, dan Xiu 2020).

## Konten

1. [*Autoencoders* untuk ekstraksi fitur non-linear](#autoencoders-for-nonlinear-feature-extraction)
    * [Contoh kode: Menggeneralisasi PCA dengan pengurangan dimensi non-linear](#code-example-generalizing-pca-with-nonlinear-dimensionality-reduction)
    * [Contoh kode: convolutional autoencoders untuk mengompresi dan menghilangkan derau (denoise) pada gambar](#code-example-convolutional-autoencoders-to-compress-and-denoise-images)
    * [Seq2seq autoencoders untuk mengekstrak fitur deret waktu bagi trading](#seq2seq-autoencoders-to-extract-time-series-features-for-trading)
    * [Contoh kode: Variational autoencoders - mempelajari cara menghasilkan data input](#code-example-variational-autoencoders---learning-how-to-generate-the-input-data)
2. [Contoh kode: Autoencoder bersyarat untuk ramalan imbal hasil dan trading](#code-example-a-conditional-autoencoder-for-return-forecasts-and-trading)
    * [Membuat kumpulan data baru dengan harga saham dan informasi metadata](#creating-a-new-dataset-with-stock-price-and-metadata-information)
    * [Menghitung karakteristik aset prediktif](#computing-predictive-asset-characteristics)
    * [Membuat dan melatih arsitektur conditional autoencoder](#creating-and-training-the-conditional-autoencoder-architecture)
    * [Mengevaluasi hasil](#evaluating-the-results)

## Autoencoders untuk ekstraksi fitur non-linear

Dalam Bab 17, [*Deep Learning untuk Trading*](../17_deep_learning), kita melihat bagaimana jaringan saraf berhasil pada *Supervised Learning* dengan mengekstrak representasi fitur hierarkis yang berguna untuk tugas yang diberikan. Jaringan saraf konvolusional, misalnya, mempelajari dan mensintesis pola yang semakin kompleks dari data seperti kisi, misalnya, untuk mengidentifikasi atau mendeteksi objek dalam gambar atau untuk mengklasifikasikan deret waktu.
*Autoencoder*, sebaliknya, adalah jaringan saraf yang dirancang khusus untuk mempelajari representasi baru yang menyandikan input dengan cara yang membantu menyelesaikan tugas lain. Untuk tujuan ini, pelatihan memaksa jaringan untuk mereproduksi input. Karena *autoencoders* biasanya menggunakan data yang sama sebagai input dan output, mereka juga dianggap sebagai contoh dari pembelajaran mandiri (*self-supervised learning*).
Dalam prosesnya, parameter lapisan tersembunyi h menjadi kode yang mewakili input, mirip dengan model `word2vec` yang dibahas di [Bab 16](../16_word_embeddings).

Untuk tinjauan yang baik, lihat Bab 14 dalam *Deep Learning*:
- [*Autoencoders*](http://www.deeplearningbook.org/contents/autoencoders.html), Ian Goodfellow, Yoshua Bengio dan Aaron Courville, Deep Learning Book, MIT Press 2016.

Antarmuka Keras dari TensorFlow membuatnya cukup mudah untuk membangun berbagai jenis *autoencoders* dan contoh-contoh berikut diadaptasi dari tutorial Keras.

- [*Building Autoencoders in Keras*](https://blog.keras.io/building-autoencoders-in-keras.html).

### Contoh kode: Menggeneralisasi PCA dengan pengurangan dimensi non-linear

Kasus penggunaan tradisional mencakup pengurangan dimensi, yang dicapai dengan membatasi ukuran lapisan tersembunyi sehingga melakukan kompresi yang merugi (*lossy compression*). *Autoencoder* semacam itu disebut *undercomplete* dan tujuannya adalah memaksanya untuk mempelajari properti paling menonjol dari data dengan meminimalkan fungsi kerugian. Selain arsitektur *feedforward*, *autoencoders* juga dapat menggunakan lapisan konvolusional untuk mempelajari representasi fitur hierarkis.

Notebook [*deep_autoencoders*](01_deep_autoencoders.ipynb) mengilustrasikan cara mengimplementasikan beberapa model *autoencoder* menggunakan TensorFlow, termasuk *autoencoders* menggunakan jaringan maju dalam dan kendala kelangkaan (*sparsity constraints*).

### Contoh kode: convolutional autoencoders untuk mengompresi dan menghilangkan derau (denoise) pada gambar

Seperti yang dibahas di Bab 18, [CNN: Deret Waktu sebagai Gambar dan Klasifikasi Gambar Satelit](../18_convolutional_neural_nets), arsitektur *feedforward* yang terhubung penuh tidak cocok untuk menangkap korelasi lokal yang khas pada data dengan struktur seperti kisi. Sebaliknya, *autoencoders* juga dapat menggunakan lapisan konvolusional untuk mempelajari representasi fitur hierarkis. *Convolutional autoencoders* memanfaatkan konvolusi dan pembagian parameter untuk mempelajari pola dan fitur hierarkis terlepas dari lokasi, translasi, atau perubahan ukurannya.

Notebook [*convolutional_denoising_autoencoders*](02_convolutional_denoising_autoencoders.ipynb) berlanjut untuk mendemonstrasikan cara mengimplementasikan *convolutional* dan *denoising autoencoders* untuk memulihkan input gambar yang rusak.

### Seq2seq autoencoders untuk mengekstrak fitur deret waktu bagi trading

*Sequence-to-sequence autoencoders* didasarkan pada komponen RNN, seperti *Long Short-Term Memory* (LSTM) atau *Gated Recurrent Units* (GRUs). Mereka mempelajari representasi terkompresi dari data sekuensial dan telah diterapkan pada data video, teks, audio, dan deret waktu.

- [*A ten-minute introduction to sequence-to-sequence learning in Keras*](https://blog.keras.io/a-ten-minute-introduction-to-sequence-to-sequence-learning-in-keras.html), Francois Chollet, September 2017.
- [*Unsupervised Learning of Video Representations using LSTMs*](https://arxiv.org/abs/1502.04681), Nitish Srivastava, Elman Mansimov, Ruslan Salakhutdinov, 2016.
- [*Gradient Trader Part 1: The Surprising Usefulness of Autoencoders*](https://rickyhan.com/jekyll/update/2017/09/14/autoencoders.html).
- [*Deep Learning Financial Market Data*](http://wp.doc.ic.ac.uk/hipeds/wp-content/uploads/sites/78/2017/01/Steven_Hutt_Deep_Networks_Financial.pdf).
    - Motivasi: Regulator mengidentifikasi pola aktivitas perdagangan yang dilarang yang merugikan pasar yang tertib. Bursa Keuangan bertanggung jawab untuk memelihara pasar yang tertib. (misalnya *Flash Crash*).
    - Tantangan: Mengidentifikasi pola perdagangan yang dilarang dengan cepat dan efisien.
    - **Tujuan**: Membangun fungsi pencarian pola perdagangan menggunakan *Deep Learning*. Diberikan sampel pola perdagangan, identifikasi pola serupa dalam data LOB historis.

### Contoh kode: Variational autoencoders - mempelajari cara menghasilkan data input

*Variational Autoencoders* (VAE) adalah perkembangan yang lebih baru yang berfokus pada pemodelan generatif. Lebih spesifik lagi, VAE dirancang untuk mempelajari model variabel laten untuk data input. Perhatikan bahwa kita menemui variabel laten di Bab 14, Pemodelan Topik.

Oleh karena itu, VAE tidak membiarkan jaringan mempelajari fungsi sembarang selama ia mereproduksi input dengan setia. Sebaliknya, mereka bertujuan untuk mempelajari parameter distribusi probabilitas yang menghasilkan data input. Dengan kata lain, VAE adalah model generatif karena, jika berhasil, Anda dapat menghasilkan titik data baru dengan mengambil sampel dari distribusi yang dipelajari oleh VAE.

Notebook [*variational_autoencoder*](03_variational_autoencoder.ipynb) menunjukkan cara membangun *Variational Autoencoder* menggunakan Keras.

- [*Auto-encoding variational bayes*](https://arxiv.org/abs/1312.6114), Diederik P Kingma, Max Welling, 2014.
- [Tutorial: Apa itu *variational autoencoder*?](https://jaan.io/what-is-variational-autoencoder-vae-tutorial/).
- [*Variational Autoencoder / Deep Latent Gaussian Model in tensorflow and pytorch*](https://github.com/altosaar/variational-autoencoder).

## Contoh kode: Autoencoder bersyarat untuk ramalan imbal hasil dan trading

Penelitian terbaru oleh [Gu, Kelly, dan Xiu](https://www.aqr.com/Insights/Research/Working-Paper/Autoencoder-Asset-Pricing-Models) mengembangkan model penetapan harga aset berdasarkan eksposur sekuritas terhadap faktor risiko. Ini dibangun di atas konsep faktor risiko berbasis data yang kita bahas di Bab 13 saat memperkenalkan PCA serta model faktor risiko yang dibahas di Bab 4, Rekayasa Fitur Keuangan: Cara Meneliti Alpha Factors.
Para penulis bertujuan untuk menunjukkan bahwa karakteristik aset yang digunakan oleh model faktor untuk menangkap pendorong sistematis 'anomali' hanyalah proksi untuk eksposur yang bervariasi waktu terhadap faktor risiko yang tidak dapat diukur secara langsung.
Dalam konteks ini, anomali adalah imbal hasil yang melebihi yang dijelaskan oleh eksposur terhadap risiko pasar agregat (lihat pembahasan model penetapan harga aset modal di [Bab 5](../05_strategy_evaluation)).

### Membuat kumpulan data baru dengan harga saham dan informasi metadata

Implementasi referensi menggunakan harga saham dan data karakteristik perusahaan untuk lebih dari 30.000 ekuitas AS dari *Center for Research in Security Prices* (CRSP) dari 1957-2016 pada frekuensi bulanan. Ia menghitung 94 metrik yang mencakup berbagai atribut aset yang disarankan sebagai prediktif terhadap imbal hasil dalam penelitian akademik sebelumnya dan terdaftar di Green, Hand, dan Zhang (2017), yang berupaya memverifikasi klaim ini.
Karena kita tidak memiliki akses ke data CRSP yang berkualitas tinggi namun mahal, kita memanfaatkan `yfinance` (lihat Bab 2, [Data Pasar dan Fundamental: Sumber dan Teknik](../02_market_and_fundamental_data)) untuk mengunduh harga dan metadata dari Yahoo Finance. Ada sisi negatif dalam memilih data gratis, termasuk:
- kurangnya kontrol kualitas terkait penyesuaian,
- bias sintasan (*survivorship bias*) karena kita tidak bisa mendapatkan data untuk saham yang tidak lagi terdaftar, dan
- cakupan yang lebih kecil baik dalam hal jumlah ekuitas maupun panjang sejarahnya.

Notebook [*build_us_stock_dataset*](04_build_us_stock_dataset.ipynb) berisi contoh kode yang relevan untuk bagian ini.

### Menghitung karakteristik aset prediktif

Para penulis menguji 94 atribut aset dan mengidentifikasi 20 metrik paling berpengaruh sambil menegaskan bahwa pentingnya fitur turun dengan cepat setelah itu. 20 karakteristik saham teratas jatuh ke dalam tiga kategori, yaitu:
- Tren harga, termasuk momentum (industri), pembalikan (*reversal*) jangka pendek dan panjang, atau imbal hasil maksimum baru-baru ini.
- Likuiditas seperti *turnover*, volume dolar, atau kapitalisasi pasar.
- Ukuran risiko, misalnya, volatilitas imbal hasil total dan idiosinkratik atau beta pasar.

Dari 20 metrik ini, kita membatasi analisis pada 16 metrik di mana kita memiliki atau dapat memperkirakan masukan yang relevan. Notebook [*conditional_autoencoder_for_trading_data*](05_conditional_autoencoder_for_trading_data.ipynb) mendemonstrasikan cara menghitung metrik yang relevan.

### Membuat dan melatih arsitektur conditional autoencoder

*Conditional autoencoder* yang diusulkan oleh para penulis memungkinkan distribusi imbal hasil yang bervariasi waktu yang memperhitungkan perubahan karakteristik aset.
Untuk tujuan ini, mereka memperluas arsitektur *autoencoder* standar yang kita bahas di bagian pertama bab ini untuk memungkinkan fitur membentuk penyandian.

Notebook [*conditional_autoencoder_for_asset_pricing_model*](06_conditional_autoencoder_for_asset_pricing_model.ipynb) mendemonstrasikan cara membuat dan melatih arsitektur ini.

### Mengevaluasi hasil

Notebook [*alphalens_analysis*](07_alphalens_analysis.ipynb) mengukur kinerja keuangan dari prediksi model.
