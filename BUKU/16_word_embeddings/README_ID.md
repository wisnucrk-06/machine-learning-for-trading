# Word Embeddings untuk Earnings Calls dan Pengarsipan SEC

Bab ini memperkenalkan penggunaan jaringan saraf (*neural networks*) untuk mempelajari representasi vektor dari unit semantik individu seperti kata atau paragraf. Vektor-vektor ini padat (*dense*) daripada jarang (*sparse*) seperti pada model *bag-of-words* dan memiliki beberapa ratus entri bernilai riil daripada puluhan ribu entri biner atau diskrit. Mereka disebut *embeddings* karena mereka menetapkan lokasi untuk setiap unit semantik dalam ruang vektor kontinu.

*Embeddings* dihasilkan dari pelatihan model untuk menghubungkan token dengan konteksnya dengan keuntungan bahwa penggunaan yang serupa menyiratkan vektor yang serupa. Akibatnya, *embeddings* menyandikan aspek semantik seperti hubungan antar kata melalui lokasi relatif mereka. Mereka adalah fitur yang kuat untuk digunakan dalam model *Deep Learning* yang akan kita perkenalkan di bab-bab berikutnya.

## Konten

1. [Bagaimana Word Embeddings menyandikan Semantik](#how-word-embeddings-encode-semantics)
    * [Bagaimana model bahasa saraf mempelajari penggunaan dalam konteks](#how-neural-language-models-learn-usage-in-context)
    * [Model word2vec: embeddings kata dan frasa yang skalabel](#the-word2vec-model-scalable-word-and-phrase-embeddings)
    * [Mengevaluasi embeddings: aritmatika vektor dan analogi](#evaluating-embeddings-vector-arithmetic-and-analogies)
2. [Contoh kode: Bekerja dengan model embedding](#code-example-working-with-embedding-models)
    * [Bekerja dengan Global Vectors for Word Representation (GloVe)](#working-with-global-vectors-for-word-representation-glove)
    * [Mengevaluasi embeddings menggunakan analogi](#evaluating-embeddings-using-analogies)
3. [Contoh kode: melatih embeddings spesifik ranah menggunakan berita keuangan](#code-example-training-domain-specific-embeddings-using-financial-news)
    * [Pemrosesan awal berita keuangan: deteksi kalimat dan n-grams](#preprocessing-financial-news-sentence-detection-and-n-grams)
    * [Arsitektur Skip-gram di TensorFlow 2 dan visualisasi dengan TensorBoard](#skip-gram-architecture-in-tensorflow-2-and-visualization-with-tensorboard)
    * [Cara melatih embeddings lebih cepat dengan Gensim](#how-to-train-embeddings-faster-with-gensim)
4. [Contoh Kode: Vektor kata dari Pengarsipan SEC menggunakan gensim](#code-example-word-vectors-from-sec-filings-using-gensim)
    * [Pemrosesan awal: pemilihan konten, deteksi kalimat, dan n-grams](#preprocessing-content-selection-sentence-detection-and-n-grams)
    * [Pelatihan dan evaluasi model](#model-training-and-evaluation)
5. [Contoh kode: Analisis sentimen dengan Doc2Vec](#code-example-sentiment-analysis-with-doc2vec)
6. [Cakrawala Baru: Atensi, Transformer, dan Pra-pelatihan](#new-frontiers-attention-transformers-and-pretraining)
    * [*Attention is all you need*: mentransformasikan pembangkitan bahasa alami](#attention-is-all-you-need-transforming-natural-language-generation)
    * [BERT: Menuju model bahasa pra-pelatihan yang lebih universal](#bert-towards-a-more-universal-pretrained-language-model)
    * [Menggunakan model mutakhir pra-pelatihan](#using-pretrained-state-of-the-art-models)
7. [Sumber Daya Tambahan](#additional-resources)

## Bagaimana Word Embeddings menyandikan Semantik

*Word embeddings* merepresentasikan token sebagai vektor berdimensi lebih rendah sehingga lokasi relatif mereka mencerminkan hubungan mereka dalam hal bagaimana mereka digunakan dalam konteks. Mereka mewujudkan hipotesis distribusional dari linguistik yang mengklaim bahwa kata-kata paling baik ditentukan oleh kata-kata di sekitarnya.

Vektor kata mampu menangkap banyak aspek semantik; tidak hanya sinonim yang berdekatan satu sama lain, tetapi kata-kata dapat memiliki beberapa tingkat kesamaan, misalnya kata *‘driver’* bisa serupa dengan *‘motorist’* atau dengan *‘factor’*. Selain itu, *embeddings* mencerminkan hubungan di antara pasangan kata seperti analogi (Tokyo bagi Jepang seperti halnya Paris bagi Prancis, atau *went* bagi *go* seperti halnya *saw* bagi *see*).

### Bagaimana model bahasa saraf mempelajari penggunaan dalam konteks

*Word embeddings* dihasilkan dari pelatihan jaringan saraf dangkal untuk memprediksi sebuah kata mendapi konteksnya. Sementara model bahasa tradisional mendefinisikan konteks sebagai kata-kata yang mendahului target, model *word embedding* menggunakan kata-kata yang terkandung dalam jendela simetris yang mengelilingi target.

Sebaliknya, model *bag-of-words* menggunakan seluruh dokumen sebagai konteks dan menggunakan hitungan (berbobot) untuk menangkap kemunculan bersama kata-kata daripada vektor prediktif.

### Model word2vec: embeddings kata dan frasa yang skalabel

Model `word2vec` adalah jaringan saraf dua lapis yang mengambil korpus teks sebagai masukan dan mengeluarkan sekumpulan vektor *embedding* untuk kata-kata dalam korpus tersebut. Ada dua arsitektur berbeda untuk mempelajari vektor kata secara efisien menggunakan jaringan saraf dangkal.
- Model **continuous-bag-of-words** (CBOW) memprediksi kata target menggunakan rata-rata vektor kata konteks sebagai masukan sehingga urutan mereka tidak menjadi masalah. CBOW berlatih lebih cepat dan cenderung sedikit lebih akurat untuk istilah yang sering muncul, tetapi kurang memperhatikan kata-kata yang jarang muncul.
- Model **skip-gram** (SG), sebaliknya, menggunakan kata target untuk memprediksi kata-kata yang diambil sampelnya dari konteks. Ini bekerja dengan baik dengan kumpulan data kecil dan menemukan representasi yang baik bahkan untuk kata atau frasa langka.

### Mengevaluasi embeddings: aritmatika vektor dan analogi

Dimensi vektor kata dan frasa tidak memiliki makna eksplisit. Namun, *embeddings* menyandikan penggunaan serupa sebagai kedekatan dalam ruang laten dengan cara yang terbawa ke hubungan semantik. Hal ini menghasilkan properti menarik bahwa analogi dapat diekspresikan dengan menambah dan mengurangi vektor kata.

Sama seperti kata-kata yang dapat digunakan dalam konteks yang berbeda, mereka dapat dikaitkan dengan kata lain dengan cara yang berbeda, dan hubungan ini sesuai dengan arah yang berbeda dalam ruang laten. Dengan demikian, ada beberapa jenis analogi yang harus dicerminkan oleh *embeddings* jika data pelatihan memungkinkan.

Penulis `word2vec` menyediakan daftar beberapa ribu hubungan yang mencakup aspek geografi, tata bahasa dan sintaksis, serta hubungan keluarga untuk mengevaluasi kualitas vektor *embedding* (lihat direktori [analogies](data/analogies)).

## Contoh kode: Bekerja dengan model embedding

Mirip dengan teknik *Unsupervised Learning* lainnya, tujuan mempelajari vektor *embedding* adalah untuk menghasilkan fitur untuk tugas lain seperti klasifikasi teks atau analisis sentimen.
Ada beberapa opsi untuk mendapatkan vektor *embedding* untuk korpus dokumen tertentu:
- Gunakan *embeddings* yang dipelajari dari korpus besar generik seperti Wikipedia atau Google News.
- Latih model Anda sendiri menggunakan dokumen yang mencerminkan ranah minat.

### Bekerja dengan Global Vectors for Word Representation (GloVe)

`GloVe` adalah algoritma *Unsupervised* yang dikembangkan di laboratorium NLP Stanford yang mempelajari representasi vektor untuk kata-kata dari statistik kemunculan bersama kata-kata global yang diagregasi (lihat referensi). Vektor yang dilatih sebelumnya pada sumber berskala web berikut tersedia:
- *Common Crawl* dengan 42 miliar atau 840 miliar token dan kosakata 1,9 juta atau 2,2 juta token.
- Wikipedia 2014 + Gigaword 5 dengan 6 miliar token dan kosakata 400 ribu token.
- Twitter menggunakan 2 miliar tweet, 27 miliar token dan kosakata 1,2 juta token.

Tabel berikut menunjukkan akurasi pada tes semantik `word2vec` yang dicapai oleh vektor `GloVE` yang dilatih pada Wikipedia:

| Kategori | Sampel | Akurasi | Kategori | Sampel | Akurasi |
|--------------------------|---------|----------|-----------------------|---------|----------|
| capital-common-countries | 506 | 94,86% | comparative | 1332 | 88,21% |
| capital-world | 8372 | 96,46% | superlative | 1056 | 74,62% |
| city-in-state | 4242 | 60,00% | present-participle | 1056 | 69,98% |
| currency | 752 | 17,42% | nationality-adjective | 1640 | 92,50% |
| family | 506 | 88,14% | past-tense | 1560 | 61,15% |
| adjective-to-adverb | 992 | 22,58% | plural | 1332 | 78,08% |
| opposite | 756 | 28,57% | plural-verbs | 870 | 58,51% |

Ada beberapa sumber untuk *word embeddings* yang telah dilatih sebelumnya. Opsi populer termasuk `GloVE` dari Stanford dan vektor bawaan `spaCy`.
- Notebook [*using_trained_vectors*](01_using_trained_vectors.ipynb) mengilustrasikan cara bekerja dengan vektor yang telah dilatih sebelumnya.

### Mengevaluasi embeddings menggunakan analogi

Notebook [*evaluating_embeddings*](02_evaluating_embeddings.ipynb) mendemonstrasikan cara menguji kualitas vektor kata menggunakan analogi dan hubungan semantik lainnya di antara kata-kata.

## Contoh kode: melatih embeddings spesifik ranah menggunakan berita keuangan

Banyak tugas memerlukan *embeddings* dari kosakata khusus ranah yang mungkin tidak dapat ditangkap oleh model yang dilatih sebelumnya pada korpus generik. Model `word2vec` standar tidak dapat menetapkan vektor ke kata-kata di luar kosakata (*out-of-vocabulary*) dan sebaliknya menggunakan vektor default yang mengurangi nilai prediktifnya.

Sebagai contoh, ketika bekerja dengan dokumen khusus industri, kosakata atau penggunaannya dapat berubah seiring waktu saat teknologi atau produk baru muncul. Akibatnya, *embeddings* perlu berkembang juga. Selain itu, dokumen seperti rilis pendapatan perusahaan menggunakan bahasa bernuansa yang kemungkinan tidak tercermin dengan baik oleh vektor `GloVe` yang dilatih sebelumnya pada artikel Wikipedia.

Lihat direktori [data](../data) untuk instruksi tentang sumber kumpulan data berita keuangan.

### Pemrosesan awal berita keuangan: deteksi kalimat dan n-grams

Notebook [*financial_news_preprocessing*](03_financial_news_preprocessing.ipynb) mendemonstrasikan cara menyiapkan data sumber untuk model kita.

### Arsitektur Skip-gram di TensorFlow 2 dan visualisasi dengan TensorBoard

Notebook [*financial_news_word2vec_tensorflow*](04_financial_news_word2vec_tensorflow.ipynb) mengilustrasikan cara membangun model `word2vec` menggunakan antarmuka Keras dari TensorFlow 2 yang akan kita perkenalkan jauh lebih terperinci di bab berikutnya.

### Cara melatih embeddings lebih cepat dengan Gensim

Implementasi TensorFlow sangat transparan dalam hal arsitekturnya, tetapi tidak terlalu cepat. Pustaka pemrosesan bahasa alami (NLP) `gensim` yang juga kita gunakan untuk pemodelan topik di bab terakhir, menawarkan kinerja yang lebih baik dan lebih menyerupai implementasi `word2vec` berbasis C yang disediakan oleh penulis aslinya.

Notebook [*financial_news_word2vec_gensim*](05_financial_news_word2vec_gensim.ipynb) menunjukkan cara mempelajari vektor kata secara lebih efisien.

## Contoh Kode: Vektor kata dari Pengarsipan SEC menggunakan gensim

Dalam bagian ini, kita akan mempelajari vektor kata dan frasa dari pengarsipan tahunan SEC menggunakan `gensim` untuk mengilustrasikan nilai potensial *word embeddings* untuk *Algorithmic Trading*. Di bagian-bagian berikut, kita akan menggabungkan vektor-vektor ini sebagai fitur dengan imbal hasil harga untuk melatih jaringan saraf guna memprediksi harga ekuitas dari konten pengarsipan sekuritas.

Secara khusus, kita menggunakan kumpulan data yang berisi lebih dari 22.000 laporan tahunan 10-K dari periode 2013-2016 yang diajukan oleh perusahaan yang terdaftar dan berisi informasi keuangan serta komentar manajemen (lihat Bab 3 tentang [Data Alternatif](../03_alternative_data)). Untuk sekitar setengah dari 11 ribu pengarsipan perusahaan yang kita miliki harga sahamnya untuk melabeli data guna pemodelan prediktif (lihat referensi tentang sumber data dan notebook di folder [sec-filings](sec-filings) untuk detailnya).

- [*2013-2016 Cleaned/Parsed 10-K Filings with the SEC*](https://data.world/jumpyaf/2013-2016-cleaned-parsed-10-k-filings-with-the-sec).
- [*Stock Market Predictions with Natural Language Deep Learning*](https://www.microsoft.com/developerblog/2017/12/04/predicting-stock-performance-deep-learning/).

### Pemrosesan awal: pemilihan konten, deteksi kalimat, dan n-grams

Notebook [*sec_preprocessing*](06_sec_preprocessing.ipynb) menunjukkan cara mengurai dan melakukan tokenisasi teks menggunakan `spaCy`, mirip dengan pendekatan di Bab 14, [Data Teks untuk Trading: Analisis Sentimen](../14_working_with_text_data).

### Pelatihan dan evaluasi model

Notebook [*sec_word2vec*](07_sec_word2vec.ipynb) menggunakan implementasi `word2vec` dari `gensim` dengan arsitektur *skip-gram* untuk mempelajari vektor kata bagi kumpulan data pengarsipan SEC.

## Contoh kode: Analisis sentimen dengan Doc2Vec

Klasifikasi teks memerlukan penggabungan beberapa *word embeddings*. Pendekatan yang umum adalah merata-ratakan vektor *embedding* untuk setiap kata dalam dokumen. Ini menggunakan informasi dari semua *embeddings* dan secara efektif menggunakan penambahan vektor untuk sampai pada titik lokasi yang berbeda dalam ruang *embedding*. Namun, informasi relevan tentang urutan kata hilang.

Sebaliknya, generasi mutakhir *embeddings* untuk potongan teks seperti paragraf atau ulasan produk adalah dengan menggunakan model `doc2vec`. Model ini dikembangkan oleh penulis `word2vec` sesaat setelah memublikasikan kontribusi asli mereka. Serupa dengan `word2vec`, ada juga dua jenis `doc2vec`:
- Model *distributed bag of words* (DBOW) sesuai dengan model `word2vec` CBOW. Vektor dokumen dihasilkan dari pelatihan jaringan pada tugas sintetis memprediksi kata target berdasarkan vektor kata konteks dan vektor dokumen itu sendiri.
- Model *distributed memory* (DM) sesuai dengan arsitektur `word2vec` *skip-gram*. Vektor dokumen dihasilkan dari pelatihan jaringan saraf untuk memprediksi kata target menggunakan vektor dokumen penuh.

Notebook [*doc2vec_yelp_sentiment*](08_doc2vec_yelp_sentiment.ipynb) menerapkan `doc2vec` pada sampel acak 1 juta ulasan Yelp dengan penilaian bintang terkaitnya.

## Cakrawala Baru: Atensi, Transformer, dan Pra-pelatihan

Vektor `word2vec` dan `GloVe` menangkap lebih banyak informasi semantik daripada pendekatan *bag-of-words*, tetapi hanya memungkinkan satu representasi panjang tetap untuk setiap token yang tidak membedakan antara penggunaan khusus konteks. Untuk mengatasi masalah yang belum terpecahkan seperti makna ganda untuk satu kata yang sama, yang disebut polisemi, beberapa model baru telah muncul yang dibangun di atas mekanisme atensi (*attention mechanism*) yang dirancang untuk mempelajari *word embeddings* yang lebih kontekstual ([Vaswani dkk. 2017](https://arxiv.org/abs/1706.03762)). Karakteristik utama dari model-model ini adalah:
- penggunaan model bahasa dua arah (*bidirectional*) yang memproses teks dari kiri-ke-kanan dan kanan-ke-kiri untuk representasi konteks yang lebih kaya, dan
- penggunaan pra-pelatihan semi-diawasi (*semi-supervised pretraining*) pada korpus besar generik untuk mempelajari aspek bahasa universal dalam bentuk *embeddings* dan bobot jaringan yang dapat digunakan dan diselaraskan (*fine-tuned*) untuk tugas-tugas tertentu.

### Attention is all you need: mentransformasikan pembangkitan bahasa alami

Pada tahun 2018, Google merilis model BERT, yang merupakan singkatan dari *Bidirectional Encoder Representations from Transformers* ([Devlin dkk. 2019](https://arxiv.org/abs/1810.04805)). Dalam terobosan besar untuk penelitian NLP, model ini mencapai hasil yang luar biasa pada sebelas tugas pemahaman bahasa alami mulai dari menjawab pertanyaan dan pengenalan entitas bernama hingga parafrase dan analisis sentimen sebagaimana diukur oleh tolok ukur *General Language Understanding Evaluation* (GLUE).

- [*The Annotated Transformer*](http://nlp.seas.harvard.edu/2018/04/03/attention.html).
- [*Visualizing A Neural Machine Translation Model (Mechanics of Seq2seq Models With Attention)*](https://jalammar.github.io/visualizing-neural-machine-translation-mechanics-of-seq2seq-models-with-attention/).

### BERT: Menuju model bahasa pra-pelatihan yang lebih universal

Model BERT dibangun di atas dua ide utama, yaitu arsitektur *transformer* yang dijelaskan di bagian sebelumnya dan pra-pelatihan tanpa pengawasan sehingga tidak perlu dilatih dari nol untuk setiap tugas baru; melainkan, bobotnya diselaraskan (*fine-tuned*).
- BERT membawa mekanisme atensi ke tingkat baru (yang lebih dalam) dengan menggunakan 12 atau 24 lapisan tergantung pada arsitektur, masing-masing dengan 12 atau 16 kepala atensi (*attention heads*), menghasilkan hingga 24 x 16 = 384 mekanisme atensi untuk mempelajari *embeddings* khusus konteks.
- BERT menggunakan pra-pelatihan dua arah tanpa pengawasan untuk mempelajari bobotnya terlebih dahulu pada dua tugas: pemodelan bahasa bermasker (*masked language modeling* - memprediksi kata yang hilang mendapi konteks kiri dan kanan) dan prediksi kalimat berikutnya (*next sentence prediction* - memprediksi apakah satu kalimat mengikuti kalimat lainnya).

- [*The Illustrated BERT, ELMo, and co. (How NLP Cracked Transfer Learning)*](https://jalammar.github.io/illustrated-bert/).
- [*The General Language Understanding Evaluation (GLUE) benchmark*](https://gluebenchmark.com/leaderboard).
- [NLP Keuangan di S&P Global](https://www.youtube.com/watch?v=rdmaR4WRYEM&list=PLBmcuObd5An4UC6jvK_-eSl6jCvP1gwXc&index=9).

### Menggunakan model mutakhir pra-pelatihan

- [*Huggingface Transformers*](https://github.com/huggingface/transformers).
    - `Transformers` (sebelumnya dikenal sebagai `pytorch-transformers` dan `pytorch-pretrained-bert`) menyediakan arsitektur serbaguna mutakhir (BERT, GPT-2, RoBERTa, XLM, DistilBert, XLNet, T5, CTRL...) untuk Pemahaman Bahasa Alami (*Natural Language Understanding* - NLU) dan Pembangkitan Bahasa Alami (*Natural Language Generation* - NLG) dengan lebih dari ribuan model pra-pelatihan dalam 100+ bahasa dan interoperabilitas mendalam antara `PyTorch` & `TensorFlow 2.0`.
- [*spacy-transformers*](https://github.com/explosion/spacy-transformers).
    - Paket ini (sebelumnya `spacy-pytorch-transformers`) menyediakan pipa model `spaCy` yang membungkus paket `transformers` Hugging Face, sehingga Anda dapat menggunakannya di `spaCy`. Hasilnya adalah akses mudah ke arsitektur *transformer* mutakhir, seperti BERT, GPT-2, XLNet, dll.
- [*Allen NLP*](https://allennlp.org/).
    - *Deep learning* untuk NLP: AllenNLP memudahkan perancangan dan evaluasi model *Deep Learning* baru untuk hampir semua masalah NLP, bersama dengan infrastruktur untuk menjalankannya dengan mudah di awan (*cloud*) atau di laptop Anda.
    - Model mutakhir: AllenNLP menyertakan implementasi referensi model berkualitas tinggi untuk masalah NLP inti (misalnya pelabelan peran semantik) dan aplikasi NLP (misalnya implikasi tekstual).
- [*Sentence Transformers: Multilingual Sentence Embeddings using BERT / RoBERTa / XLM-RoBERTa & Co. with PyTorch*].
    - BERT / RoBERTa / XLM-RoBERTa menghasilkan *embeddings* kalimat yang kurang optimal jika digunakan secara langsung. Repositori ini menyelaraskan BERT / RoBERTa / DistilBERT / ALBERT / XLNet dengan struktur jaringan siam (*siamese*) atau triplet untuk menghasilkan *embeddings* kalimat yang bermakna secara semantik yang dapat digunakan dalam skenario tanpa pengawasan: Kemiripan tekstual semantik melalui kesamaan kosinus, pengelompokan, pencarian semantik.

## Sumber Daya Tambahan

- [*GloVe: Global Vectors for Word Representation*](https://github.com/stanfordnlp/GloVe).
- [*Common Crawl Data*](http://commoncrawl.org/the-data/).
- [*word2vec analogy samples*](https://github.com/nicholas-leonard/word2vec/blob/master/questions-words.txt).
- [*spaCy word vectors and semantic similarity*](https://spacy.io/usage/vectors-similarity).
- [*2013-2016 Cleaned/Parsed 10-K Filings with the SEC*](https://data.world/jumpyaf/2013-2016-cleaned-parsed-10-k-filings-with-the-sec).
- [*Stanford Sentiment Tree Bank*](https://nlp.stanford.edu/sentiment/treebank.html).
- [*Word embeddings | TensorFlow Core*](https://www.tensorflow.org/tutorials/text/word_embeddings).
- [*Visualizing Data using the Embedding Projector in TensorBoard*](https://www.tensorflow.org/tensorboard/tensorboard_projector_plugin).
