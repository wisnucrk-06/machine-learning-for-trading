# Pemodelan Topik untuk Earnings Calls dan Berita Keuangan

Bab ini menggunakan *Unsupervised Machine Learning* untuk mengekstrak topik laten dari dokumen. Tema-tema ini dapat menghasilkan wawasan mendalam ke dalam sekumpulan besar dokumen secara otomatis. Mereka sangat berguna untuk memahami tatanan data itu sendiri dan memungkinkan penandaan dokumen yang ringkas karena menggunakan tingkat asosiasi topik dan dokumen.

Model topik memungkinkan ekstraksi fitur teks yang canggih dan dapat diinterpretasikan yang dapat digunakan dalam berbagai cara untuk mengekstrak sinyal trading dari koleksi besar dokumen. Mereka mempercepat peninjauan dokumen, membantu mengidentifikasi dan mengelompokkan dokumen yang serupa, dan dapat dianotasi sebagai dasar untuk pemodelan prediktif. Aplikasinya meliputi identifikasi tema utama dalam pengungkapan perusahaan atau transkrip panggilan pendapatan (*earnings call*), ulasan pelanggan atau kontrak, dianotasi menggunakan, misalnya, analisis sentimen atau pelabelan langsung dengan imbal hasil aset berikutnya. Lebih spesifik lagi, dalam bab ini, kita akan membahas:

## Konten

1. [Mempelajari topik laten: tujuan dan pendekatan](#learning-latent-topics-goals-and-approaches)
2. [Latent semantic indexing (LSI)](#latent-semantic-indexing-lsi)
    * [Contoh kode: cara mengimplementasikan LSI menggunakan scikit-learn](#code-example-how-to-implement-lsi-using-scikit-learn)
3. [Probabilistic Latent Semantic Analysis (pLSA)](#probabilistic-latent-semantic-analysis-plsa)
    * [Contoh kode: cara mengimplementasikan pLSA menggunakan scikit-learn](#code-example-how-to-implement-plsa-using-scikit-learn)
4. [Latent Dirichlet Allocation (LDA)](#latent-dirichlet-allocation-lda)
    * [Contoh kode: distribusi Dirichlet](#code-example-the-dirichlet-distribution)
    * [Cara mengevaluasi topik LDA](#how-to-evaluate-lda-topics)
    * [Contoh kode: cara mengimplementasikan LDA menggunakan scikit-learn](#code-example-how-to-implement-lda-using-scikit-learn)
    * [Cara memvisualisasikan hasil LDA menggunakan pyLDAvis](#how-to-visualize-lda-results-using-pyldavis)
    * [Contoh kode: cara mengimplementasikan LDA menggunakan gensim](#code-example-how-to-implement-lda-using-gensim)
    * [Referensi](#references)
5. [Contoh kode: Memodelkan topik yang dibahas selama panggilan pendapatan (earnings calls)](#code-example-modeling-topics-discussed-during-earnings-calls)
6. [Contoh kode: pemodelan topik dengan artikel berita keuangan](#code-example-topic-modeling-with-financial-news-articles)
7. [Sumber Daya](#resources)
    * [Aplikasi](#applications)
    * [Pustaka Pemodelan Topik](#topic-modeling-libraries)

## Mempelajari topik laten: tujuan dan pendekatan

Upaya awal model topik untuk meningkatkan model ruang vektor (dikembangkan pada pertengahan 1970-an) menerapkan aljabar linear untuk mengurangi dimensi matriks dokumen-istilah. Pendekatan ini mirip dengan algoritma yang kita bahas sebagai analisis komponen utama di bab 12 tentang *Unsupervised Learning*. Meskipun efektif, sulit untuk mengevaluasi hasil model-model ini tanpa adanya model tolok ukur.

Sebagai tanggapan, muncul model probabilistik yang mengasumsikan proses pembangkitan dokumen secara eksplisit dan menyediakan algoritma untuk merekayasa balik proses ini dan memulihkan topik yang mendasarinya.

Tabel di bawah ini menyoroti tonggak sejarah utama dalam evolusi model yang akan kita bahas lebih terperinci di bagian berikut.

| Model | Tahun | Deskripsi |
|-----------------------------------------------|------|---------------------------------------------------------------------------------------------------------------|
| *Latent Semantic Indexing* (LSI) | 1988 | Menangkap hubungan dokumen-istilah semantik dengan mengurangi dimensi ruang kata |
| *Probabilistic Latent Semantic Analysis* (pLSA) | 1999 | Merekayasa balik proses generatif yang mengasumsikan kata menghasilkan topik dan dokumen sebagai campuran topik |
| *Latent Dirichlet Allocation* (LDA) | 2003 | Menambahkan proses generatif untuk dokumen: model Bayesian hierarkis tiga tingkat |

## Latent semantic indexing (LSI)

*Latent Semantic Analysis* bertujuan untuk meningkatkan hasil kueri yang mengabaikan dokumen relevan yang berisi sinonim dari istilah kueri. Tujuannya adalah untuk memodelkan hubungan antara dokumen dan istilah agar dapat memprediksi bahwa suatu istilah harus dikaitkan dengan sebuah dokumen, meskipun, karena variabilitas dalam penggunaan kata, tidak ada asosiasi seperti itu yang diamati.

LSI menggunakan aljabar linear untuk menemukan sejumlah k topik laten dengan mendekomposisi DTM. Lebih spesifik lagi, ia menggunakan *Singular Value Decomposition* (SVD) untuk menemukan perkiraan DTM peringkat lebih rendah terbaik menggunakan k nilai & vektor singular. Dengan kata lain, LSI adalah aplikasi teknik *Unsupervised Learning* dari pengurangan dimensi yang kita temui di bab 12 (dengan beberapa detail tambahan). Para penulis bereksperimen dengan pengelompokan hierarkis tetapi menemukannya terlalu membatasi untuk memodelkan hubungan dokumen-topik dan topik-istilah secara eksplisit atau menangkap asosiasi dokumen atau istilah dengan beberapa topik.

### Contoh kode: cara mengimplementasikan LSI menggunakan scikit-learn

Notebook [*latent_semantic_indexing*](01_latent_semantic_indexing.ipynb) mendemonstrasikan cara menerapkan LSI ke artikel berita BBC yang kita gunakan di bab terakhir.

## Probabilistic Latent Semantic Analysis (pLSA)

*Probabilistic Latent Semantic Analysis* (pLSA) mengambil perspektif statistik pada LSA dan menciptakan model generatif untuk mengatasi kurangnya landasan teoritis LSA.

pLSA secara eksplisit memodelkan probabilitas setiap kemunculan bersama dokumen d dan kata w yang dijelaskan oleh DTM sebagai campuran dari distribusi multinomial independen bersyarat yang melibatkan topik t. Jumlah topik adalah hiperparameter yang dipilih sebelum pelatihan dan tidak dipelajari dari data.

### Contoh kode: cara mengimplementasikan pLSA menggunakan scikit-learn

Notebook [*probabilistic_latent_analysis*](02_probabilistic_latent_analysis.ipynb) mendemonstrasikan cara menerapkan LSI ke artikel berita BBC yang kita gunakan di bab terakhir.

- [*Relation between PLSA and NMF and Implications*](http://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.70.8839&rep=rep1&type=pdf), Gaussier, Goutte, 2005.

## Latent Dirichlet Allocation (LDA)

*Latent Dirichlet Allocation* memperluas pLSA dengan menambahkan proses generatif untuk topik.
Ini adalah model topik yang paling populer karena cenderung menghasilkan topik bermakna yang dapat dipahami manusia, dapat menetapkan topik ke dokumen baru, dan dapat diperluas. Varian model LDA dapat mencakup metadata seperti penulis, atau menyertakan data gambar, atau mempelajari topik hierarkis.

LDA adalah model Bayesian hierarkis yang mengasumsikan topik adalah distribusi probabilitas atas kata-kata, dan dokumen adalah distribusi atas topik. Lebih spesifik lagi, model ini mengasumsikan bahwa topik mengikuti distribusi Dirichlet yang jarang, yang menyiratkan bahwa dokumen hanya mencakup sekumpulan kecil topik, dan topik hanya menggunakan sekumpulan kecil kata secara sering.

### Contoh kode: distribusi Dirichlet

Distribusi Dirichlet menghasilkan vektor probabilitas yang dapat digunakan dengan distribusi diskrit. Artinya, ia secara acak menghasilkan sejumlah nilai yang diberikan yang positif dan bernilai total satu. Ia memiliki parameter 𝜶 dari nilai riil positif yang mengontrol konsentrasi probabilitas.

Notebook [*dirichlet_distribution*](03_dirichlet_distribution.ipynb) berisi simulasi sehingga Anda dapat bereksperimen dengan nilai parameter yang berbeda.

### Cara mengevaluasi topik LDA

Model topik *Unsupervised* tidak memberikan jaminan bahwa hasilnya akan bermakna atau dapat diinterpretasikan, dan tidak ada metrik objektif untuk menilai hasilnya seperti dalam *Supervised Learning*. Evaluasi topik oleh manusia dianggap sebagai 'standar emas' tetapi berpotensi mahal dan tidak tersedia segera dalam skala besar.

Dua opsi untuk mengevaluasi hasil secara lebih objektif mencakup perpleksitas (*perplexity*) yang mengevaluasi model pada dokumen yang tidak terlihat dan metrik koherensi topik yang bertujuan untuk mengevaluasi kualitas semantik dari pola yang ditemukan.

### Contoh kode: cara mengimplementasikan LDA menggunakan scikit-learn

Notebook [*lda_with_sklearn*](04_lda_with_sklearn.ipynb) menunjukkan cara menerapkan LDA pada artikel berita BBC. Kita menggunakan `sklearn.decomposition.LatentDirichletAllocation` untuk melatih model LDA dengan lima topik.

### Cara memvisualisasikan hasil LDA menggunakan pyLDAvis

Visualisasi topik memfasilitasi evaluasi kualitas topik menggunakan penilaian manusia. `pyLDAvis` adalah port python dari `LDAvis`, dikembangkan dalam R dan D3.js. Kami akan memperkenalkan konsep-konsep kunci; setiap notebook implementasi LDA berisi contoh-contoh.

`pyLDAvis` menampilkan hubungan global di antara topik-topik sambil juga memfasilitasi evaluasi semantik mereka dengan memeriksa istilah-istilah yang paling erat terkait dengan setiap topik individu dan, sebaliknya, topik yang terkait dengan setiap istilah. Ia juga mengatasi tantangan bahwa istilah yang sering muncul dalam korpus cenderung mendominasi distribusi multinomial atas kata-kata yang mendefinisikan topik. `LDAVis` memperkenalkan relevansi r dari istilah w ke topik t untuk menghasilkan peringkat fleksibel dari istilah kunci menggunakan parameter bobot 0<=ƛ<=1.

- [Presentasi oleh Penulis](https://speakerdeck.com/bmabey/visualizing-topic-models) dan [Makalah oleh Penulis (asli)](http://www.aclweb.org/anthology/W14-3110).
- [Dokumentasi](http://pyldavis.readthedocs.io/en/latest/index.html).

### Contoh kode: cara mengimplementasikan LDA menggunakan gensim

Gensim adalah pustaka NLP khusus dengan implementasi LDA yang cepat dan banyak fitur tambahan. Kita juga akan menggunakannya di bab berikutnya untuk mempelajari vektor kata (lihat notebook [*lda_with_gensim*](05_lda_with_gensim.ipynb) untuk detailnya).

### Referensi

- [Situs David Blei @ Columbia](http://www.cs.columbia.edu/~blei/)
- [Makalah Pengantar](http://www.cs.columbia.edu/~blei/papers/Blei2012.pdf) dan [makalah tinjauan yang lebih teknis](http://www.cs.columbia.edu/~blei/papers/BleiLafferty2009.pdf).
- [Blei Lab @ GitHub](https://github.com/Blei-Lab).
- [*Exploring Topic Coherence over many models and many topics*](https://www.aclweb.org/anthology/D/D12/D12-1087.pdf).
- [Makalah tentang berbagai Metode](http://www.aclweb.org/anthology/N10-1012).
- [Postingan Blog - Tinjauan Umum](http://qpleple.com/topic-coherence-to-evaluate-topic-models/).

## Contoh kode: Memodelkan topik yang dibahas selama panggilan pendapatan (earnings calls)

Dalam Bab 3 tentang [Data Alternatif](../03_alternative_data/02_earnings_calls), kita mempelajari cara mengambil data panggilan pendapatan dari situs SeekingAlpha.

Dalam bagian ini, kita akan mengilustrasikan pemodelan topik menggunakan sumber ini. Saya menggunakan sampel dari sekitar 700 transkrip panggilan pendapatan dari 2018 dan 2019 (lihat direktori [data](../data)). Ini adalah sampel yang cukup kecil; untuk aplikasi praktis, kita memerlukan kumpulan data yang lebih besar.

Notebook [*lda_earnings_calls*](06_lda_earnings_calls.ipynb) berisi detail tentang memuat, menjelajahi, dan memproses awal data, serta melatih dan mengevaluasi model yang berbeda.

## Contoh kode: pemodelan topik dengan artikel berita keuangan

Notebook [*lda_financial_news*](07_lda_financial_news.ipynb) menunjukkan cara meringkas korpus besar artikel berita keuangan yang bersumber dari Reuters dan lainnya (lihat [data](../data) untuk sumber) menggunakan LDA.

## Sumber Daya

### Aplikasi

- [*Applications of Topic Models*](https://mimno.infosci.cornell.edu/papers/2017_fntir_tm_applications.pdf), Jordan Boyd-Graber, Yuening Hu, David Mimno, 2017.
- [*High Quality Topic Extraction from Business News Explains Abnormal Financial Market Volatility*](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3675119/pdf/pone.0064846.pdf).
- [*What are You Saying? Using Topic to Detect Financial Misreporting*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2803733).
- [LDA di peramban - implementasi javascript](https://github.com/mimno/jsLDA).
- [David Mimno @ Cornell University](https://mimno.infosci.cornell.edu/).

### Pustaka Pemodelan Topik

- [Daftar Perangkat Lunak Pemodelan Topik Sumber Terbuka David Blei](http://www.cs.columbia.edu/~blei/topicmodeling_software.html).
- [Mallet (MAchine Learning for LanguagE Toolkit (dalam Java)](http://mallet.cs.umass.edu/).
