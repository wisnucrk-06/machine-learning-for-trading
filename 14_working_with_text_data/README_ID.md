# Data Teks untuk Trading: Analisis Sentimen

Ini adalah yang pertama dari tiga bab yang didedikasikan untuk mengekstraksi sinyal untuk strategi *Algorithmic Trading* dari data teks menggunakan pemrosesan bahasa alami (*Natural Language Processing* atau NLP) dan *Machine Learning*.

Data teks sangat kaya akan konten tetapi sangat tidak terstruktur sehingga memerlukan lebih banyak pemrosesan awal untuk memungkinkan algoritma *ML* mengekstrak informasi yang relevan. Tantangan utama terletak pada mengubah teks menjadi format numerik tanpa kehilangan maknanya. Kita akan membahas beberapa teknik yang mampu menangkap nuansa bahasa sehingga dapat digunakan sebagai masukan untuk algoritma *ML*.

Dalam bab ini, kita akan memperkenalkan teknik ekstraksi fitur fundamental yang berfokus pada unit semantik individu, yaitu kata-kata atau kelompok kata pendek yang disebut token. Kita akan menunjukkan cara merepresentasikan dokumen sebagai vektor hitungan token dengan membuat matriks dokumen-istilah (*document-term matrix*) dan kemudian menggunakannya sebagai masukan untuk klasifikasi berita dan analisis sentimen. Kita juga akan memperkenalkan algoritma Naive Bayes yang populer untuk tujuan ini.

Dalam dua bab berikutnya, kita akan membangun teknik-teknik ini dan menggunakan algoritma *ML* seperti pemodelan topik (*topic modeling*) dan pembedaman vektor kata (*word-vector embeddings*) untuk menangkap informasi yang terkandung dalam konteks yang lebih luas.

## Konten

1. [ML dengan data teks - dari bahasa ke fitur](#ml-with-text-data---from-language-to-features)
    * [Tantangan Pemrosesan Bahasa Alami](#challenges-of-natural-language-processing)
    * [Kasus penggunaan](#use-cases)
    * [Alur kerja NLP](#the-nlp-workflow)
2. [Dari teks ke token – pipa NLP (NLP pipeline)](#from-text-to-tokens--the-nlp-pipeline)
    * [Contoh kode: pipa NLP dengan spaCy dan textacy](#code-example-nlp-pipeline-with-spacy-and-textacy)
        - [Data](#data)
    * [Contoh kode: NLP dengan TextBlob](#code-example-nlp-with-textblob)
3. [Menghitung token – matriks dokumen-istilah (document-term matrix)](#counting-tokens--the-document-term-matrix)
    * [Contoh kode: matriks dokumen-istilah dengan scikit-learn](#code-example-document-term-matrix-with-scikit-learn)
4. [NLP untuk trading: klasifikasi teks dan analisis sentimen](#nlp-for-trading-text-classification-and-sentiment-analysis)
    * [Klasifikasi Naive Bayes](#the-naive-bayes-classifier)
    * [Contoh kode: klasifikasi artikel berita](#code-example-news-article-classification)
    * [Contoh kode: analisis sentimen](#code-examples-sentiment-analysis)
        - [Klasifikasi biner: data twitter](#binary-classification-twitter-data)
        - [Membandingkan berbagai algoritma ML pada data Yelp multikelas yang besar](#comparing-different-ml-algorithms-on-large-multiclass-yelp-data)

## ML dengan data teks - dari bahasa ke fitur

Data teks dapat menjadi sangat berharga mengingat betapa banyak informasi yang dikomunikasikan dan disimpan manusia menggunakan bahasa alami. Berbagai sumber data yang relevan untuk investasi berkisar dari dokumen formal seperti laporan perusahaan, kontrak, atau paten hingga berita, opini, dan riset atau komentar analis hingga berbagai jenis postingan atau pesan media sosial.

Sumber daya yang berguna meliputi:
- [*Speech and Language Processing*](https://web.stanford.edu/~jurafsky/slp3/ed3book.pdf), Daniel Jurafsky & James H. Martin, edisi ke-3, draf, 2018.
- [*Statistical natural language processing and corpus-based computational linguistics*](https://nlp.stanford.edu/links/statnlp.html), daftar sumber daya teranotasi, Stanford University.
- [Sumber Data NLP](https://github.com/niderhoff/nlp-datasets).

### Tantangan Pemrosesan Bahasa Alami

Konversi teks tidak terstruktur ke dalam format yang dapat dibaca mesin memerlukan pemrosesan awal yang cermat untuk menjaga aspek semantik data yang berharga. Bagaimana manusia memperoleh makna dari dan memahami konten bahasa belum sepenuhnya dipahami dan meningkatkan pemahaman bahasa oleh mesin tetap menjadi bidang penelitian yang sangat aktif.

NLP menantang karena penggunaan data teks yang efektif untuk *Machine Learning* membutuhkan pemahaman tentang cara kerja internal bahasa serta pengetahuan tentang dunia yang dirujuknya. Tantangan utamanya meliputi:
- Ambiguitas karena polisemi, yaitu sebuah kata atau frasa dapat memiliki makna berbeda yang bergantung pada konteks (*‘Local High School Dropouts Cut in Half’*).
- Penggunaan bahasa yang tidak standar dan terus berkembang, terutama di media sosial.
- Idiom: *‘throw in the towel’*.
- Nama entitas bisa jadi rumit: *‘Where is A Bug's Life playing?’*.
- Kebutuhan akan pengetahuan tentang dunia: *‘Mary and Sue are sisters’* vs *‘Mary and Sue are mothers’*.

### Kasus penggunaan

| Kasus Penggunaan | Deskripsi | Contoh |
|---|---|---|
| *Chatbots* | Memahami bahasa alami dari pengguna dan memberikan respons cerdas | [Api.ai](https://api.ai/) |
| Temu balik informasi | Menemukan hasil yang relevan dan serupa | [Google](https://www.google.com/) |
| Ekstraksi informasi | Informasi terstruktur dari dokumen tidak terstruktur | [Events from Gmail](https://support.google.com/calendar/answer/6084018?hl=en) |
| Terjemahan mesin | Satu bahasa ke bahasa lain | [Google Translate](https://translate.google.com/) |
| Penyederhanaan teks | Menjaga makna teks, tetapi menyederhanakan tata bahasa dan kosa kata | [Rewordify](https://rewordify.com/), [Simple English Wikipedia](https://simple.wikipedia.org/wiki/Main_Page) |
| Input teks prediktif | Pengetikan yang lebih cepat atau lebih mudah | [Phrase completion](https://justmarkham.shinyapps.io/textprediction/), [A much better application](https://farsite.shinyapps.io/swiftkey-cap/) |
| Analisis sentimen | Sikap pembicara | [Hater News](https://medium.com/@KevinMcAlear/building-hater-news-62062c58325c) |
| Peringkasan otomatis | Peringkasan ekstraktif atau abstraktif | [reddit's autotldr algo](https://smmry.com/about), [autotldr example](https://www.reddit.com/r/technology/comments/35brc8/21_million_people_still_use_aol_dialup/cr2zzj0) |
| Pembangkitan bahasa alami | Menghasilkan teks dari data | [How a computer describes a sports match](http://www.bbc.com/news/technology-34204052), [Publishers withdraw more than 120 gibberish papers](http://www.nature.com/news/publishers-withdraw-more-than-120-gibberish-papers-1.14763) |
| Pengenalan dan pembangkitan ucapan | *Speech-to-text*, *text-to-speech* | [Google's Web Speech API demo](https://www.google.com/intl/en/chrome/demos/speech.html), [Vocalware Text-to-Speech demo](https://www.vocalware.com/index/demo) |
| Menjawab pertanyaan | Menentukan maksud pertanyaan, mencocokkan kueri dengan basis pengetahuan, mengevaluasi hipotesis | [How did Watson beat Jeopardy champion Ken Jennings?](http://blog.ted.com/how-did-supercomputer-watson-beat-jeopardy-champion-ken-jennings-experts-discuss/), [Watson Trivia Challenge](http://www.nytimes.com/interactive/2010/06/16/magazine/watson-trivia-game.html), [The AI Behind Watson](http://www.aaai.org/Magazine/Watson/watson.php) |

### Alur kerja NLP

Tujuan utama penggunaan *Machine Learning* dari data teks untuk *Algorithmic Trading* adalah mengekstraksi sinyal dari dokumen. Dokumen adalah sampel individu dari sumber data teks yang relevan, misalnya laporan perusahaan, tajuk berita atau artikel berita, atau tweet. Korpus, pada gilirannya, adalah kumpulan dokumen.
Gambar berikut memaparkan langkah-langkah utama untuk mengubah dokumen menjadi kumpulan data yang dapat digunakan untuk melatih algoritma *Supervised Machine Learning* yang mampu membuat prediksi yang dapat ditindaklanjuti.

<p align="center">
<img src="https://i.imgur.com/LPxpc8D.png" width="90%">
</p>

## Dari teks ke token – pipa NLP (NLP pipeline)

Tabel berikut merangkum tugas-tugas utama dari pipa NLP:

| Fitur | Deskripsi |
|-----------------------------|-------------------------------------------------------------------|
| Tokenisasi | Membagi teks menjadi kata-kata, tanda baca, dll. |
| Penandaan kelas kata (*Part-of-speech tagging*) | Menetapkan jenis kata ke token, seperti kata kerja atau kata benda. |
| Penguraian dependensi (*Dependency parsing*) | Melabeli dependensi sintaksis token, seperti subjek <=> objek. |
| *Stemming* & Lematisasi | Menetapkan bentuk dasar kata: "was" => "be", "rats" => "rat". |
| Deteksi batas kalimat | Menemukan dan membagi kalimat individu. |
| Pengenalan Entitas Bernama (*Named Entity Recognition*) | Melabeli objek "dunia nyata", seperti orang, perusahaan, atau lokasi. |
| Kesamaan (*Similarity*) | Mengevaluasi kesamaan kata, rentang teks, dan dokumen. |

### Contoh kode: pipa NLP dengan spaCy dan textacy

Notebook [*nlp_pipeline_with_spaCy*](01_nlp_pipeline_with_spaCy.ipynb) mendemonstrasikan cara membangun pipa NLP menggunakan pustaka python sumber terbuka [spaCy](https://spacy.io/). Pustaka [textacy](https://chartbeat-labs.github.io/textacy/index.html) dibangun di atas spaCy dan menyediakan akses mudah ke atribut spaCy serta fungsionalitas tambahan.

- Dokumen [spaCy](https://spacy.io/) dan [instruksi instalasi](https://spacy.io/usage/#installation).
- `textacy` mengandalkan `spaCy` untuk menyelesaikan tugas NLP tambahan - lihat [dokumentasi](https://chartbeat-labs.github.io/textacy/index.html).

#### Data
- [Artikel BBC](http://mlg.ucd.ie/datasets/bbc.html), gunakan file teks mentah.
- [TED2013](http://opus.nlpl.eu/TED2013.php), korpus paralel terjemahan pembicaraan TED dalam 15 bahasa.

### Contoh kode: NLP dengan TextBlob

Pustaka `TextBlob` menyediakan antarmuka yang disederhanakan untuk tugas NLP umum termasuk penandaan kelas kata, ekstraksi frasa kata benda, analisis sentimen, klasifikasi, terjemahan, dan lainnya.

Notebook [*nlp_with_textblob*](02_nlp_with_textblob.ipynb) mengilustrasikan fungsinya.

- [Dokumentasi](https://textblob.readthedocs.io/en/dev/).
- [Analisis Sentimen](https://github.com/sloria/TextBlob/blob/dev/textblob/en/en-sentiment.xml).

Alternatif yang baik adalah NLTK, platform terkemuka untuk membangun program Python guna bekerja dengan data bahasa manusia. Ini menyediakan antarmuka yang mudah digunakan ke lebih dari 50 korpus dan sumber daya leksikal seperti WordNet, bersama dengan rangkaian pustaka pemrosesan teks untuk klasifikasi, tokenisasi, *stemming*, penandaan, penguraian, dan penalaran semantik, pembungkus (*wrappers*) untuk pustaka NLP kekuatan industri, dan forum diskusi aktif.

- Dokumentasi Natural Language ToolKit (NLTK) [Documentation](http://www.nltk.org/).

## Menghitung token – matriks dokumen-istilah (document-term matrix)

Bagian ini memperkenalkan model *bag-of-words* yang mengubah data teks menjadi representasi ruang vektor numerik yang memungkinkan perbandingan dokumen menggunakan jaraknya. Kita mendemonstrasikan cara membuat matriks dokumen-istilah menggunakan pustaka `sklearn`.

- [*TF-IDF is about what matters*](https://planspace.org/20150524-tfidf_is_about_what_matters/).

### Contoh kode: matriks dokumen-istilah dengan scikit-learn

Modul pemrosesan awal `scikit-learn` menawarkan dua alat untuk membuat matriks dokumen-istilah.
1. `CountVectorizer` menggunakan hitungan biner atau absolut untuk mengukur frekuensi istilah `tf(d, t)` untuk setiap dokumen `d` dan token `t`.
2. `TfIDFVectorizer`, sebaliknya, menimbang frekuensi istilah (absolut) dengan frekuensi dokumen terbalik (*inverse document frequency* atau idf). Akibatnya, istilah yang muncul di lebih banyak dokumen akan menerima bobot lebih rendah daripada token dengan frekuensi yang sama untuk dokumen tertentu tetapi frekuensi lebih rendah di seluruh dokumen.

Notebook [*document_term_matrix*](03_document_term_matrix.ipynb) mendemonstrasikan penggunaan dan konfigurasi.

## NLP untuk trading: klasifikasi teks dan analisis sentimen

Setelah data teks diubah menjadi fitur numerik menggunakan teknik pemrosesan bahasa alami yang dibahas di bagian sebelumnya, klasifikasi teks bekerja seperti tugas klasifikasi lainnya.

Dalam bagian ini, kita akan menerapkan teknik pemrosesan awal ini pada artikel berita, ulasan produk, dan data Twitter serta mengajarkan berbagai klasifikator untuk memprediksi kategori berita diskrit, skor ulasan, dan polaritas sentimen.

Pertama, kita akan memperkenalkan model Naive Bayes, algoritma klasifikasi probabilistik yang bekerja baik dengan fitur teks yang dihasilkan oleh model *bag-of-words*.

- [*Daily Market News Sentiment and Stock Prices*](https://www.econstor.eu/handle/10419/125094), David E. Allen & Michael McAleer & Abhay K. Singh, 2015, Tinbergen Institute Discussion Paper.
- [*Predicting Economic Indicators from Web Text Using Sentiment Composition*](http://www.ijcce.org/index.php?m=content&c=index&a=show&catid=39&id=358), Abby Levenberg, dkk, 2014.
- [Hasil riset NLP JP Morgan](https://www.jpmorgan.com/global/research/machine-learning).

### Klasifikasi Naive Bayes

Algoritma Naive Bayes sangat populer untuk klasifikasi teks karena biaya komputasi dan kebutuhan memori yang rendah memfasilitasi pelatihan pada kumpulan data berdimensi tinggi yang sangat besar. Performa prediktifnya dapat bersaing dengan model yang lebih kompleks, memberikan dasar yang baik, dan paling dikenal karena deteksi spam yang sukses.

Model ini mengandalkan teorema Bayes dan asumsi bahwa berbagai fitur tidak bergantung satu sama lain mendapati kelas hasil. Dengan kata lain, untuk hasil tertentu, mengetahui nilai satu fitur (misalnya keberadaan token dalam dokumen) tidak memberikan informasi apa pun tentang nilai fitur lainnya.

### Contoh kode: klasifikasi artikel berita

Kita mulai dengan ilustrasi model Naive Bayes untuk mengklasifikasikan 2.225 artikel berita BBC yang kita ketahui termasuk dalam lima kategori berbeda.

Notebook [*text_classification*](04_text_classification.ipynb) berisi contoh-contoh yang relevan.

### Contoh kode: analisis sentimen

Analisis sentimen adalah salah satu kegunaan NLP dan *Machine Learning* yang paling populer untuk trading karena perspektif positif atau negatif terhadap aset atau pendorong harga lainnya kemungkinan besar akan berdampak pada imbal hasil.

Umumnya, pendekatan pemodelan untuk analisis sentimen mengandalkan kamus seperti pustaka `TextBlob` atau model yang dilatih pada hasil untuk ranah tertentu. Yang terakhir lebih disukai karena memungkinkan pelabelan yang lebih bertarget, misalnya dengan mengaitkan fitur teks dengan perubahan harga berikutnya daripada skor sentimen tidak langsung.

Lihat direktori [data](../data) untuk instruksi mendapatkan data.

#### Klasifikasi biner: data twitter

Kita mengilustrasikan *Machine Learning* untuk analisis sentimen menggunakan [kumpulan data Twitter](http://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip) dengan label polaritas biner, dan kumpulan data ulasan bisnis Yelp besar dengan skala hasil lima poin.

Notebook [*sentiment_analysis_twitter*](05_sentiment_analysis_twitter.ipynb) berisi contoh yang relevan.

- [Cheng-Caverlee-Lee September 2009 - Januari 2010 Twitter Scrape](https://archive.org/details/twitter_cikm_2010).

#### Membandingkan berbagai algoritma ML pada data Yelp multikelas yang besar

Untuk mengilustrasikan pemrosesan dan klasifikasi teks pada skala yang lebih besar, kita juga menggunakan [Kumpulan Data Yelp](https://www.yelp.com/dataset).

Notebook [*sentiment_analysis_yelp*](06_sentiment_analysis_yelp.ipynb) berisi contoh yang relevan.

- [*Yelp Dataset Challenge*](https://www.yelp.com/dataset/challenge).
