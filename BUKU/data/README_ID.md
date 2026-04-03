# Sumber Data yang digunakan dalam buku ini

Kita akan menggunakan data historis yang tersedia secara bebas dari sumber pasar, fundamental, dan alternatif. Bab 2, Data Pasar dan Fundamental, serta Bab 3, Data Alternatif untuk Keuangan, membahas karakteristik dan akses ke sumber data ini serta memperkenalkan penyedia utama yang akan kita gunakan di seluruh buku ini.

Beberapa contoh sumber data yang akan kita cari dan gunakan meliputi, antara lain:
- Harga harian Quandl dan titik data lainnya untuk lebih dari 3.000 saham AS.
- Data harga perdagangan dan kuotasi *bar* menit Algoseek untuk saham-saham NASDAQ 100.
- Data harga harian Stooq untuk ekuitas Jepang serta ETF dan saham AS.
- Data harga harian dan fundamental Yahoo Finance untuk saham AS.
- Data *order book* NASDAQ ITCH.
- Pengarsipan SEC *Electronic Data Gathering, Analysis, and Retrieval* (EDGAR).
- Transkrip panggilan laba (*earnings call transcripts*) dari Seeking Alpha.
- Berbagai data fundamental makro dari Federal Reserve dan lainnya.
- Data berita keuangan dari Reuters, dll.
- Data sentimen Twitter.
- Data sentimen ulasan bisnis Yelp.

## Cara mendapatkan Data

Ada beberapa notebook yang memandu Anda melalui proses mendapatkan data:
- Notebook [`create_datasets`](create_datasets.ipynb) berisi informasi tentang mengunduh **harga saham Wiki Quandl** dan beberapa sumber lain yang kita gunakan di seluruh buku ini, seperti tolok ukur S&P500, dan metadata ekuitas AS.
- Notebook [`create_stooq_data`](create_stooq_data.ipynb) mendemonstrasikan cara mengunduh harga historis untuk saham Jepang serta saham dan ETF AS dari STOOQ.
  > Harap dicatat bahwa STOOQ akan menonaktifkan unduhan otomatis dan mewajibkan CAPTCHA mulai 10 Desember 2020 sehingga kode yang mengunduh dan mengekstrak file zip tidak lagi berfungsi; silakan buka situs web mereka untuk unduhan manual.
- Notebook [`create_yelp_review_data`](create_yelp_review_data.ipynb) menggabungkan data teks dengan fitur numerik tambahan untuk analisis sentimen dari ulasan pengguna Yelp.
- Notebook [`glove_word_vectors`](glove_word_vectors.ipynb) mengunduh vektor kata pra-pelatihan (*pre-trained word vectors*).
- Notebook [`twitter_sentiment`](twitter_sentiment.ipynb) mengunduh dan mengekstrak data twitter untuk analisis sentimen.

Selain itu, instruksi untuk mendapatkan sumber data untuk aplikasi spesifik disediakan di direktori dan notebook yang relevan.
