# Bab 23 - Langkah Selanjutnya

Dalam bab penutup ini, kita akan merangkum secara singkat alat-alat utama, aplikasi, dan pelajaran yang diperoleh di seluruh buku ini untuk menghindari kehilangan pandangan terhadap gambaran besarnya setelah begitu banyak detail. Kita kemudian akan mengidentifikasi area-area yang tidak kita bahas tetapi akan sangat berharga untuk difokuskan saat Anda memperluas banyak teknik *Machine Learning* yang telah kita perkenalkan dan menjadi produktif dalam penggunaan sehari-hari.
Singkatnya, dalam bab ini, kita akan:
- Meninjau poin-poin utama dan pelajaran yang dipetik.
- Menunjukkan langkah-langkah selanjutnya untuk membangun teknik-teknik dalam buku ini.
- Menyarankan cara-cara untuk memasukkan *ML* ke dalam proses investasi Anda.

## Konten

1. [Poin-poin Utama dan Pelajaran yang Dipetik](#key-takeaways-and-lessons-learned)
    * [Data adalah bahan yang paling penting](#data-is-the-single-most-important-ingredient)
    * [Keahlian ranah: memisahkan sinyal dari derau](#domain-expertise-separate-the-signal-from-the-noise)
    * [*ML* adalah perangkat untuk memecahkan masalah dengan data](#ml-is-a-toolkit-for-solving-problems-with-data)
    * [Waspadai backtest overfitting](#beware-of-backtest-overfitting)
    * [Cara mendapatkan wawasan dari model kotak hitam (black-box)](#how-gain-insights-from-black-box-models)
2. [*Machine Learning* untuk Trading dalam Praktik](#machine-learning-for-trading-in-practice)
    * [Teknologi manajemen data](#data-management-technologies)
    * [Alat-alat machine learning](#machine-learning-tools)
    * [Platform trading daring](#online-trading-platforms)

## Poin-poin Utama dan Pelajaran yang Dipetik

Wawasan penting untuk diingat saat Anda melanjutkan ke praktik *Machine Learning* untuk trading meliputi:
- Data adalah satu-satunya bahan terpenting yang membutuhkan pencarian sumber dan penanganan yang cermat.
- Keahlian ranah adalah kunci untuk menyadari nilai yang terkandung dalam data dan menghindari beberapa jebakan dalam menggunakan *ML*.
- *ML* menawarkan alat yang dapat Anda adaptasi dan gabungkan untuk menciptakan solusi bagi kasus penggunaan Anda.
- Pilihan tujuan model dan diagnostik kinerja adalah kunci untuk iterasi yang produktif menuju sistem yang optimal.
- *Backtest Overfitting* adalah tantangan besar yang membutuhkan perhatian signifikan.
- Transparansi model kotak hitam dapat membantu membangun kepercayaan dan memfasilitasi adopsi *ML* oleh orang-orang yang skeptis.

### Data adalah bahan yang paling penting

Wawasan utamanya adalah teknik *ML* mutakhir seperti jaringan saraf dalam berhasil karena kinerja prediktifnya terus meningkat dengan lebih banyak data. Di sisi lain, kompleksitas model dan data harus sesuai untuk menyeimbangkan *Bias-Variance Trade-off*, yang menjadi lebih menantang semakin tinggi rasio derau-terhadap-sinyal (*noise-to-signal ratio*) dari data tersebut. Mengelola kualitas data dan mengintegrasikan kumpulan data adalah langkah kunci dalam mewujudkan nilai potensial.

### Keahlian ranah: memisahkan sinyal dari derau

Kami menekankan bahwa data informatif adalah syarat mutlak untuk keberhasilan aplikasi *ML*. Namun, keahlian ranah sama pentingnya untuk menentukan arah strategis, memilih data yang relevan, merekayasa fitur-fitur informatif, dan merancang model yang kuat.

### ML adalah perangkat untuk memecahkan masalah dengan data

*Machine Learning* menawarkan solusi algoritmik dan teknik yang dapat diterapkan pada banyak kasus penggunaan. Bagian 2, 3, dan 4 dari buku ini telah menyajikan *Machine Learning* sebagai sekumpulan alat beragam yang dapat menambah nilai pada berbagai langkah proses strategi, termasuk:
- Pembangkitan ide dan riset *Alpha Factor*.
- Agregasi sinyal dan optimasi portofolio.
- Pengujian strategi.
- Eksekusi perdagangan.
- Evaluasi strategi.

### Waspadai backtest overfitting

Kita telah membahas risiko penemuan palsu akibat *Overfitting* pada data historis secara berulang di sepanjang buku ini. Bab 5, tentang evaluasi strategi, menguraikan pendorong utama dan perbaikan potensial. Rasio derau-terhadap-sinyal yang rendah dan kumpulan data yang relatif kecil (dibandingkan dengan data gambar atau teks skala web) membuat tantangan ini sangat serius di ranah perdagangan. Kesadaran sangatlah kritis karena kemudahan akses ke data dan alat untuk menerapkan *ML* meningkatkan risiko secara signifikan.

Tidak ada jawaban yang mudah karena risikonya tidak dapat dihindari. Namun, kita telah menyajikan metode untuk menyesuaikan metrik *Backtesting* guna memperhitungkan uji coba berulang seperti rasio Sharpe yang dideflasi. Saat bekerja menuju strategi perdagangan langsung, perdagangan simulasi (*paper-trading*) bertahap, dan kinerja yang dipantau secara ketat selama eksekusi di pasar perlu menjadi bagian dari proses implementasi.

### Cara mendapatkan wawasan dari model kotak hitam (black-box)

Jaringan saraf dalam dan ensembel yang kompleks dapat menimbulkan kecurigaan ketika dianggap sebagai model kotak hitam yang tidak dapat ditembus, khususnya mengingat risiko *Backtest Overfitting*. Kita memperkenalkan beberapa metode untuk mendapatkan wawasan tentang bagaimana model-model ini membuat prediksi di Bab 12, *Boosting Your Trading Strategy*.

Selain ukuran konvensional dari pentingnya fitur, inovasi teori permainan terbaru dari *SHapley Additive exPlanations* (SHAP) merupakan langkah signifikan menuju pemahaman mekanika model yang kompleks. Nilai SHAP memungkinkan atribusi fiturnya yang tepat dan nilai-nilainya terhadap prediksi sehingga menjadi lebih mudah untuk memvalidasi logika model berdasarkan teori spesifik tentang perilaku pasar untuk target investasi tertentu. Selain justifikasi, skor pentingnya fitur yang tepat dan atribusi prediksi memungkinkan wawasan yang lebih dalam tentang pendorong hasil investasi yang diminati.

## Machine Learning untuk Trading dalam Praktik

Saat Anda melanjutkan untuk mengintegrasikan berbagai alat dan teknik ke dalam proses investasi dan perdagangan Anda, ada banyak hal yang dapat Anda fokuskan. Jika tujuan Anda adalah membuat keputusan yang lebih baik, Anda harus memilih proyek yang realistis namun ambisius mengingat keahlian Anda saat ini. Ini akan membantu Anda mengembangkan alur kerja yang efisien yang didukung oleh alat-alat produktif dan mendapatkan pengalaman praktis.

### Teknologi manajemen data

Peran sentral data dalam proses ML4T memerlukan kemahiran dengan berbagai teknologi untuk menyimpan, mentransformasikan, dan menganalisis data dalam skala besar, termasuk penggunaan layanan berbasis awan (*cloud*) seperti *Amazon Web Services*, *Microsoft Azure*, dan *Google Cloud*.

### Alat-alat machine learning

Kita telah membahas banyak pustaka ekosistem Python dalam buku ini. Python telah berevolusi menjadi bahasa pilihan untuk *Data Science* dan *Machine Learning*. Kumpulan pustaka sumber terbuka terus berkembang secara beragam dan matang, serta dibangun di atas inti yang kuat dari pustaka komputasi ilmiah NumPy dan SciPy.

Ada beberapa penyedia yang bertujuan untuk memfasilitasi alur kerja *Machine Learning*:
- `H2O.ai` menawarkan platform H2O yang mengintegrasikan komputasi awan dengan otomatisasi *Machine Learning*. Platform ini memungkinkan pengguna untuk menyesuaikan ribuan model potensial dengan data mereka guna mengeksplorasi pola dalam data. Ia memiliki antarmuka dalam Python serta R dan Java.
- `Datarobot` bertujuan untuk mengotomatisasi proses pengembangan model dengan menyediakan platform untuk membangun dan menyebarkan model prediktif dengan cepat di awan atau di tempat (*on-premise*).
- `Dataiku` adalah platform *Data Science* kolaboratif yang dirancang untuk membantu analis dan insinyur mengeksplorasi, membuat prototipe, membangun, dan mengirimkan produk data mereka sendiri.

Ada juga beberapa inisiatif sumber terbuka yang dipimpin oleh perusahaan yang membangun dan memperluas ekosistem Python:
- Dana lindung nilai kuantitatif [Two Sigma](https://www.twosigma.com/) berkontribusi pada alat analisis kuantitatif di lingkungan Jupyter Notebook di bawah proyek [BeakerX](https://github.com/twosigma/beakerx).
- Bloomberg telah mengintegrasikan Jupyter Notebook ke dalam terminalnya untuk memfasilitasi analisis interaktif dari data keuangannya.

### Platform trading daring

Opsi utama untuk mengembangkan strategi perdagangan yang menggunakan *Machine Learning* adalah platform daring, yang sering kali mencari dan mengalokasikan modal ke strategi perdagangan yang sukses.

Solusi populer meliputi:
- [Quantopian](https://www.quantopian.com/),
- [Quantconnect](https://www.quantconnect.com/), dan
- [QuantRocket](https://www.quantrocket.com/).

Selain itu, [Interactive Brokers](https://www.interactivebrokers.com/en/home.php) menawarkan [Python API](https://www.interactivebrokers.com/en/index.php?f=44094) yang dapat Anda gunakan untuk mengembangkan solusi perdagangan Anda sendiri.

[Alpaca](https://alpaca.markets/) menawarkan eksekusi strategi *Algorithmic Trading* bebas komisi. Beberapa pustaka menyediakan integrasi:
- `pipeline-live`: Ekstensi Pipa Zipline untuk Trading Langsung.
- `pylivetrader`: kerangka kerja trading langsung python sederhana dengan antarmuka zipline.

[Backtrader](https://www.backtrader.com/) ditujukan untuk *Backtesting* dan perdagangan dengan berbagai integrasi broker.
