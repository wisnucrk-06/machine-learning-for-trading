# Alur Kerja ML4T: Dari Model ML ke Backtesting Strategi

Bab ini mengintegrasikan berbagai blok bangunan dari alur kerja *Machine Learning* untuk trading (ML4T) dan menyajikan perspektif menyeluruh tentang proses perancangan, simulasi, dan evaluasi strategi trading yang didorong oleh *ML*. Yang terpenting, bab ini mendemonstrasikan secara lebih rinci cara mempersiapkan, merancang, menjalankan, dan mengevaluasi *Backtesting* menggunakan pustaka Python `backtrader` dan `Zipline`.

Tujuan akhir dari alur kerja ML4T adalah untuk mengumpulkan bukti dari data historis yang membantu memutuskan apakah akan menerapkan strategi kandidat di pasar langsung dan menempatkan sumber daya keuangan pada risiko. Proses ini dibangun di atas keterampilan yang Anda kembangkan di bab-bab sebelumnya karena mengandalkan kemampuan Anda untuk:

- Bekerja dengan beragam sumber data untuk merekayasa faktor-faktor yang informatif.
- Merancang model *ML* yang menghasilkan sinyal prediktif untuk menginformasikan strategi trading Anda.
- Mengoptimalkan portofolio yang dihasilkan dari perspektif risiko-imbal hasil.

Simulasi realistis dari strategi Anda juga perlu merepresentasikan secara setia bagaimana pasar sekuritas beroperasi dan bagaimana perdagangan dieksekusi. Oleh karena itu, detail institusional bursa, seperti jenis pesanan mana yang tersedia dan bagaimana harga ditentukan (lihat [Bab 2, Data Pasar dan Fundamental](../02_market_and_fundamental_data)), juga menjadi penting saat Anda merancang *Backtesting* atau mengevaluasi apakah mesin *Backtesting* menyertakan fitur prasyarat untuk pengukuran kinerja yang akurat. Terakhir, ada beberapa aspek metodologis yang memerlukan perhatian untuk menghindari hasil yang bias dan penemuan palsu yang akan menyebabkan keputusan investasi yang buruk.

Data yang digunakan untuk beberapa simulasi *Backtesting* dihasilkan oleh skrip [`data_prep.py`](00_data/data_prep.py) di direktori [`data`](00_data) dan didasarkan pada prediksi imbal hasil regresi linear di [Bab 7, Model Linear](../07_linear_models).

## Konten

1. [Cara melakukan Backtesting strategi yang didorong oleh ML](#how-to-backtest-an-ml-driven-strategy)
2. [Perangkap Backtesting dan cara menghindarinya](#the-pitfalls-of-backtesting-and-how-to-avoid-them)
    * [Mendapatkan data yang benar](#getting-the-data-right)
    * [Mendapatkan simulasi yang benar](#getting-the-simulation-right)
    * [Mendapatkan statistik yang benar: Data-snooping dan Backtesting Overfitting](#getting-the-statistics-right-data-snooping-and-backtest-overfitting)
    * [Contoh Kode: Deflated Sharpe Ratio](#code-example-the-deflated-sharpe-ratio)
    * [Referensi](#references)
3. [Cara kerja mesin Backtesting](#how-a-backtesting-engine-works)
    * [Vektorisasi vs Backtesting berbasis peristiwa](#vectorized-vs-event-driven-backtesting)
    * [Contoh kode: Backtesting vektorisasi sederhana](#code-example-a-simple-vectorized-backtest)
    * [Aspek Implementasi Utama](#key-implementation-aspects)
4. [backtrader: alat yang fleksibel untuk Backtesting lokal](#backtrader-a-flexible-tool-for-local-backtests)
    * [Konsep kunci dari arsitektur Cerebro backtrader](#key-concepts-of-backtraders-cerebro-architecture)
    * [Contoh Kode: Cara menggunakan backtrader dalam praktik](#code-example-how-to-use-backtrader-in-practice)
    * [Sumber Daya](#resources)
5. [zipline: Backtesting siap produksi oleh Quantopian](#zipline-production-ready-backtesting-by-quantopian)
    * [Contoh Kode: Memasukkan Data dan melatih model ML, luring dan di Quantopian](#code-examples-ingesting-data-and-training-ml-models-offline-and-on-quantopian)

## Cara melakukan Backtesting strategi yang didorong oleh ML

Secara singkat, alur kerja ML4T adalah tentang melakukan *Backtesting* strategi trading yang memanfaatkan *Machine Learning* untuk menghasilkan sinyal perdagangan, memilih dan menentukan ukuran posisi, atau mengoptimalkan eksekusi perdagangan. Ini melibatkan langkah-langkah berikut, dengan semesta investasi dan cakrawala tertentu:
- Cari dan siapkan data pasar, fundamental, dan alternatif.
- Rekayasa *Alpha Factor* prediktif dan fitur-fitur lainnya.
- Desain, selaraskan, dan evaluasi model *ML* untuk menghasilkan sinyal perdagangan.
- Putuskan perdagangan berdasarkan sinyal-sinyal ini, misalnya dengan menerapkan aturan.
- Tentukan ukuran posisi individu dalam konteks portofolio.
- Simulasikan perdagangan yang dihasilkan yang dipicu menggunakan data pasar historis.
- Evaluasi bagaimana posisi yang dihasilkan tersebut akan berkinerja.

<p align="center">
<img src="https://i.imgur.com/kcgItgp.png" width="75%">
</p>

## Perangkap Backtesting dan cara menghindarinya

*Backtesting* mensimulasikan strategi algoritmik berdasarkan data historis dengan tujuan menghasilkan hasil kinerja yang digeneralisasi ke kondisi pasar baru. Selain ketidakpastian umum seputar prediksi dalam konteks pasar yang terus berubah, beberapa aspek implementasi dapat membias hasil dan meningkatkan risiko salah mengartikan kinerja *in-sample* sebagai pola yang akan bertahan di *out-of-sample*.

### Mendapatkan data yang benar

Masalah data yang merusak validitas *Backtesting* meliputi:
- bias tinjauan ke masa depan (*look-ahead bias*),
- bias kelangsungan hidup (*survivorship bias*),
- kontrol pencilan (*outlier control*), serta
- pemilihan periode sampel.

### Mendapatkan simulasi yang benar

Masalah praktis terkait dengan implementasi simulasi historis meliputi:
- kegagalan untuk melakukan *mark to market* guna mencerminkan harga pasar secara akurat dan memperhitungkan penurunan (*drawdowns*); 
- asumsi yang tidak realistis tentang ketersediaan, biaya, atau dampak pasar dari perdagangan; atau 
- waktu sinyal dan eksekusi perdagangan yang salah.

### Mendapatkan statistik yang benar: Data-snooping dan Backtesting Overfitting

Tantangan paling menonjol bagi validitas *Backtesting*, termasuk hasil yang dipublikasikan, berkaitan dengan penemuan pola palsu karena pengujian berulang selama proses pemilihan strategi. Memilih strategi setelah menguji berbagai kandidat pada data yang sama kemungkinan besar akan membias pilihan karena hasil positif lebih mungkin disebabkan oleh sifat stokastik dari ukuran kinerja itu sendiri. Dengan kata lain, strategi tersebut terlalu disesuaikan, atau mengalami *Overfitting*, pada data yang ada dan menghasilkan hasil positif yang menipu.

Marcos Lopez de Prado telah banyak menulis tentang risiko *Backtesting*, dan cara mendeteksi atau menghindarinya. Ini mencakup simulator daring untuk *Backtesting Overfitting*.

### Contoh Kode: Deflated Sharpe Ratio

De Lopez Prado dan David Bailey menurunkan SR yang dikempiskan (*Deflated SR*) untuk menghitung probabilitas bahwa SR signifikan secara statistik sambil mengontrol efek inflasi dari pengujian berulang, imbal hasil yang tidak normal, dan panjang sampel yang lebih pendek.

Skrip python [*deflated_sharpe_ratio*](01_multiple_testing/deflated_sharpe_ratio.py) di direktori [*multiple_testing*](01_multiple_testing) berisi implementasi Python dengan referensi untuk penurunan rumus terkait.

### Referensi

- [*The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality*](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf), Bailey, David dan Lopez de Prado, Marcos, Journal of Portfolio Management, 2013.
- [*Backtest Overfitting: An Interactive Example*](http://datagrid.lbl.gov/backtest/)
- [*Backtesting*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2606462), Lopez de Prado, Marcos, 2015.
- [*Secretary Problem (Optimal Stopping)*](https://www.geeksforgeeks.org/secretary-problem-optimal-stopping-problem/)
- [*Optimal Stopping and Applications*](https://www.math.ucla.edu/~tom/Stopping/Contents.html), Ferguson, Departemen Matematika, UCLA.
- [*Advances in Machine Learning Lectures 4/10 - Backtesting I*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3257420), Marcos Lopez de Prado, 2018.
- [*Advances in Machine Learning Lectures 5/10 - Backtesting II*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3257497), Marcos Lopez de Prado, 2018.

## Cara kerja mesin Backtesting

Sederhananya, mesin *Backtesting* melakukan iterasi atas harga historis (dan data lainnya), meneruskan nilai saat ini ke algoritme Anda, menerima pesanan sebagai imbalannya, dan melacak posisi yang dihasilkan serta nilainya. Dalam praktiknya, ada banyak persyaratan untuk membuat simulasi alur kerja ML4T yang realistis dan tangguh seperti yang digambarkan di atas. Perbedaan antara pendekatan vektorisasi dan berbasis peristiwa mengilustrasikan betapa reproduksi setia dari lingkungan perdagangan yang sebenarnya menambah kompleksitas yang signifikan.

### Vektorisasi vs Backtesting berbasis peristiwa

*Backtesting* vektorisasi adalah cara paling dasar untuk mengevaluasi strategi. Ini cukup mengalikan vektor sinyal yang mewakili ukuran posisi target dengan vektor imbal hasil untuk cakrawala investasi guna menghitung kinerja periode tersebut.

### Contoh kode: Backtesting vektorisasi sederhana

Kami mengilustrasikan pendekatan vektorisasi menggunakan prediksi imbal hasil harian yang kami buat menggunakan *ridge regression* di [Bab 7](../07_linear_models).

- Contoh kode untuk bagian ini ada di notebook [*vectorized_backtest*](02_vectorized_backtest.ipynb).

### Aspek Implementasi Utama

Persyaratan untuk simulasi realistis mungkin dipenuhi oleh satu platform yang mendukung semua langkah proses secara menyeluruh, atau oleh beberapa alat yang masing-masing mengkhususkan diri pada aspek yang berbeda. Misalnya, Anda dapat menangani perancangan dan pengujian model *ML* yang menghasilkan sinyal menggunakan pustaka *ML* generik seperti `scikit-learn` atau pustaka lainnya yang akan kita temui dalam buku ini dan memasukkan output model ke dalam mesin *Backtesting* terpisah. Sebagai alternatif, Anda dapat menjalankan seluruh alur kerja ML4T dari awal hingga akhir pada satu platform seperti Quantopian dan QuantConnect.

Detail implementasi berikut perlu ditangani untuk menjalankan proses ini, dan dibahas secara lebih rinci di bagian buku ini:
- Pemasukan data (*Data ingestion*): Format, frekuensi, dan waktu.
- Rekayasa faktor: Komputasi bawaan vs pustaka pihak ketiga.
- Model *ML*, prediksi, dan sinyal.
- Aturan perdagangan dan eksekusi.
- Evaluasi kinerja.

## backtrader: alat yang fleksibel untuk Backtesting lokal

`backtrader` adalah pustaka Python yang populer, fleksibel, dan ramah pengguna untuk *Backtesting* lokal dengan dokumentasi yang sangat baik, dikembangkan sejak 2015 oleh Daniel Rodriguez. Selain komunitas besar dan aktif dari trader individu, ada beberapa bank dan rumah perdagangan yang menggunakan `backtrader` untuk membuat prototipe dan menguji strategi baru sebelum memindahkannya ke platform siap produksi menggunakan, misalnya, Java. Anda juga dapat menggunakan `backtrader` untuk perdagangan langsung dengan beberapa broker pilihan Anda (lihat dokumentasi `backtrader` dan [Bab 23, Langkah Selanjutnya](../23_next_steps)).

- Contoh kode untuk bagian ini ada di notebook [*backtesting_with_backtrader*](03_backtesting_with_backtrader.ipynb).

### Konsep kunci dari arsitektur Cerebro backtrader

Arsitektur Cerebro (bahasa Spanyol untuk "otak") dari `backtrader` mewakili komponen kunci dari alur kerja *Backtesting* sebagai objek Python (yang dapat diperluas). Objek-objek ini berinteraksi untuk memfasilitasi pemrosesan data input dan penghitungan faktor, merumuskan dan mengeksekusi strategi, menerima dan mengeksekusi pesanan, serta melacak dan mengukur kinerja. Sebuah instans Cerebro mengatur keseluruhan proses mulai dari mengumpulkan masukan, mengeksekusi *Backtesting* bar-per-bar, dan memberikan hasil.

Pustaka ini menggunakan konvensi untuk interaksi-interaksi ini yang memungkinkan Anda mengabaikan beberapa detail dan merampingkan penyiapan *Backtesting*. Saya sangat menyarankan menelusuri [dokumentasi](https://www.backtrader.com/docu/) untuk menyelam lebih dalam jika Anda berencana menggunakan `backtrader` untuk mengembangkan strategi Anda sendiri.

<p align="center">
<img src="https://i.imgur.com/MTp7UaQ.png" width="75%">
</p>

### Contoh Kode: Cara menggunakan backtrader dalam praktik

Kami akan mendemonstrasikan `backtrader` menggunakan lagi prediksi imbal hasil harian oleh *ridge regression* dari Bab 7, Model Linear, seperti untuk *Backtesting* vektorisasi sebelumnya di bab ini. Kami akan membuat instans Cerebro, memuat data, merumuskan dan menambahkan Strategi, menjalankan *Backtesting*, dan meninjau hasilnya.

Notebook [*backtesting_with_backtrader*](03_backtesting_with_backtrader.ipynb) berisi contoh kode dan beberapa detail tambahan.

### Sumber Daya

- Situs web [backtrader](https://www.backtrader.com/) 
    - [Dokumentasi](https://www.backtrader.com/docu/)
    - [Instalasi](https://www.backtrader.com/docu/installation/)

## zipline: Backtesting siap produksi oleh Quantopian

Pustaka sumber terbuka [Zipline](https://zipline.ml4trading.io/index.html) adalah sistem *Backtesting* berbasis peristiwa yang dipelihara dan digunakan dalam produksi oleh dana investasi kuantitatif [Quantopian](https://www.quantopian.com/) untuk memfasilitasi pengembangan algoritme dan perdagangan langsung. Ini mengotomatiskan reaksi algoritme terhadap peristiwa perdagangan dan menyediakannya dengan data titik waktu saat ini dan historis yang menghindari bias tinjauan ke masa depan.

Di [Bab 4](../04_alpha_factor_research), kami memperkenalkan `zipline` untuk mensimulasikan penghitungan *Alpha Factor*, dan di [Bab 5](../05_strategy_evaluation) kami menambahkan perdagangan untuk mensimulasikan strategi sederhana dan mengukur kinerjanya serta mengoptimalkan kepemilikan portofolio menggunakan teknik yang berbeda.

### Contoh Kode: Memasukkan Data dan melatih model ML, luring dan di Quantopian

Kode untuk bagian ini ada di subdirektori [`ml4t_workflow_with_zipline`](04_ml4t_workflow_with_zipline). Silakan lihat [README](04_ml4t_workflow_with_zipline/README.md) untuk detailnya.
