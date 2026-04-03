# Zipline: Backtesting Siap-Produksi oleh Quantopian

Mesin *Backtesting* `Zipline` mendukung riset daring, *Backtesting*, dan platform perdagangan *live (paper)* Quantopian. Sebagai sebuah dana lindung nilai (*hedge fund*), Quantopian bertujuan untuk mengidentifikasi algoritma kuat yang berkinerja unggul, tunduk pada kriteria manajemen risikonya. Untuk tujuan ini, mereka telah menggunakan kompetisi untuk memilih strategi terbaik dan mengalokasikan modal untuk berbagi keuntungan dengan para pemenang.

Quantopian pertama kali merilis `Zipline` pada tahun 2012 sebagai versi 0.5, dan versi terbaru 1.3 berasal dari Juli 2018. `Zipline` bekerja dengan baik dengan pustaka saudaranya [`Alphalens`](https://quantopian.github.io/alphalens/index.html), [`pyfolio`](https://quantopian.github.io/pyfolio/), dan [`empyrical`](http://quantopian.github.io/empyrical/) yang kita perkenalkan di Bab 4 dan 5, serta terintegrasi dengan baik dengan `NumPy`, `pandas`, dan pustaka numerik, namun mungkin tidak selalu mendukung versi terbaru.

## Konten

1. [Instalasi](#installation)
2. [Arsitektur Zipline](#zipline-architecture)
3. [Kalender bursa dan API Pipeline untuk simulasi yang kuat](#exchange-calendars-and-the-pipeline-api-for-robust-simulations)
    * [Bundles dkk: Data Point-in-time dengan penyesuaian on-the-fly](#bundles-and-friends-point-in-time-data-with-on-the-fly-adjustments)
    * [API Algorithm: Backtesting terjadwal](#the-algorithm-api-backtests-on-a-schedule)
    * [Masalah yang Diketahui](#known-issues)
4. [Contoh Kode: Cara memuat bundle OHLCV Anda sendiri dengan data menit](#code-example-how-to-load-your-own-ohlcv-bundles-with-minute-data)
    * [Menyiapkan data AlgoSeek untuk dijadikan bundle](#getting-algoseek-data-ready-to-be-bundled)
    * [Menulis fungsi ingest bundle kustom Anda](#writing-your-custom-bundle-ingest-function)
    * [Mendaftarkan bundle Anda](#registering-your-bundle)
    * [Membuat dan mendaftarkan TradingCalendar kustom](#creating-and-registering-a-custom-tradingcalendar)
5. [Contoh Kode: API Pipeline - Backtesting sinyal machine learning](#code-example-the-pipeline-api---backtesting-a-machine-learning-signal)
6. [Contoh Kode: Cara melatih model selama backtest](#code-example-how-to-train-a-model-during-the-backtest)
7. [Contoh Kode: Cara menggunakan lingkungan riset di Quantopian](#code-example-how-to-use-the-research-environment-on-quantopian)

## Instalasi

Silakan ikuti instruksi di direktori [instalasi](../../installation/) untuk menggunakan versi `Zipline` yang telah diperbaiki (*patched*) yang akan kita gunakan untuk contoh-contoh dalam buku ini.

> Notebook ini menggunakan lingkungan `conda` `backtest`. Silakan lihat [instruksi instalasi](../../installation/README.md) untuk mengunduh gambar *Docker* terbaru atau cara alternatif untuk menyiapkan lingkungan Anda.

## Arsitektur Zipline

`Zipline` dirancang untuk beroperasi pada skala ribuan sekuritas, dan masing-masing dapat dikaitkan dengan sejumlah besar indikator. Ia menerapkan lebih banyak struktur pada proses *Backtesting* daripada `backtrader` untuk memastikan kualitas data dengan menghilangkan bias tinjauan ke masa depan (*look-ahead bias*), misalnya, dan mengoptimalkan efisiensi komputasi saat menjalankan *Backtesting*.

Bagian buku ini membahas lebih dekat konsep-konsep kunci dan elemen arsitektur yang ditunjukkan pada Gambar berikut sebelum mendemonstrasikan cara menggunakan `Zipline` untuk melakukan *Backtesting* model yang didorong oleh *ML* pada data pilihan Anda.

<p align="center">
<img src="https://i.imgur.com/LZChG64.png" width="75%">
</p>

## Kalender bursa dan API Pipeline untuk simulasi yang kuat

Fitur utama yang berkontribusi pada tujuan skalabilitas dan keandalan adalah *data bundles* yang menyimpan data pasar *OHLCV* dengan penyesuaian *on-the-fly* untuk pemecahan saham dan dividen, kalender perdagangan yang mencerminkan jam operasional bursa di seluruh dunia, dan API `Pipeline` yang kuat. Bagian ini menguraikan penggunaannya untuk melengkapi pengenalan singkat `Zipline` di bab-bab sebelumnya.

### Bundles dkk: Data Point-in-time dengan penyesuaian on-the-fly

Penyimpanan data utama adalah sebuah **bundle** yang berada di disk dalam format kolumnar terkompresi [`bcolz`](https://bcolz.readthedocs.io/en/latest/) untuk pengambilan yang efisien, digabungkan dengan metadata yang disimpan dalam basis data `SQLite`. *Bundles* dirancang untuk hanya berisi data *OHLCV* dan terbatas pada frekuensi harian dan menit. Fitur yang hebat adalah *bundles* menyimpan informasi pemecahan saham dan dividen, dan `Zipline` menghitung **point-in-time adjustments** tergantung pada periode waktu yang Anda pilih untuk *Backtesting* Anda.

`Zipline` mengandalkan pustaka [`Trading Calendars`](https://zipline.ml4trading.io/trading-calendars.html) (juga dikelola oleh Quantopian) untuk detail operasional bursa di seluruh dunia, seperti zona waktu, waktu pembukaan dan penutupan pasar, atau hari libur. Sumber data memiliki domain (untuk saat ini, ini adalah negara) dan perlu menyesuaikan dengan kalender bursa yang ditetapkan. Quantopian secara aktif mengembangkan dukungan untuk sekuritas internasional, dan fitur-fitur ini mungkin berkembang.

Setelah instalasi, perintah `zipline ingest -b quandl` memungkinkan Anda menginstal kumpulan data Wiki `Quandl` (frekuensi harian) segera. Hasilnya berakhir di direktori `.zipline` yang secara default berada di folder *home* Anda tetapi dapat mengubah lokasinya dengan mengatur variabel lingkungan `ZIPLINE_ROOT`. Selain itu, Anda dapat merancang *bundles* Anda sendiri dengan data *OHLCV*.

Kekurangan dari *bundles* adalah mereka tidak mengizinkan Anda menyimpan data selain informasi harga dan volume. Namun, dua alternatif memungkinkan Anda mencapai hal ini: fungsi `fetch_csv()` mengunduh *DataFrames* dari sebuah URL dan dirancang untuk sumber data `Quandl` lainnya, misalnya fundamental. `Zipline` secara wajar mengharap data merujuk pada sekuritas yang sama di mana Anda telah menyediakan data *OHLCV* dan menyelaraskan *bars* sebagaimana mestinya. Tidak terlalu sulit untuk melakukan perubahan kecil pada kode sumber pustaka untuk memuat dari CSV lokal atau *HDF5* menggunakan `pandas` sebagai gantinya, dan [versi yang telah diperbaiki](https://github.com/stefan-jansen/zipline) yang disertakan dalam lingkungan `conda` `backtest` mencakup modifikasi ini.

Selain itu, `DataFrameLoader` dan `BlazeLoader` memungkinkan Anda untuk memasukkan atribut tambahan ke sebuah `Pipeline` (lihat demo `DataFrameLoader` di bagian lain bab ini). `BlazeLoader` dapat berinterface dengan banyak sumber, termasuk basis data. Namun, karena API `Pipeline` terbatas pada data harian, `fetch_csv()` akan sangat penting untuk menambahkan fitur pada frekuensi menit seperti yang akan kita lakukan di bab-bab selanjutnya.

### API Algorithm: Backtesting terjadwal

Kelas `TradingAlgorithm` mengimplementasikan API Algorithm `Zipline` dan beroperasi pada `BarData` yang telah diselaraskan dengan kalender perdagangan tertentu. Setelah pengaturan awal, *Backtesting* berjalan untuk periode yang ditentukan dan mengeksekusi logika perdagangannya saat peristiwa tertentu terjadi. Peristiwa ini didorong oleh frekuensi perdagangan harian atau menit, tetapi Anda juga dapat **menjadwalkan fungsi arbitrer** untuk mengevaluasi sinyal, menempatkan pesanan, dan menyeimbangkan kembali portofolio Anda, atau mencatat informasi tentang simulasi yang sedang berlangsung.

Anda dapat mengeksekusi sebuah algoritma dari baris perintah, dalam notebook `Jupyter`, dan dengan menggunakan metode `run_algorithm()` dari kelas `TradingAlgorithm` yang mendasarinya. Algoritma memerlukan metode `initialize()` yang dipanggil sekali saat simulasi dimulai. Ia menjaga status melalui kamus `context` dan menerima informasi yang dapat ditindaklanjuti melalui variabel `data` yang berisi data *Point-in-Time* (*PIT*) saat ini dan historis. Anda dapat menambahkan properti ke kamus `context` yang tersedia untuk semua metode `TradingAlgorithm` lainnya atau mendaftarkan *pipelines* yang melakukan pemrosesan data yang lebih kompleks, seperti menghitung *Alpha Factors* dan menyaring sekuritas.

Eksekusi algoritma terjadi melalui metode opsional yang dijadwalkan secara otomatis oleh `Zipline` atau pada interval yang ditentukan pengguna. Metode `before_trading_start()` dipanggil setiap hari sebelum pasar buka dan berfungsi utama untuk mengidentifikasi sekumpulan sekuritas yang mungkin diperdagangkan oleh algoritma pada hari itu. Metode `handle_data()` dipanggil pada frekuensi perdagangan yang diberikan, misalnya setiap menit.

Setelah selesai, algoritma mengembalikan *DataFrame* berisi metrik kinerja portofolio jika ada perdagangan, serta metrik yang ditentukan pengguna. Seperti yang ditunjukkan di [Bab 5](../../05_strategy_evaluation), outputnya kompatibel dengan [`pyfolio`](https://quantopian.github.io/pyfolio/) sehingga Anda dapat membuat lembar kinerja (*performance tearsheets*) dengan cepat.

### Masalah yang Diketahui

[Perdagangan live](https://github.com/zipline-live/zipline) sistem Anda sendiri hanya tersedia dengan `Interactive Brokers` dan tidak didukung sepenuhnya oleh Quantopian.

## Contoh Kode: Cara memuat bundle OHLCV Anda sendiri dengan data menit

Kita akan menggunakan sampel `NASDAQ100` yang disediakan oleh `AlgoSeek` yang kita perkenalkan di [Bab 2](../../02_market_and_fundamental_data/02_algoseek_intraday) untuk mendemonstrasikan cara menulis *bundle* kustom Anda sendiri untuk data pada **frekuensi menit**. Lihat [Bab 11](../../11_decision_trees_random_forests/00_custom_bundle) untuk contoh penggunaan data harian pada ekuitas Jepang.

Ada empat langkah:

1. Pisahkan data *OHLCV* Anda menjadi satu file per *ticker* dan simpan metadata, penyesuaian pemecahan saham, dan dividen.
2. Tulis skrip untuk meneruskan hasilnya ke fungsi `ingest()` yang pada gilirannya menangani penulisan *bundle* ke format `bcolz` dan `SQLite`.
3. Daftarkan *bundle* dalam skrip `extension.py` yang berada di direktori `ZIPLINE_ROOT/.zipline` (secara default di folder *home* pengguna Anda), dan buat tautan simbolis (*symlink*) untuk sumber datanya.
4. Untuk data `AlgoSeek`, kita juga menyediakan `TradingCalendar` kustom karena mencakup aktivitas perdagangan di luar jam pasar standar NYSE.

Direktori [`custom_bundles`](01_custom_bundles) berisi contoh kode.

### Menyiapkan data AlgoSeek untuk dijadikan bundle

Di [Bab 2](../../02_market_and_fundamental_data/02_algoseek_intraday), kita mengurai file harian yang berisi data *OHLCV* `AlgoSeek` `NASDAQ 100` untuk mendapatkan deret waktu untuk setiap *ticker*. Kita akan menggunakan hasil ini karena `Zipline` juga menyimpan setiap sekuritas secara individual.

Selain itu, kita mendapatkan metadata ekuitas menggunakan fungsi `get_nasdaq_symbols()` dari [`pandas-dataReader`](https://pandas-datareader.readthedocs.io/en/latest/). Terakhir, karena data Wiki `Quandl` mencakup *ticker* `NASDAQ 100` untuk periode yang relevan, kita mengekstrak penyesuaian pemecahan saham dan dividen dari basis data `SQLite` *bundle* tersebut.

Hasilnya adalah penyimpanan *HDF5* `algoseek.h5` yang berisi data harga dan volume pada sekitar 135 *ticker* serta data meta dan penyesuaian terkait. Skrip `algoseek_preprocessing` mengilustrasikan prosesnya.

### Menulis fungsi ingest bundle kustom Anda

[Dokumentasi](https://zipline.ml4trading.io/bundles.html#writing-a-new-bundle) `Zipline` menguraikan parameter yang diperlukan untuk fungsi `ingest()` yang memulai proses I/O tetapi tidak memberikan banyak detail praktis. Skrip `algoseek_1min_trades.py` menunjukkan cara menjalankan bagian ini untuk data menit.

Singkatnya, ada fungsi `load_equities()` yang menyediakan metadata, fungsi `ticker_generator()` yang memasukkan simbol ke `data_generator()` yang pada gilirannya memuat dan memformat data pasar setiap simbol, dan fungsi `algoseek_to_bundle()` yang mengintegrasikan semua bagian dan mengembalikan fungsi `ingest()` yang diinginkan.

Penyelarasan zona waktu penting karena `Zipline` menerjemahkan semua deret data ke UTC; kita menambahkan informasi zona waktu `US/Eastern` ke data *OHLCV* dan mengonversinya ke UTC. Untuk memfasilitasi eksekusi, kita membuat *symlinks* untuk skrip ini dan data `algoseek.h5` di folder `custom_data` di direktori `.zipline` yang akan kita tambahkan ke `PATH` pada langkah berikutnya agar `Zipline` menemukan informasi ini. Untuk tujuan ini, kita menjalankan perintah *shell* berikut:

1. Tetapkan jalur absolut ke direktori ini ke `SOURCE_DIR`: `export SOURCE_DIR = absolute/path/to/machine-learning-for-trading/08_strategy_workflow/04_ml4t_workflow_with_zipline/01_custom_bundles`
2. buat tautan simbolis ke:
    - `algoseek.h5` di `ZIPLINE_ROOT/.zipline`: `ln -s SOURCE_DIR/algoseek.h5 $ZIPLINE_ROOT/.zipline/custom_data/.`
    - `algoseek_1min_trades.py`: `ln -s SOURCE_DIR/algoseek_1min_trades.py $ZIPLINE_ROOT/.zipline/.`

### Mendaftarkan bundle Anda

Sebelum kita dapat menjalankan `zipline ingest -b algoseek`, kita perlu mendaftarkan *bundle* kustom kita agar `Zipline` tahu apa yang sedang kita bicarakan. Untuk tujuan ini, kita akan menambahkan baris berikut ke skrip `extension.py` di direktori `.zipline`. Anda mungkin harus membuat file ini bersama dengan beberapa masukan dan pengaturan (lihat contoh [`extension`](extension.py)).

Pendaftarannya sendiri cukup mudah tetapi menyoroti beberapa detail penting:
1. `Zipline` perlu dapat mengimpor fungsi `algoseek_to_bundle()`, sehingga lokasinya harus ada di jalur pencarian (*search path*), misalnya dengan menggunakan `sys.path.append()`.
2. Kita merujuk ke kalender kustom yang akan kita buat dan daftarkan pada langkah berikutnya.
3. Kita perlu menginformasikan `Zipline` bahwa hari perdagangan kita lebih lama dari standar enam setengah jam hari-hari NYSE untuk menghindari ketidakselarasan.

### Membuat dan mendaftarkan TradingCalendar kustom

Seperti disebutkan dalam pengenalan bagian ini, Quantopian juga menyediakan pustaka `Trading Calendar` untuk mendukung perdagangan di seluruh dunia. Paket tersebut berisi banyak contoh yang cukup mudah untuk dijadikan *subclass*. Berdasarkan kalender NYSE, kita hanya perlu menimpa waktu buka/tutup, meletakkan hasilnya di `extension.py`, dan menambahkan registrasi untuk kalender ini. Dan sekarang kita dapat merujuk ke kalender perdagangan ini untuk memastikan sebuah *Backtesting* mencakup aktivitas di luar jam pasar.

## Contoh Kode: API Pipeline - Backtesting sinyal machine learning

API [`Pipeline`](https://www.quantopian.com/docs/user-guide/tools/pipeline) memfasilitasi definisi dan komputasi *Alpha Factors* untuk lintas-bagian sekuritas dari data historis. `Pipeline` secara signifikan meningkatkan efisiensi karena mengoptimalkan komputasi di seluruh periode *Backtesting* daripada menangani setiap peristiwa secara terpisah. Dengan kata lain, ia terus mengikuti arsitektur yang didorong oleh peristiwa tetapi memvektorisasi komputasi faktor-faktor jika memungkinkan.

Sebuah `Pipeline` menggunakan kelas `Factors`, `Filters`, dan `Classifiers` untuk mendefinisikan komputasi yang menghasilkan kolom dalam tabel dengan nilai *PIT* untuk sekumpulan sekuritas. `Factors` mengambil satu atau lebih *input arrays* dari data *bar* historis dan menghasilkan satu atau lebih output untuk setiap sekuritas. Ada banyak faktor bawaan, dan Anda juga dapat merancang komputasi `CustomFactor` Anda sendiri.

Gambar berikut menunjukkan bagaimana pemuatan data menggunakan `DataFrameLoader`, penghitungan sinyal prediktif `MLSignal` menggunakan API `Pipeline`, dan berbagai aktivitas terjadwal terintegrasi dengan algoritma perdagangan keseluruhan yang dieksekusi melalui fungsi `run_algorithm()`. Kita akan membahas detail dan kode terkait di bagian ini.

![Alur Kerja Pipeline](../../assets/zip_pipe_flow.png)

Anda perlu mendaftarkan `Pipeline` Anda dengan metode `initialize()` dan kemudian dapat mengeksekusinya di setiap langkah waktu atau pada jadwal kustom. `Zipline` menyediakan banyak komputasi bawaan seperti rata-rata bergerak atau `Bollinger Bands` yang dapat digunakan untuk menghitung faktor standar dengan cepat, tetapi juga memungkinkan pembuatan faktor kustom seperti yang akan kita ilustrasikan selanjutnya.

Yang paling penting, API `Pipeline` membuat riset *Alpha Factor* menjadi modular karena memisahkan komputasi *Alpha Factor* dari algoritma lainnya, termasuk penempatan dan eksekusi pesanan perdagangan serta pembukuan kepemilikan portofolio, nilai, dan sebagainya.

Notebook [`backtesting_with_zipline`](04_ml4t_workflow_with_zipline/02_backtesting_with_zipline.ipynb) mendemonstrasikan penggunaan antarmuka `Pipeline` saat memuat prediksi *ML* dari sumber data lokal (*HDF5*) lainnya. Lebih spesifiknya, ia memuat prediksi imbal hasil harian model `lasso` yang dihasilkan di [Bab 7](../../07_linear_models) bersama dengan data harga untuk semesta kita ke dalam sebuah `Pipeline` dan menggunakan `CustomFactor` untuk memilih 10 prediksi teratas dan terbawah masing-masing sebagai posisi *long* dan *short*.

Tujuannya adalah untuk menggabungkan prediksi imbal hasil harian dengan data *OHCLV* dari *bundle* `Quandl` kita dan kemudian mengambil posisi *long* pada hingga 10 ekuitas dengan prediksi imbal hasil tertinggi dan *short* pada ekuitas dengan prediksi imbal hasil terendah, mewajibkan setidaknya lima saham di masing-masing sisi mirip dengan contoh `backtrader` di atas. Lihat komentar di notebook untuk detail implementasi.

## Contoh Kode: Cara melatih model selama backtest

Kita juga dapat mengintegrasikan pelatihan model ke dalam *Backtesting* kita. Anda dapat menemukan kode untuk contoh ujung-ke-ujung (*end-to-end*) berikut dari alur kerja *ML4T* kita di notebook `ml4t_with_zipline`.

Notebook [`ml4t_with_zipline`](04_ml4t_workflow_with_zipline/03_ml4t_with_zipline.ipynb) menunjukkan cara melatih model *ML* secara lokal sebagai bagian dari `Pipeline` menggunakan `CustomFactor` dan berbagai indikator teknis sebagai fitur untuk data `bundle` harian menggunakan alur kerja yang ditampilkan pada gambar berikut:

![Arsitektur Zipline](../../assets/zip_pipe_model_flow.png)

Tujuannya adalah untuk mereplikasi secara kasar prediksi imbal hasil harian yang kita gunakan di bab sebelumnya dan yang dihasilkan di [Bab 7](../../07_linear_models). Namun, kita akan menggunakan beberapa faktor `Pipeline` tambahan untuk mengilustrasikan penggunaannya.

Elemen baru yang utama adalah `CustomFactor` yang menerima fitur dan imbal hasil sebagai input untuk melatih model dan menghasilkan prediksi. Lihat notebook untuk komentar tentang implementasi.

## Contoh Kode: Cara menggunakan lingkungan riset di Quantopian

Notebook [`ml4t_quantopian`](04_ml4t_quantopian.ipynb) menunjukkan cara melatih model *ML* di platform Quantopian untuk memanfaatkan berbagai sumber data yang tersedia di sana.
