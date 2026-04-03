# Dari Prakiraan Volatilitas hingga Arbitrase Statistik: Model Deret Waktu Linear

Dalam bab ini, kita akan membangun model linear dinamis untuk merepresentasikan waktu secara eksplisit dan menyertakan variabel yang diamati pada interval atau jeda (*lags*) tertentu. Karakteristik utama dari data deret waktu (*time-series*) adalah urutan sekuensialnya: alih-alih sampel acak dari observasi individu seperti pada kasus data penampang (*cross-sectional*), data kita adalah realisasi tunggal dari proses stokastik yang tidak dapat kita ulangi.

Tujuan kita adalah mengidentifikasi **pola sistematis dalam deret waktu** yang membantu kita memprediksi bagaimana deret waktu akan berperilaku di masa depan. Lebih spesifik lagi, kita fokus pada model yang mengekstrak sinyal dari urutan historis output dan, secara opsional, variabel input kontemporer atau tertunda lainnya untuk memprediksi nilai output di masa depan. Misalnya, kita mungkin mencoba memprediksi imbal hasil masa depan untuk sebuah saham menggunakan imbal hasil masa lalu, dikombinasikan dengan imbal hasil historis dari tolok ukur atau variabel makroekonomi. Kita fokus pada model deret waktu linear sebelum beralih ke model non-linear seperti jaringan saraf rekuren (*recurrent*) atau konvolusional di Bagian 4.

Model deret waktu sangat populer mengingat dimensi waktu yang melekat pada trading. Aplikasi utamanya meliputi **prediksi imbal hasil dan volatilitas aset**, serta identifikasi pergerakan bersama (*co-movements*) dari deret harga aset. Data deret waktu kemungkinan akan menjadi lebih lazim seiring dengan semakin luasnya rangkaian perangkat yang terhubung yang mengumpulkan pengukuran rutin dengan konten sinyal potensial.

Kita pertama-tama memperkenalkan alat untuk mendiagnosis karakteristik deret waktu dan untuk mengekstrak fitur yang menangkap pola potensial. Kemudian kita memperkenalkan model deret waktu univariat dan multivariat dan menerapkannya untuk memprakirakan data makro dan pola volatilitas. Kita menyimpulkan dengan konsep **kointegrasi** (*cointegration*) dan cara menerapkannya untuk mengembangkan **strategi pairs trading**.

## Konten

1. [Alat untuk diagnostik dan ekstraksi fitur](#tools-for-diagnostics-and-feature-extraction)
    * [Cara menguraikan pola deret waktu](#how-to-decompose-time-series-patterns)
    * [Statistik jendela bergulir (rolling window) dan rata-rata bergerak (moving averages)](#rolling-window-statistics-and-moving-averages)
    * [Cara mengukur autokorelasi](#how-to-measure-autocorrelation)
    * [Cara mendiagnosis dan mencapai stasioneritas](#how-to-diagnose-and-achieve-stationarity)
    * [Cara menerapkan transformasi deret waktu](#how-to-apply-time-series-transformations)
    * [Cara mendiagnosis dan menangani akar unit (unit roots)](#how-to-diagnose-and-address-unit-roots)
    * [Contoh kode: bekerja dengan data deret waktu](#code-example-working-with-time-series-data)
    * [Sumber Daya](#resources)
2. [Model Deret Waktu Univariat](#univariate-time-series-models)
    * [Cara membangun model autoregresif](#how-to-build-autoregressive-models)
    * [Cara membangun model rata-rata bergerak (moving average)](#how-to-build-moving-average-models)
    * [Cara membangun model ARIMA dan ekstensinya](#how-to-build-arima-models-and-extensions)
    * [Contoh kode: memprakirakan fundamental makro dengan model ARIMA dan SARIMAX](#code-example-forecasting-macro-fundamentals-with-arima-and-sarimax-models)
    * [Cara menggunakan model deret waktu untuk memprakirakan volatilitas](#how-to-use-time-series-models-to-forecast-volatility)
    * [Cara membangun model prakiraan volatilitas](#how-to-build-a-volatility-forecasting-model)
    * [Contoh kode: prakiraan volatilitas](#code-examples-volatility-forecasts)
    * [Sumber Daya](#resources-2)
3. [Model Deret Waktu Multivariat](#multivariate-time-series-models)
    * [Model vektor autoregresif (VAR)](#the-vector-autoregressive-var-model)
    * [Contoh kode: Cara menggunakan model VAR untuk prakiraan fundamental makro](#code-example-how-to-use-the-var-model-for-macro-fundamentals-forecasts)
    * [Sumber Daya](#resources-3)
4. [Kointegrasi – deret waktu dengan tren umum](#cointegration--time-series-with-a-common-trend)
    * [Pairs trading: Arbitrase statistik dengan kointegrasi](#pairs-trading-statistical-arbitrage-with-cointegration)
    * [Pendekatan alternatif untuk memilih dan memperdagangkan aset yang bergerak bersama](#alternative-approaches-to-selecting-and-trading-comoving-assets)
    * [Contoh kode: Pairs trading dalam praktik](#code-example-pairs-trading-in-practice)
        - [Menghitung heuristik berbasis jarak untuk mengidentifikasi pasangan yang terkointegrasi](#computing-distance-based-heuristics-to-identify-cointegrated-pairs)
        - [Menghitung awal pengujian kointegrasi](#precomputing-the-cointegration-tests)
    * [Sumber Daya](#resources-4)

## Alat untuk diagnostik dan ekstraksi fitur

Sebagian besar contoh di bagian ini menggunakan data yang disediakan oleh Federal Reserve yang dapat Anda akses menggunakan `pandas datareader` yang kami perkenalkan di [Bab 2, Data Pasar dan Fundamental](../02_market_and_fundamental_data).

### Cara menguraikan pola deret waktu

Data deret waktu biasanya berisi campuran dari berbagai pola yang dapat diuraikan menjadi beberapa komponen, yang masing-masing mewakili kategori pola yang mendasarinya. Secara khusus, deret waktu sering terdiri dari komponen sistematis tren, musiman (*seasonality*), dan siklus, serta kebisingan (*noise*) non-sistematis. Komponen-komponen ini dapat dikombinasikan dalam model linear aditif, khususnya ketika fluktuasi tidak bergantung pada level deret tersebut, atau dalam model multiplikatif non-linear.

- Dokumentasi fungsionalitas Deret Waktu dan Tanggal `pandas` [docs](https://pandas.pydata.org/pandas-docs/stable/timeseries.html)
- [*Forecasting - Principles & Practice, Hyndman, R. dan Athanasopoulos, G., ch.6 'Time Series Decomposition'*](https://otexts.org/fpp2/decomposition.html)

### Statistik jendela bergulir (rolling window) dan rata-rata bergerak (moving averages)

Pustaka `pandas` menyertakan fungsionalitas yang sangat fleksibel untuk mendefinisikan berbagai jenis jendela, termasuk jendela bergulir (*rolling*), berbobot eksponensial (*exponentially weighted*), dan jendela yang berkembang (*expanding*).

- Dokumentasi fungsi jendela `pandas` [docs](https://pandas.pydata.org/pandas-docs/stable/computation.html#window-functions)

### Cara mengukur autokorelasi

Autokorelasi (juga disebut korelasi serial) mengadaptasi konsep korelasi ke konteks deret waktu: sama seperti koefisien korelasi mengukur kekuatan hubungan linear antara dua variabel, koefisien autokorelasi mengukur sejauh mana hubungan linear antara nilai deret waktu yang dipisahkan oleh jeda (*lag*) tertentu.

Kami menyajikan alat-alat berikut untuk mengukur autokorelasi:
- *autocorrelation function* (ACF)
- *partial autocorrelation function* (PACF)
- korelogram sebagai plot ACF atau PACF terhadap jumlah jeda (*lags*).

### Cara mendiagnosis dan mencapai stasioneritas

Properti statistik, seperti rata-rata, variansi, atau autokorelasi, dari deret waktu stasioner tidak bergantung pada periode, artinya properti tersebut tidak berubah dari waktu ke waktu. Oleh karena itu, stasioneritas menyiratkan bahwa deret waktu tidak memiliki tren atau efek musiman dan bahwa statistik deskriptif, seperti rata-rata atau deviasi standar, ketika dihitung untuk jendela bergulir yang berbeda, adalah konstan atau tidak banyak berubah dari waktu ke waktu.

### Cara menerapkan transformasi deret waktu

Untuk memenuhi asumsi stasioneritas model deret waktu linear, kita perlu mentransformasikan deret waktu asli, seringkali dalam beberapa langkah. Transformasi umum mencakup penerapan logaritma (alami) untuk mengubah pola pertumbuhan eksponensial menjadi tren linear dan menstabilkan variansi, atau pembedaan (*differencing*).

### Cara mendiagnosis dan menangani akar unit (unit roots)

Akar unit (*unit roots*) menimbulkan masalah khusus untuk menentukan transformasi yang akan membuat deret waktu menjadi stasioner. Dalam praktiknya, deret waktu suku bunga atau harga aset seringkali tidak stasioner, misalnya, karena tidak ada level harga di mana deret tersebut akan kembali (*revert*). Contoh paling menonjol dari deret tidak stasioner adalah *random walk*.

Karakteristik penentu dari deret tidak stasioner akar unit adalah memori panjang: karena nilai saat ini adalah jumlah dari gangguan masa lalu, inovasi besar bertahan jauh lebih lama daripada deret stasioner yang *mean-reverting*. Mengidentifikasi transformasi yang benar, dan secara khusus, jumlah dan jeda yang tepat untuk pembedaan tidak selalu jelas. Kami menyajikan beberapa heuristik untuk memandu proses tersebut.

Uji akar unit statistik adalah cara umum untuk menentukan secara objektif apakah pembedaan (tambahan) diperlukan. Ini adalah uji hipotesis statistik stasioneritas yang dirancang untuk menentukan apakah pembedaan diperlukan.

### Contoh kode: bekerja dengan data deret waktu

- Notebook [*tsa_and_stationarity*](01_tsa_and_stationarity.ipynb) mengilustrasikan konsep-yang dibahas di bagian ini.

### Sumber Daya

- [*Analysis of Financial Time Series, 3rd Edition, Ruey S. Tsay*](https://www.wiley.com/en-us/Analysis+of+Financial+Time+Series%2C+3rd+Edition-p-9780470414354)
- [*Quantitative Equity Investing: Techniques and Strategies, Frank J. Fabozzi, Sergio M. Focardi, Petter N. Kolm*](https://www.wiley.com/en-us/Quantitative+Equity+Investing%3A+Techniques+and+Strategies-p-9780470262474)
- Dokumentasi Analisis Deret Waktu `statsmodels` [docs](https://www.statsmodels.org/dev/tsa.html)

## Model Deret Waktu Univariat

Model deret waktu univariat menghubungkan nilai deret waktu pada titik waktu yang diminati ke kombinasi linear dari nilai deret yang tertunda dan kemungkinan istilah gangguan masa lalu.

Sementara model penghalusan eksponensial didasarkan pada deskripsi tren dan musiman dalam data, model ARIMA bertujuan untuk menggambarkan autokorelasi dalam data. Model ARIMA(p, d, q) memerlukan stasioneritas dan memanfaatkan dua blok bangunan:
- Istilah autoregresif (AR) yang terdiri dari nilai-p tertunda dari deret waktu.
- Istilah *Moving Average* (MA) yang berisi gangguan-q tertunda.

### Cara membangun model autoregresif

Model AR orde p bertujuan untuk menangkap ketergantungan linear antara nilai deret waktu pada jeda yang berbeda. Ini sangat mirip dengan regresi linear berganda pada nilai output yang tertunda.

### Cara membangun model rata-rata bergerak (moving average)

Model MA orde q menggunakan q gangguan masa lalu daripada nilai deret waktu yang tertunda dalam model yang menyerupai regresi. Karena kita tidak mengamati nilai gangguan *white-noise*, MA(q) bukanlah model regresi seperti yang telah kita lihat sejauh ini. Alih-alih menggunakan kuadrat terkecil (*least squares*), model MA(q) diestimasi menggunakan *maximum likelihood* (MLE).

### Cara membangun model ARIMA dan ekstensinya

Model *autoregressive integrated moving-average* ARIMA(p, d, q) menggabungkan proses AR(p) dan MA(q) untuk memanfaatkan saling melengkapi dari blok bangunan ini dan menyederhanakan pengembangan model dengan menggunakan bentuk yang lebih ringkas dan mengurangi jumlah parameter, yang pada gilirannya mengurangi risiko *Overfitting*.

- Dokumentasi Model *State-Space* `statsmodels` [docs](https://www.statsmodels.org/dev/statespace.html)

### Contoh kode: memprakirakan fundamental makro dengan model ARIMA dan SARIMAX

Kita akan membangun model SARIMAX untuk data bulanan pada deret waktu produksi industri untuk periode 1988-2017. Lihat notebook [*arima_models*](02_arima_models.ipynb) untuk detail implementasi.

### Cara menggunakan model deret waktu untuk memprakirakan volatilitas

Area aplikasi yang sangat penting untuk model deret waktu univariat adalah prediksi volatilitas. Volatilitas deret waktu keuangan biasanya tidak konstan dari waktu ke waktu tetapi berubah, dengan serangan volatilitas yang mengelompok bersama (*clustering together*). Perubahan variansi menciptakan tantangan untuk prakiraan deret waktu menggunakan model ARIMA klasik.

### Cara membangun model prakiraan volatilitas

Pengembangan model volatilitas untuk rangkaian imbal hasil aset terdiri dari empat langkah:
1. Bangun model deret waktu ARMA untuk deret waktu keuangan berdasarkan ketergantungan serial yang diungkapkan oleh ACF dan PACF.
2. Uji sisa (*residuals*) model untuk efek ARCH/GARCH, sekali lagi mengandalkan ACF dan PACF untuk deret sisa kuadrat.
3. Tentukan model volatilitas jika efek korelasi serial signifikan, dan secara bersama-sama mengestimasi persamaan rata-rata dan volatilitas.
4. Periksa model yang sesuai dengan cermat dan perbaiki jika perlu.

### Contoh kode: prakiraan volatilitas

Notebook [*arch_garch_models*](03_arch_garch_models.ipynb) mendemonstrasikan penggunaan pustaka ARCH untuk mengestimasi model deret waktu untuk prakiraan volatilitas dengan data NASDAQ.

### Sumber Daya

- NYU Stern [VLAB](https://vlab.stern.nyu.edu/)
- Pustaka ARCH
    - [dokumentasi](https://arch.readthedocs.io/en/latest/index.html) 
    - [contoh](http://nbviewer.jupyter.org/github/bashtage/arch/blob/master/examples/univariate_volatility_modeling.ipynb)

## Model Deret Waktu Multivariat

Model deret waktu multivariat dirancang untuk menangkap dinamika beberapa deret waktu secara serentak dan memanfaatkan ketergantungan di seluruh deret ini untuk prediksi yang lebih andal.

Model deret waktu univariat seperti pendekatan ARMA terbatas pada hubungan statistik antara variabel target dan nilai tertunda atau gangguan tertunda serta deret eksogen dalam kasus ARMAX. Sebaliknya, model deret waktu multivariat juga memungkinkan nilai tertunda dari deret waktu lainnya untuk memengaruhi target. Efek ini berlaku untuk semua deret, menghasilkan interaksi yang kompleks.

Selain prakiraan yang berpotensi lebih baik, deret waktu multivariat juga digunakan untuk mendapatkan wawasan tentang ketergantungan antar-deret. Misalnya, dalam ekonomi, deret waktu multivariat digunakan untuk memahami bagaimana perubahan kebijakan pada satu variabel, seperti suku bunga, dapat memengaruhi variabel lain di berbagai cakrawala waktu.

- [*New Introduction to Multiple Time Series Analysis, Lütkepohl, Helmut, Springer, 2005*](https://www.springer.com/us/book/9783540401728)

### Model vektor autoregresif (VAR)

Model vektor autoregresif VAR(p) memperluas model AR(p) ke k deret dengan membuat sistem k persamaan di mana masing-masing berisi p nilai tertunda dari semua k deret.

Model VAR(p) juga memerlukan stasioneritas, sehingga langkah-langkah awal dari pemodelan deret waktu univariat terbawa. Pertama, jelajahi deret tersebut dan tentukan transformasi yang diperlukan, lalu terapkan uji Dickey-Fuller yang diperkuat untuk memverifikasi bahwa kriteria stasioneritas terpenuhi untuk setiap deret dan terapkan transformasi lebih lanjut jika tidak. Ini dapat diestimasi dengan OLS dengan syarat informasi awal atau dengan MLE, yang setara untuk kesalahan yang berdistribusi normal tetapi tidak sebaliknya.

Jika beberapa atau semua k deret tidak stasioner akar unit, mereka mungkin terkointegrasi (*cointegrated*) (lihat bagian berikutnya). Ekstensi konsep akar unit ke beberapa deret waktu ini berarti bahwa kombinasi linear dari dua atau lebih deret adalah stasioner dan, karenanya, *mean-reverting*.

### Contoh kode: Cara menggunakan model VAR untuk prakiraan fundamental makro

Notebook [*vector_autoregressive_model*](04_vector_autoregressive_model.ipynb) mendemonstrasikan cara menggunakan `statsmodels` untuk mengestimasi model VAR untuk deret waktu fundamental makro.

### Sumber Daya

- Dokumentasi Vektor Autoregresi `statsmodels` [docs](https://www.statsmodels.org/dev/vector_ar.html)
- [*Time Series Analysis in Python with statsmodels*](https://conference.scipy.org/proceedings/scipy2011/pdfs/statsmodels.pdf), Wes McKinney, Josef Perktold, Skipper Seabold, SciPY Conference 2011.

## Kointegrasi – deret waktu dengan tren umum

Konsep deret multivariat terintegrasi diperumit oleh fakta bahwa semua komponen deret dari proses tersebut mungkin terintegrasi secara individual tetapi prosesnya tidak terintegrasi secara bersama dalam arti bahwa satu atau lebih kombinasi linear dari deret tersebut ada yang menghasilkan deret stasioner baru.

Dengan kata lain, kombinasi dari dua deret yang terkointegrasi memiliki rata-rata stabil di mana kombinasi linear ini kembali (*reverts*). Deret multivariat dengan karakteristik ini dikatakan terkointegrasi. Ini juga berlaku ketika deret individu terintegrasi dengan orde yang lebih tinggi dan kombinasi linear mengurangi keseluruhan orde integrasi.

Kami mendemonstrasikan dua pendekatan utama untuk pengujian kointegrasi:
- Metode dua langkah Engle–Granger.
- Prosedur Johansen.

### Pairs trading: Arbitrase statistik dengan kointegrasi

Arbitrase statistik mengacu pada strategi yang menggunakan beberapa model atau metode statistik untuk mengambil keuntungan dari apa yang tampak seperti kesalahan penetapan harga relatif aset sambil mempertahankan tingkat netralitas pasar.

*Pairs trading* adalah strategi yang secara konseptual lugas yang telah digunakan oleh para trader algoritmik setidaknya sejak pertengahan tahun delapan puluhan (Gatev, Goetzmann, dan Rouwenhorst 2006). Tujuannya adalah untuk menemukan dua aset yang harganya secara historis bergerak bersama, melacak *spread* (perbedaan antara harga mereka), dan, setelah *spread* melebar, membeli pecundang (*loser*) yang telah jatuh di bawah tren umum dan melakukan *short* pada pemenang (*winner*). Jika hubungan tetap bertahan, kaki beli (*long*) dan/atau kaki jual (*short*) akan memberikan keuntungan saat harga menyatu dan posisi ditutup.

Pendekatan ini meluas ke konteks multivariat dengan membentuk keranjang dari beberapa sekuritas dan memperdagangkan satu aset terhadap satu keranjang atau dua keranjang satu sama lain.

Dalam praktiknya, strategi ini memerlukan dua langkah:
1. Fase pembentukan (*Formation phase*): Identifikasi sekuritas yang memiliki hubungan *mean-reverting* jangka panjang. Idealnya, *spread* harus memiliki variansi yang tinggi untuk memungkinkan perdagangan menguntungkan yang sering terjadi sambil tetap kembali ke tren umum secara andal.
2. Fase perdagangan (*Trading phase*): Memicu aturan masuk dan keluar perdagangan saat pergerakan harga menyebabkan *spread* menyimpang dan menyatu.

Beberapa pendekatan untuk fase pembentukan dan perdagangan telah muncul dari penelitian yang semakin aktif di area ini di berbagai kelas aset selama beberapa tahun terakhir. Sub-bagian berikutnya menguraikan perbedaan utama sebelum kita menyelami contoh aplikasi.

### Pendekatan alternatif untuk memilih dan memperdagangkan aset yang bergerak bersama

Sebuah survei komprehensif baru-baru ini tentang strategi *pairs trading* [*Statistical Arbitrage Pairs Trading Strategies: Review and Outlook*](https://www.iwf.rw.fau.de/files/2016/03/09-2015.pdf), Krauss (2017) mengidentifikasi empat metodologi yang berbeda ditambah sejumlah pendekatan lain yang lebih baru, termasuk prakiraan berbasis *ML*:

- Pendekatan **Jarak** (*Distance*): Metode tertua dan paling banyak dipelajari yang mengidentifikasi pasangan kandidat dengan metrik jarak seperti korelasi dan menggunakan ambang batas non-parametrik seperti *Bollinger Bands* untuk memicu perdagangan masuk dan keluar. Kesederhanaan komputasi memungkinkan aplikasi skala besar dengan profitabilitas yang terbukti di berbagai pasar dan kelas aset untuk periode waktu yang lama sejak Gatev, dkk. (2006). Namun, kinerjanya telah menurun baru-baru ini.
- Pendekatan **Kointegrasi**: Seperti yang diuraikan sebelumnya, pendekatan ini mengandalkan model ekonometri dari hubungan jangka panjang di antara dua atau lebih variabel dan memungkinkan uji statistik yang menjanjikan keandalan lebih daripada metrik jarak sederhana. Contoh dalam kategori ini menggunakan prosedur Engle-Granger dan Johansen untuk mengidentifikasi pasangan dan keranjang sekuritas serta heuristik sederhana yang bertujuan untuk menangkap konsep tersebut (Vidyamurthy 2004). Aturan perdagangan sering menyerupai ambang batas sederhana yang digunakan dengan metrik jarak.
- Pendekatan **Deret Waktu**: Dengan fokus pada fase perdagangan, strategi dalam kategori ini bertujuan untuk memodelkan *spread* sebagai proses stokastik *mean-reverting* dan mengoptimalkan aturan masuk dan keluar yang sesuai (Elliott, Hoek, dan Malcolm 2005). Ini mengasumsikan pasangan yang menjanjikan telah diidentifikasi.
- Pendekatan **Kontrol Stokastik**: Serupa dengan pendekatan deret waktu, tujuannya adalah mengoptimalkan aturan perdagangan menggunakan teori kontrol stokastik untuk menemukan fungsi nilai dan kebijakan guna menghasilkan portofolio optimal (Liu dan Timmermann 2013). Kita akan membahas jenis pendekatan ini di Bab 21, *Reinforcement Learning*.
- **Pendekatan lain**: Selain identifikasi pasangan berdasarkan pembelajaran tidak diawasi seperti analisis komponen utama (lihat Bab 13, *Unsupervised Learning*) dan model statistik seperti copula (Patton 2012), *Machine Learning* telah menjadi populer baru-baru ini untuk mengidentifikasi pasangan berdasarkan prakiraan harga atau imbal hasil relatif mereka (Huck 2019). Kita akan membahas beberapa algoritma *ML* yang dapat digunakan untuk tujuan ini dan mengilustrasikan strategi *pairs trading* multivariat yang sesuai di bab-bab mendatang.

### Contoh kode: Pairs trading dalam praktik

**Pendekatan jarak** mengidentifikasi pasangan menggunakan korelasi harga aset (yang dinormalisasi) atau imbal hasilnya dan bersifat sederhana serta jauh lebih ringan secara komputasi daripada uji kointegrasi.
- Notebook [*cointegration_tests*](05_cointegration_tests.ipynb) mengilustrasikan hal ini untuk sampel ~150 saham dengan data harian selama empat tahun: dibutuhkan ~30ms untuk menghitung korelasi dengan imbal hasil sebuah ETF, dibandingkan dengan 18 detik untuk serangkaian uji kointegrasi (menggunakan `statsmodels`) - 600 kali lebih lambat.

Keunggulan kecepatan sangat berharga karena jumlah pasangan potensial adalah produk dari jumlah kandidat yang akan dipertimbangkan di kedua sisi sehingga mengevaluasi kombinasi 100 saham dan 100 ETF memerlukan perbandingan 10.000 pengujian (kami akan membahas tantangan bias pengujian ganda di bawah).

Di sisi lain, metrik jarak belum tentu memilih pasangan yang paling menguntungkan: korelasi dimaksimalkan untuk pergerakan bersama yang sempurna yang pada gilirannya menghilangkan peluang perdagangan yang sebenarnya. Studi empiris mengonfirmasi bahwa volatilitas *spread* harga dari pasangan terkointegrasi hampir dua kali lebih tinggi daripada volatilitas *spread* harga dari pasangan jarak (Huck dan Afawubo 2015).

Untuk menyeimbangkan pertukaran antara biaya komputasi dan kualitas pasangan yang dihasilkan, Krauss (2017) merekomendasikan prosedur yang menggabungkan kedua pendekatan berdasarkan tinjauan literaturnya:
1. Pilih pasangan dengan *spread* stabil yang menunjukkan sedikit penyimpangan (*drift*) untuk mengurangi jumlah kandidat.
2. Uji pasangan yang tersisa dengan variansi *spread* tertinggi untuk kointegrasi.

Proses ini bertujuan untuk memilih pasangan terkointegrasi dengan risiko divergensi yang lebih rendah sambil memastikan *spread* yang lebih volatil yang pada gilirannya menghasilkan peluang keuntungan yang lebih tinggi.

Sejumlah besar pengujian memperkenalkan bias *data snooping* seperti yang dibahas di Bab 6, Alur Kerja *Machine Learning*: pengujian berulang kemungkinan akan meningkatkan jumlah hasil positif palsu (*false positives*) yang secara keliru menolak hipotesis nol tidak ada kointegrasi. Meskipun signifikansi statistik mungkin tidak diperlukan untuk perdagangan yang menguntungkan (Chan 2008), sebuah studi tentang pasangan komoditas (Cummins dan Bucca 2012) menunjukkan bahwa mengendalikan tingkat kesalahan sesama kelompok (*familywise error rate*) untuk meningkatkan kekuatan pengujian menurut Romano dan Wolf (2010) dapat menghasilkan kinerja yang lebih baik.

#### Menghitung heuristik berbasis jarak untuk mengidentifikasi pasangan yang terkointegrasi

- Notebook [*cointegration_tests*](05_cointegration_tests.ipynb) melihat lebih dekat betapa prediktifnya berbagai heuristik untuk tingkat pergerakan bersama harga aset untuk hasil pengujian kointegrasi. Contoh kode menggunakan sampel 172 saham dan 138 ETF yang diperdagangkan di NYSE dan NASDAQ dengan data harian dari 2010 - 2019 yang disediakan oleh Stooq.

Sekuritas tersebut mewakili volume dolar rata-rata terbesar selama periode sampel dalam kelas masing-masing; aset yang sangat berkorelasi dan stasioner telah dihapus. Lihat notebook [*create_datasets*](../data/create_datasets.ipynb) di folder data repositori GitHub untuk instruksi pengunduhan data dan notebook `cointegration_tests` untuk kode yang relevan serta detail prapemrosesan dan eksplorasi tambahan.

#### Menghitung awal pengujian kointegrasi

Notebook [*statistical_arbitrage_with_cointegrated_pairs*](06_statistical_arbitrage_with_cointegrated_pairs.ipynb) mengimplementasikan strategi arbitrase statistik berdasarkan kointegrasi untuk sampel saham dan ETF serta periode 2017-2019.

Pertama-tama ia menghasilkan dan menyimpan uji kointegrasi untuk semua pasangan kandidat dan sinyal perdagangan yang dihasilkan sebelum kita melakukan *Backtesting* strategi berdasarkan sinyal-sinyal ini mengingat intensitas komputasi dari proses tersebut.

### Sumber Daya

- Quantopian menawarkan berbagai sumber daya tentang *pairs trading*:
    - [*Introduction to Pairs Trading*](https://www.quantopian.com/lectures/introduction-to-pairs-trading)
    - [*Quantopian Johansen*](https://www.quantopian.com/posts/trading-baskets-co-integrated-with-spy)
    - [*Quantopian PT*](https://www.quantopian.com/posts/how-to-build-a-pairs-trading-strategy-on-quantopian)
    - [*Pairs Trading Basics: Correlation, Cointegration And Strategy*](https://blog.quantinsti.com/pairs-trading-basics/)
- Postingan blog tambahan meliputi:
    - [*Pairs Trading using Data-Driven Techniques: Simple Trading Strategies Part 3*](https://medium.com/auquan/pairs-trading-data-science-7dbedafcfe5a)
    - [*Pairs Trading Johansen & Kalman*](https://letianzj.github.io/kalman-filter-pairs-trading.html)
    - [*Copulas*](https://twiecki.io/blog/2018/05/03/copulas/) oleh Thomas Wiecki.
