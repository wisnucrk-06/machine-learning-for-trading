# Data Pasar & Fundamental: Sumber dan Teknik

Data selalu menjadi pendorong utama dalam perdagangan, dan para trader sejak lama telah berupaya mendapatkan keuntungan dari akses ke informasi yang lebih unggul. Upaya-upaya ini setidaknya berawal dari rumor bahwa Keluarga Rothschild mendapat keuntungan besar dari pembelian obligasi setelah mendapatkan berita lebih awal tentang kemenangan Inggris di Waterloo yang dibawa oleh burung merpati melintasi saluran tersebut.

Saat ini, investasi dalam akses data yang lebih cepat berbentuk konsorsium *Go West* dari perusahaan-perusahaan **High-Frequency Trading** (HFT) terkemuka yang menghubungkan *Chicago Mercantile Exchange* (CME) dengan Tokyo. Latensi pulang-pergi antara CME dan bursa BATS di New York telah turun mendekati batas teoritis delapan milidetik karena para trader bersaing untuk mengeksploitasi peluang arbitrase. Pada saat yang sama, regulator dan bursa telah mulai memperkenalkan "polisi tidur" (*speed bumps*) yang memperlambat perdagangan untuk membatasi efek samping pada kompetisi akibat akses informasi yang tidak merata.

Secara tradisional, investor sebagian besar mengandalkan **data pasar dan fundamental yang tersedia untuk publik**. Upaya untuk membuat atau memperoleh kumpulan data pribadi, misalnya melalui survei eksklusif, masih terbatas. Strategi konvensional fokus pada fundamental ekuitas dan membangun model keuangan pada laporan keuangan yang dilaporkan, kemungkinan digabungkan dengan data industri atau makro untuk memproyeksikan laba per saham (*earnings per share*) dan harga saham. Sebagai alternatif, mereka memanfaatkan analisis teknis untuk mengekstrak sinyal dari data pasar menggunakan indikator yang dihitung dari informasi harga dan volume.

**Algoritma *Machine Learning* (ML)** menjanjikan eksploitasi data pasar dan fundamental secara lebih efisien daripada aturan dan heuristik yang ditentukan manusia, terutama bila digabungkan dengan data alternatif, topik pada bab berikutnya. Kami akan mengilustrasikan cara menerapkan algoritma *ML* mulai dari model linear hingga jaringan saraf rekuren (*Recurrent Neural Networks* - RNN) pada data pasar dan fundamental serta menghasilkan sinyal yang dapat diperdagangkan.

Bab ini memperkenalkan sumber data pasar dan fundamental serta menjelaskan bagaimana mereka mencerminkan lingkungan tempat mereka dibuat. Detail dari **lingkungan perdagangan** penting tidak hanya untuk interpretasi data pasar yang tepat tetapi juga untuk desain dan eksekusi strategi Anda serta implementasi simulasi *Backtesting* yang realistis. Kami juga mengilustrasikan cara mengakses dan bekerja dengan data perdagangan dan laporan keuangan dari berbagai sumber menggunakan Python.

## Konten

1. [Data pasar mencerminkan lingkungan perdagangan](#market-data-reflects-the-trading-environment)
    * [Mikrostruktur pasar: Seluk-beluk perdagangan](#market-microstructure-the-nuts-and-bolts-of-trading)
2. [Bekerja dengan data pasar frekuensi tinggi](#working-with-high-frequency-market-data)
    * [Cara bekerja dengan data order book NASDAQ](#how-to-work-with-nasdaq-order-book-data)
    * [Bagaimana perdagangan dikomunikasikan: Protokol FIX](#how-trades-are-communicated-the-fix-protocol)
    * [Umpan data NASDAQ TotalView-ITCH](#the-nasdaq-totalview-itch-data-feed)
        - [Contoh Kode: Mengurai dan menormalisasi data tick](#code-example-parsing-and-normalizing-tick-data-)
        - [Sumber Daya Tambahan](#additional-resources)
    * [AlgoSeek minute bars: Data kuotasi dan perdagangan ekuitas](#algoseek-minute-bars-equity-quote-and-trade-data)
        - [Dari umpan terkonsolidasi ke bar menit](#from-the-consolidated-feed-to-minute-bars)
        - [Contoh Kode: Cara memproses data intraday AlgoSeek](#code-example-how-to-process-algoseek-intraday-data)
3. [Akses API ke Data Pasar](#api-access-to-market-data)
    * [Akses data jarak jauh menggunakan pandas](#remote-data-access-using-pandas)
    * [Contoh Kode](#code-examples)
    * [Sumber data](#data-sources)
    * [Berita Industri](#industry-news)
4. [Cara bekerja dengan data Fundamental](#how-to-work-with-fundamental-data)
    * [Data laporan keuangan](#financial-statement-data)
    * [Pemrosesan otomatis menggunakan markup XBRL](#automated-processing-using-xbrl-markup)
    * [Contoh Kode: Membangun deret waktu data fundamental](#code-example-building-a-fundamental-data-time-series)
    * [Sumber data fundamental lainnya](#other-fundamental-data-sources)
5. [Penyimpanan data yang efisien dengan pandas](#efficient-data-storage-with-pandas)
    * [Contoh Kode](#code-example)

## Data pasar mencerminkan lingkungan perdagangan

Data pasar adalah produk dari bagaimana trader menempatkan pesanan untuk instrumen keuangan secara langsung atau melalui perantara di salah satu dari banyak pasar, dan bagaimana pesanan tersebut diproses serta bagaimana harga ditetapkan dengan mempertemukan permintaan dan penawaran. Hasilnya, data tersebut mencerminkan lingkungan institusional tempat perdagangan berlangsung, termasuk aturan dan regulasi yang mengatur pesanan, eksekusi perdagangan, dan pembentukan harga. Lihat [Harris](https://global.oup.com/ushe/product/trading-and-exchanges-9780195144703?cc=us&lang=en&) (2003) untuk gambaran global dan [Jones](https://www0.gsb.columbia.edu/faculty/cjones/papers/2018.08.31%20US%20Equity%20Market%20Data%20Paper.pdf) (2018) untuk detail pasar AS.

Trader algoritmik menggunakan algoritma, termasuk *ML*, untuk menganalisis aliran pesanan beli dan jual serta statistik volume dan harga yang dihasilkan guna mengekstrak sinyal perdagangan yang menangkap wawasan, misalnya, tentang dinamika permintaan-penawaran atau perilaku peserta pasar tertentu. Bagian ini meninjau fitur-fitur institusional yang berdampak pada simulasi strategi perdagangan selama *Backtesting* sebelum kita mulai bekerja dengan data *tick* aktual yang dihasilkan oleh salah satu lingkungan tersebut, yaitu NASDAQ.

### Mikrostruktur pasar: Seluk-beluk perdagangan

Mikrostruktur pasar mempelajari bagaimana lingkungan institusional memengaruhi proses perdagangan dan membentuk hasil seperti penemuan harga (*price discovery*), *bid-ask spreads* dan kuotasi, perilaku perdagangan intraday, dan biaya transaksi. Ini adalah salah satu bidang penelitian keuangan yang tumbuh paling cepat, didorong oleh perkembangan pesat perdagangan algoritmik dan elektronik.

Saat ini, dana lindung nilai (*hedge funds*) mensponsori analis internal untuk melacak detail rumit yang berkembang pesat dan memastikan eksekusi pada harga pasar terbaik serta merancang strategi yang mengeksploitasi gesekan pasar. Bagian ini memberikan gambaran singkat tentang konsep-konsep kunci, yaitu berbagai tempat perdagangan dan tipe pesanan, sebelum kita menyelami data yang dihasilkan oleh perdagangan.

- [Trading and Exchanges - Market Microstructure for Practitioners](https://global.oup.com/ushe/product/trading-and-exchanges-9780195144703?cc=us&lang=en&), Larry Harris, Oxford University Press, 2003
- [Understanding the Market for Us Equity Market Data](https://www0.gsb.columbia.edu/faculty/cjones/papers/2018.08.31%20US%20Equity%20Market%20Data%20Paper.pdf), Charles Jones, NYSE, 2018 
- [World Federation of Exchanges](https://www.world-exchanges.org/our-work/statistics)
- [Econophysics of Order-driven Markets](https://www.springer.com/gp/book/9788847017658), Abergel et al, 2011
    - Menyajikan ide dan penelitian dari berbagai komunitas (fisikawan, ekonom, matematikawan, insinyur keuangan) tentang pemodelan dan analisis pasar yang didorong oleh pesanan (*order-driven markets*). Ketertarikan utama dalam studi ini adalah mekanisme yang mengarah pada keteraturan statistik dari statistik harga. Hasil yang berkaitan dengan masalah penting lainnya seperti dampak pasar, profitabilitas strategi perdagangan, atau model matematika untuk efek mikrostruktur, juga disajikan.

## Bekerja dengan data pasar frekuensi tinggi

Dua kategori data pasar mencakup ribuan perusahaan yang terdaftar di bursa AS yang diperdagangkan di bawah Reg NMS: Umpan terkonsolidasi menggabungkan data perdagangan dan kuotasi dari setiap tempat perdagangan, sedangkan setiap bursa individu menawarkan produk eksklusif dengan informasi aktivitas tambahan untuk tempat tersebut.

Dalam bagian ini, pertama-tama kita akan menyajikan data aliran pesanan eksklusif yang disediakan oleh NASDAQ yang merepresentasikan aliran aktual dari pesanan, perdagangan, dan harga yang dihasilkan saat terjadi secara *tick-by-tick*. Kemudian, kita mendemonstrasikan cara meregulasi aliran data kontinu yang tiba pada interval tidak teratur ini menjadi *bars* dengan durasi tetap. Terakhir, kita memperkenalkan data ekuitas *minute bar* AlgoSeek yang berisi informasi perdagangan dan kuotasi terkonsolidasi. Dalam setiap kasus, kita mengilustrasikan cara bekerja dengan data menggunakan Python sehingga Anda dapat memanfaatkan sumber-sumber ini untuk strategi perdagangan Anda.

### Cara bekerja dengan data order book NASDAQ

Sumber utama data pasar adalah *order book*, yang diperbarui secara *real-time* sepanjang hari untuk mencerminkan semua aktivitas perdagangan. Bursa biasanya menawarkan data ini sebagai layanan *real-time* berbayar, namun mungkin menyediakan beberapa data historis secara gratis.

Di Amerika Serikat, pasar saham menyediakan kuotasi dalam tiga tingkatan, yaitu Level I, II, dan III yang menawarkan informasi dan kapabilitas yang semakin granular:
- Level I: informasi harga beli (*bid*) dan harga jual (*ask*) *real-time*, seperti yang tersedia dari banyak sumber daring.
- Level II: menambahkan informasi tentang harga *bid* dan *ask* oleh pembuat pasar khusus serta ukuran dan waktu transaksi terkini untuk wawasan yang lebih baik tentang likuiditas suatu ekuitas.
- Level III: menambahkan kemampuan untuk memasukkan atau mengubah kuotasi, mengeksekusi pesanan, dan mengonfirmasi perdagangan, dan hanya tersedia untuk pembuat pasar dan perusahaan anggota bursa. Akses ke kuotasi Level III memungkinkan pialang terdaftar untuk memenuhi persyaratan eksekusi terbaik.

Aktivitas perdagangan tercermin dalam banyak pesan tentang pesanan yang dikirim oleh peserta pasar. Pesan-pesan ini biasanya menyesuaikan dengan protokol komunikasi elektronik *Financial Information eXchange* (FIX) untuk pertukaran transaksi sekuritas dan data pasar secara *real-time* atau protokol bursa asli.

- [The Limit Order Book](https://arxiv.org/pdf/1012.0349.pdf)
- [Feature Engineering for Mid-Price Prediction With Deep Learning](https://arxiv.org/abs/1904.05384)
- [Price jump prediction in Limit Order Book](https://arxiv.org/pdf/1204.1381.pdf)
- [Handling and visualizing order book data](https://github.com/0b01/recurrent-autoencoder/blob/master/Visualizing%20order%20book.ipynb) oleh Ricky Han

### Bagaimana perdagangan dikomunikasikan: Protokol FIX

Aktivitas perdagangan tercermin dalam banyak pesan tentang pesanan perdagangan yang dikirim oleh peserta pasar. Pesan-pesan ini biasanya menyesuaikan dengan protokol komunikasi elektronik *Financial Information eXchange* (FIX) untuk pertukaran transaksi sekuritas dan data pasar secara *real-time* atau protokol bursa asli.

- [FIX Trading Standards](https://www.fixtrading.org/standards/)
- Python: [Simplefix](https://github.com/da4089/simplefix)
- Versi C++: [quickfixengine](http://www.quickfixengine.org/)
- Antarmuka [Interactive Brokers](https://www.interactivebrokers.com/en/index.php?f=4988)

### Umpan data NASDAQ TotalView-ITCH

Meskipun FIX memiliki pangsa pasar besar yang dominan, bursa juga menawarkan protokol asli. Nasdaq menawarkan protokol umpan data langsung TotalView ITCH yang memungkinkan pelanggan untuk melacak pesanan individu untuk instrumen ekuitas mulai dari penempatan hingga eksekusi atau pembatalan.

- [Spesifikasi](http://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHspecification.pdf) ITCH
- [Contoh File](ftp://emi.nasdaq.com/ITCH/)

#### Contoh Kode: Mengurai dan menormalisasi data tick

- Folder [NASDAQ TotalView ITCH Order Book](01_NASDAQ_TotalView-ITCH_Order_Book) berisi notebook untuk
    - mengunduh contoh data *tick* NASDAQ Total View,
    - mengurai pesan dari data sumber biner
    - merekonstruksi *order book* untuk saham tertentu
    - memvisualisasikan data aliran pesanan
    - menormalisasi data *tick*
- Layanan Data Biner: modul [`struct`](https://docs.python.org/3/library/struct.html)

#### Sumber Daya Tambahan

 - Protokol bursa asli [di seluruh dunia](https://en.wikipedia.org/wiki/List_of_electronic_trading_protocols_
 - [High-frequency trading in a limit order book](https://www.math.nyu.edu/faculty/avellane/HighFrequencyTrading.pdf), Avellaneda dan Stoikov, Quantitative Finance, Vol. 8, No. 3, April 2008, 217–224
 - [Using a Simulator to Develop Execution Algorithms](http://www.math.ualberta.ca/~cfrei/PIMS/Almgren5.pdf), Robert Almgren, quantitative brokers, 2016
 - [Backtesting Microstructure Strategies](https://rickyhan.com/jekyll/update/2019/12/22/how-to-simulate-market-microstructure.html), Ricky Han, 2019
 - [Optimal High-Frequency Market Making](http://stanford.edu/class/msande448/2018/Final/Reports/gr5.pdf), Fushimi et al, 2018
 - [Simulating and analyzing order book data: The queue-reactive model](https://arxiv.org/pdf/1312.0563.pdf), Huan et al, 2014
 - [How does latent liquidity get revealed in the limit order book?](https://arxiv.org/pdf/1808.09677.pdf), Dall’Amico et al, 2018

### AlgoSeek minute bars: Data kuotasi dan perdagangan ekuitas

AlgoSeek menyediakan data intraday historis dengan kualitas yang sebelumnya hanya tersedia bagi investor institusi. *AlgoSeek Equity bars* menyediakan data kuotasi dan perdagangan intraday yang sangat detail dalam format yang ramah pengguna yang bertujuan memudahkan desain dan *Backtesting* strategi intraday yang didorong oleh *ML*. Seperti yang akan kita lihat, data tersebut mencakup tidak hanya informasi OHLCV tetapi juga informasi tentang *bid-ask spread* dan jumlah *ticks* dengan pergerakan harga naik dan turun, di antara yang lainnya.
AlgoSeek telah berbaik hati menyediakan contoh data *minute bar* untuk saham-saham NASDAQ 100 dari periode 2013-2017 untuk tujuan demonstrasi dan akan menyediakan subset data ini bagi pembaca buku ini.

#### Dari umpan terkonsolidasi ke bar menit

*AlgoSeek minute bars* didasarkan pada data yang disediakan oleh *Securities Information Processor* (SIP) yang mengelola umpan terkonsolidasi yang disebutkan di awal bagian ini. Anda dapat menemukan dokumentasinya di https://www.algoseek.com/data-drive.html.

Bidang data kuotasi dan perdagangan
Data *minute bar* berisi hingga 54 bidang. Ada delapan bidang untuk elemen pembukaan (*open*), tertinggi (*high*), terendah (*low*), dan penutupan (*close*) dari *bar*, yaitu:
- Cap waktu untuk *bar* dan perdagangan terkait
- Harga dan ukuran untuk kuotasi *bid-ask* yang berlaku dan perdagangan yang relevan

Ada juga 14 titik data dengan informasi volume untuk periode *bar*:
- Jumlah saham dan perdagangan terkait
- Volume perdagangan pada atau di bawah *bid*, di antara kuotasi *bid* dan titik tengah (*midpoint*), pada titik tengah, di antara titik tengah dan kuotasi *ask*, serta pada atau di atas *ask*, serta untuk persilangan (*crosses*)
- Jumlah saham yang diperdagangkan dengan *up-ticks* atau *down-ticks*, yaitu saat harga naik atau turun, serta saat harga tidak berubah, dibedakan berdasarkan arah pergerakan harga sebelumnya

#### Contoh Kode: Cara memproses data intraday AlgoSeek

Direktori [`algoseek_intraday`](02_algoseek_intraday) berisi instruksi tentang cara mengunduh contoh data dari AlgoSeek.

- Informasi ini akan segera disediakan.

## Akses API ke Data Pasar

Ada beberapa pilihan untuk mengakses data pasar via API menggunakan Python. Dalam bab ini, pertama-tama kami menyajikan beberapa sumber yang terintegrasi dalam pustaka [`pandas`](https://pandas.pydata.org/). Kemudian kami memperkenalkan secara singkat platform perdagangan Quantopian, penyedia data Quandl (diakuisisi oleh NASDAQ pada 12/2018) dan pustaka *Backtesting* [`zipline`](https://github.com/quantopian/zipline) yang akan kita gunakan nanti di buku ini, serta mencantumkan beberapa pilihan tambahan untuk mengakses berbagai tipe data pasar. Direktori [`data_providers`](03_data_providers) berisi beberapa notebook yang mengilustrasikan penggunaan pilihan-pilihan tersebut.

### Akses data jarak jauh menggunakan pandas

- Dokumentasi [`read_html`](https://pandas.pydata.org/pandas-docs/stable/)
- Konstituen S&P 500 dari [Wikipedia](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies)
- Dokumentasi [`pandas-datareader`](https://pandas-datareader.readthedocs.io/en/latest/index.html)

### Contoh Kode

Folder [`data_providers`](03_data_providers) berisi contoh untuk menggunakan berbagai penyedia data.
1. Akses data jarak jauh menggunakan [pandas DataReader](03_data_providers/01_pandas_datareader_demo.ipynb)
2. Mengunduh data pasar dan fundamental dengan [yfinance](03_data_providers/02_yfinance_demo.ipynb)
3. Mengurai Data Tick Limit Order dari [LOBSTER](03_data_providers/03_lobster_itch_data.ipynb)
4. [Demo API Quandl](03_data_providers/04_quandl_demo.ipynb)
5. [Akses data Zipline](03_data_providers/05_zipline_data_demo.ipynb)

### Sumber data

- Dokumentasi [Quandl](https://docs.quandl.com/docs) dan [API Python](https://www.quandl.com/tools/python﻿)
- [yfinance](https://github.com/ranaroussi/yfinance)
- [Quantopian](https://www.quantopian.com/posts)
- [Zipline](https://zipline.ml4trading.io/﻿)
- [LOBSTER](https://lobsterdata.com/)
- [The Investor Exchange](https://iextrading.com/﻿)
- Infrastruktur data keuangan [IEX Cloud](https://iexcloud.io/)
- [Money.net](https://www.money.net/)
- [Trading Economic](https://tradingeconomics.com/)
- [Barchart](https://www.barchart.com/)
- [Alpha Vantage](https://www.alphavantage.co/﻿)
- [Alpha Trading Labs](https://www.alphatradinglabs.com/)
- Alat pasar saham [Tiingo](https://www.tiingo.com/)

### Berita Industri

- [Bloomberg and Reuters lose data share to smaller rivals](https://www.ft.com/content/622855dc-2d31-11e8-9b4b-bc4b9f08f381), FT, 2018

## Cara bekerja dengan data Fundamental

Data fundamental berkaitan dengan pendorong ekonomi yang menentukan nilai sekuritas. Sifat data bergantung pada kelas aset:
- Untuk ekuitas dan kredit korporasi, ini mencakup laporan keuangan perusahaan serta data industri dan ekonomi luas.
- Untuk obligasi pemerintah, ini mencakup data makro internasional dan nilai tukar mata uang asing.
- Untuk komoditas, ini mencakup determinan penawaran dan permintaan spesifik aset, seperti data cuaca untuk tanaman pangan.

Kami akan fokus pada fundamental ekuitas untuk AS, di mana data lebih mudah diakses. Ada sekitar 13.000+ perusahaan publik di seluruh dunia yang menghasilkan 2 juta halaman laporan tahunan dan 30.000+ jam panggilan laba. Dalam perdagangan algoritmik, data fundamental dan fitur yang direkayasa dari data ini dapat digunakan untuk menurunkan sinyal perdagangan secara langsung, misalnya sebagai indikator nilai, dan merupakan masukan penting bagi model prediktif, termasuk model *Machine Learning*.

### Data laporan keuangan

*Securities and Exchange Commission* (SEC) mewajibkan penerbit instrumen di AS, yaitu perusahaan terbuka dan sekuritas, termasuk reksa dana untuk menyerahkan tiga laporan keuangan triwulanan (Form 10-Q) dan satu laporan tahunan (Form 10-K), selain berbagai persyaratan pelaporan regulasi lainnya.

Sejak awal 1990-an, SEC menyediakan laporan-laporan ini melalui sistem *Electronic Data Gathering, Analysis, and Retrieval* (EDGAR). Laporan tersebut merupakan sumber data utama untuk analisis fundamental ekuitas dan sekuritas lainnya, seperti kredit korporasi, di mana nilainya bergantung pada prospek bisnis dan kesehatan keuangan penerbit.

### Pemrosesan otomatis menggunakan markup XBRL

Analisis otomatis dari pelaporan regulasi menjadi jauh lebih mudah sejak SEC memperkenalkan XBRL, standar global yang bebas, terbuka, dan universal untuk representasi dan pertukaran laporan bisnis secara elektronik. XBRL didasarkan pada XML; ia mengandalkan [taksonomi](https://www.sec.gov/dera/data/edgar-log-file-data-set.html) yang mendefinisikan arti dari elemen-elemen laporan dan memetakan ke label yang menonjolkan informasi terkait dalam versi elektronik laporan tersebut. Salah satu taksonomi tersebut mewakili *US Generally Accepted Accounting Principles* (GAAP).

SEC memperkenalkan pelaporan XBRL sukarela pada tahun 2005 sebagai respons terhadap skandal akuntansi sebelum mewajibkan format ini bagi semua pelapor sejak 2009 dan terus memperluas cakupan wajib ke pelaporan regulasi lainnya. SEC mengelola situs web yang mencantumkan taksonomi saat ini yang membentuk konten dari laporan yang berbeda dan dapat digunakan untuk mengekstrak item spesifik.

Ada beberapa cara untuk melacak dan mengakses data fundamental yang dilaporkan ke SEC:
- Sebagai bagian dari [*EDGAR Public Dissemination Service*](https://www.sec.gov/oit/announcement/public-dissemination-service-system-contact.html) (PDS), umpan elektronik dari pelaporan yang diterima tersedia dengan biaya tertentu.
- SEC memperbarui [umpan RSS](https://www.sec.gov/structureddata/rss-feeds-submitted-filings) setiap 10 menit, yang mencantumkan pengiriman keterbukaan yang terstruktur.
- Ada [file indeks](https://www.sec.gov/edgar/searchedgar/accessing-edgar-data.htm) publik untuk pengambilan semua laporan melalui FTP untuk pemrosesan otomatis.
- Kumpulan data laporan keuangan (dan catatan) berisi data XBRL yang telah diurai dari semua laporan keuangan dan catatan yang menyertainya.

SEC juga menerbitkan file log yang berisi [lalu lintas pencarian internet](https://www.sec.gov/dera/data/edgar-log-file-data-set.html) untuk laporan EDGAR melalui SEC.gov, meskipun dengan penundaan enam bulan.

### Contoh Kode: Membangun deret waktu data fundamental

Cakupan data dalam kumpulan data [*Financial Statement and Notes*](https://www.sec.gov/dera/data/financial-statement-and-notes-data-set.html) terdiri dari data numerik yang diekstrak dari laporan keuangan utama (Neraca, laporan laba rugi, arus kas, perubahan ekuitas, dan laba rugi komprehensif) dan catatan kaki pada laporan tersebut. Data tersedia sejak awal tahun 2009.

Folder [`04_sec_edgar`](04_sec_edgar) berisi notebook [`edgar_xbrl`](04_sec_edgar/edgar_xbrl.ipynb) untuk mengunduh dan mengurai data EDGAR dalam format XBRL, dan membuat metrik fundamental seperti rasio P/E dengan menggabungkan data laporan keuangan dan harga.

### Sumber data fundamental lainnya

- [Kompilasi sumber daya makro oleh Yale Law School](https://library.law.yale.edu/news/75-sources-economic-data-statistics-reports-and-commentary)
- [Capital IQ](www.capitaliq.com)
- [Compustat](www.compustat.com)
- [MSCI Barra](www.mscibarra.com)
- [Northfield Information Services](www.northinfo.com)
- [Quantitative Services Group](www.qsg.com)

## Penyimpanan data yang efisien dengan pandas

Kita akan menggunakan banyak kumpulan data yang berbeda di buku ini, dan ada baiknya untuk membandingkan format utama demi efisiensi dan kinerja. Secara khusus, kita membandingkan hal berikut:

- CSV: Format file teks datar standar, dipisahkan koma (*comma-separated*).
- HDF5: *Hierarchical data format*, awalnya dikembangkan di *National Center for Supercomputing*, adalah format penyimpanan yang cepat dan terukur untuk data numerik, tersedia di pandas menggunakan pustaka PyTables.
- Parquet: Format penyimpanan biner berbasis kolom, bagian dari ekosistem Apache Hadoop, yang menyediakan kompresi dan penyandian data yang efisien dan telah dikembangkan oleh Cloudera dan Twitter. Ini tersedia untuk pandas melalui pustaka `pyarrow`, yang dipimpin oleh Wes McKinney, penulis asli pandas.

### Contoh Kode

Notebook [`storage_benchmark`](05_storage_benchmark/storage_benchmark.ipynb) di direktori [`05_storage_benchmark`](05_storage_benchmark) membandingkan kinerja pustaka-pustaka di atas.
