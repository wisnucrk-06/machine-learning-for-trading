## Cara bekerja dengan data Fundamental

*Securities and Exchange Commission* (SEC) mewajibkan penerbit instrumen di AS, yaitu perusahaan terbuka dan sekuritas, termasuk reksa dana untuk menyerahkan tiga laporan keuangan triwulanan (Form 10-Q) dan satu laporan tahunan (Form 10-K), di samping berbagai persyaratan pelaporan regulasi lainnya.

Sejak awal 1990-an, SEC menyediakan laporan-laporan ini melalui sistem *Electronic Data Gathering, Analysis, and Retrieval* (EDGAR). Laporan tersebut merupakan sumber data utama untuk analisis fundamental ekuitas dan sekuritas lainnya, seperti kredit korporasi, di mana nilainya bergantung pada prospek bisnis dan kesehatan keuangan penerbit.

#### Pemrosesan otomatis menggunakan markup XBRL

Analisis otomatis dari pelaporan regulasi menjadi jauh lebih mudah sejak SEC memperkenalkan XBRL, standar global yang bebas, terbuka, dan universal untuk representasi dan pertukaran laporan bisnis secara elektronik. XBRL didasarkan pada XML; ia mengandalkan [taksonomi](https://www.sec.gov/dera/data/edgar-log-file-data-set.html) yang mendefinisikan arti dari elemen-elemen laporan dan memetakan ke label yang menonjolkan informasi terkait dalam versi elektronik laporan tersebut. Salah satu taksonomi tersebut mewakili *US Generally Accepted Accounting Principles* (GAAP).

SEC memperkenalkan pelaporan XBRL sukarela pada tahun 2005 sebagai respons terhadap skandal akuntansi sebelum mewajibkan format ini bagi semua pelapor sejak 2009 dan terus memperluas cakupan wajib ke pelaporan regulasi lainnya. SEC mengelola situs web yang mencantumkan taksonomi saat ini yang membentuk konten dari laporan yang berbeda dan dapat digunakan untuk mengekstrak item spesifik.

Ada beberapa cara untuk melacak dan mengakses data fundamental yang dilaporkan ke SEC:
- Sebagai bagian dari [*EDGAR Public Dissemination Service*](https://www.sec.gov/oit/announcement/public-dissemination-service-system-contact.html) (PDS), umpan elektronik dari pelaporan yang diterima tersedia dengan biaya tertentu.
- SEC memperbarui [umpan RSS](https://www.sec.gov/structureddata/rss-feeds-submitted-filings) setiap 10 menit, yang mencantumkan pengiriman keterbukaan yang terstruktur.
- Ada [file indeks](https://www.sec.gov/edgar/searchedgar/accessing-edgar-data.htm) publik untuk pengambilan semua laporan melalui FTP untuk pemrosesan otomatis.
- Kumpulan data laporan keuangan (dan catatan) berisi data XBRL yang telah diurai dari semua laporan keuangan dan catatan yang menyertainya.

SEC juga menerbitkan file log yang berisi [lalu lintas pencarian internet](https://www.sec.gov/dera/data/edgar-log-file-data-set.html) untuk laporan EDGAR melalui SEC.gov, meskipun dengan penundaan enam bulan.

#### Membangun deret waktu data fundamental

Cakupan data dalam kumpulan data [*Financial Statement and Notes*](https://www.sec.gov/dera/data/financial-statement-and-notes-data-set.html) terdiri dari data numerik yang diekstrak dari laporan keuangan utama (Neraca, laporan laba rugi, arus kas, perubahan ekuitas, dan laba rugi komprehensif) dan catatan kaki pada laporan tersebut. Data tersedia sejak awal tahun 2009.

Folder [`03_sec_edgar`](03_sec_edgar) berisi notebook [`edgar_xbrl`](03_sec_edgar/edgar_xbrl.ipynb) untuk mengunduh dan mengurai data EDGAR dalam format XBRL, dan membuat metrik fundamental seperti rasio P/E dengan menggabungkan data laporan keuangan dan harga.

### Sumber data fundamental lainnya

- [Kompilasi sumber daya makro oleh Yale Law School](https://library.law.yale.edu/news/75-sources-economic-data-statistics-reports-and-commentary)
- [Capital IQ](www.capitaliq.com)
- [Compustat](www.compustat.com)
- [MSCI Barra](www.mscibarra.com)
- [Northfield Information Services](www.northinfo.com)
- [Quantitative Services Group](www.qsg.com)
