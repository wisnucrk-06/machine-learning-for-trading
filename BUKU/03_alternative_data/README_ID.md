# Data Alternatif untuk Trading

Bab ini menjelaskan bagaimana individu, proses bisnis, dan sensor menghasilkan data alternatif. Bab ini juga menyediakan kerangka kerja untuk menavigasi dan mengevaluasi pasokan data alternatif yang terus berkembang untuk tujuan investasi.

Ini mendemonstrasikan alur kerja, mulai dari akuisisi hingga prapemrosesan dan penyimpanan menggunakan Python untuk data yang diperoleh melalui *web scraping* guna mempersiapkan penerapan *ML*. Bab ini diakhiri dengan memberikan contoh sumber, penyedia, dan aplikasi.

## Konten

1. [Revolusi Data Alternatif](#revolusi-data-alternatif)
    * [Sumber Daya](#sumber-daya)
2. [Sumber data alternatif](#sumber-data-alternatif)
3. [Kriteria untuk mengevaluasi kumpulan data alternatif](#kriteria-untuk-mengevaluasi-kumpulan-data-alternatif)
    * [Sumber Daya](#sumber-daya-2)
4. [Pasar untuk Data Alternatif](#pasar-untuk-data-alternatif)
5. [Bekerja dengan Data Alternatif](#bekerja-dengan-data-alternatif)
    * [Contoh Kode: Web Scraping Open Table](#contoh-kode-web-scraping-open-table)
    * [Contoh Kode: Transkrip Laba SeekingAlpha](#contoh-kode-transkrip-laba-seekingalpha)
    * [Pustaka Python & Dokumentasi](#pustaka-python--dokumentasi)

## Revolusi Data Alternatif

Untuk *Algorithmic Trading*, sumber data baru menawarkan keunggulan informasi jika mereka menyediakan akses ke informasi yang tidak tersedia dari sumber tradisional, atau menyediakan akses lebih cepat. Mengikuti tren global, industri investasi berkembang pesat melampaui data pasar dan fundamental ke sumber alternatif untuk meraup *alpha* melalui keunggulan informasi. Pengeluaran tahunan untuk data, kemampuan teknologi, dan talenta terkait diperkirakan akan meningkat dari $3 miliar saat ini sebesar 12,8% per tahun hingga 2020.

Hari ini, investor dapat mengakses data makro atau data spesifik perusahaan secara waktu nyata (*real-time*) yang secara historis hanya tersedia dengan frekuensi yang jauh lebih rendah. Kasus penggunaan untuk sumber data baru meliputi:
- Data harga daring pada sekumpulan barang dan jasa yang representatif dapat digunakan untuk mengukur inflasi.
- Jumlah kunjungan toko atau pembelian memungkinkan estimasi waktu nyata dari penjualan perusahaan atau industri tertentu atau aktivitas ekonomi.
- Citra satelit dapat mengungkapkan hasil pertanian, atau aktivitas di tambang atau di anjungan minyak sebelum informasi ini tersedia di tempat lain.

### Sumber Daya

- [*The Digital Universe in 2020*](https://www.emc.com/collateral/analyst-reports/idc-the-digital-universe-in-2020.pdf)
- [*Big data: The next frontier for innovation, competition, and productivity*](https://www.mckinsey.com/business-functions/digital-mckinsey/our-insights/big-data-the-next-frontier-for-innovation), McKinsey 2011
- [*McKinsey on Artificial Intelligence*](https://www.mckinsey.com/featured-insights/artificial-intelligence)

## Sumber data alternatif

Kumpulan data alternatif dihasilkan oleh banyak sumber tetapi dapat diklasifikasikan secara garis besar sebagai yang dihasilkan oleh:
- Individu yang memposting di media sosial, mengulas produk, atau menggunakan mesin pencari.
- Bisnis yang mencatat transaksi komersial, khususnya pembayaran kartu kredit, atau menangkap aktivitas rantai pasokan sebagai perantara.
- Sensor yang, di antara banyak hal lainnya, menangkap aktivitas ekonomi melalui gambar seperti satelit atau kamera keamanan, atau melalui pola pergerakan seperti menara telepon seluler.

Sifat data alternatif terus berkembang pesat seiring dengan tersedianya sumber data baru dan sumber yang sebelumnya dilabeli "alternatif" menjadi bagian dari arus utama (*mainstream*). *Baltic Dry Index* (BDI), misalnya, mengumpulkan data dari beberapa ratus perusahaan pelayaran untuk memperkirakan penawaran/permintaan pengangkut curah kering dan sekarang tersedia di Bloomberg Terminal.

Sumber data alternatif berbeda dalam aspek-aspek krusial yang menentukan nilai atau konten sinyal untuk strategi *Algorithmic Trading*.

## Kriteria untuk mengevaluasi kumpulan data alternatif

Tujuan akhir dari data alternatif adalah untuk memberikan keunggulan informasi dalam pencarian kompetitif untuk sinyal perdagangan yang menghasilkan *alpha*, yaitu imbal hasil investasi yang positif dan tidak berkorelasi. Dalam praktiknya, sinyal yang diekstraksi dari kumpulan data alternatif dapat digunakan secara mandiri atau dikombinasikan dengan sinyal lain sebagai bagian dari strategi kuantitatif.

### Sumber Daya

- [*Big Data and AI Strategies*](http://valuesimplex.com/articles/JPM.pdf), Kolanovic, M. dan Krishnamachari, R., JP Morgan, Mei 2017

## Pasar untuk Data Alternatif

Industri investasi akan menghabiskan sekitar $2 miliar-$3 miliar untuk layanan data pada tahun 2018, dan angka ini diperkirakan akan tumbuh dua digit per tahun sejalan dengan industri lainnya. Pengeluaran ini mencakup akuisisi data alternatif, investasi dalam teknologi terkait, dan perekrutan talenta yang berkualifikasi.

 - [*Alternative Data*](https://alternativedata.org/)

## Bekerja dengan Data Alternatif

Bagian ini mengilustrasikan akuisisi data alternatif menggunakan *web scraping*, menargetkan pertama data restoran OpenTable, dan kemudian pindah ke transkrip panggilan laba yang disediakan oleh Seeking Alpha.

- [Kuantifikasi Perilaku Trading di Pasar Keuangan Menggunakan Google Trends](https://www.nature.com/articles/srep01684), Preis, Moat dan Stanley, Nature, 2013
- [Kuantifikasi perilaku trading istilah semantik StockTwits di pasar keuangan: Aplikasi efektif dari algoritma pohon keputusan](https://www.sciencedirect.com/science/article/pii/S0957417415005473), Al Nasseri dkk, Expert Systems with Applications, 2015

### Contoh Kode: Web Scraping Open Table

> Catatan: berbeda dari semua contoh lainnya, kode yang menggunakan Selenium ditulis untuk dijalankan pada *host* daripada menggunakan citra Docker karena bergantung pada peramban. Kode ini telah diuji pada Ubuntu dan Mac saja.

Subfolder [01_opentable](01_opentable) ini berisi skrip [*opentable_selenium*](01_opentable/opentable_selenium.py) untuk melakukan *scraping* data OpenTable menggunakan Scrapy dan Selenium.

- [Cara Melihat Kode Sumber Halaman Web di Setiap Peramban](https://www.lifewire.com/view-web-source-code-4151702)

### Contoh Kode: Transkrip Laba SeekingAlpha

> Pembaruan: sayangnya, SeekingAlpha telah memperbarui situs web mereka untuk menggunakan *captcha* sehingga pengunduhan otomatis tidak lagi dimungkinkan dengan cara yang dijelaskan di sini.

> Catatan: berbeda dari semua contoh lainnya, kode ditulis untuk dijalankan pada *host* daripada menggunakan citra Docker karena bergantung pada peramban. Kode ini telah diuji pada Ubuntu dan Mac saja.

Subfolder [02_earnings_calls](02_earnings_calls) berisi skrip [*sa_selenium*](02_earnings_calls/sa_selenium.py) untuk melakukan *scraping* transkrip panggilan laba dari situs web [SeekingAlpha](www.seekingalpha.com).

## Pustaka Python & Dokumentasi

- requests [dokumentasi](http://docs.python-requests.org/en/master/)
- beautifulsoup [dokumentasi](https://www.crummy.com/software/BeautifulSoup/bs4/doc/)
- Selenium [dokumentasi](https://www.seleniumhq.org/)
- Scrapy [dokumentasi](https://scapy.readthedocs.io/en/latest/)
