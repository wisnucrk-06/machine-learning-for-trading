# Bekerja dengan Data Pasar: Order Book NASDAQ_TotalView-ITCH

Meskipun FIX memiliki pangsa pasar besar yang dominan, bursa juga menawarkan protokol asli. Nasdaq menawarkan protokol umpan data langsung TotalView ITCH yang memungkinkan pelanggan untuk melacak pesanan individu untuk instrumen ekuitas mulai dari penempatan hingga eksekusi atau pembatalan.

Hasilnya, protokol ini memungkinkan rekonstruksi *order book* yang melacak daftar pesanan beli dan jual batas (*limit*) aktif untuk sekuritas atau instrumen keuangan tertentu. *Order book* mengungkapkan kedalaman pasar sepanjang hari dengan mencantumkan jumlah saham yang ditawar (*bid*) atau ditawarkan (*offered*) pada setiap titik harga. Ia juga dapat mengidentifikasi peserta pasar yang bertanggung jawab atas pesanan beli dan jual tertentu kecuali jika ditempatkan secara anonim. Kedalaman pasar adalah indikator kunci likuiditas dan dampak harga potensial dari pesanan pasar (*market orders*) yang berukuran besar.

Selain mencocokkan pesanan pasar dan pesanan batas, Nasdaq juga mengoperasikan lelang atau persilangan (*crosses*) yang mengeksekusi sejumlah besar perdagangan pada saat pembukaan dan penutupan pasar. *Crosses* menjadi lebih penting seiring pertumbuhan investasi pasif dan pencarian peluang oleh trader untuk mengeksekusi blok saham yang lebih besar. TotalView juga mendiseminasi *Net Order Imbalance Indicator* (NOII) untuk persilangan pembukaan dan penutupan Nasdaq serta persilangan IPO/Halt Nasdaq.

> Contoh ini memerlukan banyak memori, kemungkinan di atas 16GB (saya menggunakan 64GB dan belum memeriksa persyaratan minimumnya). Jika Anda menemui kendala kapasitas, harap diingat bahwa menjalankan kode ini tidak krusial bagi bagian lain dalam buku ini. Pertama-tama, ini bertujuan untuk mendemonstrasikan jenis data apa yang akan Anda kerjakan dalam konteks investasi institusional di mana sistem dibangun untuk mengelola data yang jauh lebih besar daripada contoh satu hari ini.

## Mengurai Pesan ITCH Biner

Spesifikasi ITCH v5.0 mendeklarasikan lebih dari 20 jenis pesan yang terkait dengan peristiwa sistem, karakteristik saham, penempatan dan modifikasi pesanan batas, serta eksekusi perdagangan. Spesifikasi ini juga berisi informasi tentang ketidakseimbangan pesanan bersih sebelum persilangan pembukaan dan penutupan.

Nasdaq menawarkan contoh file biner harian selama beberapa bulan. Repositori GitHub untuk bab ini berisi notebook, `build_order_book.ipynb` yang mengilustrasikan cara mengurai contoh file pesan ITCH dan merekonstruksi perdagangan yang dieksekusi serta *order book* untuk setiap *tick*.

Tabel berikut menunjukkan frekuensi jenis pesan yang paling umum untuk contoh file yang digunakan dalam buku ini (bertanggal 29 Maret 2018). Kode tersebut sementara telah diperbarui untuk menggunakan contoh baru dari 27 Maret 2019.

| Tipe pesan | Dampak order book                                                                  | Jumlah pesan |
|:------------:|------------------------------------------------------------------------------------|-------------------:|
| A            | Pesanan batas tanpa atribusi baru                                                | 136,522,761        |
| D            | Pesanan dibatalkan                                                                 | 133,811,007        |
| U            | Pesanan dibatalkan dan diganti                                                     | 21,941,015         |
| E            | Eksekusi penuh atau sebagian; kemungkinan beberapa pesan untuk pesanan asli yang sama | 6,687,379          |
| X            | Dimodifikasi setelah pembatalan sebagian                                           | 5,088,959          |
| F            | Tambah pesanan dengan atribusi                                                     | 2,718,602          |
| P            | Pesan Perdagangan (non-cross)                                                      | 1,120,861          |
| C            | Dieksekusi seluruhnya atau sebagian pada harga yang berbeda dari harga tampilan awal | 157,442            |
| Q            | Pesan Perdagangan Silang (*Cross Trade*)                                          | 17,233             |

Untuk setiap pesan, spesifikasi menjabarkan komponen beserta panjang dan tipe datanya masing-masing:

| Nama                    | Ofset   | Panjang | Nilai      | Catatan                                                                              |
|-------------------------|---------|---------|------------|--------------------------------------------------------------------------------------|
| Tipe Pesan              | 0       | 1       | S          | Pesan Peristiwa Sistem                                                               |
| Lokasi Saham            | 1       | 2       | Integer    | Selalu 0                                                                             |
| Nomor Pelacakan         | 3       | 2       | Integer    | Nomor pelacakan internal Nasdaq                                                      |
| Cap Waktu               | 5       | 6       | Integer    | Nanodetik sejak tengah malam                                                         |
| Nomor Referensi Pesanan | 11      | 8       | Integer    | Nomor referensi unik yang diberikan kepada pesanan baru saat diterima.               |
| Indikator Beli/Jual     | 19      | 1       | Alpha      | Tipe pesanan yang ditambahkan. B = Pesanan Beli (*Buy*). S = Pesanan Jual (*Sell*).  |
| Saham                   | 20      | 4       | Integer    | Jumlah total saham yang terkait dengan pesanan yang ditambahkan ke buku.             |
| Saham                   | 24      | 8       | Alpha      | Simbol saham, diisi spasi di kanan                                                   |
| Harga                   | 32      | 4       | Harga (4)  | Harga tampilan dari pesanan baru. Rujuk Tipe Data untuk catatan pemrosesan bidang.   |
| Atribusi                | 36      | 4       | Alpha      | Pengidentifikasi peserta pasar Nasdaq yang terkait dengan pesanan yang dimasukkan.   |

Notebook [`01_build_itch_order_book`](01_parse_itch_order_flow_messages.ipynb), [`02_rebuild_nasdaq_order_book`](02_rebuild_nasdaq_order_book.ipynb), dan [`03_normalize_tick_data`](03_normalize_tick_data.ipynb) berisi kode untuk
- mengunduh contoh data *tick* NASDAQ Total View,
- mengurai pesan dari data sumber biner,
- merekonstruksi *order book* untuk saham tertentu,
- memvisualisasikan data aliran pesanan,
- menormalisasi data *tick*.

Kode telah diperbarui untuk menggunakan file contoh NASDAQ terbaru bertanggal 27 Maret 2019.

Peringatan: data *tick* berukuran sekitar 12GB dan beberapa langkah pemrosesan dapat memakan waktu beberapa jam pada CPU i7 4-core dengan RAM 32GB.

## Meregulasi data tick

Data perdagangan diindeks berdasarkan nanodetik dan sangat berderau (*noisy*). *Bid-ask bounce*, misalnya, menyebabkan harga berfluktuasi di antara harga *bid* dan *ask* ketika inisiasi perdagangan bergantian antara pesanan pasar beli dan jual. Untuk meningkatkan rasio derau-sinyal dan memperbaiki properti statistik, kita perlu melakukan *resampling* dan meregulasi data *tick* dengan mengagregasi aktivitas perdagangan.

Kita biasanya mengumpulkan harga pembukaan (*open* - pertama), terendah (*low*), tertinggi (*high*), dan penutupan (*close* - terakhir) untuk periode agregasi, di samping harga rata-rata tertimbang volume (*Volume-Weighted Average Price* - VWAP), jumlah saham yang diperdagangkan, dan cap waktu yang terkait dengan data tersebut.

Notebook [`03_normalize_tick_data`](03_normalize_tick_data.ipynb) mengilustrasikan cara menormalisasi *tick* yang berderau menggunakan *bars* waktu dan volume yang menggunakan metode agregasi berbeda.
