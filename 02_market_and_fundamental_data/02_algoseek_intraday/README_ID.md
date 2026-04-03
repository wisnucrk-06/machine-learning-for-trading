# Cara memproses data intraday NASDAQ 100 AlgoSeek

Anda dapat mengunduh contoh data *Minute Bar* NASDAQ100 Algoseek dengan informasi Perdagangan & Kuotasi untuk tahun 2015-2017 dari situs web Algoseek [di sini](https://www.algoseek.com/ml4t-book-data.html). Notebook [`algoseek_minute_data`](1_algoseek_minute_data.ipynb) berisi kode untuk mengekstrak dan menggabungkan data yang akan kita gunakan di [Bab 12](../../12_gradient_boosting_machines) untuk mengembangkan model *Gradient Boosting* yang memprediksi imbal hasil satu menit untuk strategi trading intraday.

Ekstrak direktori tersebut, ubah namanya menjadi `1min_taq`, dan pindahkan ke folder `nasdaq100` baru di direktori [data](../../data). Direktori tersebut berisi sekitar 5GB data *minute bar* NASDAQ 100 dalam format perdagangan-dan-kuotasi. Lihat [dokumentasi](https://us-equity-market-data-docs.s3.amazonaws.com/algoseek.US.Equity.TAQ.Minute.Bars.pdf) untuk detail tentang definisi dari berbagai bidang (*fields*).
Informasi berikut berasal dari data *Trade & Quote Minute Bar* Algoseek yang ditautkan di atas.

## Bidang Trade & Quote Minute Bar

Bidang Kuotasi didasarkan pada perubahan NBBO ([National Best Bid Offer](https://www.investopedia.com/terms/n/nbbo.asp)) dari harga dan ukuran *top-of-book* dari setiap bursa.

Bidang *bar* Perdagangan & Kuotasi yang ditingkatkan mencakup bidang-bidang berikut:
- **Field**: Nama Bidang.
- **Q / T**: Bidang berdasarkan Kuotasi (*Quotes*) atau Perdagangan (*Trades*)
- **Type**: Format bidang
- **No Value**: Nilai bidang ketika tidak ada nilai atau data.
  - Catatan: “Never” berarti bidang harus selalu memiliki nilai KECUALI untuk *bar* pertama hari itu.
- **Description**: Deskripsi bidang.

| id  | Field                   | Q/T  | Type                          |  No Value | Description                                                                                                                                                                                                         |
|:---:|-------------------------|:----:|-------------------------------|:---------:|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1  | `Date`                   |      | YYYYMMDD                      | Never     | Tanggal Perdagangan                                                                                                                                                                                                 |
| 2  | `Ticker`                 |      | String                        | Never     | Simbol *Ticker*                                                                                                                                                                                                     |
| 3  | `TimeBarStart`           |      | HHMM <br>HHMMSS <br>HHMMSSMMM | Never     | Untuk *bar* menit: HHMM. <br>Untuk *bar* detik: HHMMSS. <br>Contoh:<br>- Satu *bar* detik 130302 adalah dari waktu lebih besar dari 130301 hingga 130302.<br>- Satu *bar* menit 1104 adalah dari waktu lebih besar dari 1103 hingga 1104. |
| 4  | `OpenBarTime`            | Q    | HHMMSSMMM                     | Never     | Waktu pembukaan *Bar*, misalnya satu menit:<br>11:03:00.000                                                                                                                                                         |
| 5  | `OpenBidPrice`           | Q    | Number                        | Never     | Harga *Bid* NBBO pada saat pembukaan *bar*                                                                                                                                                                          |
| 6  | `OpenBidSize`            | Q    | Number                        | Never     | Total Ukuran dari semua Bursa dengan<br>`OpenBidPrice`                                                                                                                                                              |
| 7  | `OpenAskPrice`           | Q    | Number                        | Never     | Harga *Ask* NBBO pada saat pembukaan *bar*                                                                                                                                                                          |
| 8  | `OpenAskSize`            | Q    | Number                        | Never     | Total Ukuran dari semua Bursa dengan<br>`OpenAskPrice`                                                                                                                                                              |
| 9  | `FirstTradeTime`         | T    | HHMMSSMMM                     | Blank     | Waktu Perdagangan pertama                                                                                                                                                                                           |
| 10 | `FirstTradePrice`        | T    | Number                        | Blank     | Harga Perdagangan pertama                                                                                                                                                                                           |
| 11 | `FirstTradeSize`         | T    | Number                        | Blank     | Jumlah saham perdagangan pertama                                                                                                                                                                                    |
| 12 | `HighBidTime`            | Q    | HHMMSSMMM                     | Never     | Waktu Harga *Bid* NBBO tertinggi                                                                                                                                                                                    |
| 13 | `HighBidPrice`           | Q    | Number                        | Never     | Harga *Bid* NBBO tertinggi                                                                                                                                                                                          |
| 14 | `HighBidSize`            | Q    | Number                        | Never     | Total Ukuran dari semua Bursa dengan `HighBidPrice`                                                                                                                                                                 |
| 15 | `AskPriceAtHighBidPrice` | Q    | Number                        | Never     | Harga *Ask* pada saat Harga *Bid* Tertinggi                                                                                                                                                                         |
| 16 | `AskSizeAtHighBidPrice`  | Q    | Number                        | Never     | Total Ukuran dari semua Bursa dengan `AskPriceAtHighBidPrice`                                                                                                                                                       |
| 17 | `HighTradeTime`          | T    | HHMMSSMMM                     | Blank     | Waktu Perdagangan Tertinggi                                                                                                                                                                                         |
| 18 | `HighTradePrice`         | T    | Number                        | Blank     | Harga Perdagangan tertinggi                                                                                                                                                                                         |
| 19 | `HighTradeSize`          | T    | Number                        | Blank     | Jumlah saham perdagangan tertinggi                                                                                                                                                                                  |
| 20 | `LowBidTime`             | Q    | HHMMSSMMM                     | Never     | Waktu *Bid* terendah                                                                                                                                                                                                |
| 21 | `LowBidPrice`            | Q    | Number                        | Never     | Harga *Bid* NBBO terendah dalam *bar*.                                                                                                                                                                              |
| 22 | `LowBidSize`             | Q    | Number                        | Never     | Total Ukuran dari semua Bursa dengan `LowBidPrice`                                                                                                                                                                  |
| 23 | `AskPriceAtLowBidPrice`  | Q    | Number                        | Never     | Harga *Ask* pada harga *Bid* terendah                                                                                                                                                                               |
| 24 | `AskSizeAtLowBidPrice`   | Q    | Number                        | Never     | Total Ukuran dari semua Bursa dengan `AskPriceAtLowBidPrice`                                                                                                                                                        |
| 25 | `LowTradeTime`           | T    | HHMMSSMMM                     | Blank     | Waktu Perdagangan terendah                                                                                                                                                                                          |
| 26 | `LowTradePrice`          | T    | Number                        | Blank     | Harga Perdagangan terendah                                                                                                                                                                                          |
| 27 | `LowTradeSize`           | T    | Number                        | Blank     | Jumlah saham perdagangan terendah                                                                                                                                                                                  |
| 28 | `CloseBarTime`           | Q    | HHMMSSMMM                     | Never     | Waktu Penutupan *Bar*, misalnya satu menit: 11:03:59.999                                                                                                                                                           |
| 29 | `CloseBidPrice`          | Q    | Number                        | Never     | Harga *Bid* NBBO pada penutupan *bar*                                                                                                                                                                               |
| 30 | `CloseBidSize`           | Q    | Number                        | Never     | Total Ukuran dari semua Bursa dengan `CloseBidPrice`                                                                                                                                                                |
| 31 | `CloseAskPrice`          | Q    | Number                        | Never     | Harga *Ask* NBBO pada penutupan *bar*                                                                                                                                                                               |
| 32 | `CloseAskSize`           | Q    | Number                        | Never     | Total Ukuran dari semua Bursa dengan `CloseAskPrice`                                                                                                                                                                |
| 33 | `LastTradeTime`          | T    | HHMMSSMMM                     | Blank     | Waktu Perdagangan terakhir                                                                                                                                                                                          |
| 34 | `LastTradePrice`         | T    | Number                        | Blank     | Harga Perdagangan terakhir                                                                                                                                                                                          |
| 35 | `LastTradeSize`          | T    | Number                        | Blank     | Jumlah saham perdagangan terakhir                                                                                                                                                                                   |
| 36 | `MinSpread`              | Q    | Number                        | Never     | Ukuran *spread bid-ask* minimum. Ini mungkin 0 jika pasar mengalami persilangan (*crossed*) selama *bar* tersebut.<br/>Jika *spread* negatif karena kuotasi balik (*back quote*), jadikan 0.                        |
| 37 | `MaxSpread`              | Q    | Number                        | Never     | *Spread bid-ask* maksimum dalam *bar*                                                                                                                                                                               |
| 38 | `CancelSize`             | T    | Number                        | 0         | Total saham yang dibatalkan. Default=kosong                                                                                                                                                                         |
| 39 | `VolumeWeightPrice`      | T    | Number                        | Blank     | Harga rata-rata tertimbang volume perdagangan (*Trade Volume weighted average price*) <br>Sum((`Trade1Shares`*`Price`)+(`Trade2Shares`*`Price`)+…)/`TotalShares`. <br>Catatan: Kosong jika tidak ada perdagangan. |
| 40 | `NBBOQuoteCount`         | Q    | Number                        | 0         | Jumlah kuotasi NBBO *Bid* dan *Ask* selama periode *bar*.                                                                                                                                                           |
| 41 | `TradeAtBid`             | Q,T  | Number                        | 0         | Jumlah volume perdagangan yang terjadi pada atau di bawah *bid* (perdagangan yang dilaporkan/tercetak terlambat bisa di bawah *bid* saat ini).                                                                      |
| 42 | `TradeAtBidMid`          | Q,T  | Number                        | 0         | Jumlah volume perdagangan yang terjadi di antara *bid* dan titik tengah (*mid-point*):<br/>(Harga Perdagangan > NBBO *Bid* ) & (Harga Perdagangan < NBBO *Mid* )                                                     |
| 43 | `TradeAtMid`             | Q,T  | Number                        | 0         | Jumlah volume perdagangan yang terjadi pada titik tengah.<br/>HargaPerdagangan = Titik Tengah NBBO                                                                                                                  |
| 44 | `TradeAtMidAsk`          | Q,T  | Number                        | 0         | Jumlah volume *ask* yang terjadi di antara titik tengah dan *ask*:<br/>(Harga Perdagangan > NBBO *Mid*) & (Harga Perdagangan < NBBO *Ask*)                                                                          |
| 45 | `TradeAtAsk`             | Q,T  | Number                        | 0         | Jumlah volume perdagangan yang terjadi pada atau di atas *Ask*.                                                                                                                                                     |
| 46 | `TradeAtCrossOrLocked`   | Q,T  | Number                        | 0         | Jumlah volume perdagangan untuk *bar* ketika *best bid/offer* nasional terkunci atau bersilangan. <br>Terkunci (*Locked*) adalah Bid = Ask <br>Bersilangan (*Crossed*) adalah Bid > Ask                             |
| 47 | `Volume`                 | T    | Number                        | 0         | Jumlah total saham yang diperdagangkan                                                                                                                                                                              |
| 48 | `TotalTrades`            | T    | Number                        | 0         | Jumlah total perdagangan                                                                                                                                                                                            |
| 49 | `FinraVolume`            | T    | Number                        | 0         | Jumlah saham diperdagangkan yang dilaporkan oleh FINRA. <br/>Perdagangan yang dilaporkan oleh FINRA berasal dari internalisasi pialang-dealer, *dark pools*, *Over-The-Counter*, dll.<br/>Perdagangan FINRA mewakili volume yang tersembunyi atau tidak tersedia secara publik untuk diperdagangkan. |
| 50 | `UptickVolume`           | T    | Integer                       | 0         | Jumlah total saham yang diperdagangkan dengan *upticks* selama *bar*.<br/>Sebuah *uptick* = ( harga perdagangan > harga perdagangan terakhir )                                                                      |
| 51 | `DowntickVolume`         | T    | Integer                       | 0         | Jumlah total saham yang diperdagangkan dengan *downticks* selama *bar*.<br/>Sebuah *downtick* = ( harga perdagangan < harga perdagangan terakhir )                                                                  |
| 52 | `RepeatUptickVolume`     | T    | Integer                       | 0         | Jumlah total saham di mana harga perdagangan sama (berulang) dan perubahan harga terakhir adalah naik selama *bar*. <br/>*Repeat uptick* = ( harga perdagangan == harga perdagangan terakhir ) & (arah *tick* terakhir == naik ) |
| 53 | `RepeatDowntickVolume`   | T    | Integer                       | 0         | Jumlah total saham di mana harga perdagangan sama (berulang) dan perubahan harga terakhir adalah turun selama *bar*. <br/>*Repeat downtick* = ( harga perdagangan == harga perdagangan terakhir ) & (arah *tick* terakhir == turun ) |
| 54 | `UnknownVolume`          | T    | Integer                       | 0         | Ketika perdagangan pertama hari itu terjadi, arah *tick* adalah “tidak dikenal” karena tidak ada Perdagangan sebelumnya untuk membandingkannya.<br/>Bidang ini adalah volume perdagangan pertama setelah jam 4 pagi dan bertindak sebagai nilai inisiasi untuk arah volume *tick*.<br/>Di masa depan *bar* ini akan diubah namanya menjadi `UnknownTickDirectionVolume`. |

### Catatan

**Bidang Kosong**

Bidang kosong tidak memiliki nilai dan bertanda “Blank”, misalnya `FirstTradeTime` dan tidak ada perdagangan selama periode *bar*.
Bidang `Volume` yang mengukur jumlah total saham yang diperdagangkan dalam *bar* akan bernilai `0` jika tidak ada Perdagangan (lihat kolom `No Value` di atas untuk setiap bidang).

**Tidak Ada OHLC Bid/Ask/Trade**

Selama kerangka waktu *bar* mungkin tidak ada perubahan pada NBBO atau Perdagangan aktual.
Misalnya, bisa ada *bar* dengan OHLC Bid/Ask tetapi tidak ada OHLC Perdagangan.

**Kejadian Tunggal**

Untuk *bar* dengan hanya satu perdagangan, satu *bid* NBBO atau satu *ask* NBBO maka harga pembukaan/tertinggi/terendah/penutupan (*Open/High/Low/Close*), ukuran, dan waktu akan sama.

**Bidang `AskPriceAtHighBidPrice`, `AskSizeAtHighBidPrice`, `AskPriceAtLowBidPrice`, `AskSizeAtLowBidPrice`**

Untuk menyediakan harga Bid/Ask yang konsisten pada suatu titik waktu sambil menunjukkan Bid/Ask terendah/tertinggi untuk *bar* tersebut, AlgoSeek menggunakan `Bid` terendah/tertinggi dan `Ask` yang sesuai pada harga tersebut.

## FAQ

**Mengapa Harga Perdagangan sering berada di dalam rentang Harga Bid hingga Harga Ask?**

Bid/Ask Terendah/Tertinggi adalah harga NBBO terendah dan tertinggi untuk rentang *bar*.
Sangat sering suatu Perdagangan mungkin tidak terjadi pada harga-harga ini karena harga tersebut mungkin hanya bertahan beberapa detik atau eksekusi sedang disilangkan pada titik tengah karena jenis pesanan tersembunyi yang dieksekusi pada titik tengah atau sebagai peningkatan harga atas `Bid`/`Ask` saat ini.

**Bagaimana cara mendapatkan saham yang dapat diperdagangkan di bursa?**

Untuk mendapatkan volume yang dapat diperdagangkan di bursa dalam sebuah *bar*, kurangi `Volume` dengan `FinraVolume`.
- `Volume` adalah jumlah total saham yang diperdagangkan.
- `FinraVolume` adalah jumlah total saham diperdagangkan yang dilaporkan sebagai eksekusi oleh FINRA.

Ketika perdagangan dilakukan di luar bursa yang terdaftar, hal itu harus dilaporkan ke FINRA oleh perusahaan pialang atau *dark pool*. Contohnya meliputi:
- persilangan internal oleh pialang dealer
- perdagangan blok *over-the-counter*, dan
- eksekusi *dark pool*.
