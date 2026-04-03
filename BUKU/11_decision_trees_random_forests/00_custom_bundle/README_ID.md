# Bundle Kustom untuk Saham Jepang bersumber dari STOOQ

Kita akan membuat [*custom bundle*](https://zipline.ml4trading.io/bundles.html#writing-a-new-bundle) untuk `Zipline` menggunakan data ekuitas Jepang; lihat [instruksi unduhan](../../data/create_stooq_data.ipynb) terlebih dahulu.

Kita akan mengambil langkah-langkah berikut:
1. Buat beberapa file data yang berisi informasi tentang *tickers*, harga, dan penyesuaian (*adjustments*)
2. Mengodekan fungsi *ingest* `Zipline` yang menangani pemrosesan dan penyimpanan data
3. Mendefinisikan ekstensi `Zipline` yang mendaftarkan *bundle* baru tersebut
4. Menempatkan file di direktori `Zipline_ROOT` untuk memastikan perintah `Zipline ingest` menemukannya

## Persiapan

`Zipline` mengizinkan pembuatan *bundle* kustom yang berisi informasi pembukaan, tertinggi, terendah, penutupan, dan volume (*OHLCV*), serta penyesuaian seperti pemecahan saham (*stock splits*) dan pembayaran dividen.

Secara default, ia menyimpan data di direktori `.Zipline` di direktori pengguna, `~/.Zipline`. Namun, Anda dapat memodifikasi lokasi target dengan mengatur variabel lingkungan `Zipline_ROOT` seperti yang kita lakukan untuk gambar *docker* yang disediakan bersama buku ini.

## Prapemrosesan data

Untuk menyiapkan data, kita membuat tiga jenis tabel data dalam format *HDF5*:
1. `equities`: berisi `sid` yang unik, `ticker`, dan `name` untuk sekuritas tersebut.
2. tabel harga dengan data *OHLCV* untuk masing-masing dari ~2.900 aset, bernama `jp.<sid>`
3. `splits`: berisi faktor pemecahan dan wajib ada; data kita sudah disesuaikan jadi kita hanya menambahkan satu baris dengan faktor 1.0 untuk satu aset.

File `stooq_preprocessing` mengimplementasikan langkah-langkah ini dan menghasilkan tabel dalam file *HDF5* `stooq.h5`.

## Fungsi ingest `Zipline`

File `stooq_jp_stocks.py` mendefinisikan fungsi `stooq_jp_to_bundle(interval='1d')` yang mengembalikan fungsi `ingest` yang diperlukan oleh `Zipline` untuk menghasilkan *bundle* kustom (lihat [dokumentasi](https://zipline.ml4trading.io/bundles.html#writing-a-new-bundle)). Fungsi tersebut perlu memiliki *signature* sebagai berikut:

```python
ingest(environ,
       asset_db_writer,
       minute_bar_writer,
       daily_bar_writer,
       adjustment_writer,
       calendar,
       start_session,
       end_session,
       cache,
       show_progress,
       output_dir)
```

Fungsi ini memuat informasi yang kita buat pada langkah sebelumnya selama proses `ingest`. Ini terdiri dari `data_generator()` yang memuat *tuple* `(sid, ticker)` sesuai kebutuhan, dan menghasilkan info *OHLCV* terkait dalam format yang benar. Ia juga menambahkan informasi tentang bursa sehingga `Zipline` dapat mengasosiasikan kalender yang tepat, dan rentang tanggal perdagangan.

Ia juga memuat data penyesuaian, yang dalam hal ini tidak memainkan peran aktif.

## Registrasi Bundle

`Zipline` perlu tahu bahwa *bundle* tersebut ada dan bagaimana cara membuat fungsi `ingest` yang baru saja kita definisikan. Untuk tujuan ini, kita membuat file `extension.py` yang mengomunikasikan nama *bundle* tersebut, di mana menemukan fungsi yang mengembalikan fungsi `ingest` (yaitu `stooq_jp_to_bundle()` dalam `stooq_jp_stocks.py`), dan menunjukkan kalender perdagangan yang akan digunakan (`XTKS` untuk bursa Tokyo).

## Lokasi File

Terakhir, kita perlu meletakkan file-file ini di lokasi yang tepat sehingga `Zipline` menemukannya. Kita dapat menggunakan tautan simbolis (*symbolic links*) sambil tetap menyimpan file aktual di direktori ini.

Lebih spesifik lagi, kita akan membuat tautan simbolis ke:
1. `stooq_jp_stocks.py` di direktori `ZIPLINE_ROOT`, dan
2. `stooq.h5` di `ZIPLINE_ROOT/custom_data`

Di Linux atau MacOSX, ini berarti membuka *shell* dan menjalankan perintah berikut (di mana `PROJECT_DIR` merujuk pada jalur absolut ke folder akar repositori ini di mesin Anda):
```bash
cd $ZIPLINE_ROOT
ln -s PROJECT_DIR/11_decision_trees_random_forests/00_custom_bundle/stooq_jp_stocks.py
ln -s PROJECT_DIR/machine-learning-for-trading/11_decision_trees_random_forests/00_custom_bundle/extension.py .
mkdir custom_data
ln -s PROJECT_DIR/11_decision_trees_random_forests/00_custom_bundle/stooq.h5 custom_data/.
```

Hasilnya, struktur direktori Anda akan terlihat sebagai berikut (beberapa file ini akan berupa tautan simbolis):
```python
ZIPLINE_ROOT
    |-extension.py
    |-stooq_jp_stocks.py
    |-custom_data
        |-stooq.h5
```
