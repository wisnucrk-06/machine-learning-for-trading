# 02 Akses API ke data pasar

Ada beberapa pilihan untuk mengakses data pasar via API menggunakan Python.

## pandas datareader

Notebook [`01_pandas_datareader_demo`](01_pandas_datareader_demo.ipynb) menyajikan beberapa sumber yang terintegrasi dalam pustaka `pandas`.
- Pustaka `pandas` memungkinkan akses ke data yang ditampilkan di situs web menggunakan fungsi `read_html`.
- Pustaka `pandas-datareader` terkait menyediakan akses ke titik akhir API dari berbagai penyedia data melalui antarmuka standar.

## yfinance: Data pasar dan fundamental Yahoo! Finance

Notebook [`yfinance_demo`](02_yfinance_demo.ipynb) menunjukkan cara menggunakan `yfinance` untuk mengunduh berbagai data dari Yahoo! Finance. Pustaka ini mengatasi penghentian API data historis dengan mengikis data dari situs web dengan cara yang andal dan efisien menggunakan API yang *Pythonic*.

## Data tick LOBSTER

Notebook [`03_lobster_itch_data`](03_lobster_itch_data.ipynb) mendemonstrasikan penggunaan data *order book* yang disediakan oleh LOBSTER (*Limit Order Book System - The Efficient Reconstructor*), sebuah alat data *limit order book* [daring](https://lobsterdata.com/info/WhatIsLOBSTER.php) yang bertujuan untuk menyediakan data *limit order book* yang mudah digunakan dan berkualitas tinggi.

Sejak 2013, LOBSTER bertindak sebagai penyedia data bagi komunitas akademis, memberikan akses ke data *limit order book* yang direkonstruksi untuk seluruh semesta saham yang diperdagangkan di NASDAQ. Baru-baru ini, ia mulai menawarkan layanan komersial.

## Quandl

Notebook [`03_quandl_demo`](03_quandl_demo.ipynb) menunjukkan bagaimana Quandl menggunakan API yang sangat mudah untuk menyediakan data gratis dan premium miliknya. Lihat [dokumentasi](https://www.quandl.com/tools/api) untuk detail lebih lanjut.

## zipline & Quantopian

Notebook [`zipline_data`](05_zipline_data.ipynb) secara singkat memperkenalkan pustaka *Backtesting* `zipline` yang akan kita gunakan di seluruh buku ini dan menunjukkan cara mengakses data harga saham saat menjalankan *Backtesting*. Untuk instalasi, silakan rujuk ke instruksi [di sini](../../installation).
