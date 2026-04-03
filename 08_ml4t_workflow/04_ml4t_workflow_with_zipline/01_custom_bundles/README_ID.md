# Zipline: Mengunggah (*Ingesting*) data menit kustom

Skrip `python` di direktori ini memberikan gambaran tentang cara mengunggah (*ingest*) data menit kustom di `Zipline`. Ini didasarkan pada data perdagangan *minute-bar* `Algoseek`, yang tidak tersedia secara gratis.
Namun, Anda dapat membuat kumpulan data serupa dengan mengekstrak kolom pertama (*first*), tertinggi (*high*), terendah (*low*), terakhir (*last*), dan volume dari sampel gratis data perdagangan-dan-kuotasi yang disediakan dengan bermurah hati oleh [`Algoseek`](https://www.algoseek.com) [di sini](https://www.algoseek.com/ml4t-book-data.html).

Sayangnya, API `Pipeline` `Zipline` tidak berfungsi untuk data *minute-bar*, jadi kita tidak menggunakan *bundle* kustom ini di dalam buku tetapi saya meninggalkan contoh kode ini di sini untuk adaptasi pada proyek Anda sendiri.
