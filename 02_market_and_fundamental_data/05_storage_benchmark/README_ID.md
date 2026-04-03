## Penyimpanan data yang efisien dengan pandas

Notebook [`storage_benchmark`](storage_benchmark.ipynb) membandingkan format penyimpanan utama demi efisiensi dan kinerja.

Secara khusus, notebook tersebut membandingkan:
- CSV: Format file teks datar standar, dipisahkan koma (*comma-separated*).
- HDF5: *Hierarchical data format*, awalnya dikembangkan di *National Center for Supercomputing*, adalah format penyimpanan yang cepat dan terukur untuk data numerik, tersedia di pandas menggunakan pustaka PyTables.
- Parquet: Format penyimpanan biner berbasis kolom, bagian dari ekosistem Apache Hadoop, yang menyediakan kompresi dan penyandian data yang efisien dan telah dikembangkan oleh Cloudera dan Twitter. Ini tersedia untuk pandas melalui pustaka `pyarrow`, yang dipimpin oleh Wes McKinney, penulis asli pandas.

Notebook ini menggunakan `DataFrame` pengujian yang dapat dikonfigurasi untuk berisi data numerik atau teks, atau keduanya. Untuk pustaka HDF5, kita menguji format tetap (*fixed*) dan tabel. Format tabel memungkinkan kueri dan dapat ditambahi data (*append*).

### Hasil Pengujian

Singkatnya, hasilnya adalah:
- Untuk data murni numerik, format HDF5 berkinerja terbaik, dan format tabel juga berbagi jejak memori terkecil bersama CSV sebesar 1,6 GB. Format tetap menggunakan ruang dua kali lebih banyak, dan format parquet menggunakan 2 GB.
- Untuk campuran data numerik dan teks, parquet secara signifikan lebih cepat, dan HDF5 menggunakan keunggulannya pada pembacaan relatif terhadap CSV.

Notebook ini mengilustrasikan cara mengonfigurasi, menguji, dan mengumpulkan pengaturan waktu menggunakan *cell magic* `%%timeit`. Pada saat yang sama mendemonstrasikan penggunaan perintah pandas terkait yang diperlukan untuk menggunakan format penyimpanan ini.
