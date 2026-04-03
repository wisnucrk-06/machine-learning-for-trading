## Cara Mengikis (*Scrape*) Transkrip Panggilan Laba

> Pembaruan: Sayangnya, SeekingAlpha telah memperbarui situs web mereka dengan menggunakan *captcha* sehingga unduhan otomatis tidak lagi dimungkinkan dengan cara yang dijelaskan di sini.

Data tekstual adalah sumber data alternatif yang esensial. Salah satu contoh informasi tekstual adalah transkrip panggilan laba (*earnings calls*) di mana para eksekutif tidak hanya mempresentasikan hasil keuangan terbaru, tetapi juga menanggapi pertanyaan dari analis keuangan. Investor memanfaatkan transkrip untuk mengevaluasi perubahan sentimen, penekanan pada topik tertentu, atau gaya komunikasi.

Kami akan mengilustrasikan pengikisan (*scraping*) dan penguraian (*parsing*) transkrip panggilan laba dari situs web perdagangan populer [www.seekingalpha.com](www.seekingalpha.com).

### Instruksi

> Catatan: Berbeda dengan semua contoh lainnya, kode ini ditulis untuk dijalankan pada *host* alih-alih menggunakan gambar Docker karena bergantung pada peramban. Kode ini telah diuji di Ubuntu dan Mac saja.

Bagian ini berisi kode untuk mengambil transkrip panggilan laba dari Seeking Alpha.

Jalankan file `python sa_selenium.py` untuk mengikis transkrip dan menyimpan hasilnya di bawah `transcripts/parts` serta simbol perusahaan dalam file CSV, yang dinamai berdasarkan aspek panggilan laba yang mereka tangkap:
- `content`: pernyataan dan konten tanya jawab (Q&A)
- `participants`: seperti yang dicantumkan oleh Seeking Alpha
- `earnings`: tanggal dan perusahaan yang dirujuk oleh panggilan laba tersebut

Hal ini memerlukan [`geckodriver`](https://github.com/mozilla/geckodriver/releases) dan [Firefox](https://www.mozilla.org/en-US/firefox/new/).

- Di macOS, Anda dapat menggunakan `brew install geckodriver`.
- Lihat [di sini](https://askubuntu.com/questions/870530/how-to-install-geckodriver-in-ubuntu) untuk Ubuntu.
