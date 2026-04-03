## Melakukan Scraping data OpenTable

Sumber data alternatif yang umum adalah situs web ulasan seperti Glassdoor atau Yelp yang menyampaikan wawasan dari orang dalam menggunakan komentar karyawan atau ulasan tamu. Data ini memberikan masukan berharga bagi model *ML* yang bertujuan untuk memprediksi prospek bisnis atau secara langsung nilai pasarnya untuk mendapatkan sinyal perdagangan.

Data tersebut perlu diekstraksi dari sumber HTML, terlepas dari hambatan hukum apa pun. Untuk mengilustrasikan alat *web scraping* yang ditawarkan Python, kita akan mengambil informasi tentang reservasi restoran dari OpenTable. Data semacam ini dapat digunakan untuk meramalkan aktivitas ekonomi berdasarkan geografi, harga real estat, atau pendapatan rantai restoran.

### Membangun kumpulan data reservasi restoran

> Catatan: berbeda dari semua contoh lainnya, kode yang menggunakan Selenium ditulis untuk dijalankan pada *host* daripada menggunakan citra Docker karena bergantung pada peramban. Kode ini telah diuji pada Ubuntu dan Mac saja.

Dengan alat otomatisasi peramban [Selenium](https://www.seleniumhq.org/), Anda dapat mengikuti tautan ke halaman berikutnya dan dengan cepat membangun kumpulan data lebih dari 10.000 restoran di NYC yang kemudian dapat Anda perbarui secara berkala untuk melacak deret waktu.

Untuk menyiapkan selenium, jalankan:
```bash
./selenium_setup.sh
```
dengan izin yang sesuai, yaitu setelah menjalankan `chmod +x selenium_setup.sh`.

Skrip [*opentable_selenium*](opentable_selenium.py) mengilustrasikan cara melakukan *scraping* dan menyimpan data. Cukup jalankan sebagai:
```python
python opentable_selenium.py
```

Karena situs web sering berubah, kode ini dapat berhenti berfungsi kapan saja.

### Satu langkah lebih jauh – Scrapy dan splash

Scrapy adalah pustaka yang kuat untuk membangun bot yang mengikuti tautan, mengambil konten, dan menyimpan hasil uraian dengan cara yang terstruktur. Dalam kombinasi dengan peramban *headless* splash, ia juga dapat menginterpretasikan JavaScript dan menjadi alternatif yang efisien untuk Selenium.

Anda dapat menjalankan *spider* menggunakan perintah `scrapy crawl opentable` di direktori `01_opentable` di mana hasilnya dicatat ke `spider.log`.
