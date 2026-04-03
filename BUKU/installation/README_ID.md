# Instruksi Instalasi

Tidak perlu mencoba menginstal semua pustaka sekaligus karena hal ini meningkatkan kemungkinan menemui konflik versi. Sebaliknya, kami menyarankan agar Anda menginstal pustaka yang diperlukan untuk bab tertentu saat Anda mempelajarinya.

> Pembaruan Maret 2022: `zipline-reloaded`, `pyfolio-reloaded`, `alphalens-reloaded`, dan `empyrical-reloaded` sekarang tersedia di saluran `conda-forge`. Saluran `ml4t` hanya berisi versi usang dan akan segera dihapus.

> Masih ada dukungan yang tidak lengkap untuk MacOS yang menggunakan *chip* M1/Silicone. Beberapa paket yang kompatibel dengan arsitektur baru hanya tersedia via `conda`/`mamba`, yang lain hanya via `pip`. Akibatnya, belum ada skrip instalasi tunggal - saya berharap dapat menyederhanakan hal ini seiring matangnya dukungan di seluruh ekosistem PyData. Untuk saat ini, silakan buat lingkungan berbasis `conda`/`pip` terpisah untuk menginstal paket-paket sesuai kebutuhan dan dukungan.

> Pembaruan 10 September 2021: File lingkungan baru yang agnostik terhadap OS `ml4t-base.[txt, yml]` untuk instalasi `pip` (Linux, MacOS) dan `conda` (Linux, MacOS, Windows) tersedia, mencakup versi terbaru [Zipline](https://github.com/stefan-jansen/zipline-reloaded), [Alphalens](https://github.com/stefan-jansen/alphalens-reloaded), dan [Pyfolio](https://github.com/stefan-jansen/pyfolio-reloaded). File-file ini bersifat agnostik OS karena hanya menyertakan pustaka utama dan bukan dependensi khusus OS, menyerahkan pemilihan versi terbaru yang kompatibel dan dependensi khusus OS kepada manajer paket pilihan Anda.

> Pembaruan 25 April 2021: [Versi Zipline baru](https://github.com/stefan-jansen/zipline-reloaded) mengizinkan menjalankan notebook *Backtesting* tanpa Docker di semua sistem operasi; instruksi instalasi sekarang merujuk ke file lingkungan Windows/MacOS/Linux.

> Pembaruan 14 Maret 2021: Saya baru saja merilis [versi Zipline baru](https://github.com/stefan-jansen/zipline-reloaded) yang berjalan di Python 3.7-3.9; lihat [info rilis](https://github.com/stefan-jansen/zipline-reloaded/releases/tag/2.0.0rc4) dan [dokumentasi](https://zipline.ml4trading.io/). Akibatnya, solusi Docker tidak lagi diperlukan ke depannya dan saya akan menyediakan file lingkungan baru selama bulan April.

> Pembaruan 26 Feb 2021: Rilis 2.0 mengurangi jumlah lingkungan menjadi 2 dan menaikkan versi Python ke 3.8 untuk `ml4t` utama dan ke 3.6 untuk lingkungan `backtest`.
> Instruksi di bawah mencerminkan perubahan ini.
>
> Untuk memperbarui gambar Docker ke versi terbaru, jalankan:
> ```docker pull appliedai/packt:latest```

Buku ini menggunakan Python 3.8 dan berbagai pustaka terkait *ML* serta trading yang dapat diinstal:

1. Menggunakan [mamba](https://github.com/mamba-org/mamba) dalam [lingkungan conda](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html) berdasarkan distribusi [Miniconda](https://docs.conda.io/en/latest/miniconda.html) dan file lingkungan `ml4t.yml` yang disediakan,
   - Jika Anda menemui masalah dengan file khusus OS, silakan gunakan file agnostik `installation/ml4t-base.yml` sebagai gantinya.
   - Jalankan:
   - ```bash
     conda create -n ml4t python=3.8
     mamba env update -n ml4t -f ml4t-base.yml
     conda activate ml4t
     ```
2. Khusus untuk macOS dan Linux: melalui [pip](https://pip.pypa.io/en/stable/) dalam lingkungan virtual Python yang dibuat dengan, misalnya, `pyenv` atau `venv` menggunakan file persyaratan `ml4t.txt` yang disediakan.
3. Usang (*Deprecated*): menggunakan [Docker](https://www.docker.com/) Desktop untuk mengambil gambar dari [Docker Hub](https://www.docker.com/products/docker-hub) dan membuat kontainer lokal dengan perangkat lunak yang diperlukan untuk menjalankan notebook.

Kami akan mendeskripsikan cara mendapatkan kode sumber dan kemudian menguraikan dua opsi pertama secara bergantian. Kemudian, kami membahas cara bekerja dengan notebook [Jupyter](https://jupyter.org/) untuk melihat dan mengeksekusi contoh kode. Terakhir, kami mencantumkan instruksi instalasi Docker lama (*legacy*).

## Mendapatkan sampel kode

Anda dapat bekerja dengan sampel kode dengan mengunduh versi kompresi dari [repositori GitHub](https://github.com/stefan-jansen/machine-learning-for-trading), atau dengan [mengkloning](https://www.howtogeek.com/451360/how-to-clone-a-github-repository/) kontennya. Kloning akan menghasilkan unduhan yang lebih besar karena menyertakan riwayat komit (*commit history*).

Alternatifnya, Anda dapat membuat *fork* dari repositori tersebut dan melanjutkan pengembangan dari sana setelah mengkloning kontennya.

Untuk bekerja dengan kode secara lokal, lakukan hal berikut:
1. Pilih lokasi sistem file di mana Anda ingin menyimpan kode dan data.
2. Menggunakan tautan `ssh` atau `https` atau opsi unduhan yang disediakan oleh tombol hijau `Code` di [repositori GitHub](https://github.com/stefan-jansen/machine-learning-for-trading), baik kloning atau ekstrak kode ke folder target.
    - Untuk mengkloning repo awal, jalankan `git clone https://github.com/stefan-jansen/machine-learning-for-trading.git` dan masuk ke direktori baru tersebut.
    - Jika Anda mengkloning repo dan tidak mengganti namanya, direktori akar akan bernama `machine-learning-for-trading`, versi ZIP akan diekstrak ke `machine-learning-for-trading-master`.

## Cara menginstal pustaka yang diperlukan menggunakan lingkungan `conda`

Instruksi ini mengandalkan distribusi [miniconda](https://docs.conda.io/en/latest/miniconda.html) dari Anaconda, manajer paket [mamba](https://github.com/mamba-org/mamba) untuk memfasilitasi manajemen dependensi, dan file lingkungan khusus OS di `installation/[windows|macos|linux]/ml4t.yml` dengan versi pustaka yang dipatok.

Alternatifnya, tersedia juga file lingkungan `installation/ml4t-base.yml` yang hanya berisi daftar pustaka yang diperlukan tanpa dependensi; jika Anda menggunakan file ini, Anda akan mendapatkan versi terbaru - namun perlu disadari bahwa pada suatu titik perangkat lunak yang lebih baru mungkin menjadi tidak kompatibel dengan contoh-contoh tersebut.

Anda juga bisa menginstal paket-paket yang diperlukan hanya untuk notebook yang Anda minati; versi terbaru (per Maret 2021) seharusnya berfungsi.

### Instal miniconda

Notebook ini mengandalkan lingkungan virtual tunggal berbasis [miniconda3](https://docs.conda.io/en/latest/miniconda.html) yang perlu Anda instal terlebih dahulu.

Anda dapat menemukan instruksi terperinci untuk berbagai sistem operasi [di sini](https://conda.io/projects/conda/en/latest/user-guide/install/index.html).

### Membuat lingkungan conda dari file lingkungan

[conda] adalah manajer paket yang disediakan oleh distribusi python [Anaconda](https://www.anaconda.com/). Sayangnya, saat ini [tidak dalam kondisi yang sangat baik](https://github.com/conda/conda/issues/9707). Sebagai gantinya, kita akan menggunakan manajer paket [mamba](https://github.com/mamba-org/mamba) yang lebih baru dan jauh lebih cepat untuk menginstal paket. Anda dapat menginstalnya menggunakan:
```python
conda install -n base -c conda-forge mamba
```

Untuk membuat [lingkungan virtual](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html) dengan versi terbaru dari pustaka yang digunakan dalam notebook (per April 2021), Anda hanya perlu menjalankan salah satu opsi berikut (tergantung sistem operasi Anda) dari baris perintah di direktori akar repo yang dikloning:

```bash
conda env create -n ml4t python=3.8
mamba env update -n ml4t -f installation/windows/ml4t.yml 
mamba env update -n ml4t -f installation/macosx/ml4t.yml # usang; gunakan ml4t-base.yml
mamba env update -n ml4t -f installation/linux/ml4t.yml 
```

Lihat juga [di sini](https://towardsdatascience.com/getting-started-with-python-environments-using-conda-32e9f2779307) untuk tutorial lebih terperinci tentang lingkungan virtual.

Jika Anda ingin membuat lingkungan baru dengan versi pustaka terbaru kapan pun Anda membaca ini, jalankan:

```bash
conda env create -f installation/ml4t-base.yml
```

### Mengaktifkan lingkungan conda

Setelah Anda membuatnya, Anda dapat mengaktifkan lingkungan tersebut menggunakan namanya, yang dalam kasus kita adalah `ml4t`:

```bash
conda activate ml4t
```

Untuk menonaktifkan, cukup gunakan:

```bash
conda deactivate
```

## Menginstal pustaka menggunakan pip

Anda harus menginstal pustaka yang diperlukan dalam [lingkungan virtual](https://realpython.com/python-virtual-environments-a-primer/). Lihat dokumen untuk opsi bawaan `venv`, atau alternatif `pyenv` yang memungkinkan Anda menjalankan beberapa versi Python secara paralel.

Beberapa pustaka memerlukan instalasi perangkat lunak khusus OS sebelumnya, yang mungkin bergantung pada status mesin Anda. Kami mencantumkan beberapa kasus umum di bawah ini. Jika Anda menemui masalah lain, silakan berkonsultasi dengan dokumentasi pustaka yang menyebabkan masalah tersebut. Jika hal ini tidak menyelesaikan masalah, silakan ajukan masalah (*issue*) di GitHub kami sehingga kami dapat melihat dan memperbarui instruksi di sini sebagaimana mestinya.

### Prasyarat: MacOS

Instalasi untuk MacOS memerlukan pustaka berikut yang dapat diinstal melalui [homebrew](https://brew.sh/):
```bash
brew install lightgbm swig xz ta-lib
```

### Prasyarat: Linux

Pada Ubuntu, prasyarat dapat dipenuhi melalui `apt`. Untuk TA-Lib, [langkah-langkah yang diperlukan](https://artiya4u.medium.com/installing-ta-lib-on-ubuntu-944d8ca24eae) adalah:

```bash
# instal alat bantu build
sudo apt install build-essential wget -y

# Unduh dan ekstrak kode sumber
wget https://artiya4u.keybase.pub/TA-lib/ta-lib-0.4.0-src.tar.gz
tar -xvf ta-lib-0.4.0-src.tar.gz

# Konfigurasi dan build dari sumber.
cd ta-lib/
./configure --prefix=/usr
make

# Instal ke sistem
sudo make install
```

### Menginstal persyaratan

Asumsikan Anda telah membuat dan mengaktifkan lingkungan virtual, Anda hanya perlu menjalankan (tergantung OS Anda):
```bash
pip install -U pip setuptools wheel
pip install -r installation/macosx/ml4t.txt # untuk macOS; usang; gunakan ml4t-base.txt
pip install -r installation/linux/ml4t.txt # untuk Ubuntu
```

## Instruksi pasca-instalasi

### Dapatkan Kunci API QUANDL

Untuk mengunduh data ekuitas AS yang akan kita gunakan untuk beberapa contoh di seluruh buku pada langkah berikutnya, [daftarkan](https://www.quandl.com/sign-up) akun Quandl pribadi untuk mendapatkan kunci API. Kunci tersebut akan ditampilkan di halaman [profil](https://www.quandl.com/account/profile) Anda.

Jika Anda menggunakan sistem berbasis UNIX seperti Mac OSX, Anda mungkin ingin menyimpan kunci API dalam variabel lingkungan seperti `QUANDL_API_KEY`, misalnya dengan menambahkan `export QUANDL_API_KEY=<kunci_anda>` ke `.bash_profile` Anda.

### Melakukan Ingest data Zipline

Untuk menjalankan *Backtesting* Zipline, kita perlu melakukan `ingest` data. Lihat [Tutorial Pemula](https://zipline.ml4trading.io/beginner-tutorial.html) untuk informasi lebih lanjut.

Secara default, Zipline menyimpan data di direktori pengguna Anda di bawah direktori `~/.zipline`.

Dari jendela perintah, aktifkan lingkungan virtual `ml4t` Anda dan jalankan:
```bash
zipline ingest -b quandl
```

Anda akan melihat banyak pesan (termasuk beberapa peringatan yang bisa diabaikan) saat Zipline memproses sekitar 3.000 seri harga saham.

### Bekerja dengan notebook Jupyter

Bagian ini membahas cara menyiapkan ekstensi notebook yang mempermudah kerja dalam lingkungan ini dan cara mengonversi notebook ke skrip python jika lebih disukai.

#### Menyiapkan ekstensi jupyter

Notebook jupyter dapat menggunakan berbagai [ekstensi](https://github.com/ipython-contrib/jupyter_contrib_nbextensions) yang disediakan oleh komunitas. Ada banyak yang berguna yang dijelaskan dalam [dokumentasi](https://jupyter-contrib-nbextensions.readthedocs.io/en/latest/).

Notebook di repo ini diformat untuk menggunakan ekstensi [Table of Contents (2)](https://jupyter-contrib-nbextensions.readthedocs.io/en/latest/nbextensions/toc2/README.html). Untuk pengalaman terbaik, aktifkan melalui Konfigurator di tab `Nbextensions` yang tersedia di peramban Anda setelah memulai server jupyter. Ubah pengaturan untuk mencentang opsi 'Leave h1 items out of ToC' jika tidak diatur secara default.

#### Mengonversi notebook jupyter ke skrip python

Buku ini menggunakan notebook [jupyter](https://jupyter.org/) untuk menyajikan kode dengan komentar ekstensif dan informasi konteks serta memfasilitasi visualisasi hasil di satu tempat. Beberapa contoh kode lebih panjang dan lebih masuk akal untuk dijalankan sebagai skrip `python`; Anda dapat mengonversi notebook ke skrip dengan menjalankan perintah berikut di baris perintah:

```bash
$ jupyter nbconvert --to script [NOTEBOOK_ANDA].ipynb
```

## Instruksi Warisan (*Legacy*): Menjalankan notebook menggunakan kontainer Docker

Docker Desktop adalah aplikasi yang sangat populer untuk mesin MacOS dan Windows karena memungkinkan pembagian aplikasi dalam kontainer dengan mudah di berbagai OS. Untuk buku ini, kami menyediakan gambar Docker yang memungkinkan Anda menginstansiasi kontainer untuk menjalankan Ubuntu 20.04 sebagai OS tamu dengan [lingkungan conda](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html) yang sudah terinstal pada Windows 10 atau Mac OS X tanpa perlu khawatir tentang dependensi pada *host* Anda.

### Menginstal Docker Desktop

Seperti biasa, instalasi berbeda untuk Mac OS X dan Windows 10, serta memerlukan langkah tambahan untuk Windows 10 Home untuk mengaktifkan virtualisasi.

Kami akan membahas instalasi untuk setiap OS secara terpisah dan kemudian membahas beberapa penyesuaian pengaturan yang diperlukan dalam kedua kasus.

#### Docker Desktop di Mac OS X

Menginstal Docker Desktop di Mac OS X sangat mudah:
1. Ikuti panduan terperinci di [dokumentasi](https://docs.docker.com/docker-for-mac/install/) Docker untuk mengunduh dan menginstal Docker Desktop dari [Docker Hub](https://hub.docker.com/editions/community/docker-ce-desktop-mac/). Panduan tersebut juga mencakup bagaimana Docker Desktop dan Docker Toolbox [bisa berdampingan](https://docs.docker.com/docker-for-mac/docker-toolbox/).
2. Gunakan [homebrew](https://brew.sh/) dengan mengikuti tutorial [di sini](https://aspetraining.com/resources/blog/docker-on-mac-homebrew-a-step-by-step-tutorial).

Buka terminal dan jalankan tes berikut untuk memeriksa apakah Docker berfungsi:
```Docker
docker run hello-world
```

Tinjau panduan [Memulai](https://docs.docker.com/docker-for-mac/) untuk Mac OS guna membiasakan diri dengan pengaturan dan perintah utama.

#### Docker Desktop di Windows

Docker Desktop berfungsi di Windows 10 edisi Home dan Pro; edisi Home memerlukan langkah tambahan untuk mengaktifkan *Virtual Machine Platform*.

##### Windows 10 Home: mengaktifkan Virtual Machine Platform

Anda sekarang dapat menginstal Docker Desktop pada mesin Windows Home menggunakan *backend* [Windows Subsystem for Linux](https://fossbytes.com/what-is-windows-subsystem-for-linux-wsl/) (WSL 2). Docker Desktop pada Windows Home adalah versi lengkap Docker Desktop untuk pengembangan kontainer Linux.

Mesin Windows 10 Home harus memenuhi [persyaratan](https://docs.docker.com/docker-for-windows/install-windows-home/#system-requirements) tertentu. Ini termasuk Windows 10 Home versi 2004 (rilis Mei 2020) atau lebih tinggi. Rilis Docker Desktop Edge juga mendukung Windows 10, versi 1903 atau lebih tinggi.

Aktifkan WSL 2 sebagaimana dijelaskan [di sini](https://docs.microsoft.com/en-us/windows/wsl/install-win10), dengan langkah-langkah berikut:

1. Aktifkan fitur opsional Windows Subsystem for Linux. Buka PowerShell sebagai Administrator dan jalankan:
    ```bash
    dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart
    ```
2. Pastikan sistem Anda memenuhi persyaratan yang diuraikan [di sini](https://docs.microsoft.com/en-us/windows/wsl/install-win10#requirements) dan perbarui versi Windows 10 Anda jika perlu.
3. Aktifkan fitur opsional Virtual Machine Platform dengan membuka PowerShell sebagai Administrator dan jalankan:
    ```bash
    dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart
    ```
4. Mulai ulang mesin Anda untuk menyelesaikan instalasi WSL dan perbarui ke WSL 2.
5. Unduh dan jalankan [paket pembaruan](https://wslstorestorage.blob.core.windows.net/wslblob/wsl_update_x64.msi) kernel Linux. Anda akan dimintai izin tinggi, pilih 'ya' untuk menyetujui instalasi ini.
6. Tetapkan WSL 2 sebagai versi default Anda saat menginstal distribusi Linux baru dengan membuka PowerShell sebagai Administrator dan jalankan perintah berikut:
    ```bash
    wsl --set-default-version 2
    ```

##### Windows 10: Instalasi Docker Desktop

Setelah kita mengaktifkan WSL 2 untuk Windows Home, langkah-langkah yang tersisa untuk menginstal Docker Desktop adalah sama untuk Windows 10 [Home](https://docs.docker.com/docker-for-windows/install-windows-home/) dan [Pro, Enterprise atau Education](https://docs.docker.com/docker-for-windows/install-windows-home/). Rujuk ke panduan tertaut untuk setiap versi OS guna mengetahui persyaratan sistem.

1. Unduh dan jalankan (klik ganda) penginstal dari [Docker Hub](https://hub.docker.com/editions/community/docker-ce-desktop-windows/).
2. Saat diminta, pastikan opsi `Enable Hyper-V Windows Features` dipilih pada halaman Konfigurasi.
3. Ikuti instruksi pada wisaya instalasi untuk mengotorisasi penginstal dan melanjutkan instalasi.
4. Jika instalasi berhasil, klik `Close` untuk menyelesaikan proses instalasi.
5. Jika akun admin Anda berbeda dengan akun pengguna Anda, Anda harus menambahkan pengguna ke grup `docker-users`. Jalankan `Computer Management` sebagai administrator dan navigasikan ke `Local Users and Groups > Groups > docker-users`. Klik kanan untuk menambahkan pengguna ke grup. Keluar dan masuk kembali agar perubahan diterapkan.

Buka Powershell dan jalankan tes berikut untuk memeriksa apakah Docker berfungsi:
```Docker
docker run hello-world
```

Tinjau panduan [Memulai](https://docs.docker.com/docker-for-windows/) untuk Windows guna membiasakan diri dengan pengaturan dan perintah utama.

### Pengaturan Docker Desktop: memori dan pembagian file

Panduan mulai untuk setiap OS yang dirujuk di atas mendeskripsikan pengaturan Docker Desktop.

#### Meningkatkan memori

- Di bawah `Preferences`, cari `Resources` untuk mengetahui bagaimana Anda dapat meningkatkan memori yang dialokasikan ke kontainer; pengaturan default terlalu rendah mengingat ukuran datanya. Tingkatkan ke setidaknya 4GB, lebih baik 8GB atau lebih.
- Beberapa contoh cukup intensif memori, misalnya data *tick* NASDAQ dan contoh pengarsipan SEC di Bab 2, dan akan memerlukan alokasi memori yang jauh lebih tinggi.

#### Pemecahan masalah izin pembagian file

Kita akan mengunduh contoh kode dan data ke drive lokal pada OS *host* Anda tetapi menjalankannya dari kontainer Docker dengan memasang (*mounting*) drive lokal Anda sebagai volume. Ini seharusnya berfungsi baik dengan versi saat ini, tetapi jika Anda menerima **kesalahan izin** (*permission errors*), silakan merujuk ke bagian **File Sharing** di panduan pengguna Docker. GUI Docker memungkinkan Anda menetapkan izin secara eksplisit. Lihat juga penjelasan (agak usang) [di sini](https://rominirani.com/docker-on-windows-mounting-host-directories-d96f3f056a2c).

### Mendapatkan sampel kode

Anda dapat bekerja dengan sampel kode dengan mengunduh versi kompresi dari [repositori GitHub](https://github.com/stefan-jansen/machine-learning-for-trading), atau dengan [mengkloning](https://www.howtogeek.com/451360/how-to-clone-a-github-repository/) kontennya. Kloning akan menghasilkan unduhan yang lebih besar karena menyertakan riwayat komit.

Alternatifnya, Anda dapat membuat *fork* dari repositori tersebut dan melanjutkan pengembangan dari sana setelah mengkloning kontennya.

Untuk bekerja dengan kode secara lokal, lakukan hal berikut:
1. Pilih lokasi sistem file di mana Anda ingin menyimpan kode dan data.
2. Menggunakan tautan `ssh` atau `https` atau opsi unduhan yang disediakan oleh tombol hijau `Code` di [repositori GitHub](https://github.com/stefan-jansen/machine-learning-for-trading), baik kloning atau ekstrak kode ke folder target.
    - Untuk mengkloning repo awal, jalankan `git clone https://github.com/stefan-jansen/machine-learning-for-trading.git` dan masuk ke direktori baru tersebut.
    - Jika Anda mengkloning repo dan tidak mengganti namanya, direktori akar akan bernama `machine-learning-for-trading`, versi ZIP akan diekstrak ke `machine-learning-for-trading-master`.

### Dapatkan Kunci API QUANDL

Untuk mengunduh data ekuitas AS yang akan kita gunakan untuk beberapa contoh di seluruh buku pada langkah berikutnya, [daftarkan](https://www.quandl.com/sign-up) akun Quandl pribadi untuk mendapatkan kunci API. Kunci tersebut akan ditampilkan di halaman [profil](https://www.quandl.com/account/profile) Anda.

Jika Anda menggunakan sistem berbasis UNIX seperti Mac OSX, Anda mungkin ingin menyimpan kunci API dalam variabel lingkungan seperti `QUANDL_API_KEY`, misalnya dengan menambahkan `export QUANDL_API_KEY=<kunci_anda>` ke `.bash_profile` Anda.

### Mengunduh gambar Docker dan menjalankan kontainer

Kita akan menggunakan [gambar](https://hub.docker.com/repository/docker/appliedai/packt) Docker berbasis OS Ubuntu 20.04 dengan distribusi Python [miniconda](https://docs.conda.io/en/latest/miniconda.html) dari Anaconda yang sudah terinstal. Gambar ini dilengkapi dengan dua lingkungan conda yang dijelaskan di bawah ini.

Dengan perintah Docker tunggal, kita dapat menyelesaikan beberapa hal sekaligus:
- hanya pada jalankan pertama: mengambil gambar Docker dari akun Docker Hub `appliedai` dan repositori `packt` dengan tag `latest`.
- membuat kontainer lokal dengan nama `ml4t` dan menjalankannya dalam mode interaktif, meneruskan port 8888 yang digunakan oleh server `jupyter`.
- memasang direktori saat ini yang berisi file proyek awal sebagai volume di direktori `/home/packt/ml4t` di dalam kontainer.
- menetapkan variabel lingkungan `QUANDL_API_KEY` dengan nilai kunci Anda (yang perlu Anda isi untuk `<kunci API Anda>`), dan
- memulai terminal `bash` di dalam kontainer, menghasilkan jendela perintah baru untuk pengguna `packt`.

1. Buka Terminal atau jendela Powershell.
2. Navigasikan ke direktori yang berisi sampel kode [ML4T](https://github.com/stefan-jansen/machine-learning-for-trading) yang Anda dapatkan di atas.
3. Di direktori akar versi lokal repositori, jalankan perintah berikut, dengan mempertimbangkan format jalur berbeda yang diperlukan oleh Mac dan Windows:
    - **Mac OS**: Anda dapat menggunakan perintah `pwd` sebagai variabel *shell* yang berisi jalur absolut ke direktori kerja saat ini (dan Anda dapat menggunakan `$QUANDL_API_KEY` jika Anda membuat variabel lingkungan tersebut pada langkah sebelumnya):
        ```docker
        docker run -it -v $(pwd):/home/packt/ml4t -p 8888:8888 -e QUANDL_API_KEY=<kunci API Anda> --name ml4t appliedai/packt:latest bash
        ```
   - **Windows**: masukkan jalur absolut ke direktori saat ini **dengan garis miring ke depan (*forward slashes*)**, misalnya `C:/Users/stefan/Documents/machine-learning-for-trading` alih-alih `C:\Users\stefan\Documents\machine-learning-for-trading`, sehingga perintahnya menjadi (untuk contoh ini):
     ```docker
     docker run -it -v C:/Users/stefan/Documents/machine-learning-for-trading:/home/packt/ml4t -p 8888:8888 -e QUANDL_API_KEY=<kunci API Anda> --name ml4t appliedai/packt:latest bash
     ```
4. Jalankan `exit` dari *shell* kontainer untuk keluar dan menghentikan kontainer.
5. Untuk melanjutkan pekerjaan, Anda dapat menjalankan `docker start -a -i ml4t` dari terminal Mac OS atau Windows Powershell di direktori akar untuk memulai ulang kontainer dan menghubungkannya ke *shell host* dalam mode interaktif.

> Untuk memperbarui gambar Docker ke versi terbaru, jalankan:
> ```docker pull appliedai/packt:latest```

### Menjalankan notebook dari kontainer

Sekarang Anda menjalankan *shell* di dalam kontainer dan dapat mengakses kedua [lingkungan conda](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html). Jalankan `conda env list` untuk melihat bahwa ada lingkungan `base`, `ml4t` (default), dan `backtest`.

Lingkungan `backtest` diperlukan karena versi terbaru Zipline 1.4.1 hanya mendukung Python 3.6 dan versi usang dari berbagai dependensi lain yang sebagian juga memerlukan kompilasi. Saya berharap dapat memperbarui Zipline di masa depan untuk berjalan di Python 3.8 juga.

Kita menggunakan lingkungan `ml4t` kecuali untuk belasan notebook terkait *Backtesting* yang menggunakan Zipline secara langsung dengan input yang dihasilkan oleh Zipline. Notebook yang memerlukan lingkungan `backtest` berisi pemberitahuan.

> Jika Anda ingin menggunakan GPU untuk contoh *Deep Learning*, Anda dapat menjalankan `conda install tensorflow-gpu` jika Anda telah menginstal [versi CUDA](https://www.tensorflow.org/install/source#gpu) yang sesuai.
> **Alternatifnya**, Anda dapat memanfaatkan gambar [Docker TensorFlow](https://www.tensorflow.org/install/docker) dan menginstal pustaka tambahan apa pun di sana; contoh *DL* tidak memerlukan apa pun yang terlalu rumit untuk diinstal.

- Anda dapat beralih ke lingkungan lain menggunakan `conda activate <nama_env>` atau menggunakan menu Kernel Jupyter Notebook atau Jupyter Lab berkat ekstensi `nb_conda_kernels`.
- Anda mungkin melihat pesan kesalahan yang menyarankan Anda menjalankan `conda init bash`. Setelah melakukannya, muat ulang *shell* dengan perintah `source .bashrc`.

### Melakukan Ingest data Zipline

Untuk menjalankan *Backtesting* Zipline, kita perlu melakukan `ingest` data. Lihat [Tutorial Pemula](https://zipline.ml4trading.io/beginner-tutorial.html) untuk informasi lebih lanjut.

Gambar telah dikonfigurasi untuk menyimpan data di direktori `.zipline` di direktori tempat Anda memulai kontainer (yang seharusnya merupakan folder akar dari kode awal yang telah Anda unduh di atas).

Dari jendela perintah *shell* kontainer, jalankan:
```bash
conda activate backtest
zipline ingest -b quandl
```
Anda akan melihat banyak pesan saat Zipline memproses sekitar 3.000 seri harga saham.

#### Masalah Zipline yang Diketahui

> Saya telah menambal masalah kode negara berikut dalam [versi Zipline terbaru](https://github.com/stefan-jansen/zipline/commit/b33e5c955a58d888f55101874f45cd141c61d3e1), jadi Anda tidak perlu lagi mengotak-atik basis data aset secara manual.

Saat menjalankan *Backtesting*, Anda kemungkinan besar akan menemui [kesalahan](https://github.com/quantopian/zipline/issues/2517) karena versi Zipline saat ini memerlukan entri kode negara di tabel pertukaran dari basis data `assets-7.sqlite` tempat penyimpanan metadata aset.

[Masalah GitHub](https://github.com/quantopian/zipline/issues/2517) yang tertaut mendeskripsikan cara mengatasinya dengan membuka [basis data SQLite](https://sqlitebrowser.org/dl/) dan memasukkan `US` di kolom `country_code` pada tabel pertukaran (*exchanges*).

Dalam praktiknya, langkahnya adalah:
1. Gunakan [SQLite Browser](https://sqlitebrowser.org/dl/) untuk membuka file `assets-7.sqlite` di direktori yang berisi unduhan bundel terbaru Anda. Jalurnya akan terlihat seperti ini (di Linux/Mac OSX) jika Anda menjalankan perintah seperti yang dijelaskan: `~/machine-learning-for-trading/data/.zipline/data/quandl/2020-12-29T02;06;08.894865/`
2. Pilih tabel `exchanges` seperti yang diuraikan dalam tangkapan layar berikut:
<p align="center">
<img src="https://i.imgur.com/khq6gtX.png" title="Memodifikasi QUANDL SQLite - Langkah 1" width="50%"/>
</p>
3. Masukkan kode negara dan simpan hasilnya (Anda akan mendapatkan perintah saat menutup program):
<p align="center">
<img src="https://i.imgur.com/mtdiylk.png" title="Memodifikasi QUANDL SQLite - Langkah 1" width="50%"/>
</p>

Itu saja. Sayangnya, Anda (harus..) mengulangi ini setiap kali Anda menjalankan `zipline ingest -b quandl`. Kesalahan ini masih terjadi saat Anda menjalankan `zipline ingest` untuk bundel `quantopian-quandl` default karena perintah ini membypass proses `ingest` dan malah mengunduh versi kompresi dari hasil yang dihasilkan oleh versi Zipline yang lebih lama.

### Bekerja dengan notebook di dalam kontainer Docker

Anda dapat menjalankan notebook [jupyter](https://jupyter.org/) menggunakan antarmuka [notebook](https://jupyter-notebook-beginner-guide.readthedocs.io/en/latest/what_is_jupyter.html) tradisional atau [Jupyter Lab](https://jupyterlab.readthedocs.io/en/stable/) yang lebih baru; keduanya tersedia di semua lingkungan `conda`. Selain itu, Anda memulai jupyter dari lingkungan `base` dan beralih lingkungan dari notebook berkat paket `nb_conda_kernels`.

Untuk memulai, jalankan salah satu dari dua perintah berikut:
```bash
jupyter notebook --ip 0.0.0.0 --no-browser --allow-root
jupyter lab --ip 0.0.0.0 --no-browser --allow-root
```
Tersedia juga pintasan `alias` untuk masing-masing sehingga Anda tidak perlu mengetiknya:
- `nb` untuk versi `jupyter notebook`, dan
- `lab` for the `jupyter lab` versi.

Terminal kontainer akan menampilkan beberapa pesan saat memulai server jupyter. Selesai, server akan menampilkan URL yang harus Anda tempelkan ke peramban untuk mengakses server jupyter dari direktori kerja saat ini.

Anda dapat memodifikasi lingkungan apa pun menggunakan alur kerja conda standar; lihat [dokumentasi](https://docs.docker.com/storage/) Docker tentang cara menyimpan kontainer setelah membuat perubahan.
