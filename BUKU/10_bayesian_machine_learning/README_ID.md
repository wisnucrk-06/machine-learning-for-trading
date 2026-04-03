# Bayesian ML: Dari Prakiraan Resesi hingga Pairs Trading Dinamis

Dalam bab ini, kita akan memperkenalkan pendekatan Bayesian pada *Machine Learning* (*ML*) dan bagaimana perspektif mereka yang berbeda tentang ketidakpastian memberikan nilai tambah saat mengembangkan dan mengevaluasi strategi trading.

Statistik Bayesian memungkinkan kita untuk mengukur ketidakpastian tentang peristiwa masa depan dan menyempurnakan estimasi kita dengan cara yang berprinsip seiring dengan datangnya informasi baru. Pendekatan dinamis ini beradaptasi dengan baik terhadap sifat pasar keuangan yang terus berkembang. Ini sangat berguna ketika ada lebih sedikit data yang relevan dan kita memerlukan metode yang secara sistematis mengintegrasikan pengetahuan atau asumsi sebelumnya (*prior*).

Kita akan melihat bahwa pendekatan Bayesian pada *Machine Learning* memungkinkan wawasan yang lebih kaya tentang ketidakpastian di sekitar metrik statistik, estimasi parameter, dan prediksi. Aplikasinya berkisar dari manajemen risiko yang lebih granular hingga pembaruan dinamis dari model prediktif yang menggabungkan perubahan dalam lingkungan pasar. Pendekatan Black-Litterman untuk alokasi aset (lihat [Bab 5, Optimasi Portofolio dan Evaluasi Kinerja](../05_strategy_evaluation)) dapat diinterpretasikan sebagai model Bayesian. Pendekatan ini menghitung imbal hasil aset yang diharapkan sebagai rata-rata dari keseimbangan pasar dan pandangan investor, yang dibobot oleh volatilitas masing-masing aset, korelasi antar-aset, dan kepercayaan pada setiap prakiraan.

## Konten

1. [Cara Kerja Bayesian Machine Learning](#how-bayesian-machine-learning-works)
    * [Referensi](#references)
    * [Cara memperbarui asumsi dari bukti empiris](#how-to-update-assumptions-from-empirical-evidence)
    * [Inferensi Eksak: Estimasi Maximum a Posterior](#exact-inference-maximum-a-posterior-estimation)
        - [Cara menjaga inferensi tetap sederhana: Prior Konjugat](#how-to-keep-inference-simple-conjugate-priors)
        - [Contoh kode: Cara mengestimasi probabilitas pergerakan harga aset secara dinamis](#code-example-how-to-dynamically-estimate-the-probabilities-of-asset-price-moves)
    * [Inferensi perkiraan deterministik dan stokastik](#deterministic-and-stochastic-approximate-inference)
2. [Pemrograman Probabilistik dengan PyMC3](#probabilistic-programming-with-pymc3)
    * [Bayesian ML dengan Theano](#bayesian-ml-with-theano)
    * [Alur kerja PyMC3](#the-pymc3-workflow)
    * [Contoh kode: Memprediksi resesi dengan PyMC3](#code-example-predicting-a-recession-with-pymc3)
    * [Data: Indikator Utama Resesi](#the-data-leading-recession-indicators)
        - [Definisi Model: Regresi Logistik Bayesian](#model-definition-bayesian-logistic-regression)
3. [Bayesian ML untuk Trading](#bayesian-ml-for-trading)
    * [Contoh Kode: Rasio Sharpe Bayesian untuk perbandingan kinerja](#code-example-bayesian-sharpe-ratio-for-performance-comparison)
    * [Contoh Kode: Regresi Bergulir Bayesian untuk Pairs Trading](#code-example-bayesian-rolling-regression-for-pairs-trading)
    * [Contoh Kode: Model Volatilitas Stokastik](#code-example-stochastic-volatility-models)
4. [Sumber Daya](#resources)
    * [PyMC3](#pymc3)
    * [Pustaka pemrograman probabilistik alternatif](#alternative-probabilistic-programming-libraries)

## Cara Kerja Bayesian Machine Learning

Statistik klasik dikatakan mengikuti pendekatan frekuentis karena menginterpretasikan probabilitas sebagai frekuensi relatif dari suatu peristiwa dalam jangka panjang, yaitu setelah mengamati sejumlah besar percobaan. Dalam konteks probabilitas, suatu peristiwa adalah kombinasi dari satu atau lebih hasil elementer dari suatu eksperimen, seperti salah satu dari enam hasil yang sama dalam lemparan dua dadu atau harga aset yang turun sebesar 10 persen atau lebih pada hari tertentu.

Statistik Bayesian, sebaliknya, memandang probabilitas sebagai ukuran keyakinan atau kepercayaan pada terjadinya suatu peristiwa. Perspektif Bayesian, dengan demikian, memberikan lebih banyak ruang untuk pandangan subjektif dan perbedaan pendapat daripada interpretasi frekuentis. Perbedaan ini paling mencolok untuk peristiwa yang tidak cukup sering terjadi untuk mencapai ukuran objektif frekuensi jangka panjang.

Dengan kata lain, statistik frekuentis mengasumsikan bahwa data adalah sampel acak dari suatu populasi dan bertujuan untuk mengidentifikasi parameter tetap yang menghasilkan data tersebut. Statistik Bayesian, pada gilirannya, menganggap data sebagai sesuatu yang diberikan dan menganggap parameter sebagai variabel acak dengan distribusi yang dapat disimpulkan dari data. Akibatnya, pendekatan frekuentis memerlukan setidaknya sebanyak mungkin titik data dengan parameter yang akan diestimasi. Pendekatan Bayesian, di sisi lain, kompetibel dengan kumpulan data yang lebih kecil, dan sangat cocok untuk pembelajaran daring (*online learning*) dari satu sampel pada satu waktu.

Pandangan Bayesian sangat berguna untuk banyak peristiwa dunia nyata yang langka atau unik, setidaknya dalam aspek-aspek penting. Contohnya termasuk hasil pemilihan berikutnya atau pertanyaan apakah pasar akan jatuh dalam waktu tiga bulan. Dalam setiap kasus, terdapat data historis yang relevan serta keadaan unik yang terungkap seiring mendekatnya peristiwa tersebut.

Kita pertama-tama memperkenalkan teorema Bayes yang mengkristalkan konsep pembaruan keyakinan dengan menggabungkan asumsi sebelumnya (*prior*) dengan bukti empiris baru dan membandingkan estimasi parameter yang dihasilkan dengan rekan frekuentis mereka. Kami kemudian mendemonstrasikan dua pendekatan untuk inferensi statistik Bayesian, yaitu prior konjugat dan inferensi perkiraan yang menghasilkan wawasan tentang distribusi posterior dari parameter laten, yaitu parameter yang tidak teramati, seperti nilai yang diharapkan:

1. Prior Konjugat memfasilitasi proses pembaruan dengan memberikan solusi bentuk tertutup yang memungkinkan kita menghitung solusi secara tepat. Namun, metode analitis yang eksak seperti itu tidak selalu tersedia.
2. Inferensi perkiraan (*Approximate inference*) mensimulasikan distribusi yang dihasilkan dari penggabungan asumsi dan data serta menggunakan sampel dari distribusi ini untuk menghitung wawasan statistik.

#### Referensi

- [*Bayesian Methods for Hackers*](http://camdavidsonpilon.github.io/Probabilistic-Programming-and-Bayesian-Methods-for-Hackers/)
- [Blog Andrew Gelman](https://andrewgelman.com/)
- [Blog Thomas Wiecki](https://twiecki.github.io/)

### Cara memperbarui asumsi dari bukti empiris

Teorema yang dicetuskan oleh Pendeta Thomas Bayes lebih dari 250 tahun yang lalu menggunakan teori probabilitas fundamental untuk menetapkan bagaimana probabilitas atau keyakinan harus berubah saat informasi baru yang relevan tiba sebagaimana ditangkap oleh kutipan John Maynard Keynes "Ketika fakta berubah, saya mengubah pikiran saya. Apa yang Anda lakukan, Tuan?".

- [Aturan Bayes: Panduan](https://arbital.com/p/bayes_rule/?l=1zq)
- [*Bayesian Updating with Continuous Priors*](https://ocw.mit.edu/courses/mathematics/18-05-introduction-to-probability-and-statistics-spring-2014/readings/MIT18_05S14_Reading13a.pdf), MIT Open Courseware, 18.05 Introduction to Probability and Statistics.

### Inferensi Eksak: Estimasi Maximum a Posterior

Aplikasi praktis dari aturan Bayes untuk menghitung probabilitas posterior secara eksak cukup terbatas karena penghitungan istilah bukti dalam penyebutnya cukup menantang.

#### Cara menjaga inferensi tetap sederhana: Prior Konjugat
Distribusi *prior* adalah konjugat sehubungan dengan *likelihood* ketika posterior yang dihasilkan adalah tipe distribusi yang sama dengan *prior* kecuali untuk parameter yang berbeda. Konjugasi *prior* dan *likelihood* menyiratkan solusi bentuk tertutup untuk posterior yang memfasilitasi proses pembaruan dan menghindari kebutuhan untuk menggunakan metode numerik untuk mendekati posterior.

#### Contoh kode: Cara mengestimasi probabilitas pergerakan harga aset secara dinamis

Notebook [*updating_conjugate_priors*](01_updating_conjugate_priors.ipynb) mendemonstrasikan cara menggunakan prior konjugat untuk memperbarui estimasi pergerakan harga dari sampel S&P 500.

### Inferensi perkiraan deterministik dan stokastik

Untuk sebagian besar model yang relevan secara praktis, tidak mungkin untuk menurunkan distribusi posterior yang tepat secara analitis dan menghitung nilai yang diharapkan untuk parameter laten.

Meskipun untuk beberapa aplikasi distribusi posterior atas parameter yang tidak teramati akan menarik, paling sering aplikasi tersebut terutama diperlukan untuk mengevaluasi ekspektasi, misalnya untuk membuat prediksi. Dalam situasi seperti itu, kita dapat mengandalkan inferensi perkiraan:
- **Teknik stokastik** berdasarkan pengambilan sampel *Markov Chain Monte Carlo* (MCMC) telah mempopulerkan penggunaan metode Bayesian di banyak domain. Mereka umumnya memiliki properti untuk konvergen ke hasil yang tepat. Dalam praktiknya, metode pengambilan sampel dapat menuntut secara komputasi dan seringkali terbatas pada masalah skala kecil.
    - [*A Conceptual Introduction to Hamiltonian Monte Carlo*](https://arxiv.org/pdf/1701.02434.pdf), Michael Betancourt, 2018.
    - [*The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo*](https://arxiv.org/abs/1111.4246), Matthew D. Hoffman, Andrew Gelman, 2011.
    - [*ML, MAP, and Bayesian — The Holy Trinity of Parameter Estimation and Data Prediction*](https://engineering.purdue.edu/kak/Trinity.pdf)
- **Metode deterministik** yang disebut variasi inferensi (*variational inference*) atau variasi Bayes didasarkan pada pendekatan analitis terhadap distribusi posterior dan dapat berskala dengan baik untuk aplikasi besar. Mereka membuat asumsi penyederhanaan, misalnya, bahwa posterior terfaktorisasi dengan cara tertentu atau memiliki bentuk parametrik tertentu seperti Gaussian. Oleh karena itu, mereka tidak menghasilkan hasil yang eksak dan dapat digunakan sebagai pelengkap metode pengambilan sampel.
    - [*Variational Inference: A Review for Statisticians*](https://arxiv.org/pdf/1601.00670.pdf), David Blei dkk, 2018.

## Pemrograman Probabilistik dengan PyMC3

Pemrograman probabilistik menyediakan bahasa untuk mendeskripsikan dan menyesuaikan distribusi probabilitas sehingga kita dapat merancang, menyandikan, dan secara otomatis mengestimasi serta mengevaluasi model yang kompleks. Ini bertujuan untuk mengabstraksi beberapa kompleksitas komputasi dan analitis untuk memungkinkan kita fokus pada aspek penalaran dan inferensi Bayesian yang secara konseptual lebih lugas dan intuitif.
Bidang ini menjadi cukup dinamis sejak bahasa baru muncul semenjak Uber merilis sumber terbuka Pyro (berdasarkan PyTorch) dan Google baru-baru ini menambahkan modul probabilitas ke TensorFlow.

### Bayesian ML dengan Theano

- [PyMC3](https://docs.pymc.io/) dirilis pada Januari 2017 untuk menambahkan metode Hamiltonian MC ke penyampel *Metropolis-Hastings* yang digunakan dalam PyMC2 (dirilis 2012). PyMC3 menggunakan [Theano](http://www.deeplearning.net/software/theano/) sebagai *backend* komputasinya untuk kompilasi C dinamis dan diferensiasi otomatis. Theano adalah pustaka optimasi yang berfokus pada matriks dan mendukung GPU yang dikembangkan di *Montreal Institute for Learning Algorithms* (MILA) milik Yoshua Bengio yang menginspirasi TensorFlow. MILA baru-baru ini berhenti mengembangkan Theano lebih lanjut karena keberhasilan pustaka *deep learning* yang lebih baru (lihat bab 16 untuk detailnya).
- [PyMC4](https://github.com/pymc-devs/pymc4), yang direncanakan untuk tahun 2019, akan menggunakan TensorFlow sebagai gantinya, dengan dampak yang diduga terbatas pada API.

### Alur kerja PyMC3

PyMC3 bertujuan untuk sintaks yang intuitif dan mudah dibaca, namun kuat yang mencerminkan cara ahli statistik mendeskripsikan model. Proses pemodelan umumnya mengikuti empat langkah berikut:
1) Sandikan model probabilitas dengan mendefinisikan:
    1) Distribusi *prior* yang mengukur pengetahuan dan ketidakpastian tentang variabel laten.
    2) Fungsi *likelihood* yang mengondisikan parameter pada data yang diamati.
2) Analisis posterior menggunakan salah satu opsi yang dijelaskan di bagian sebelumnya:
    1) Dapatkan estimasi titik menggunakan inferensi MAP.
    2) Ambil sampel dari posterior menggunakan metode MCMC.
    3) Dekati posterior menggunakan variasi Bayes.
3) Periksa model Anda menggunakan berbagai alat diagnostik.
4) Hasilkan prediksi.

- [Dokumentasi](https://docs.pymc.io/)
- [*Probabilistic Programming in Python using PyMC*](https://arxiv.org/abs/1507.08050), Salvatier dkk 2015.
- [*Theano: A Python framework for fast computation of mathematical expressions*](https://pdfs.semanticscholar.org/6b57/0069f14c7588e066f7138e1f21af59d62e61.pdf), Al-Rfou dkk, 2016.
- [*Bayesian Methods for Hackers*](https://github.com/CamDavidsonPilon/Probabilistic-Programming-and-Bayesian-Methods-for-Hackers)
- [*Bad Traces, or, Don't Use Metropolis*](https://colindcarroll.com/2018/01/01/bad-traces-or-dont-use-metropolis/)
- PyMC 4 di [GitHub](https://github.com/pymc-devs/pymc4) dengan panduan desain dan contoh penggunaan.

### Contoh kode: Memprediksi resesi dengan PyMC3

Notebook [*pymc3_workflow*](02_pymc3_workflow.ipynb) mengilustrasikan berbagai aspek alur kerja PyMC3 menggunakan regresi logistik sederhana untuk memodelkan prediksi resesi.

### Data: Indikator Utama Resesi

Kita akan menggunakan kumpulan data yang kecil dan sederhana sehingga kita dapat fokus pada alur kerja. Kita menggunakan layanan *Federal Reserve’s Economic Data* (FRED) (lihat Bab 2) untuk mengunduh tanggal resesi AS sebagaimana didefinisikan oleh *National Bureau of Economic Research*. Kita juga mencari empat variabel yang biasa digunakan untuk memprediksi timbulnya resesi (Kelley 2019) dan tersedia via FRED, yaitu:
- *Spread* jangka panjang dari kurva imbal hasil treasury, yang didefinisikan sebagai selisih antara imbal hasil Treasury sepuluh tahun dan tiga bulan.
- Indikator sentimen konsumen dari University of Michigan.
- *National Financial Conditions Index* (NFCI), dan
- Sub-indeks leverage non-finansial NFCI.

#### Definisi Model: Regresi Logistik Bayesian

Seperti yang dibahas dalam [Model Linear](../07_linear_models), regresi logistik mengestimasi hubungan linear antara sekumpulan fitur dan hasil biner, yang dimediasi oleh fungsi sigmoid untuk memastikan model menghasilkan probabilitas. Pendekatan frekuentis menghasilkan estimasi titik untuk parameter yang mengukur pengaruh setiap fitur terhadap probabilitas bahwa titik data termasuk dalam kelas positif, dengan interval kepercayaan berdasarkan asumsi tentang distribusi parameter.

Regresi logistik Bayesian, sebaliknya, mengestimasi distribusi posterior atas parameter itu sendiri. Posterior memungkinkan estimasi yang lebih kuat tentang apa yang disebut interval kredibel Bayesian untuk setiap parameter dengan manfaat transparansi lebih tentang ketidakpastian model.

Notebook [*pymc3_workflow*](02_pymc3_workflow.ipynb) mendemonstrasikan alur kerja PYMC3, termasuk:
- Inferensi MAP
- Estimasi Markov Chain Monte Carlo 
    - Metropolis-Hastings
    - Penyampel NUTS
- Inferensi Variasional
- Diagnostik Model
    - Plot Enerji (*Energy*) dan Hutan (*Forest*)
    - Pemeriksaan Prediktif Posterior (PPD), dan 
    - Interval Kredibel (*Credible Intervals* atau CI)
- Prediksi
- Animasi Penyampel MCMC
    
## Bayesian ML untuk Trading

Sekarang kita sudah akrab dengan pendekatan Bayesian pada *ML* dan pemrograman probabilistik dengan PyMC3, mari kita jelajahi beberapa aplikasi terkait trading yang relevan, yaitu:
- Memodelkan rasio Sharpe sebagai model probabilistik untuk perbandingan kinerja yang lebih mendalam.
- Menghitung rasio lindung nilai (*hedge ratios*) *pairs trading* menggunakan regresi linear Bayesian.
- Menganalisis model deret waktu linear dari perspektif Bayesian.

### Contoh Kode: Rasio Sharpe Bayesian untuk perbandingan kinerja

Notebook [*bayesian_sharpe_ratio*](03_bayesian_sharpe_ratio.ipynb) mengilustrasikan cara mendefinisikan rasio Sharpe (SR) sebagai model probabilistik menggunakan PyMC3, dan cara membandingkan distribusi posteriornya untuk rangkaian imbal hasil yang berbeda.

Estimasi Bayesian untuk dua rangkaian menawarkan wawasan yang sangat kaya karena memberikan distribusi lengkap dari nilai-nilai kredibel untuk ukuran efek, rata-rata SR kelompok dan perbedaannya, serta deviasi standar dan perbedaannya. Implementasi Python ini dibuat oleh Thomas Wiecki dan terinspirasi oleh paket R BEST (Meredith dan Kruschke 2018), lihat 'Sumber Daya' di bawah.

Kasus penggunaan yang relevan dari SR Bayesian mencakup analisis perbedaan antara strategi alternatif, atau antara imbal hasil *in-sample* strategi relatif terhadap imbal hasil *out-of-sample* (lihat notebook `bayesian_sharpe_ratio` untuk detailnya). Rasio Sharpe Bayesian juga merupakan bagian dari *Bayesian tearsheet* milik `pyfolio`.

### Contoh Kode: Regresi Bergulir Bayesian untuk Pairs Trading

[Bab terakhir](../09_time_series_models) memperkenalkan *pairs trading* sebagai strategi trading populer yang mengandalkan **kointegrasi** dari dua atau lebih aset. Mendapati aset tersebut, kita perlu mengestimasi rasio lindung nilai untuk memutuskan besaran relatif posisi beli (*long*) dan jual (*short*). Pendekatan dasar menggunakan regresi linear.

Notebook [*rolling_regression*](04_rolling_regression.ipynb) mengilustrasikan bagaimana regresi linear Bayesian melacak perubahan dalam hubungan antara dua aset dari waktu ke waktu. Ini mengikuti contoh Thomas Wiecki (lihat 'Sumber Daya' di bawah).

### Contoh Kode: Model Volatilitas Stokastik

Seperti yang dibahas dalam bab [Model Deret Waktu](../09_time_series_models), harga aset memiliki volatilitas yang bervariasi dari waktu ke waktu. Dalam beberapa periode, imbal hasil sangat bervariasi, sementara di periode lain sangat stabil.

Model volatilitas stokastik memodelkan hal ini dengan variabel volatilitas laten, yang dimodelkan sebagai proses stokastik. Penyampel *No-U-Turn* diperkenalkan menggunakan model semacam itu, dan notebook [*stochastic_volatility*](05_stochastic_volatility.ipynb) mengilustrasikan kasus penggunaan ini.

## Sumber Daya

### PyMC3

Thomas Wiecki, salah satu penulis utama PyMC3 yang juga memimpin Data Science di Quantopian telah membuat beberapa contoh yang diikuti dan dikembangkan oleh bagian berikut. Dokumentasi PyMC3 memiliki banyak tutorial tambahan.

- [Tutorial PyMC3](https://docs.pymc.io/nb_tutorials/index.html)
- [*Tackling the Poor Assumptions of Naive Bayes Text Classifiers*](http://people.csail.mit.edu/jrennie/papers/icml03-nb.pdf), Rennie, dkk, MIT SAIL, 2003.
- [*On Discriminative vs Generative Classifiers: A comparison of logistic regression and naive Bayes*](https://ai.stanford.edu/~ang/papers/nips01-discriminativegenerative.pdf), Jordan, Ng, 2002.
- [*Bayesian estimation supersedes the t test*](http://Indonesian.ucla.edu/~kruschke/BEST/BEST.pdf), John K. Kruschke, Journal of Experimental Psychology, 2012.
- [*Automatic Differentiation Variational Inference*](https://arxiv.org/pdf/1603.00788.pdf)

### Pustaka pemrograman probabilistik alternatif
- Repositori Komunitas [Pemrograman Probabilistik](http://www.probabilistic-programming.org/wiki/Home) dengan tautan ke makalah dan perangkat lunak.
- [Stan](https://mc-stan.org/)
- [Edward](http://Indonesianlib.org/)
- [TensorFlow Probability](https://github.com/tensorflow/probability)
- [Pyro](http://pyro.ai/)
