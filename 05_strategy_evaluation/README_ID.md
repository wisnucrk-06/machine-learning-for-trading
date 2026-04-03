# Optimasi Portofolio dan Evaluasi Kinerja

Untuk menguji strategi sebelum implementasi dalam kondisi pasar, kita perlu mensimulasikan perdagangan yang akan dilakukan algoritma dan memverifikasi kinerjanya. Evaluasi strategi mencakup *Backtesting* terhadap data historis untuk mengoptimalkan parameter strategi dan pengujian ke depan (*forward-testing*) untuk memvalidasi kinerja *in-sample* terhadap data baru yang *out-of-sample*. Tujuannya adalah untuk menghindari penemuan palsu akibat menyesuaikan strategi dengan keadaan masa lalu yang spesifik.

Dalam konteks portofolio, imbal hasil aset yang positif dapat mengompensasi pergerakan harga yang negatif. Perubahan harga positif untuk satu aset lebih mungkin mengompensasi kerugian pada aset lain jika korelasi antara kedua posisi tersebut semakin rendah. Berdasarkan bagaimana risiko portofolio bergantung pada kovarians posisi, Harry Markowitz mengembangkan teori di balik manajemen portofolio modern berdasarkan diversifikasi pada tahun 1952. Hasilnya adalah optimasi *mean-variance* yang memilih bobot untuk kumpulan aset tertentu guna meminimalkan risiko, yang diukur sebagai deviasi standar imbal hasil untuk imbal hasil yang diharapkan tertentu.

*Capital Asset Pricing Model* (CAPM) memperkenalkan premi risiko, yang diukur sebagai imbal hasil yang diharapkan melebihi investasi bebas risiko, sebagai imbalan keseimbangan karena memegang aset. Imbalan ini mengompensasi paparan terhadap satu faktor risiko—pasar—yang sistematis sebagai kebalikan dari idiosinkratik terhadap aset sehingga tidak dapat didiversifikasi.

Manajemen risiko telah berkembang menjadi lebih canggih seiring munculnya faktor risiko tambahan dan pilihan paparan yang lebih terperinci. Kriteria Kelly adalah pendekatan populer untuk optimasi portofolio dinamis, yang merupakan pilihan urutan posisi dari waktu ke waktu; kriteria ini terkenal diadaptasi dari aplikasi aslinya dalam perjudian ke pasar saham oleh Edward Thorp pada tahun 1968.

Sebagai hasilnya, ada beberapa pendekatan untuk mengoptimalkan portofolio yang mencakup penerapan *Machine Learning* (*ML*) untuk mempelajari hubungan hierarkis di antara aset dan memperlakukan kepemilikan mereka sebagai pelengkap atau pengganti sehubungan dengan profil risiko portofolio. Bab ini akan mencakup topik-topik berikut:

## Konten

1. [Cara mengukur kinerja portofolio](#how-to-measure-portfolio-performance)
    * [(Adjusted) Sharpe Ratio](#the-adjusted-sharpe-ratio)
    * [Hukum dasar manajemen aktif](#the-fundamental-law-of-active-management)
2. [Cara mengelola Risiko & Imbal Hasil Portofolio](#how-to-manage-portfolio-risk--return)
    * [Evolusi manajemen portofolio modern](#the-evolution-of-modern-portfolio-management)
    * [Optimasi Mean-variance](#mean-variance-optimization)
        - [Contoh Kode: Mencari garis efisien (efficient frontier) dalam Python](#code-examples-finding-the-efficient-frontier-in-python)
    * [Alternatif untuk optimasi mean-variance](#alternatives-to-mean-variance-optimization)
        - [Portofolio 1/N](#the-1n-portfolio)
        - [Portofolio minimum-variance](#the-minimum-variance-portfolio)
        - [Pendekatan Black-Litterman](#the-black-litterman-approach)
        - [Cara menentukan ukuran taruhan – aturan Kelly](#how-to-size-your-bets--the-kelly-rule)
        - [Alternatif untuk Optimasi MV dengan Python](#alternatives-to-mv-optimization-with-python)
    * [Hierarchical Risk Parity](#hierarchical-risk-parity)
3. [Trading dan mengelola portofolio dengan `Zipline`](#trading-and-managing-a-portfolio-with-zipline)
    * [Contoh Kode: Backtesting dengan perdagangan dan optimasi portofolio](#code-examples-backtests-with-trades-and-portfolio-optimization-)
4. [Mengukur kinerja Backtesting dengan `pyfolio`](#measure-backtest-performance-with-pyfolio)
    * [Contoh Kode: Evaluasi `pyfolio` dari Backtesting `Zipline`](#code-example-pyfolio-evaluation-from-a-zipline-backtest)

## Cara mengukur kinerja portofolio

Untuk mengevaluasi dan membandingkan berbagai strategi atau untuk meningkatkan strategi yang sudah ada, kita memerlukan metrik yang mencerminkan kinerjanya sehubungan dengan tujuan kita. Dalam investasi dan perdagangan, tujuan yang paling umum adalah **imbal hasil dan risiko dari portofolio investasi**.

Tujuan imbal hasil dan risiko menyiratkan pertukaran (*trade-off*): mengambil lebih banyak risiko dapat menghasilkan imbal hasil yang lebih tinggi dalam beberapa keadaan, tetapi juga menyiratkan penurunan (*downside*) yang lebih besar. Untuk membandingkan bagaimana berbagai strategi menavigasi pertukaran ini, rasio yang menghitung ukuran imbal hasil per unit risiko sangatlah populer. Kita akan membahas **Sharpe ratio** dan ***Information Ratio*** (*IR*) secara bergantian.

### (Adjusted) Sharpe Ratio

*Ex-ante Sharpe Ratio* (SR) membandingkan kelebihan imbal hasil portofolio yang diharapkan terhadap volatilitas kelebihan imbal hasil ini, yang diukur dengan deviasi standarnya. Ini mengukur kompensasi sebagai rata-rata kelebihan imbal hasil per unit risiko yang diambil. Metrik ini dapat diestimasi dari data.

Imbal hasil keuangan sering kali melanggar asumsi iid. Andrew Lo telah menurunkan penyesuaian yang diperlukan untuk distribusi dan agregasi waktu imbal hasil yang stasioner tetapi memiliki autokorelasi. Hal ini penting karena properti deret waktu dari strategi investasi (misalnya, *mean reversion*, momentum, dan bentuk korelasi serial lainnya) dapat memiliki dampak yang tidak sepele pada estimator SR itu sendiri, terutama saat menyetahunkan (*annualizing*) SR dari data frekuensi yang lebih tinggi.

- [*The Statistics of Sharpe Ratios*](https://www.jstor.org/stable/4480405?seq=1#page_scan_tab_contents), Andrew Lo, Financial Analysts Journal, 2002

### Hukum dasar manajemen aktif

Adalah fakta yang unik bahwa Renaissance Technologies (RenTec), dana kuantitas dengan kinerja terbaik yang didirikan oleh Jim Simons yang kami sebutkan di [Bab 1](../01_machine_learning_for_trading), telah menghasilkan imbal hasil yang serupa dengan Warren Buffet meskipun pendekatannya sangat berbeda. Perusahaan investasi Warren Buffet, Berkshire Hathaway, memegang sekitar 100-150 saham untuk periode yang cukup lama, sedangkan RenTec dapat mengeksekusi 100.000 perdagangan per hari. Bagaimana kita bisa membandingkan strategi yang berbeda ini?

*ML* adalah tentang mengoptimalkan fungsi tujuan (*objective functions*). Dalam *Algorithmic Trading*, tujuannya adalah imbal hasil dan risiko dari portofolio investasi keseluruhan, biasanya relatif terhadap tolok ukur (yang bisa berupa uang tunai, suku bunga bebas risiko, atau indeks harga aset seperti S&P 500).

*Information Ratio* (*IR*) yang tinggi menyiratkan performa unggul (*out-performance*) yang menarik relatif terhadap risiko tambahan yang diambil. Hukum Dasar Manajemen Aktif memecah *IR* menjadi ***Information Coefficient*** (*IC*) sebagai ukuran keterampilan memprakirakan, dan kemampuan untuk menerapkan keterampilan ini melalui taruhan independen. Ini merangkum pentingnya untuk bermain sering (lebar/breadth tinggi) dan bermain dengan baik (*IC* tinggi).

*IC* mengukur korelasi antara *Alpha Factor* dan imbal hasil ke depan yang dihasilkan dari sinyalnya dan menangkap keakuratan keterampilan memprakirakan manajer. Lebar (*breadth*) strategi diukur dengan jumlah taruhan independen yang dibuat investor dalam periode waktu tertentu, dan produk dari kedua nilai tersebut proporsional dengan *IR*, yang juga dikenal sebagai risiko penilaian (*appraisal risk*) (Treynor dan Black).

Hukum dasar ini penting karena menyoroti pendorong utama performa unggul: baik prediksi yang akurat maupun kemampuan untuk membuat prakiraan independen dan bertindak berdasarkan prakiraan tersebut sangatlah penting. Dalam praktiknya, memperkirakan lebar (*breadth*) strategi sulit dilakukan mengingat korelasi penampang (*cross-sectional*) dan deret waktu di antara prakiraan.

- [*Active Portfolio Management: A Quantitative Approach for Producing Superior Returns and Controlling Risk*](https://www.amazon.com/Active-Portfolio-Management-Quantitative-Controlling/dp/0070248826) oleh Richard Grinold dan Ronald Kahn, 1999
- [*How to Use Security Analysis to Improve Portfolio Selection*](https://econpapers.repec.org/article/ucpjnlbus/v_3a46_3ay_3a1973_3ai_3a1_3ap_3a66-86.htm), Jack L Treynor dan Fischer Black, Journal of Business, 1973
- [*Portfolio Constraints and the Fundamental Law of Active Management*](https://faculty.fuqua.duke.edu/~charvey/Teaching/BA491_2005/Transfer_coefficient.pdf), Clarke dkk 2002

## Cara mengelola Risiko & Imbal Hasil Portofolio

Manajemen portofolio bertujuan untuk memilih dan menentukan ukuran posisi dalam instrumen keuangan yang mencapai pertukaran risiko-imbal hasil yang diinginkan terkait dengan tolok ukur. Sebagai manajer portofolio, di setiap periode, Anda memilih posisi yang mengoptimalkan diversifikasi untuk mengurangi risiko sambil mencapai imbal hasil target. Di berbagai periode, posisi ini mungkin memerlukan penyeimbangan kembali (*rebalancing*) untuk memperhitungkan perubahan bobot yang dihasilkan dari pergerakan harga guna mencapai atau mempertahankan profil risiko target.

### Evolusi manajemen portofolio modern

Diversifikasi memungkinkan kita untuk mengurangi risiko untuk imbal hasil yang diharapkan tertentu dengan memanfaatkan bagaimana korelasi yang tidak sempurna memungkinkan keuntungan satu aset untuk menutupi kerugian aset lain. Harry Markowitz menemukan teori portofolio modern (*Modern Portfolio Theory* atau MPT) pada tahun 1952 dan menyediakan alat matematika untuk mengoptimalkan diversifikasi dengan memilih bobot portofolio yang tepat.

### Optimasi Mean-variance

Teori portofolio modern mencari bobot portofolio optimal untuk meminimalkan volatilitas untuk imbal hasil yang diharapkan tertentu, atau memaksimalkan imbal hasil untuk tingkat volatilitas tertentu. Input prasyarat utama adalah imbal hasil aset yang diharapkan, deviasi standar, dan matriks kovarians.

- [*Portfolio Selection*](https://www.math.ust.hk/~maykwok/courses/ma362/07F/markowitz_JF.pdf), Harry Markowitz, The Journal of Finance, 1952
- [*The Capital Asset Pricing Model: Theory and Evidence*](http://mba.tuck.dartmouth.edu/bespeneckbo/default/AFA611-Eckbo%20web%20site/AFA611-S6B-FamaFrench-CAPM-JEP04.pdf), Eugene F. Fama dan Kenneth R. French, Journal of Economic Perspectives, 2004

#### Contoh Kode: Mencari garis efisien (efficient frontier) dalam Python

Kita dapat menghitung garis efisien (*efficient frontier*) menggunakan `scipy.optimize.minimize` dan estimasi historis untuk imbal hasil aset, deviasi standar, dan matriks kovarians.
- Notebook [*mean_variance_optimization*](04_mean_variance_optimization.ipynb) untuk menghitung garis efisien dalam Python.

### Alternatif untuk optimasi mean-variance

Tantangan dengan input yang akurat untuk masalah optimasi *mean-variance* telah menyebabkan adopsi beberapa alternatif praktis yang membatasi rata-rata (*mean*), variansi, atau keduanya, atau mengabaikan estimasi imbal hasil yang lebih menantang, seperti pendekatan paritas risiko yang kita bahas nanti di bagian ini.

#### Portofolio 1/N

Portofolio sederhana menyediakan tolok ukur yang berguna untuk mengukur nilai tambah dari model kompleks yang menghasilkan risiko *Overfitting*. Strategi paling sederhana—portofolio dengan bobot yang sama (*equally-weighted portfolio*)—telah terbukti menjadi salah satu yang berkinerja terbaik.

#### Portofolio minimum-variance

Alternatif lain adalah portofolio *global minimum-variance* (GMV), yang memprioritaskan minimalisasi risiko. Portofolio ini ditunjukkan dalam gambar garis efisien dan dapat dihitung sebagai berikut dengan meminimalkan deviasi standar portofolio menggunakan kerangka kerja *mean-variance*.

#### Pendekatan Black-Litterman

Pendekatan *Global Portfolio Optimization* dari Black dan Litterman (1992) menggabungkan model ekonomi dengan pembelajaran statistik dan populer karena menghasilkan estimasi imbal hasil yang diharapkan yang masuk akal dalam banyak situasi.
Teknik ini mengasumsikan bahwa pasar adalah portofolio *mean-variance* seperti yang diimplikasikan oleh model keseimbangan CAPM. Teknik ini dibangun di atas fakta bahwa kapitalisasi pasar yang diamati dapat dianggap sebagai bobot optimal yang diberikan kepada setiap sekuritas oleh pasar. Bobot pasar mencerminkan harga pasar yang, pada gilirannya, mewujudkan ekspektasi pasar terhadap imbal hasil masa depan.

- [*Global Portfolio Optimization*](http://www.sef.hku.hk/tpg/econ6017/2011/black-litterman-1992.pdf), Black, Fischer; Litterman, Robert, Financial Analysts Journal, 1992

#### Cara menentukan ukuran taruhan – aturan Kelly

Aturan Kelly memiliki sejarah panjang dalam perjudian karena memberikan panduan tentang berapa banyak yang harus dipertaruhkan pada masing-masing urutan taruhan (tak terbatas) dengan peluang yang bervariasi (tetapi menguntungkan) untuk memaksimalkan kekayaan akhir. Aturan ini diterbitkan sebagai *A New Interpretation of the Information Rate* pada tahun 1956 oleh John Kelly yang merupakan kolega Claude Shannon di Bell Labs. Dia tertarik pada taruhan yang ditempatkan pada kandidat di acara kuis baru *The $64,000 Question*, di mana seorang penonton di pantai barat menggunakan penundaan tiga jam untuk mendapatkan informasi orang dalam tentang para pemenang.

Kelly menarik hubungan ke teori informasi Shannon untuk mencari taruhan yang optimal untuk pertumbuhan modal jangka panjang ketika peluangnya menguntungkan, tetapi ketidakpastian tetap ada. Aturannya memaksimalkan kekayaan logaritmik sebagai fungsi dari peluang keberhasilan setiap permainan, dan mencakup perlindungan kebangkrutan implisit karena log(0) adalah negatif tak terhingga sehingga penjudi Kelly secara alami akan menghindari kehilangan segalanya.

- [*A New Interpretation of Information Rate*](https://www.princeton.edu/~wbialek/rome/refs/kelly_56.pdf), John Kelly, 1956
- [*Beat the Dealer: A Winning Strategy for the Game of Twenty-One*](https://www.amazon.com/Beat-Dealer-Winning-Strategy-Twenty-One/dp/0394703103), Edward O. Thorp, 1966
- [*Beat the Market: A Scientific Stock Market System*](https://www.researchgate.net/publication/275756748_Beat_the_Market_A_Scientific_Stock_Market_System), Edward O. Thorp, 1967
- [*Quantitative Trading: How to Build Your Own Algorithmic Trading Business*](https://www.amazon.com/Quantitative-Trading-Build-Algorithmic-Business/dp/0470284889/ref=sr_1_2?s=books&ie=UTF8&qid=1545525861&sr=1-2), Ernie Chan, 2008

#### Alternatif untuk Optimasi MV dengan Python

- Notebook [*kelly_rule*](05_kelly_rule.ipynb) mendemonstrasikan aplikasi untuk kasus aset tunggal dan ganda.
- Hasil yang terakhir juga disertakan dalam notebook [*mean_variance_optimization*](04_mean_variance_optimization.ipynb), bersama dengan beberapa pendekatan alternatif lainnya.

### Hierarchical Risk Parity

Pendekatan baru ini dikembangkan oleh [Marcos Lopez de Prado](http://www.quantresearch.org/) bertujuan untuk menyelesaikantiga kekhawatiran utama dari pengoptimasi kuadrat (*quadratic optimizers*), secara umum, dan *critical line algorithm* (CLA) Markowitz, secara khusus:
- instabilitas,
- konsentrasi, dan
- performa rendah.

*Hierarchical Risk Parity* (HRP) menerapkan teori graf dan *Machine Learning* untuk membangun portofolio yang terdiversifikasi berdasarkan informasi yang terkandung dalam matriks kovarians. Namun, tidak seperti pengoptimasi kuadrat, HRP tidak memerlukan keterbalikan (*invertibility*) dari matriks kovarians. Faktanya, HRP dapat menghitung portofolio pada matriks kovarians yang merosot secara buruk atau bahkan tunggal (*singular*)—sebuah hal yang mustahil bagi pengoptimasi kuadrat. Eksperimen *Monte Carlo* menunjukkan bahwa HRP memberikan variansi *out-of-sample* yang lebih rendah daripada CLA, meskipun variansi minimum adalah tujuan optimasi CLA. HRP juga menghasilkan portofolio yang kurang berisiko di luar sampel dibandingkan dengan metode paritas risiko tradisional. Kita akan membahas HRP secara lebih terperinci di [Bab 13](../13_unsupervised_learning) saat kita membahas aplikasi *Unsupervised Learning*, termasuk pengelompokan hierarkis (*hierarchical clustering*), pada trading.

- [*Building diversified portfolios that outperform out of sample*](https://jpm.pm-research.com/content/42/4/59.short), Marcos López de Prado, The Journal of Portfolio Management 42, no. 4 (2016): 59-69.
- [*Hierarchical Clustering Based Asset Allocation*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2840729), Thomas Raffinot, 2016

Kami mendemonstrasikan cara mengimplementasikan HRP dan membandingkannya dengan alternatif di Bab 13 tentang [*Unsupervised Learning*](../13_unsupervised_learning) di mana kami juga memperkenalkan pengelompokan hierarkis.

## Trading dan mengelola portofolio dengan `Zipline`

Pustaka sumber terbuka [zipline](https://zipline.ml4trading.io/index.html) adalah sistem *Backtesting* berbasis peristiwa yang dipelihara dan digunakan dalam produksi oleh dana investasi kuantitatif [Quantopian](https://www.quantopian.com/) untuk memfasilitasi pengembangan algoritma dan perdagangan langsung. Ini mengotomatiskan reaksi algoritma terhadap peristiwa perdagangan dan menyediakannya dengan data titik waktu saat ini dan historis yang menghindari bias tinjauan ke masa depan. [Bab 8 - Alur Kerja ML4T](../08_strategy_workflow) memiliki pengenalan khusus yang lebih rinci tentang *Backtesting* menggunakan `zipline` dan `backtrader`.

Di [Bab 4](../04_alpha_factor_research), kami memperkenalkan `zipline` untuk mensimulasikan penghitungan *Alpha Factor* dari data pasar penampang (*cross-sectional*), fundamental, dan alternatif yang membuntuti. Sekarang kita akan memanfaatkan *Alpha Factor* untuk menurunkan dan bertindak berdasarkan sinyal beli dan jual.

### Contoh Kode: Backtesting dengan perdagangan dan optimasi portofolio

Kode untuk bagian ini ada di dua notebook berikut:
- Notebook di bagian ini menggunakan lingkungan `conda` `backtest`. Silakan lihat [instruksi instalasi](../installation/README.md) untuk mengunduh citra Docker terbaru atau cara alternatif untuk menyiapkan lingkungan Anda.
- Notebook [*backtest_with_trades*](01_backtest_with_trades.ipynb) mensimulasikan keputusan perdagangan yang membangun portofolio berdasarkan *Alpha Factor* MeanReversion sederhana dari bab terakhir menggunakan Zipline. Kami tidak secara eksplisit mengoptimalkan bobot portofolio dan hanya menetapkan posisi dengan nilai yang sama untuk setiap kepemilikan.
- Notebook [*backtest_with_pf_optimization*](02_backtest_with_pf_optimization.ipynb) mendemonstrasikan cara menggunakan optimasi PF sebagai bagian dari *Backtesting* strategi sederhana.

## Mengukur kinerja Backtesting dengan `pyfolio`

Pyfolio memfasilitasi analisis kinerja dan risiko portofolio baik dalam sampel maupun di luar sampel menggunakan banyak metrik standar. Ini menghasilkan *tear sheets* yang mencakup analisis imbal hasil, posisi, dan transaksi, serta risiko peristiwa selama periode tekanan pasar menggunakan beberapa skenario bawaan, dan juga mencakup analisis kinerja *out-of-sample* Bayesian.

### Contoh Kode: Evaluasi `pyfolio` dari Backtesting `Zipline`

Notebook [*pyfolio_demo*](03_pyfolio_demo.ipynb) mengilustrasikan cara mengekstrak input `pyfolio` dari *Backtesting* yang dilakukan di folder sebelumnya. Kemudian dilanjutkan dengan menghitung beberapa metrik kinerja dan *tear sheets* menggunakan `pyfolio`.

- Notebook ini memerlukan lingkungan `conda` `backtest`. Silakan lihat [instruksi instalasi](../installation/README.md) untuk menjalankan citra Docker terbaru atau cara alternatif untuk menyiapkan lingkungan Anda.
