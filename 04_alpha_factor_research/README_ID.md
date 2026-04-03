# Financial Feature Engineering: Bagaimana Meneliti Alpha Factor

Strategi *Algorithmic Trading* didorong oleh sinyal yang menunjukkan kapan harus membeli atau menjual aset untuk menghasilkan imbal hasil yang unggul relatif terhadap tolok ukur (*benchmark*) seperti indeks. Bagian dari imbal hasil aset yang tidak dijelaskan oleh paparan terhadap tolok ukur ini disebut *alpha*, dan oleh karena itu sinyal yang bertujuan untuk menghasilkan imbal hasil yang tidak berkorelasi tersebut juga disebut *Alpha Factor*.

Jika Anda sudah terbiasa dengan *ML*, Anda mungkin tahu bahwa *Feature Engineering* adalah bahan utama untuk prediksi yang sukses. Hal ini tidak berbeda dalam trading. Namun, investasi sangat kaya akan penelitian selama berpuluh-puluh tahun tentang bagaimana pasar bekerja dan fitur mana yang mungkin bekerja lebih baik daripada yang lain untuk menjelaskan atau memprediksi pergerakan harga sebagai hasilnya. Bab ini memberikan gambaran umum sebagai titik awal untuk pencarian *Alpha Factor* Anda sendiri.

Bab ini juga menyajikan alat-alat utama yang memfasilitasi komputasi dan pengujian *Alpha Factor*. Kami akan menyoroti bagaimana pustaka NumPy, pandas, dan TA-Lib memfasilitasi manipulasi data dan menyajikan teknik penghalusan (*smoothing*) populer seperti *wavelets* dan *Kalman Filter* yang membantu mengurangi kebisingan (*noise*) dalam data.

Kami juga meninjau bagaimana Anda dapat menggunakan simulator perdagangan Zipline untuk mengevaluasi kinerja prediktif dari *Alpha Factor* (tradisional). Kami membahas metrik *Alpha Factor* utama seperti *Information Coefficient* dan *Factor Turnover*. Pengenalan mendalam tentang *Backtesting* strategi trading yang menggunakan *Machine Learning* menyusul di [Bab 8](../08_ml4t_workflow), yang mencakup **alur kerja ML4T** yang akan kita gunakan di seluruh buku ini untuk mengevaluasi strategi trading.

Silakan lihat [Lampiran - Perpustakaan Alpha Factor](../24_alpha_factor_library) untuk materi tambahan tentang topik ini, termasuk banyak contoh kode yang menghitung berbagai macam *Alpha Factor*.

## Konten

1. [Alpha Factor dalam praktik: dari data ke sinyal](#alpha-factors-in-practice-from-data-to-signals)
2. [Membangun di Atas Penelitian Faktor Selama Berdekade](#building-on-decades-of-factor-research)
    * [Referensi](#references)
3. [Merekayasa Alpha Factor yang memprediksi imbal hasil](#engineering-alpha-factors-that-predict-returns)
    * [Contoh Kode: Bagaimana merekayasa faktor menggunakan pandas dan NumPy](#code-example-how-to-engineer-factors-using-pandas-and-numpy)
    * [Contoh Kode: Bagaimana menggunakan TA-Lib untuk membuat Alpha Factor teknis](#code-example-how-to-use-ta-lib-to-create-technical-alpha-factors)
    * [Contoh Kode: Bagaimana menghilangkan noise dari Alpha Factor Anda dengan Kalman Filter](#code-example-how-to-denoise-your-alpha-factors-with-the-kalman-filter)
    * [Contoh Kode: Bagaimana memproses awal sinyal bising Anda menggunakan Wavelets](#code-example-how-to-preprocess-your-noisy-signals-using-wavelets)
    * [Sumber Daya](#resources)
4. [Dari sinyal ke perdagangan: Backtesting dengan `Zipline`](#from-signals-to-trades-backtesting-with-zipline)
    * [Contoh Kode: Bagaimana menggunakan Zipline untuk melakukan Backtesting strategi faktor tunggal](#code-example-how-to-use-zipline-to-backtest-a-single-factor-strategy)
    * [Contoh Kode: Menggabungkan faktor dari berbagai sumber data pada platform Quantopian](#code-example-combining-factors-from-diverse-data-sources-on-the-quantopian-platform)
    * [Contoh Kode: Memisahkan sinyal dan noise – bagaimana menggunakan Alphalens](#code-example-separating-signal-and-noise--how-to-use-alphalens)
5. [Pustaka dan Platform Algorithmic Trading Alternatif](#alternative-algorithmic-trading-libraries-and-platforms)

## Alpha Factor dalam praktik: dari data ke sinyal

*Alpha Factor* adalah transformasi dari data pasar, fundamental, dan alternatif yang mengandung sinyal prediktif. Mereka dirancang untuk menangkap risiko yang mendorong imbal hasil aset. Satu set faktor menggambarkan variabel fundamental ekonomi secara luas seperti pertumbuhan, inflasi, volatilitas, produktivitas, dan risiko demografis. Set faktor lainnya terdiri dari gaya investasi yang dapat diperdagangkan seperti portofolio pasar, investasi *value-growth*, dan investasi momentum.

Ada juga faktor-faktor yang menjelaskan pergerakan harga berdasarkan ekonomi atau pengaturan institusional pasar keuangan, atau perilaku investor, termasuk bias yang diketahui dari perilaku ini. Teori ekonomi di balik faktor-faktor tersebut bisa bersifat rasional, di mana faktor-faktor tersebut memiliki imbal hasil yang tinggi dalam jangka panjang untuk mengompensasi imbal hasil yang rendah selama masa-masa buruk, atau perilaku (*behavioral*), di mana premi risiko faktor dihasilkan dari perilaku agen yang mungkin bias atau tidak sepenuhnya rasional yang tidak dihilangkan oleh arbitrase.

## Membangun di Atas Penelitian Faktor Selama Berdekade

Dalam dunia yang ideal, kategori faktor risiko harus independen satu sama lain (ortogonal), menghasilkan premi risiko yang positif, dan membentuk set lengkap yang mencakup semua dimensi risiko dan menjelaskan risiko sistematis untuk aset dalam kelas tertentu. Dalam praktiknya, persyaratan ini hanya akan berlaku secara perkiraan.

### Referensi

- [*Dissecting Anomalies*](http://schwert.ssb.rochester.edu/f532/ff_JF08.pdf) oleh Eugene Fama dan Ken French (2008)
- [*Explaining Stock Returns: A Literature Review*](https://www.ifa.com/pdfs/explainingstockreturns.pdf) oleh James L. Davis (2001)
- [*Market Efficiency, Long-Term Returns, and Behavioral Finance*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=15108) oleh Eugene Fama (1997)
- [*The Efficient Market Hypothesis and It's Critics*](https://pubs.aeaweb.org/doi/pdf/10.1257/089533003321164958) oleh Burton Malkiel (2003)
- [*The New Palgrave Dictionary of Economics*](https://www.palgrave.com/us/book/9780333786765) (2008) oleh Steven Durlauf dan Lawrence Blume, edisi ke-2.
- [*Anomalies and Market Efficiency*](https://www.nber.org/papers/w9277.pdf) oleh G. William Schwert25 (Bab 15 dalam *Handbook of the "Economics of Finance"*, oleh Constantinides, Harris, dan Stulz, 2003)
- [*Investor Psychology and Asset Pricing*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=265132), oleh David Hirshleifer (2001)
- [Saran praktis untuk analisis kumpulan data besar dan kompleks](https://www.unofficialgoogledatascience.com/2016/10/practical-advice-for-analysis-of-large.html), Patrick Riley, Unofficial Google Data Science Blog

## Merekayasa Alpha Factor yang memprediksi imbal hasil

Berdasarkan pemahaman konseptual tentang kategori faktor utama, rasionalitasnya, dan metrik populernya, tugas utamanya adalah mengidentifikasi faktor baru yang mungkin menangkap risiko dengan lebih baik yang diwujudkan oleh pendorong imbal hasil yang diletakkan sebelumnya, atau untuk menemukan yang baru. Dalam kedua kasus tersebut, penting untuk membandingkan kinerja faktor inovatif dengan faktor yang sudah dikenal untuk mengidentifikasi perolehan sinyal inkremental.

### Contoh Kode: Bagaimana merekayasa faktor menggunakan pandas dan NumPy

Notebook [*feature_engineering.ipynb*](00_data/feature_engineering.ipynb) di direktori [data](00_data) mengilustrasikan cara merekayasa faktor dasar.

### Contoh Kode: Bagaimana menggunakan TA-Lib untuk membuat Alpha Factor teknis

Notebook [*how_to_use_talib*](02_how_to_use_talib.ipynb) mengilustrasikan penggunaan TA-Lib, yang mencakup berbagai indikator teknis umum. Indikator-indikator ini memiliki kesamaan yaitu hanya menggunakan data pasar, yaitu informasi harga dan volume.

Notebook [*common_alpha_factors*](../24_alpha_factor_library/02_common_alpha_factors.ipynb) di **lampiran** berisi puluhan contoh tambahan.

### Contoh Kode: Bagaimana menghilangkan noise dari Alpha Factor Anda dengan Kalman Filter

Notebook [*kalman_filter_and_wavelets*](03_kalman_filter_and_wavelets.ipynb) mendemonstrasikan penggunaan *Kalman Filter* menggunakan paket `PyKalman` untuk penghalusan; kita juga akan menggunakannya di [Bab 9](../09_time_series_models) saat kita mengembangkan strategi *pairs trading*.

### Contoh Kode: Bagaimana memproses awal sinyal bising Anda menggunakan Wavelets

Notebook [*kalman_filter_and_wavelets*](03_kalman_filter_and_wavelets.ipynb) juga mendemonstrasikan cara bekerja dengan *wavelets* menggunakan paket `PyWavelets`.

### Sumber Daya

- Perpustakaan Data [Fama French](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
- Situs web [numpy](https://numpy.org/)
    - [Tutorial Ringkas](https://numpy.org/devdocs/user/quickstart.html)
- Situs web [pandas](https://pandas.pydata.org/)
    - [Panduan Pengguna](https://pandas.pydata.org/docs/user_guide/index.html)
    - [10 menit untuk pandas](https://pandas.pydata.org/pandas-docs/stable/getting_started/10min.html)
    - [Tutorial Python Pandas: Pengenalan Lengkap untuk Pemula](https://www.learndatasci.com/tutorials/python-pandas-tutorial-complete-introduction-for-beginners/)
- [alphatools](https://github.com/marketneutral/alphatools) - Alat penelitian keuangan kuantitatif dalam Python
- [mlfinlab](https://github.com/hudson-and-thames/mlfinlab) - Paket berdasarkan karya Dr. Marcos Lopez de Prado mengenai penelitiannya terkait Kemajuan dalam *Financial Machine Learning*
- Dokumentasi [PyKalman](https://pykalman.github.io/)
- [Tutorial: The Kalman Filter](http://web.mit.edu/kirtley/kirtley/binlustuff/literature/control/Kalman%20filter.pdf)
- [Memahami dan Menerapkan Kalman Filtering](http://biorobotics.ri.cmu.edu/papers/sbp_papers/integrated3/kleeman_kalman_basics.pdf)
- [Bagaimana cara kerja Kalman filter, dalam gambar](https://www.bzarg.com/p/how-a-kalman-filter-works-in-pictures/)
- [*PyWavelets*](https://pywavelets.readthedocs.io/en/latest/) - Transformasi Wavelet dalam Python
- [*An Introduction to Wavelets*](https://www.eecis.udel.edu/~amer/CISC651/IEEEwavelet.pdf) 
- [*The Wavelet Tutorial*](http://web.iitd.ac.in/~sumeet/WaveletTutorial.pdf)
- [*Wavelets for Kids*](http://www.gtwavelet.bme.gatech.edu/wp/kidsA.pdf)
- [*The Barra Equity Risk Model Handbook*](https://www.alacra.com/alacra/help/barra_handbook_GEM.pdf)
- [*Active Portfolio Management: A Quantitative Approach for Producing Superior Returns and Controlling Risk*](https://www.amazon.com/Active-Portfolio-Management-Quantitative-Controlling/dp/0070248826) oleh Richard Grinold dan Ronald Kahn, 1999
- [*Modern Investment Management: An Equilibrium Approach*](https://www.amazon.com/Modern-Investment-Management-Equilibrium-Approach/dp/0471124109) oleh Bob Litterman, 2003
- [*Quantitative Equity Portfolio Management: Modern Techniques and Applications*](https://www.crcpress.com/Quantitative-Equity-Portfolio-Management-Modern-Techniques-and-Applications/Qian-Hua-Sorensen/p/book/9781584885580) oleh Edward Qian, Ronald Hua, dan Eric Sorensen
- [Korelasi Peringkat Spearman](https://statistics.laerd.com/statistical-guides/spearmans-rank-order-correlation-statistical-guide.php)

## Dari sinyal ke perdagangan: Backtesting dengan `Zipline`

Pustaka sumber terbuka [zipline](https://zipline.ml4trading.io/index.html) adalah sistem *Backtesting* berbasis peristiwa (*event-driven*) yang dipelihara dan digunakan dalam produksi oleh dana investasi kuantitatif sumber terbuka [Quantopian](https://www.quantopian.com/) untuk memfasilitasi pengembangan algoritma dan perdagangan langsung. Ini mengotomatiskan reaksi algoritma terhadap peristiwa perdagangan dan menyediakannya dengan data titik waktu (*point-in-time*) saat ini dan historis yang menghindari bias tinjauan ke masa depan (*look-ahead bias*).

- [Bab 8](../08_ml4t_workflow) berisi pengenalan yang lebih komprehensif tentang Zipline.
- Silakan ikuti [instruksi](../installation) di folder `installation`, termasuk untuk menangani **masalah yang diketahui**.

### Contoh Kode: Bagaimana menggunakan Zipline untuk melakukan Backtesting strategi faktor tunggal

Notebook [*single_factor_zipline*](04_single_factor_zipline.ipynb) mengembangkan dan menguji faktor *mean-reversion* sederhana yang mengukur seberapa besar kinerja terkini telah menyimpang dari rata-rata historis. Pembalikan jangka pendek (*short-term reversal*) adalah strategi umum yang memanfaatkan pola prediktif lemah bahwa kenaikan harga saham kemungkinan akan berbalik (*mean-revert*) kembali turun selama cakrawala dari kurang dari satu menit hingga satu bulan.

### Contoh Kode: Menggabungkan faktor dari berbagai sumber data pada platform Quantopian

Lingkungan penelitian Quantopian disesuaikan untuk pengujian cepat *Alpha Factor* prediktif. Prosesnya sangat mirip karena dibangun di atas `zipline`, tetapi menawarkan akses yang jauh lebih kaya ke sumber data.

Notebook [*multiple_factors_quantopian_research*](05_multiple_factors_quantopian_research.ipynb) mengilustrasikan cara menghitung *Alpha Factor* tidak hanya dari data pasar seperti sebelumnya tetapi juga dari data fundamental dan alternatif.
    
### Contoh Kode: Memisahkan sinyal dan noise – bagaimana menggunakan alphalens

Notebook [*performance_eval_alphalens*](06_performance_eval_alphalens.ipynb) memperkenalkan pustaka [alphalens](http://quantopian.github.io/alphalens/) untuk analisis kinerja faktor prediktif (*alpha*), yang dirilis secara sumber terbuka oleh Quantopian. Ini mendemonstrasikan bagaimana pustaka tersebut berintegrasi dengan pustaka *Backtesting* `zipline` dan pustaka analisis kinerja dan risiko portofolio `pyfolio` yang akan kita jelajahi di bab berikutnya.

`alphalens` memfasilitasi analisis kekuatan prediktif *Alpha Factor* mengenai:
- Korelasi sinyal dengan imbal hasil berikutnya.
- Profitabilitas portofolio berbobot sama atau berbobot faktor berdasarkan (subset dari) sinyal.
- Perputaran (*turnover*) faktor untuk menunjukkan potensi biaya perdagangan.
- Kinerja faktor selama peristiwa tertentu.
- Perincian dari hal-hal di atas berdasarkan sektor.

Analisis dapat dilakukan menggunakan `tearsheets` atau komputasi dan plot individual. *Tearsheets* diilustrasikan dalam repositori daring untuk menghemat tempat.

- Lihat [di sini](https://github.com/quantopian/alphalens/blob/master/alphalens/examples/alphalens_tutorial_on_quantopian.ipynb) untuk tutorial `alphalens` terperinci oleh Quantopian.

## Pustaka dan Platform Algorithmic Trading Alternatif

- [QuantConnect](https://www.quantconnect.com/)
- [Alpha Trading Labs](https://www.alphalabshft.com/)
    - Alpha Trading Labs sudah tidak aktif lagi.
- [WorldQuant](https://www.worldquantvrc.com/en/cms/wqc/home/)
- Pustaka Algorithmic Trading Python [*PyAlgoTrade*](http://gbeced.github.io/pyalgotrade/)
- [*pybacktest*](https://github.com/ematvey/pybacktest)
- [*Trading with Python*](http://www.tradingwithpython.com/)
- [*Interactive Brokers*](https://www.interactivebrokers.com/en/index.php?f=5041)
