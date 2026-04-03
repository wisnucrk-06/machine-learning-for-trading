# Model Linear: Dari Faktor Risiko hingga Prakiraan Imbal Hasil Aset

Keluarga model linear mewakili salah satu kelas hipotesis yang paling berguna. Banyak algoritma pembelajaran yang diterapkan secara luas dalam *Algorithmic Trading* mengandalkan prediktor linear karena mereka dapat dilatih secara efisien, relatif kuat terhadap data keuangan yang bising, dan memiliki kaitan kuat dengan teori keuangan. Prediktor linear juga intuitif, mudah diinterpretasikan, dan sering kali sesuai dengan data dengan cukup baik atau setidaknya memberikan garis dasar (*baseline*) yang baik.

Regresi linear telah dikenal selama lebih dari 200 tahun sejak Legendre dan Gauss menerapkannya pada astronomi dan mulai menganalisis properti statistiknya. Sejak itu, banyak ekstensi telah mengadaptasi model regresi linear dan metode *Ordinary Least Squares* (OLS) dasar untuk mempelajari parameternya:

- **Model linear tergeneralisasi** (*Generalized Linear Models* atau GLM) memperluas cakupan aplikasi dengan memungkinkan variabel respons yang menyiratkan distribusi kesalahan selain distribusi normal. GLM mencakup model probit atau logistik untuk variabel respons kategoris yang muncul dalam masalah klasifikasi.
- **Metode estimasi yang lebih kuat** (*Robust Estimation Methods*) memungkinkan inferensi statistik di mana data melanggar asumsi dasar karena, misalnya, korelasi dari waktu ke waktu atau di seluruh observasi. Hal ini sering terjadi pada data panel yang berisi observasi berulang pada unit yang sama seperti imbal hasil historis pada semesta aset.
- **Metode penyusutan** (*Shrinkage Methods*) bertujuan untuk meningkatkan kinerja prediktif model linear. Mereka menggunakan penalti kompleksitas yang membias koefisien yang dipelajari oleh model dengan tujuan mengurangi variansi model dan meningkatkan kinerja prediktif luar sampel (*out-of-sample*).

Dalam praktiknya, model linear diterapkan pada masalah regresi dan klasifikasi dengan tujuan inferensi dan prediksi. Banyak model penetapan harga aset telah dikembangkan oleh peneliti akademis dan industri yang memanfaatkan regresi linear. Aplikasinya meliputi identifikasi faktor-faktor signifikan yang mendorong imbal hasil aset untuk manajemen risiko dan kinerja yang lebih baik, serta prediksi imbal hasil selama berbagai cakrawala waktu. Masalah klasifikasi, di sisi lain, mencakup prakiraan harga terarah. Dalam bab ini, kami akan membahas topik-topik berikut:

## Konten

1. [Regresi linear: Dari inferensi ke prediksi](#linear-regression-from-inference-to-prediction)
2. [Model dasar: Regresi linear berganda](#the-baseline-model-multiple-linear-regression)
    * [Contoh Kode: Regresi linear sederhana dan berganda dengan `statsmodels` dan `scikit-learn`](#code-example-simple-and-multiple-linear-regression-with-statsmodels-and-scikit-learn)
3. [Cara membangun model faktor linear](#how-to-build-a-linear-factor-model)
    * [Dari CAPM ke model lima faktor Fama—French](#from-the-capm-to-the-famafrench-five-factor-model)
    * [Mendapatkan faktor risiko](#obtaining-the-risk-factors)
    * [Contoh Kode: Regresi Fama—Macbeth](#code-example-famamacbeth-regression)
4. [Metode penyusutan: Regularisasi untuk regresi linear](#shrinkage-methods-regularization-for-linear-regression)
    * [Lindung nilai terhadap overfitting – regularisasi dalam model linear](#hedging-against-overfitting--regularization-in-linear-models)
    * [Ridge regression](#ridge-regression)
    * [Lasso regression](#lasso-regression)
5. [Cara memprediksi imbal hasil saham dengan regresi linear](#how-to-predict-stock-returns-with-linear-regression)
    * [Contoh Kode: Inferensi dan prediksi untuk imbal hasil saham](#code-examples-inference-and-prediction-for-stock-returns-)
6. [Klasifikasi linear](#linear-classification)
    * [Model regresi logistik](#the-logistic-regression-model)
    * [Contoh Kode: Cara melakukan inferensi dengan statsmodels](#code-example-how-to-conduct-inference-with-statsmodels)
    * [Contoh Kode: Cara menggunakan regresi logistik untuk prediksi](#code-examples-how-to-use-logistic-regression-for-prediction)
7. [Referensi](#references)

## Regresi linear: Dari inferensi ke prediksi

Bagian ini memperkenalkan teknik penampang (*cross-section*) dan panel dasar untuk model linear serta peningkatan penting yang menghasilkan estimasi akurat ketika asumsi utama dilanggar. Bagian ini dilanjutkan dengan mengilustrasikan metode-metode ini dengan mengestimasi model faktor yang ada di mana-mana dalam pengembangan strategi *Algorithmic Trading*. Terakhir, bagian ini berfokus pada metode regularisasi.

- [*Introductory Econometrics*](http://economics.ut.ac.ir/documents/3030266/14100645/Jeffrey_M._Wooldridge_Introductory_Econometrics_A_Modern_Approach__2012.pdf), Wooldridge, 2012

## Model dasar: Regresi linear berganda

Bagian ini memperkenalkan spesifikasi model dan fungsi tujuan, metode untuk mempelajari parameternya, asumsi statistik yang memungkinkan inferensi dan diagnostik asumsi-asumsi ini, serta ekstensi untuk mengadaptasi model ke situasi di mana asumsi-asumsi ini gagal. Konten meliputi:

- Cara merumuskan dan melatih model.
- Teorema Gauss-Markov.
- Cara melakukan inferensi statistik.
- Cara mendiagnosis dan memperbaiki masalah.
- Cara menjalankan regresi linear dalam praktik.

### Contoh Kode: Regresi linear sederhana dan berganda dengan `statsmodels` dan `scikit-learn`

Notebook [*linear_regression_intro*](01_linear_regression_intro.ipynb) mendemonstrasikan model regresi linear sederhana dan berganda, model yang terakhir menggunakan OLS dan *gradient descent* berdasarkan `statsmodels` dan `scikit-learn`.

## Cara membangun model faktor linear

Strategi *Algorithmic Trading* menggunakan model faktor linear untuk mengukur hubungan antara imbal hasil aset dan sumber risiko yang mewakili pendorong utama imbal hasil tersebut. Setiap risiko faktor membawa premi, dan imbal hasil aset total dapat diharapkan sesuai dengan rata-rata tertimbang dari premi risiko ini.

### Dari CAPM ke model lima faktor Fama—French

Faktor risiko telah menjadi bahan utama model kuantitatif sejak *Capital Asset Pricing Model* (CAPM) menjelaskan imbal hasil yang diharapkan dari semua aset menggunakan paparan masing-masing terhadap faktor tunggal, yaitu kelebihan imbal hasil pasar yang diharapkan atas tingkat bebas risiko.

Ini berbeda dari analisis fundamental klasik gaya Dodd dan Graham di mana imbal hasil bergantung pada karakteristik perusahaan. Alasannya adalah, secara agregat, investor tidak dapat menghilangkan apa yang disebut risiko sistematis ini melalui diversifikasi. Oleh karena itu, dalam keseimbangan, mereka memerlukan kompensasi karena memegang aset yang sepadan dengan risiko sistematisnya. Model ini menyiratkan bahwa, jika pasar efisien di mana harga segera mencerminkan semua informasi publik, seharusnya tidak ada imbal hasil yang disesuaikan dengan risiko yang unggul.

### Mendapatkan faktor risiko

[Faktor risiko Fama—French](http://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) dihitung sebagai perbedaan imbal hasil pada portofolio terdiversifikasi dengan nilai tinggi atau rendah menurut metrik yang mencerminkan faktor risiko tertentu. Imbal hasil ini diperoleh dengan menyortir saham menurut metrik-metrik ini dan kemudian mengambil posisi beli (*long*) pada saham di atas persentil tertentu sambil mengambil posisi jual (*short*) pada saham di bawah persentil tertentu. Metrik yang terkait dengan faktor risiko didefinisikan sebagai berikut:

- Size (Ukuran): *Market Equity* (ME) 
- Value (Nilai): Nilai Buku Ekuitas (BE) dibagi dengan ME
- Keuntungan Operasional (*Operating Profitability* atau OP): Pendapatan dikurangi harga pokok penjualan/aset
- Investasi: Investasi/aset

Fama dan French menyediakan data faktor risiko dan portofolio penelitian yang diperbarui melalui [situs web mereka](http://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), dan Anda dapat menggunakan pustaka `pandas_datareader` untuk mendapatkan data tersebut.

### Contoh Kode: Regresi Fama—Macbeth

Untuk mengatasi masalah inferensi yang disebabkan oleh korelasi residual, Fama dan MacBeth mengusulkan metodologi dua langkah untuk regresi penampang imbal hasil pada faktor-faktor. Regresi Fama—Macbeth dua tahap dirancang untuk mengestimasi premi yang diberikan untuk paparan terhadap faktor risiko tertentu oleh pasar. Kedua tahap tersebut terdiri dari:
- **Tahap pertama**: N regresi deret waktu, satu untuk setiap aset atau portofolio, dari kelebihan imbal hasilnya pada faktor-faktor untuk mengestimasi pemuatan faktor (*factor loadings*).
- **Tahap kedua**: T regresi penampang, satu untuk setiap periode waktu, untuk mengestimasi premi risiko.

Notebook [*fama_macbeth*](02_fama_macbeth.ipynb) mengilustrasikan cara menjalankan regresi Fama-Macbeth, termasuk menggunakan pustaka `LinearModels`.

## Metode penyusutan: Regularisasi untuk regresi linear

Ketika model regresi linear mengandung banyak variabel yang berkorelasi, koefisiennya akan sulit ditentukan karena efek dari koefisien positif yang besar pada RSS dapat dibatalkan oleh koefisien negatif yang sama besarnya pada variabel yang berkorelasi. Oleh karena itu, model akan memiliki kecenderungan variansi tinggi karena ruang gerak koefisien ini yang meningkatkan risiko model mengalami *Overfitting* pada sampel.

### Lindung nilai terhadap overfitting – regularisasi dalam model linear

Satu teknik populer untuk mengontrol *Overfitting* adalah regularisasi, yang melibatkan penambahan istilah penalti ke fungsi kesalahan untuk mencegah koefisien mencapai nilai yang besar. Dengan kata lain, batasan ukuran pada koefisien dapat meredam dampak negatif yang dihasilkan pada prediksi luar sampel. Kita akan menemui metode regularisasi untuk semua model karena *Overfitting* adalah masalah yang meresap.

Dalam bagian ini, kami akan memperkenalkan metode penyusutan yang menangani dua motivasi untuk meningkatkan pendekatan model linear yang dibahas sejauh ini:
- Akurasi prediksi: Bias rendah tetapi variansi tinggi dari estimasi kuadrat terkecil menunjukkan bahwa kesalahan generalisasi dapat dikurangi dengan menyusutkan atau menetapkan beberapa koefisien ke nol, dengan demikian menukarkan sedikit bias yang lebih tinggi untuk pengurangan variansi model.
- Interpretasi: Jumlah prediktor yang besar dapat mempersulit interpretasi atau komunikasi gambaran besar dari hasil penelitian. Mungkin lebih baik mengorbankan beberapa detail untuk membatasi model pada subset parameter yang lebih kecil dengan efek terkuat.

### Ridge regression

*Ridge regression* menyusutkan koefisien regresi dengan menambahkan penalti ke fungsi tujuan yang sama dengan jumlah kuadrat koefisien, yang pada gilirannya sesuai dengan norma L2 dari vektor koefisien.

### Lasso regression

*Lasso*, yang dikenal sebagai *basis pursuit* dalam pemrosesan sinyal, juga menyusutkan koefisien dengan menambahkan penalti ke jumlah kuadrat sisa (*residuals*), tetapi penalti *lasso* memiliki efek yang sedikit berbeda. Penalti *lasso* adalah jumlah nilai absolut dari vektor koefisien, yang sesuai dengan norma L1-nya.

## Cara memprediksi imbal hasil saham dengan regresi linear

Dalam bagian ini, kita akan menggunakan regresi linear dengan dan tanpa penyusutan untuk memprediksi imbal hasil dan menghasilkan sinyal perdagangan. Untuk tujuan ini, pertama-tama kita membuat kumpulan data dan kemudian menerapkan model regresi linear yang dibahas pada bagian sebelumnya untuk mengilustrasikan penggunaannya dengan `statsmodels` dan `sklearn`.

### Contoh Kode: Inferensi dan prediksi untuk imbal hasil saham

- Notebook [*preparing_the_model_data*](03_preparing_the_model_data.ipynb) memilih semesta saham AS dan membuat beberapa fitur untuk memprediksi imbal hasil harian.
- Notebook [*statistical_inference_of_stock_returns_with_statsmodels*](04_statistical_inference_of_stock_returns_with_statsmodels.ipynb) mengestimasi beberapa model regresi linear menggunakan OLS dan pustaka `statsmodels`.
- Notebook [*predicting_stock_returns_with_linear_regression*](05_predicting_stock_returns_with_linear_regression.ipynb) menunjukkan cara memprediksi imbal hasil saham harian menggunakan regresi linear, serta model *ridge* dan *lasso* dengan `scikit-learn`.
- Notebook [*evaluating_signals_using_alphalens*](06_evaluating_signals_using_alphalens.ipynb) mengevaluasi prediksi model menggunakan `alphalens`.

## Klasifikasi linear

Ada banyak teknik klasifikasi yang berbeda untuk memprediksi respons kualitatif. Dalam bagian ini, kami akan memperkenalkan regresi logistik yang banyak digunakan yang terkait erat dengan regresi linear. Kami akan membahas metode yang lebih kompleks di bab-bab berikutnya, pada model aditif tergeneralisasi yang mencakup pohon keputusan dan *Random Forest*, serta mesin *Gradient Boosting* dan jaringan saraf.

### Model regresi logistik

Model regresi logistik muncul dari keinginan untuk memodelkan probabilitas kelas output mendapati fungsi yang linear dalam x, persis seperti model regresi linear, sementara pada saat yang sama memastikan bahwa jumlahnya satu dan tetap dalam rentang [0, 1] seperti yang kita harapkan dari probabilitas.

Dalam bagian ini, kami memperkenalkan bentuk tujuan dan fungsional dari model regresi logistik dan mendeskripsikan metode pelatihan. Kami kemudian mengilustrasikan cara menggunakan regresi logistik untuk inferensi statistik dengan data makro menggunakan `statsmodels`, dan cara memprediksi pergerakan harga menggunakan regresi logistik terregularisasi yang diimplementasikan oleh `sklearn`.

### Contoh Kode: Cara melakukan inferensi dengan statsmodels

Notebook [*logistic_regression_macro_data*](07_logistic_regression_macro_data.ipynb) mengilustrasikan cara menjalankan regresi logistik pada data makro dan melakukan inferensi statistik menggunakan `statsmodels`.

### Contoh Kode: Cara menggunakan regresi logistik untuk prediksi

Penalti L1 *lasso* dan penalti L2 *ridge* keduanya dapat digunakan dengan regresi logistik. Mereka memiliki efek penyusutan yang sama seperti yang baru saja kita bahas, dan *lasso* sekali lagi dapat digunakan untuk pemilihan variabel dengan model regresi linear apa pun.

Sama seperti regresi linear, penting untuk menstandarkan variabel input karena model terregularisasi sensitif terhadap skala. Hiperparameter regularisasi juga memerlukan penyetelan menggunakan validasi silang seperti dalam kasus regresi linear.

Notebook [*predicting_price_movements_with_logistic_regression*](08_predicting_price_movements_with_logistic_regression.ipynb) mendemonstrasikan cara menggunakan regresi logistik untuk prediksi pergerakan harga saham.

## Referensi

- [*Risk, Return, and Equilibrium: Empirical Tests*](https://www.jstor.org/stable/1831028), Eugene F. Fama dan James D. MacBeth, Journal of Political Economy, 81 (1973), pp. 607–636.
- [*Asset Pricing*](http://faculty.chicagobooth.edu/john.cochrane/teaching/asset_pricing.htm), John Cochrane, 2001.
