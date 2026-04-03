# Unsupervised Learning: Dari Faktor Risiko Berbasis Data hingga Paritas Risiko Hierarkis

*Unsupervised Learning* berguna ketika kumpulan data hanya berisi fitur dan tidak ada pengukuran hasil, atau ketika kita ingin mengekstrak informasi secara independen dari hasil tersebut. Alih-alih memprediksi hasil di masa depan, tujuannya adalah mempelajari representasi data yang informatif yang berguna untuk menyelesaikan tugas lain, termasuk eksplorasi kumpulan data. Contohnya termasuk identifikasi topik untuk meringkas dokumen (lihat [Bab 14](../14_topic_modeling)), pengurangan jumlah fitur untuk menurunkan risiko *Overfitting* dan biaya komputasi untuk *Supervised Learning*, atau untuk mengelompokkan observasi serupa sebagaimana diilustrasikan oleh penggunaan pengelompokan (*clustering*) untuk alokasi aset di akhir bab ini.

Pengurangan dimensi (*dimensionality reduction*) dan pengelompokan (*clustering*) adalah tugas utama bagi *Unsupervised Learning*:
- Pengurangan dimensi mentransformasikan fitur yang ada menjadi kumpulan baru yang lebih kecil sambil meminimalkan hilangnya informasi. Ada berbagai algoritma yang berbeda berdasarkan cara mereka mengukur hilangnya informasi, apakah mereka menerapkan transformasi linear atau non-linear, atau batasan yang mereka berikan pada kumpulan fitur baru.
- Algoritma pengelompokan mengidentifikasi dan mengelompokkan observasi atau fitur yang serupa alih-alih mengidentifikasi fitur baru. Algoritma berbeda dalam cara mereka mendefinisikan kesamaan observasi dan asumsi mereka tentang kelompok yang dihasilkan.

Lebih spesifik lagi, bab ini mencakup:
- Bagaimana analisis komponen utama dan independen (*Principal and Independent Component Analysis* atau PCA dan ICA) melakukan pengurangan dimensi linear.
- Mengidentifikasi faktor risiko berbasis data dan *eigenportfolios* dari imbal hasil aset menggunakan PCA.
- Memvisualisasikan data non-linear berdimensi tinggi secara efektif menggunakan pembelajaran manifold (*manifold learning*).
- Menggunakan T-SNE dan UMAP untuk menjelajahi data gambar berdimensi tinggi.
- Cara kerja algoritma pengelompokan *k-means*, hierarkis, dan berbasis densitas.
- Menggunakan pengelompokan aglomeratif untuk membangun portofolio tangguh dengan paritas risiko hierarkis (*hierarchical risk parity*).

## Konten

1. [Contoh Kode: kutukan dimensi (the curse of dimensionality)](#code-example-the-curse-of-dimensionality)
2. [Pengurangan Dimensi Linear](#linear-dimensionality-reduction)
    * [Contoh Kode: Analisis Komponen Utama (Principal Component Analysis)](#code-example-principal-component-analysis)
        - [Memvisualisasikan ide kunci di balik PCA](#visualizing-key-ideas-behind-pca-)
        - [Cara kerja algoritma PCA](#how-the-pca-algorithm-works)
    * [Referensi](#references)
3. [Contoh Kode: PCA untuk Trading](#code-examples-pca-for-trading-)
    * [Faktor risiko berbasis data](#data-driven-risk-factors)
    * [Eigenportfolios](#eigenportfolios)
    * [Referensi](#references-2)
4. [Analisis Komponen Independen (Independent Component Analysis)](#independent-component-analysis)
5. [Pembelajaran Manifold (Manifold Learning)](#manifold-learning)
    * [Contoh Kode: seperti apa rupa manifold itu](#code-example-what-a-manifold-looks-like-)
    * [Contoh Kode: Local Linear Embedding](#code-example-local-linear-embedding)
    * [Referensi](#references-3)
6. [Contoh Kode: memvisualisasikan data gambar dan harga aset berdimensi tinggi dengan pembelajaran manifold](#code-examples-visualizing-high-dimensional-image-and-asset-price-data-with-manifold-learning)
    * [t-distributed stochastic neighbor embedding (t-SNE)](#t-distributed-stochastic-neighbor-embedding-t-sne)
    * [UMAP](#umap)
7. [Algoritma Klaster](#cluster-algorithms)
    * [Contoh kode: membandingkan algoritma klaster](#code-example-comparing-cluster-algorithms)
    * [Contoh kode: k-Means](#code-example-k-means)
        - [Algoritma](#the-algorithm)
        - [Mengevaluasi hasil](#evaluating-the-results)
    * [Contoh kode: Pengelompokan Hierarkis](#code-example-hierarchical-clustering)
    * [Contoh kode: Pengelompokan Berbasis Densitas](#code-example-density-based-clustering)
    * [Contoh kode: Gaussian Mixture Models](#code-example-gaussian-mixture-models)
    * [Contoh kode: Paritas Risiko Hierarkis](#code-example-hierarchical-risk-parity)
        - [Algoritma](#the-algorithm-2)
        - [Backtesting perbandingan dengan alternatif](#backtest-comparison-with-alternatives)
    * [Referensi](#references-4)

## Contoh Kode: kutukan dimensi

Jumlah dimensi dari sebuah kumpulan data sangat berpengaruh karena setiap dimensi baru dapat menambahkan sinyal mengenai suatu hasil. Namun, ada juga sisi negatif yang dikenal sebagai kutukan dimensi (*the curse of dimensionality*): seiring bertambahnya jumlah fitur independen sementara jumlah observasi tetap konstan, jarak rata-rata antar titik data juga bertambah, dan densitas ruang fitur turun secara eksponensial. Implikasinya bagi *Machine Learning* sangat dramatis karena prediksi menjadi jauh lebih sulit ketika observasi lebih menjauh, yaitu berbeda satu sama lain.

Notebook [*curse_of_dimensionality*](01_linear_dimensionality_reduction/00_curse_of_dimensionality.ipynb) mensimulasikan bagaimana rata-rata dan jarak minimum antar titik data meningkat seiring bertambahnya jumlah dimensi.

## Pengurangan Dimensi Linear

Algoritma pengurangan dimensi linear menghitung kombinasi linear yang menggeser, memutar, dan menskalakan ulang fitur asli untuk menangkap variasi signifikan dalam data, mendapati batasan pada karakteristik fitur baru.

Bagian ini memperkenalkan dua algoritma ini dan kemudian mengilustrasikan cara menerapkan PCA pada imbal hasil aset untuk mempelajari faktor risiko dari data, dan untuk membangun apa yang disebut *eigen portfolios* untuk strategi trading sistematis.

- [*Dimension Reduction: A Guided Tour*](https://www.microsoft.com/en-us/research/publication/dimension-reduction-a-guided-tour-2/), Chris J.C. Burges, Foundations and Trends in Machine Learning, Januari 2010.

### Contoh Kode: Analisis Komponen Utama

PCA menemukan komponen utama sebagai kombinasi linear dari fitur yang ada dan menggunakan komponen ini untuk merepresentasikan data asli. Jumlah komponen adalah hiperparameter yang menentukan dimensi target dan harus sama dengan atau lebih kecil dari jumlah observasi atau kolom, mana saja yang lebih kecil.

#### Memvisualisasikan ide kunci di balik PCA 

Notebook [*pca_key_ideas*](01_linear_dimensionality_reduction/01_pca_key_ideas.ipynb) memvisualisasikan komponen utama dalam 2D dan 3D.

PCA bertujuan untuk menangkap sebagian besar variansi dalam data, agar mudah untuk memulihkan fitur asli, dan bahwa setiap komponen menambahkan informasi. Ia mengurangi dimensi dengan memproyeksikan data asli ke dalam ruang komponen utama. PCA membuat beberapa asumsi yang penting untuk diingat. Ini termasuk:
- variansi yang tinggi menyiratkan rasio sinyal-ke-kebisingan (*signal-to-noise ratio*) yang tinggi.
- data distandarisasi sehingga variansi dapat dibandingkan di seluruh fitur.
- transformasi linear menangkap aspek relevan dari data, dan
- statistik tingkat tinggi di luar momen pertama dan kedua tidak berpengaruh, yang menyiratkan bahwa data memiliki distribusi normal.

Penekanan pada momen pertama dan kedua selaras dengan metrik risiko/imbal hasil standar, tetapi asumsi normalitas mungkin bertentangan dengan karakteristik data pasar.

#### Cara kerja algoritma PCA

Notebook [*the_math_behind_pca*](01_linear_dimensionality_reduction/02_the_math_behind_pca.ipynb) mengilustrasikan penghitungan komponen utama.

### Referensi

- [*Mixtures of Probabilistic Principal Component Analysers*](http://www.miketipping.com/papers/met-mppca.pdf), Michael E. Tipping dan Christopher M. Bishop, Neural Computation 11(2), pp 443–482. MIT Press.
- [*Finding Structure with Randomness: Probabilistic Algorithms for Constructing Approximate Matrix Decompositions*](http://users.cms.caltech.edu/~jtropp/papers/HMT11-Finding-Structure-SIREV.pdf), N. Halko†, P. G. Martinsson, J. A. Tropp, SIAM REVIEW, Vol. 53, No. 2, pp. 217–288.
- [*Relationship between SVD and PCA. How to use SVD to perform PCA?*](https://stats.stackexchange.com/questions/134282/relationship-between-svd-and-pca-how-to-use-svd-to-perform-pca), jawaban teknis CrossValidated StackExchange yang luar biasa dengan visualisasi.

## Contoh Kode: PCA untuk Trading 

PCA berguna untuk *Algorithmic Trading* dalam beberapa aspek, termasuk derivasi faktor risiko berbasis data dengan menerapkan PCA pada imbal hasil aset, dan konstruksi portofolio yang tidak berkorelasi berdasarkan komponen utama dari matriks korelasi imbal hasil aset.

### Faktor risiko berbasis data

Di [Bab 07 - Model Linear](../07_linear_models/02_fama_macbeth.ipynb), kita menjelajahi model faktor risiko yang digunakan dalam keuangan kuantitatif untuk menangkap pendorong utama imbal hasil. Model-model ini menjelaskan perbedaan imbal hasil pada aset berdasarkan paparan mereka terhadap faktor risiko sistematis dan imbalan yang terkait dengan faktor tersebut.

Secara khusus, kita mengeksplorasi pendekatan Fama-French yang menentukan faktor berdasarkan pengetahuan sebelumnya tentang perilaku empiris dari imbal hasil rata-rata, memperlakukan faktor-faktor ini sebagai sesuatu yang dapat diamati, dan kemudian memperkirakan koefisien model risiko menggunakan regresi linear. Pendekatan alternatif memperlakukan faktor risiko sebagai variabel laten dan menggunakan teknik analisis faktor seperti PCA untuk secara bersamaan memperkirakan faktor-faktor dan bagaimana mereka menggerakkan imbal hasil dari imbal hasil historis.

- Notebook [*pca_and_risk_factor_models*](01_linear_dimensionality_reduction/03_pca_and_risk_factor_models.ipynb) mendemonstrasikan bagaimana metode ini menurunkan faktor dengan cara yang murni statistik atau berbasis data dengan keuntungan tidak memerlukan pengetahuan *ex-ante* tentang perilaku imbal hasil aset.

### Eigenportfolios

Aplikasi lain dari PCA melibatkan matriks kovarians dari imbal hasil yang dinormalisasi. Komponen utama dari matriks korelasi menangkap sebagian besar kovariasi di antara aset secara menurun dan bersifat tidak berkorelasi satu sama lain. Selain itu, kita dapat menggunakan komponen utama standar sebagai bobot portofolio.

Notebook [*pca_and_eigen_portfolios*](01_linear_dimensionality_reduction/04_pca_and_eigen_portfolios.ipynb) mengilustrasikan cara membuat *Eigenportfolios*.

### Referensi

- [*Characteristics Are Covariances: A Unified Model of Risk and Return*](http://www.nber.org/2018LTAM/kelly.pdf), Kelly, Pruitt dan Su, NBER, 2018.
- [*Statistical Arbitrage in the U.S. Equities Market*](https://math.nyu.edu/faculty/avellane/AvellanedaLeeStatArb20090616.pdf), Marco Avellaneda dan Jeong-Hyun Lee, 2008.

## Analisis Komponen Independen

Analisis komponen independen (*Independent Component Analysis* atau ICA) adalah algoritma linear lainnya yang mengidentifikasi basis baru untuk merepresentasikan data asli tetapi mengejar tujuan yang berbeda dari PCA. Lihat [Hyvärinen dan Oja](https://www.sciencedirect.com/science/article/pii/S0893608000000265) (2000) untuk pengenalan terperinci.

ICA muncul dalam pemrosesan sinyal, dan masalah yang ingin diselesaikannya disebut pemisahan sumber buta (*blind source separation*). Biasanya masalah ini dibingkai sebagai masalah pesta koktail di mana sejumlah tamu berbicara pada saat yang sama sehingga satu mikrofon akan merekam sinyal yang tumpang tindih. ICA mengasumsikan ada mikrofon berbeda sebanyak jumlah pembicara, masing-masing ditempatkan di lokasi yang berbeda sehingga merekam campuran sinyal yang berbeda pula. ICA kemudian bertujuan untuk memulihkan sinyal individu dari rekaman yang berbeda tersebut.

- [*Independent Component Analysis: Algorithms and Applications*](https://www.sciencedirect.com/science/article/pii/S0893608000000265), Aapo Hyvärinen dan Erkki Oja, Neural Networks, 2000.
- [*Independent Components Analysis*](http://cs229.stanford.edu/notes/cs229-notes11.pdf), Catatan Kuliah CS229, Andrew Ng.
- [*Common factors in prices, order flows, and liquidity*](https://www.sciencedirect.com/science/article/pii/S0304405X0000091X), Hasbrouck dan Seppi, Journal of Financial Economics, 2001.
- [*Volatility Modelling of Multivariate Financial Time Series by Using ICA-GARCH Models*](https://link.springer.com/chapter/10.1007/11508069_74), Edmond H. C. Wu, Philip L. H. Yu, dalam: Gallagher M., Hogan J.P., Maire F. (eds) Intelligent Data Engineering and Automated Learning - IDEAL 2005.
- [*The Prediction Performance of Independent Factor Models*](http://www.cs.cuhk.hk/~lwchan/papers/icapred.pdf), Chan, dalam: prosiding 2002 IEEE International Joint Conference on Neural Networks.
- [*An Overview of Independent Component Analysis and Its Applications*](http://www.informatica.si/ojs-2.4.3/index.php/informatica/article/download/334/333), Ganesh R. Naik, Dinesh K Kumar, Informatica 2011.

## Pembelajaran Manifold

Hipotesis manifold menekankan bahwa data berdimensi tinggi seringkali terletak pada atau di dekat manifold non-linear berdimensi lebih rendah yang tertanam dalam ruang berdimensi lebih tinggi.

[Pembelajaran manifold](https://scikit-learn.org/stable/modules/manifold.html) bertujuan untuk menemukan manifold dengan dimensi intrinsik dan kemudian merepresentasikan data dalam subruang ini. Contoh yang disederhanakan menggunakan jalan sebagai manifold satu dimensi dalam ruang tiga dimensi dan mengidentifikasi titik data menggunakan nomor rumah sebagai koordinat lokal.

### Contoh Kode: seperti apa rupa manifold itu 

Notebook [*manifold_learning_intro*](02_manifold_learning/01_manifold_learning_intro.ipynb) berisi beberapa contoh, termasuk gulungan swiss (*swiss roll*) dua dimensi yang mengilustrasikan struktur topologi manifold.

### Contoh Kode: Local Linear Embedding

Beberapa teknik mendekati manifold berdimensi lebih rendah. Salah satu contohnya adalah [*locally-linear embedding*](https://cs.nyu.edu/~roweis/lle/) (LLE) yang dikembangkan pada tahun 2000 oleh Sam Roweis dan Lawrence Saul.

- Notebook [*manifold_learning_lle*](02_manifold_learning/02_manifold_learning_lle.ipynb) mendemonstrasikan bagaimana ia 'membuka' gulungan swiss. Untuk setiap titik data, LLE mengidentifikasi sejumlah tetangga terdekat yang diberikan dan menghitung bobot yang merepresentasikan setiap titik sebagai kombinasi linear dari tetangganya. Ia menemukan pembedaman (*embedding*) berdimensi lebih rendah dengan memproyeksikan setiap lingkungan secara linear pada koordinat internal global pada manifold berdimensi lebih rendah dan dapat dianggap sebagai urutan aplikasi PCA.

Contoh generik menggunakan kumpulan data berikut:
- [Data MNIST](http://yann.lecun.com/exdb/mnist/)
- [Kumpulan data Fashion MNIST](https://github.com/zalandoresearch/fashion-mnist)

### Referensi

- [*Locally Linear Embedding*](https://cs.nyu.edu/~roweis/lle/), Sam T. Roweis dan Lawrence K. Saul (situs web penulis LLE).

## Contoh Kode: memvisualisasikan data gambar dan harga aset berdimensi tinggi dengan pembelajaran manifold

### t-distributed stochastic neighbor embedding (t-SNE)

[t-SNE](https://lvdmaaten.github.io/tsne/) adalah algoritma pemenang penghargaan yang dikembangkan pada tahun 2010 oleh Laurens van der Maaten dan Geoff Hinton untuk mendeteksi pola dalam data berdimensi tinggi. Algoritma ini mengambil pendekatan probabilistik non-linear untuk menempatkan data pada beberapa manifold berdimensi rendah yang berbeda namun terkait. Algoritma ini menekankan pada menjaga titik-titik yang serupa tetap berdekatan dalam dimensi rendah, sebagai kebalikan dari mempertahankan jarak antar titik yang berjauhan dalam dimensi tinggi, yang dihasilkan dari algoritma seperti PCA mementingkan meminimalkan jarak kuadrat.

- [*Visualizing Data using t-SNE*](http://www.cs.toronto.edu/~hinton/absps/tsne.pdf), van der Maaten, Hinton, Journal of Machine Learning Research, 2008.
- [*Visualizing Time-Dependent Data Using Dynamic t-SNE*](http://www.cs.rug.nl/~alext/PAPERS/EuroVis16/paper.pdf), Rauber, Falcão, Telea, Eurographics Conference on Visualization (EuroVis) 2016.
- [*t-Distributed Stochastic Neighbor Embedding Wins Merck Viz Challenge*](http://blog.kaggle.com/2012/11/02/t-distributed-stochastic-neighbor-embedding-wins-merck-viz-challenge/), Kaggle Blog 2016.
- [t-SNE: Google Tech Talk](https://www.youtube.com/watch?v=RJVL80Gg3lA&list=UUtXKDgv1AVoG88PLl8nGXmw), van der Maaten, 2013.
- [Parametric t-SNE](https://github.com/kylemcdonald/Parametric-t-SNE), implementasi t-SNE cepat menggunakan Keras oleh Kyle McDonald.

### UMAP

[UMAP](https://github.com/lmcinnes/umap) adalah algoritma yang lebih baru untuk visualisasi dan pengurangan dimensi umum. Algoritma ini mengasumsikan data terdistribusi secara seragam pada manifold yang terhubung secara lokal dan mencari padanan berdimensi rendah terdekat menggunakan topologi samar (*fuzzy topology*). Algoritma ini menggunakan parameter tetangga (*neighbors*) yang berdampak pada hasilnya secara serupa dengan perpleksitas (*perplexity*) di atas.

Algoritma ini lebih cepat dan karenanya lebih baik untuk kumpulan data besar daripada t-SNE, dan terkadang mempertahankan struktur global lebih baik daripada t-SNE. Algoritma ini juga dapat bekerja dengan fungsi jarak yang berbeda, termasuk, misalnya, kesamaan kosinus (*cosine similarity*) yang digunakan untuk mengukur jarak antara vektor hitungan kata.

- [*UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*](https://arxiv.org/abs/1802.03426), Leland McInnes, John Healy, 2018.

- Notebook [*manifold_learning_tsne_umap*](02_manifold_learning/03_manifold_learning_tsne_umap.ipynb) dan [*manifold_learning_asset_prices*](02_manifold_learning/04_manifold_learning_asset_prices.ipynb) mendemonstrasikan penggunaan t-SNE dan UMAP dengan berbagai kumpulan data, termasuk imbal hasil ekuitas.

## Algoritma Klaster

Baik pengelompokan (*clustering*) maupun pengurangan dimensi meringkas data. Pengurangan dimensi memampatkan data dengan merepresentasikannya menggunakan fitur baru yang lebih sedikit yang menangkap informasi paling relevan. Sebaliknya, algoritma pengelompokan menetapkan observasi yang ada ke subkelompok yang terdiri dari titik data serupa.

Pengelompokan dapat berfungsi untuk lebih memahami data melalui lensa kategori yang dipelajari dari variabel kontinu. Hal ini juga memungkinkan pengategorian objek baru secara otomatis sesuai dengan kriteria yang dipelajari. Contoh aplikasi terkait meliputi taksonomi hierarkis, diagnostik medis, atau segmentasi pelanggan. Sebagai alternatif, klaster dapat digunakan untuk merepresentasikan kelompok sebagai prototipe, misalnya dengan menggunakan titik tengah klaster sebagai perwakilan terbaik dari pengelompokan yang dipelajari. Contoh aplikasinya meliputi kompresi gambar.

Algoritma pengelompokan berbeda sehubungan dengan strategi mereka dalam mengidentifikasi pengelompokan:
- Algoritma kombinatorial memilih pengelompokan observasi yang paling koheren dari berbagai pengelompokan yang berbeda.
- Pemodelan probabilistik memperkirakan distribusi yang kemungkinan besar menghasilkan klaster tersebut.
- Pengelompokan hierarkis menemukan urutan klaster yang bersarang yang mengoptimalkan koherensi pada tahap tertentu yang diberikan.

Algoritma juga berbeda berdasarkan gagasan tentang apa yang merupakan kumpulan objek yang berguna yang perlu dicocokkan dengan karakteristik data, ranah, dan tujuan aplikasi. Jenis pengelompokan meliputi:
- Kelompok dengan berbagai bentuk yang terpisah jelas.
- Klaster kompak berbasis prototipe atau pusat.
- Klaster berbasis densitas dengan bentuk sewenang-wenang.
- Klaster berbasis konektivitas atau grafik.

Aspek tambahan yang penting dari algoritma pengelompokan mencakup apakah:
- algoritma tersebut memerlukan keanggotaan klaster eksklusif,
- membuat penugasan keras (biner) atau lunak (probabilistik), dan
- bersifat lengkap dan menetapkan semua titik data ke dalam klaster.

### Contoh kode: membandingkan algoritma klaster

Notebook [*clustering_algos*](03_clustering_algorithms/01_clustering_algos.ipynb) membandingkan hasil pengelompokan untuk beberapa algoritma menggunakan kumpulan data mainan yang dirancang untuk menguji algoritma pengelompokan.

### Contoh kode: k-Means

k-Means adalah algoritma pengelompokan yang paling terkenal dan pertama kali diusulkan oleh Stuart Lloyd di Bell Labs pada tahun 1957.

#### Algoritma

Algoritma ini menemukan K sentroid dan menetapkan setiap titik data ke tepat satu klaster dengan tujuan meminimalkan variansi dalam klaster (disebut inersia). Biasanya menggunakan jarak Euclidean tetapi metrik lain juga dapat digunakan. k-Means mengasumsikan bahwa klaster berbentuk bulat dan berukuran sama serta mengabaikan kovarians antar fitur.

- Notebook [*kmeans_implementation*](03_clustering_algorithms/02_kmeans_implementation.ipynb) mendemonstrasikan cara kerja algoritma k-Means.

#### Mengevaluasi hasil

Metrik kualitas klaster membantu memilih di antara hasil pengelompokan alternatif.

- Notebook [*kmeans_evaluation*](03_clustering_algorithms/03_kmeans_evaluation.ipynb) mengilustrasikan cara mengevaluasi kualitas pengelompokan menggunakan inersia dan [*silhouette score*](http://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html).

### Contoh kode: Pengelompokan Hierarkis

Pengelompokan hierarkis menghindari kebutuhan untuk menentukan jumlah klaster target karena ia mengasumsikan bahwa data dapat secara berturut-turut digabungkan ke dalam klaster yang semakin tidak serupa. Ia tidak mengejar tujuan global tetapi memutuskan secara bertahap bagaimana menghasilkan urutan klaster bersarang yang berkisar dari klaster tunggal hingga klaster yang terdiri dari titik data individu.

Meskipun pengelompokan hierarkis tidak memiliki hiperparameter seperti k-Means, ukuran ketidaksamaan antarklaster (sebagai kebalikan dari titik data individu) memiliki dampak penting pada hasil pengelompokan. Pilihannya berbeda sebagai berikut:
- *Single-link*: jarak antara tetangga terdekat dari dua klaster.
- *Complete link*: jarak maksimum antara masing-masing anggota klaster.
- Rata-rata kelompok.
- Metode Ward: meminimalkan variansi dalam klaster.

Notebook [*hierarchical_clustering*](03_clustering_algorithms/04_hierarchical_clustering.ipynb) mendemonstrasikan cara kerja algoritma ini, serta cara memvisualisasikan dan mengevaluasi hasilnya.

### Contoh kode: Pengelompokan Berbasis Densitas

Algoritma pengelompokan berbasis densitas menetapkan keanggotaan klaster berdasarkan kedekatan dengan anggota klaster lainnya. Mereka mengejar tujuan mengidentifikasi wilayah padat dengan bentuk dan ukuran sewenang-wenang. Mereka tidak memerlukan penentuan jumlah klaster tertentu tetapi sebaliknya mengandalkan parameter yang mendefinisikan ukuran lingkungan dan ambang batas densitas.

Notebook [*density_based_clustering*](03_clustering_algorithms/05_density_based_clustering.ipynb) mendemonstrasikan cara kerja DBSCAN dan DBSCAN hierarkis.

- [*Pairs Trading with density-based clustering and cointegration*](https://www.quantopian.com/posts/pairs-trading-with-machine-learning)

### Contoh kode: Gaussian Mixture Models

*Gaussian mixture models* (GMM) adalah model generatif yang mengasumsikan data telah dihasilkan oleh campuran berbagai distribusi normal multivariat. Algoritma ini bertujuan untuk memperkirakan matriks rata-rata & kovarians dari distribusi ini.

Algoritma ini menggeneralisasi algoritma k-Means: ia menambahkan kovarians antar fitur sehingga klaster dapat berbentuk elipsoid daripada bola, sementara sentroid direpresentasikan oleh rata-rata dari setiap distribusi. Algoritma GMM melakukan penugasan lunak karena setiap titik memiliki probabilitas untuk menjadi anggota klaster mana pun.

Notebook [*gaussian_mixture_models*](03_clustering_algorithms/06_gaussian_mixture_models.ipynb) mendemonstrasikan penerapan model pengelompokan GMM.

### Contoh kode: Paritas Risiko Hierarkis

Ide kunci dari paritas risiko hierarkis (*Hierarchical Risk Parity* atau HRP) adalah menggunakan pengelompokan hierarkis pada matriks kovarians agar dapat mengelompokkan aset dengan korelasi serupa bersama-sama dan mengurangi jumlah derajat kebebasan dengan hanya mempertimbangkan aset 'serupa' sebagai pengganti saat membangun portofolio.

#### Algoritma

Notebook [*hierarchical_risk_parity*](04_hierarchical_risk_parity/01_hierarchical_risk_parity.ipynb) di subfolder [*hierarchical_risk_parity*](04_hierarchical_risk_parity) mengilustrasikan penerapannya.

#### Backtesting perbandingan dengan alternatif

Notebook [*pf_optimization_with_hrp_zipline_benchmark*](04_hierarchical_risk_parity/02_pf_optimization_with_hrp_zipline_benchmark.ipynb) di subfolder [*hierarchical_risk_parity*](04_hierarchical_risk_parity) membandingkan HRP dengan metode optimasi portofolio lainnya yang dibahas di [Bab 5](../05_strategy_evaluation).

### Referensi

- [*Building Diversified Portfolios that Outperform Out-of-Sample*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2708678), Lopez de Prado, Journal of Portfolio Management, 2015.
- [*Hierarchical Clustering Based Asset Allocation*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2840729), Raffinot 2016.
- [*Visualizing the Stock Market Structure*](https://scikit-learn.org/stable/auto_examples/applications/plot_stock_market.html)
