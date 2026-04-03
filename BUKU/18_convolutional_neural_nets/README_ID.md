# Convolutional Neural Networks: Deret Waktu sebagai Gambar

Dalam bab ini, kita memperkenalkan arsitektur *Deep Learning* khusus pertama yang akan kita bahas di bagian 4. *Deep Convolutional Neural Networks*, juga disebut ConvNets atau CNN, telah memungkinkan kinerja manusia super dalam mengklasifikasikan gambar, video, ucapan, dan audio. Jaringan rekuren (*recurrent nets*), yang menjadi subjek bab berikutnya, telah berkinerja sangat baik pada data sekuensial seperti teks dan ucapan.

CNN dinamai berdasarkan operasi aljabar linear yang disebut konvolusi yang menggantikan perkalian matriks umum yang khas dari jaringan maju — *feed-forward* (dibahas dalam bab terakhir tentang *Deep Learning*) di setidaknya satu lapisan mereka. Kita akan membahas bagaimana konvolusi bekerja dan mengapa mereka sangat berguna untuk data dengan struktur reguler tertentu seperti gambar atau deret waktu.

Penelitian tentang arsitektur CNN telah berjalan sangat cepat dan arsitektur baru yang meningkatkan kinerja tolok ukur terus bermunculan. Kita akan mendeskripsikan sekumpulan blok bangunan yang secara konsisten muncul dalam aplikasi yang sukses dan mengilustrasikan penerapannya pada data gambar dan deret waktu keuangan. Kita juga akan mendemonstrasikan bagaimana pembelajaran transfer (*transfer learning*) dapat mempercepat pembelajaran dengan menggunakan bobot yang telah dilatih sebelumnya untuk beberapa lapisan CNN.

## Konten

1. [Bagaimana CNN belajar memodelkan data seperti kisi (grid)](#how-cnns-learn-to-model-grid-like-data)
    * [Contoh kode: Dari pengkodean manual ke pembelajaran dan sintesis filter dari data](#code-example-from-hand-coding-to-learning-and-synthesizing-filters-from-data)
    * [Bagaimana elemen kunci dari lapisan konvolusional beroperasi](#how-the-key-elements-of-a-convolutional-layer-operate)
    * [Tugas Visi Komputer (Computer Vision)](#computer-vision-tasks)
    * [Evolusi arsitektur CNN: inovasi utama](#the-evolution-of-cnn-architectures-key-innovations)
2. [CNN untuk Gambar: Dari Data Satelit ke Deteksi Objek](#cnn-for-images-from-satellite-data-to-object-detection)
    * [Contoh kode: LeNet5: CNN pertama dengan aplikasi industri](#code-example-lenet5-the-first-cnn-with-industrial-applications)
    * [Contoh kode: AlexNet - menghidupkan kembali riset deep learning](#code-example-alexnet---reigniting-deep-learning-research)
    * [Contoh kode: pembelajaran transfer dengan VGG16 dalam praktik](#code-example-transfer-learning-with-vgg16-in-practice)
        - [Cara mengekstrak fitur bottleneck](#how-to-extract-bottleneck-features)
        - [Cara menyelaraskan (fine-tune) model pra-pelatihan](#how-to-fine-tune-a-pre-trained-model)
    * [Contoh kode: mengidentifikasi penggunaan lahan dengan gambar satelit menggunakan pembelajaran transfer](#code-example-identifying-land-use-with-satellite-images-using-transfer-learning)
    * [Contoh kode: deteksi objek dalam praktik dengan Google Street View House Numbers](#code-example-object-detection-in-practice-with-google-street-view-house-numbers)
        - [Pemrosesan awal gambar sumber](#preprocessing-the-source-images)
        - [Pembelajaran transfer dengan lapisan akhir kustom untuk berbagai output](#transfer-learning-with-a-custom-final-layer-for-multiple-outputs)
3. [CNN untuk data deret waktu: memprediksi imbal hasil saham](#cnn-for-time-series-data-predicting-stock-returns)
    * [Contoh kode: membangun CNN autoregresif dengan konvolusi 1D](#code-example-building-an-autoregressive-cnn-with-1d-convolutions)
    * [Contoh kode: CNN-TA - pengelompokan deret waktu keuangan dalam format gambar 2D](#code-example-cnn-ta---clustering-financial-time-series-in-2d-image-format)
        - [Membuat deret waktu 2D dari indikator keuangan](#creating-the-2d-time-series-of-financial-indicators)
        - [Memilih dan mengelompokkan fitur yang paling relevan](#select-and-cluster-the-most-relevant-features)
        - [Membuat dan melatih jaringan saraf konvolusional](#create-and-train-a-convolutional-neural-network)
        - [Backtesting strategi trading long-short](#backtesting-a-long-short-trading-strategy)

## Bagaimana CNN belajar memodelkan data seperti kisi (grid)

CNN secara konseptual mirip dengan feedforward NN yang kita bahas di bab sebelumnya. Mereka terdiri dari unit-unit yang berisi parameter yang disebut bobot dan bias, dan proses pelatihan menyesuaikan parameter ini untuk mengoptimalkan output jaringan bagi input tertentu. Setiap unit menerapkan parameternya ke operasi linear pada data input atau aktivasi yang diterima dari unit lain, kemungkinan diikuti oleh transformasi non-linear.

CNN berbeda karena mereka menyandikan asumsi bahwa input memiliki struktur yang paling umum ditemukan dalam data gambar di mana piksel membentuk kisi dua dimensi, biasanya dengan beberapa saluran untuk mewakili komponen sinyal warna, seperti saluran merah, hijau, dan biru dari model warna RGB.

Elemen terpenting untuk menyandikan asumsi topologi seperti kisi adalah operasi konvolusi yang memberi nama pada CNN, dikombinasikan dengan *pooling*. Kita akan melihat bahwa asumsi spesifik tentang hubungan fungsional antara data input dan output menyiratkan bahwa CNN membutuhkan parameter yang jauh lebih sedikit dan menghitung dengan lebih efisien.

### Contoh kode: Dari pengkodean manual ke pembelajaran dan sintesis filter dari data

Untuk data gambar, struktur lokal ini secara tradisional telah memotivasi pengembangan filter berkode manual (*hand-coded filters*) yang mengekstrak pola-pola tersebut untuk digunakan sebagai fitur dalam model *Machine Learning*.
- Notebook [*filter_example*](01_filter_example.ipynb) mengilustrasikan cara menggunakan filter berkode manual dalam jaringan konvolusional dan memvisualisasikan transformasi gambar yang dihasilkan.
- Lihat [*Interpretability of Deep Learning Models with Tensorflow 2.0*](https://www.sicara.ai/blog/2019-08-28-interpretability-deep-learning-tensorflow) untuk contoh visualisasi pola yang dipelajari oleh filter CNN.

### Bagaimana elemen kunci dari lapisan konvolusional beroperasi

Feedforward NN yang terhubung penuh (*fully-connected*) tidak membuat asumsi tentang topologi, atau struktur lokal dari data input sehingga pengurutan ulang fitur secara acak tidak berdampak pada hasil pelatihan.

Namun, untuk banyak sumber data, struktur lokal sangat signifikan. Contohnya termasuk autokorelasi dalam deret waktu atau korelasi spasial antar nilai piksel karena pola umum seperti tepi atau sudut. Untuk data gambar, struktur lokal ini secara tradisional telah memotivasi pengembangan metode filter berkode manual yang mengekstrak pola lokal untuk digunakan sebagai fitur dalam model *Machine Learning*.

- [*Deep Learning*](http://www.deeplearningbook.org/contents/convnets.html), Bab 9, Convolutional Networks, Ian Goodfellow dkk, MIT Press, 2016.
- [*CS231n: Convolutional Neural Networks for Visual Recognition*](http://cs231n.stanford.edu/syllabus.html), kursus *Deep Learning* Stanford. Bermanfaat untuk membangun landasan, dengan kuliah yang menarik dan kumpulan soal yang ilustratif.
- [*Convolutional Neural Networks (CNNs / ConvNets)*](http://cs231n.github.io/convolutional-networks/#conv), Modul 2 dalam CS231n Convolutional Neural Networks for Visual Recognition, Catatan Kuliah oleh Andrew Karpathy, Stanford, 2016.
- [*ImageNet Large Scale Visual Recognition Challenge (ILSVRC)*](http://www.image-net.org/challenges/LSVRC/).
- [*Convnet Benchmarks*](https://github.com/soumith/convnet-benchmarks), Tolok ukur semua implementasi *convnets* yang dapat diakses publik.
- [ConvNetJS](https://cs.stanford.edu/people/karpathy/convnetjs/demo/cifar10.html), demo ConvNetJS CIFAR-10 di peramban oleh Andrew Karpathy.
- [*An Interactive Node-Link Visualization of Convolutional Neural Networks*](http://scs.ryerson.ca/~aharley/vis/), visualisasi CNN interaktif.
- [*GradientBased Learning Applied to Document Recognition*](http://vision.stanford.edu/cs598_spring07/papers/Lecun98.pdf), Yann LeCun Leon Bottou Yoshua Bengio dan Patrick, IEEE, 1998.
- [*Understanding Convolutions*](http://colah.github.io/posts/2014-07-Understanding-Convolutions/), Christopher Olah, 2014.
- [*Multi-Scale Context Aggregation by Dilated Convolutions*](https://arxiv.org/abs/1511.07122), Fisher Yu, Vladlen Koltun, ICLR 2016.

### Tugas Visi Komputer (Computer Vision)

Klasifikasi gambar adalah tugas visi komputer fundamental yang memerlukan pelabelan gambar berdasarkan objek tertentu yang dikandungnya. Banyak aplikasi praktis, termasuk strategi investasi dan perdagangan, memerlukan informasi tambahan.
- Tugas deteksi objek memerlukan tidak hanya identifikasi tetapi juga lokasi spasial dari semua objek yang diminati, biasanya menggunakan kotak pembatas (*bounding boxes*). Beberapa algoritma telah dikembangkan untuk mengatasi ketidakefisienan pendekatan jendela geser (*sliding-window*) berbasis tenaga kasar (*brute-force*), termasuk metode usulan wilayah (*R-CNN*) dan algoritma deteksi objek waktu nyata *You Only Look Once* (YOLO) (lihat referensi di GitHub).
- Tugas segmentasi objek melangkah lebih jauh dan memerlukan label kelas serta garis tepi dari setiap objek dalam gambar input. Ini mungkin berguna untuk menghitung objek dalam gambar dan mengevaluasi tingkat aktivitas.
- Segmentasi semantik, juga disebut penguraian pemandangan (*scene parsing*), membuat prediksi padat untuk menetapkan label kelas ke setiap piksel dalam gambar. Akibatnya, gambar dibagi menjadi wilayah semantik dan setiap piksel ditugaskan ke objek atau wilayah yang melingkupinya.

- [YOLO: Real-Time Object Detection](https://pjreddie.com/darknet/yolo/), *You Only Look Once* deteksi objek waktu nyata.
- [*Rich feature hierarchies for accurate object detection and semantic segmentation*](https://arxiv.org/pdf/1311.2524.pdf), Girshick dkk, Berkely, arxiv 2014.
- [Bermain dengan RCNN](https://cs.stanford.edu/people/karpathy/rcnn/), Andrew Karpathy, Stanford.
- [*R-CNN, Fast R-CNN, Faster R-CNN, YOLO — Object Detection Algorithms*](https://towardsdatascience.com/r-cnn-fast-r-cnn-faster-r-cnn-yolo-object-detection-algorithms-36d53571365e), Rohith Ghandi, 2018.

### Evolusi arsitektur CNN: inovasi utama

Beberapa arsitektur CNN telah mendorong batas-batas kinerja selama dua dekade terakhir dengan memperkenalkan inovasi penting. Pertumbuhan kinerja prediktif dipercepat secara drastis dengan kedatangan big data dalam bentuk ImageNet (Fei-Fei 2015) dengan 14 juta gambar yang ditugaskan ke 20.000 kelas oleh manusia melalui Mechanical Turk Amazon. *ImageNet Large Scale Visual Recognition Challenge* (ILSVRC) menjadi titik fokus kemajuan CNN di sekitar kumpulan data yang sedikit lebih kecil yaitu 1,2 juta gambar dari 1.000 kelas.

- [*Fully Convolutional Networks for Semantic Segmentation*](https://people.eecs.berkeley.edu/~jonlong/long_shelhamer_fcn.pdf), Long dkk, Berkeley.
- [*Mask R-CNN*](https://arxiv.org/abs/1703.06870), Kaiming He, Georgia Gkioxari, Piotr Dollár, Ross Girshick, arxiv, 2017.
- [*U-Net: Convolutional Networks for Biomedical Image Segmentation*](https://arxiv.org/pdf/1505.04597.pdf), Olaf Ronneberger, Philipp Fischer, dan Thomas Brox, arxiv 2015.
- [Tutorial U-Net](http://deeplearning.net/tutorial/unet.html).
- [*Very Deep Convolutional Networks for Large-Scale Visual Recognition*](http://www.robots.ox.ac.uk/~vgg/research/very_deep/), Karen Simonyan dan Andrew Zisserman tentang VGG16 yang memenangkan kompetisi ImageNet ILSVRC-2014.
- [Tolok ukur untuk model CNN populer](https://github.com/jcjohnson/cnn-benchmarks).
- [*Analysis of deep neural networks*](https://medium.com/@culurciello/analysis-of-deep-neural-networks-dcf398e71aae), Alfredo Canziani, Thomas Molnar, Lukasz Burzawa, Dawood Sheik, Abhishek Chaurasia, Eugenio Culurciello, 2018.
- [Demo LeNet-5](http://yann.lecun.com/exdb/lenet/index.html).
- [Arsitektur Jaringan Saraf](https://towardsdatascience.com/neural-network-architectures-156e5bad51ba).
- [*Deep Residual Learning for Image Recognition*](https://arxiv.org/pdf/1512.03385.pdf), Kaiming He dkk, Microsoft Research, 2015.
- [*Rethinking the Inception Architecture for Computer Vision*](https://arxiv.org/abs/1512.00567), Christian Szegedy, Vincent Vanhoucke, Sergey Ioffe, Jonathon Shlens, Zbigniew Wojna, arxiv 2015.
- [*Inception-v4, Inception-ResNet and the Impact of Residual Connections on Learning*](https://arxiv.org/abs/1602.07261), Christian Szegedy, Sergey Ioffe, Vincent Vanhoucke, Alex Alemi, arxiv, 2016.
- [Network In Network](https://arxiv.org/pdf/1312.4400v3.pdf), Min Lin dkk, arxiv 2014.
- [*Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*](https://arxiv.org/abs/1502.03167), Sergey Ioffe, Christian Szegedy, arxiv 2015.
- [*An Overview of ResNet and its Variants*](https://towardsdatascience.com/an-overview-of-resnet-and-its-variants-5281e2f56035), Vincent Fung, 2017.

## CNN untuk Gambar: Dari Data Satelit ke Deteksi Objek

Bagian ini mendemonstrasikan cara menyelesaikan tugas visi komputer utama seperti klasifikasi gambar dan deteksi objek. Seperti yang disebutkan dalam pengantar dan di Bab 3 tentang data alternatif, data gambar dapat menginformasikan strategi trading dengan memberikan petunjuk tentang tren masa depan, perubahan fundamental, atau peristiwa spesifik yang relevan untuk kelas aset target atau semesta investasi. Contoh populer termasuk memanfaatkan gambar satelit untuk petunjuk tentang pasokan komoditas pertanian, aktivitas konsumen dan ekonomi, atau status manufaktur atau rantai pasokan bahan mentah. Tugas spesifik mungkin termasuk, misalnya:
- Klasifikasi gambar: mengidentifikasi apakah lahan budidaya untuk tanaman tertentu meluas atau memprediksi kualitas dan kuantitas panen, atau
- Deteksi objek: menghitung jumlah kapal tanker minyak pada rute transportasi tertentu atau jumlah mobil di tempat parkir, atau mengidentifikasi lokasi pembelanja di mal.

### Contoh kode: LeNet5: CNN pertama dengan aplikasi industri

Semua pustaka yang kita perkenalkan di bab terakhir menyediakan dukungan untuk lapisan konvolusional.

Notebook [*digit_classification_with_lenet5*](02_digit_classification_with_lenet5.ipynb) mengilustrasikan arsitektur LeNet5 menggunakan kumpulan data digit tulisan tangan MNIST yang paling dasar.

### Contoh kode: AlexNet - menghidupkan kembali riset deep learning

Maju cepat ke 2012, dan kita beralih ke arsitektur AlexNet yang lebih dalam dan lebih modern. Kita akan menggunakan kumpulan data CIFAR10 yang menggunakan 60.000 sampel ImageNet, dimampatkan ke resolusi piksel 32x32 (dari aslinya 224x224), tetapi masih dengan tiga saluran warna. Hanya ada 10 dari 1.000 kelas asli.

Lihat notebook [*image_classification_with_alexnet*](03_image_classification_with_alexnet.ipynb) untuk implementasinya, termasuk penggunaan augmentasi data.

### Contoh kode: pembelajaran transfer dengan VGG16 dalam praktik

Dalam praktiknya, kita sering kali tidak memiliki cukup data untuk melatih CNN dari nol dengan inisialisasi acak. Pembelajaran transfer (*transfer learning*) adalah teknik *Machine Learning* yang menggunakan kembali model yang dilatih pada satu kumpulan data untuk tugas lain. Tentu saja, ini berhasil jika pembelajaran dari tugas pertama dapat dibawa ke tugas yang diminati. Jika berhasil, ini dapat menghasilkan kinerja yang lebih baik dan pelatihan yang lebih cepat yang memerlukan lebih sedikit data berlabel daripada melatih jaringan saraf dari nol pada tugas target.

Tensorflow 2, misalnya, berisi model-model pra-pelatihan untuk beberapa arsitektur referensi yang dibahas sebelumnya, yaitu VGG16 dan versi besarnya VGG19, ResNet50, InceptionV3, dan InceptionResNetV2, serta MobileNet, DenseNet, NASNet, dan MobileNetV2.

Pendekatan pembelajaran transfer untuk CNN mengandalkan pra-pelatihan pada kumpulan data yang sangat besar seperti ImageNet. Tujuannya adalah agar filter konvolusional mengekstrak representasi fitur yang menggeneralisasi ke gambar baru. Dalam langkah kedua, ia memanfaatkan hasilnya untuk menginisialisasi dan melatih ulang CNN baru atau sebagai masukan ke jaringan baru yang menangani tugas yang diminati.

Arsitektur CNN biasanya menggunakan urutan lapisan konvolusional untuk mendeteksi pola hierarkis, menambahkan satu atau lebih lapisan yang terhubung penuh untuk memetakan aktivasi konvolusional ke kelas atau nilai hasil. Output dari lapisan konvolusional terakhir yang diumpankan ke bagian yang terhubung penuh disebut fitur *bottleneck*. Kita dapat menggunakan fitur *bottleneck* dari jaringan pra-pelatihan sebagai masukan ke jaringan terhubung penuh yang baru, biasanya setelah menerapkan fungsi aktivasi ReLU.

Dengan kata lain, kita membekukan (*freeze*) lapisan konvolusional dan mengganti bagian padat (*dense*) dari jaringan tersebut. Manfaat tambahan adalah kita kemudian dapat menggunakan masukan dengan ukuran berbeda karena lapisan padatlah yang membatasi ukuran masukan.

Sebagai alternatif, kita dapat menggunakan fitur *bottleneck* sebagai masukan ke algoritma *Machine Learning* yang berbeda. Dalam arsitektur AlexNet, misalnya, lapisan *bottleneck* menghitung vektor dengan 4096 entri untuk setiap gambar input 224 x 224. Kita kemudian menggunakan vektor ini sebagai fitur untuk model baru.

Sebagai alternatif, kita dapat melangkah lebih jauh dan tidak hanya mengganti serta melatih ulang pengklasifikasi di atas CNN menggunakan data baru tetapi juga menyelaraskan (*fine-tune*) bobot dari CNN pra-pelatihan. Untuk mencapai hal ini, kita melanjutkan pelatihan, baik hanya untuk lapisan-lapisan akhir sambil membekukan bobot dari beberapa lapisan awal. Motivasinya adalah untuk mempertahankan pola yang diduga lebih generik yang dipelajari oleh lapisan bawah, seperti detektor tepi atau gumpalan warna sambil membiarkan lapisan akhir CNN beradaptasi dengan detail tugas baru. ImageNet, misalnya, berisi berbagai macam ras anjing yang dapat mengarah pada representasi fitur yang secara khusus berguna untuk membedakan antara kelas-kelas ini.

- [*Building powerful image classification models using very little data*](https://blog.keras.io/building-powerful-image-classification-models-using-very-little-data.html).
- [*How transferable are features in deep neural networks?*](https://papers.nips.cc/paper/5347-how-transferable-are-features-in-deep-neural-networks.pdf), Jason Yosinski, Jeff Clune, Yoshua Bengio, dan Hod Lipson, NIPS, 2014.
- [Tutorial Pembelajaran Transfer PyTorch](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).

#### Cara mengekstrak fitur bottleneck

Notebook [*bottleneck_features*](09_bottleneck_features.ipynb) mengilustrasikan cara mengunduh model VGG16 pra-pelatihan, baik dengan lapisan akhir untuk menghasilkan prediksi atau tanpa lapisan akhir untuk mengekstrak output yang dihasilkan oleh fitur *bottleneck*.

#### Cara menyelaraskan (fine-tune) model pra-pelatihan

Notebook [*transfer_learning*](10_transfer_learning.ipynb), diadaptasi dari tutorial TensorFlow 2, mendemonstrasikan cara membekukan beberapa atau semua lapisan dari model pra-pelatihan dan melanjutkan pelatihan menggunakan set lapisan terhubung penuh yang baru dan data dengan format yang berbeda.

### Contoh kode: mengidentifikasi penggunaan lahan dengan gambar satelit menggunakan pembelajaran transfer

Gambar satelit menonjol di antara data alternatif (lihat [Bab 3](../03_alternative_data)). Misalnya, pedagang komoditas mungkin mengandalkan gambar satelit untuk memprediksi pasokan tanaman tertentu atau aktivitas di lokasi penambangan, minyak, atau lalu lintas kapal tanker.

Untuk mengilustrasikan cara bekerja dengan jenis data ini, kita memuat [kumpulan data EuroSat](https://arxiv.org/abs/1709.00029) yang disertakan dalam kumpulan data TensorFlow 2 (Helber dkk. 2017). Kumpulan data EuroSat mencakup sekitar 27.000 gambar dalam format 64x64 yang mewakili 10 jenis penggunaan lahan berbeda.

Notebook [*satellite_images*](11_satellite_images.ipynb) mengunduh arsitektur [DenseNet201](https://www.tensorflow.org/api_docs/python/tf/keras/applications/DenseNet201) dari `tensorflow.keras.applications` dan mengganti lapisan akhirnya.

Kita menggunakan 10 persen gambar pelatihan untuk tujuan validasi dan mencapai akurasi klasifikasi luar sampel terbaik sebesar 97,96 persen setelah sepuluh *epoch*. Ini melebihi kinerja yang dikutip dalam makalah asli untuk arsitektur ResNet-50 berkinerja terbaik dengan rasio pembagian 90-10.

### Contoh kode: deteksi objek dalam praktik dengan Google Street View House Numbers

Deteksi objek memerlukan kemampuan untuk membedakan antara beberapa kelas objek dan untuk memutuskan berapa banyak serta objek mana yang ada dalam sebuah gambar.

Contoh yang menonjol adalah identifikasi Ian Goodfellow terhadap nomor rumah dari kumpulan data tampilan jalan Google. Tugas ini memerlukan identifikasi:
- berapa banyak dari hingga lima digit yang menyusun nomor rumah tersebut,
- digit yang tepat untuk setiap komponen, dan
- urutan yang tepat dari digit-digit penyusunnya.

Lihat direktori [data](../data) untuk instruksi mendapatkan kumpulan data tersebut.

#### Pemrosesan awal gambar sumber

Notebook [*svhn_preprocessing*](12_svhn_preprocessing.ipynb) berisi kode untuk menghasilkan kumpulan data yang disederhanakan dan dipotong yang menggunakan informasi kotak pembatas untuk membuat gambar 32x32 berbentuk teratur yang berisi digit; gambar aslinya berbentuk sewenang-wenang.

#### Pembelajaran transfer dengan lapisan akhir kustom untuk berbagai output

Notebook [*svhn_object_detection*](13_svhn_object_detection.ipynb) berlanjut untuk mengilustrasikan cara membangun CNN dalam menggunakan API fungsional Keras guna menghasilkan beberapa output: satu untuk memprediksi berapa banyak digit yang ada, dan lima untuk nilai masing-masing dalam urutan kemunculannya.

## CNN untuk data deret waktu: memprediksi imbal hasil saham

CNN awalnya dikembangkan untuk memproses data gambar dan telah mencapai kinerja manusia super pada berbagai tugas visi komputer. Seperti yang dibahas di bagian pertama, data deret waktu memiliki struktur seperti kisi yang mirip dengan gambar, dan CNN telah berhasil diterapkan pada representasi temporal satu, dua, dan tiga dimensi.

Penerapan CNN pada deret waktu kemungkinan besar akan membuahkan hasil jika data memenuhi asumsi kunci model bahwa pola atau hubungan lokal membantu memprediksi hasil. Dalam konteks deret waktu, pola lokal bisa berupa autokorelasi atau hubungan non-linear serupa pada interval yang relevan. Sepanjang dimensi kedua dan ketiga, pola lokal menyiratkan hubungan sistematis di antara komponen-komponen berbeda dari deret multivariat atau di antara deret-deret tersebut untuk *ticker* yang berbeda. Karena lokalitas itu penting, penting bagi data untuk diatur sebagaimana mestinya, berbeda dengan jaringan *feed-forward* di mana pengacakan elemen dari dimensi mana pun tidak berdampak negatif pada proses pembelajaran.

### Contoh kode: membangun CNN autoregresif dengan konvolusi 1D

Kita akan memperkenalkan kasus penggunaan deret waktu untuk CNN dengan model imbal hasil aset autoregresif univariat. Lebih spesifik lagi, model menerima imbal hasil 12 bulan terakhir dan menggunakan satu lapisan konvolusi satu dimensi untuk memprediksi bulan berikutnya.

Notebook [*time_series_prediction*](04_time_series_prediction.ipynb) mengilustrasikan kasus penggunaan deret waktu dengan contoh prediksi harga aset univariat yang kita perkenalkan di bab terakhir. Ingatlah bahwa kita membuat imbal hasil saham bulanan bergulir dan menggunakan 24 imbal hasil tertunda bersama dengan informasi bulan yang disandikan *one-hot* untuk memprediksi apakah imbal hasil bulanan berikutnya positif atau negatif.

### Contoh kode: CNN-TA - pengelompokan deret waktu keuangan dalam format gambar 2D

Untuk memanfaatkan struktur seperti kisi dari data deret waktu, kita dapat menggunakan arsitektur CNN untuk deret waktu univariat dan multivariat. Dalam kasus terakhir, kita menganggap deret waktu yang berbeda sebagai saluran, mirip dengan sinyal warna yang berbeda.

Pendekatan alternatif mengubah deret waktu dari *alpha factors* menjadi format dua dimensi untuk memanfaatkan kemampuan CNN dalam mendeteksi pola lokal. [Sezer dan Ozbayoglu](https://www.sciencedirect.com/science/article/abs/pii/S1568494618302151) (2018) mengusulkan [CNN-TA](https://github.com/omerbsezer/CNN-TA) yang menghitung 15 indikator teknikal untuk interval berbeda dan menggunakan pengelompokan hierarkis (lihat Bab 13) untuk menempatkan indikator-indikator yang berperilaku serupa berdekatan satu sama lain dalam kisi 2D.

#### Membuat deret waktu 2D dari indikator keuangan

Notebook [*engineer_cnn_features*](05_cnn_for_trading_feature_engineering.ipynb) membuat indikator teknikal pada interval yang berbeda.

#### Memilih dan mengelompokkan fitur yang paling relevan

Notebook [*convert_cnn_features_to_image_format*](06_cnn_for_trading_features_to_clustered_image_format.ipynb) memilih 15 fitur yang paling relevan dari 20 kandidat untuk mengisi kisi input 15⨉15 dan kemudian menerapkan pengelompokan hierarkis.

#### Membuat dan melatih jaringan saraf konvolusional

Sekarang kita siap untuk merancang, melatih, dan mengevaluasi CNN mengikuti langkah-langkah yang diuraikan di bagian sebelumnya. Notebook [*cnn_for_trading*](07_cnn_for_trading.ipynb) berisi contoh kode yang relevan.

#### Backtesting strategi trading long-short

Untuk mendapatkan gambaran tentang kualitas sinyal, kita menghitung *spread* antara portofolio berbobot sama yang diinvestasikan pada saham yang dipilih menurut kuintil sinyal menggunakan [Alphalens](https://github.com/quantopian/alphalens) (lihat [Bab 4](../04_alpha_factor_research)).

<p align="center">
<img src="https://i.imgur.com/JlKttDL.png" width="80%">
</p>
