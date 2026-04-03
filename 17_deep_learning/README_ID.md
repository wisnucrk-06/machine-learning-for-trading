# Deep Learning untuk Trading

Bab ini memulai bagian keempat, yang membahas bagaimana beberapa teknik pemodelan *Deep Learning* (DL) dapat berguna untuk investasi dan perdagangan. DL telah mencapai banyak terobosan di berbagai domain mulai dari pengenalan gambar dan ucapan hingga robotika dan agen cerdas yang telah menarik perhatian luas dan menghidupkan kembali penelitian skala besar ke dalam Kecerdasan Buatan (*Artificial Intelligence* atau AI). Harapannya tinggi bahwa perkembangan pesat akan terus berlanjut dan lebih banyak lagi solusi untuk masalah praktis yang sulit akan muncul.

Dalam bab ini, kita akan menyajikan jaringan saraf maju (*feedforward neural networks*) untuk memperkenalkan elemen kunci dalam bekerja dengan jaringan saraf yang relevan dengan berbagai arsitektur DL yang dibahas di bab-bab berikutnya. Lebih spesifik lagi, kita akan mendemonstrasikan cara melatih model besar secara efisien menggunakan algoritma propagasi balik (*backpropagation*) dan mengelola risiko *Overfitting*. Kita juga akan menunjukkan cara menggunakan kerangka kerja Keras, TensorFlow 2.0, dan PyTorch yang populer, yang akan kita manfaatkan di seluruh bagian keempat.

Di bab-bab berikutnya, kita akan membangun landasan ini untuk merancang berbagai arsitektur yang cocok untuk aplikasi investasi yang berbeda dengan fokus khusus pada data teks dan gambar alternatif. Ini termasuk jaringan saraf berulang (*Recurrent Neural Networks* atau RNN) yang disesuaikan untuk data sekuensial seperti deret waktu atau bahasa alami, dan *Convolutional Neural Networks* (CNN), yang sangat cocok untuk data gambar tetapi juga dapat digunakan dengan data deret waktu. Kita juga akan membahas *Deep Unsupervised Learning*, termasuk *autoencoders* dan *Generative Adversarial Networks* (GAN) serta pembelajaran penguatan (*Reinforcement Learning*) untuk melatih agen yang belajar secara interaktif dari lingkungan mereka.

## Konten

1. [Deep learning: Bagaimana perbedaannya dan mengapa itu penting](#deep-learning-how-it-differs-and-why-it-matters)
    * [Bagaimana fitur hierarkis membantu menjinakkan data berdimensi tinggi](#how-hierarchical-features-help-tame-high-dimensional-data)
    * [Otomatisasi ekstraksi fitur: DL sebagai pembelajaran representasi](#automating-feature-extraction-dl-as-representation-learning)
    * [Bagaimana DL berhubungan dengan machine learning dan kecerdasan buatan](#how-dl-relates-to-machine-learning-and-artificial-intelligence)
2. [Contoh kode: Merancang jaringan saraf](#code-example-designing-a-neural-network)
    * [Pilihan desain utama](#key-design-choices)
    * [Cara meregulasi jaringan saraf dalam](#how-to-regularize-deep-neural-networks)
    * [Berlatih lebih cepat: Optimasi untuk deep learning](#training-faster-optimizations-for-deep-learning)
3. [Pustaka Deep Learning Populer](#popular-deep-learning-libraries)
    * [Cara Memanfaatkan Optimasi GPU](#how-to-leverage-gpu-optimization)
    * [Cara menggunakan Tensorboard](#how-to-use-tensorboard)
    * [Contoh kode: cara menggunakan PyTorch](#code-example-how-to-use-pytorch)
    * [Contoh kode: Cara menggunakan TensorFlow](#code-example-how-to-use-tensorflow)
4. [Contoh kode: Mengoptimalkan jaringan saraf untuk strategi trading long-short](#code-example-optimizing-a-neural-network-for-a-long-short-trading-strategy)
    * [Mengoptimalkan arsitektur NN](#optimizing-the-nn-architecture)
    * [Backtesting strategi long-short berdasarkan sinyal ensembel](#backtesting-a-long-short-strategy-based-on-ensembled-signals)

## Deep learning: Bagaimana perbedaannya dan mengapa itu penting

Algoritma *Machine Learning* (*ML*) yang dibahas di Bagian 2 bekerja dengan baik pada berbagai masalah penting, termasuk pada data teks seperti yang ditunjukkan di Bagian 3. Namun, mereka kurang berhasil dalam menyelesaikan masalah utama AI seperti mengenali ucapan atau mengklasifikasikan objek dalam gambar. Keterbatasan ini telah memotivasi pengembangan DL, dan terobosan DL baru-baru ini telah sangat berkontribusi pada kebangkitan minat pada AI.

Untuk pengenalan komprehensif yang mencakup dan memperluas banyak poin di bagian ini, lihat Goodfellow, Bengio, dan Courville (2016), atau untuk versi yang jauh lebih singkat, lihat LeCun, Bengio, dan Hinton (2015).

- [*Deep Learning*](https://www.deeplearningbook.org/), Ian Goodfellow, Yoshua Bengio dan Aaron Courville, MIT Press, 2016.
- [*Deep learning*](https://www.nature.com/articles/nature14539), Yann LeCun, Yoshua Bengio, dan Geoffrey Hinton, Nature 2015.
- [*Neural Networks and Deep Learning*](http://neuralnetworksanddeeplearning.com/), Michael A. Nielsen, Determination Press, 2015.
- [*The Quest for Artificial Intelligence - A History of Ideas and Achievements*](https://ai.stanford.edu/~nilsson/QAI/qai.pdf), Nils J. Nilsson, Cambridge University Press, 2010.
- [*One Hundred Year Study on Artificial Intelligence (AI100)*](https://ai100.stanford.edu/).
- [TensorFlow Playground](http://playground.tensorflow.org/#activation=tanh&batchSize=10&dataset=circle&regDataset=reg-plane&learningRate=0.03&regularizationRate=0&noise=0&networkShape=4,2&seed=0.71056&showTestData=false&discretize=false&percTrainData=50&x=true&y=true&xTimesY=false&xSquared=false&ySquared=false&cosX=false&sinX=false&cosY=false&sinY=false&collectStats=false&problem=classification&initZero=false&hideText=false), Platform *Deep Learning* interaktif berbasis peramban.

### Bagaimana fitur hierarkis membantu menjinakkan data berdimensi tinggi

Seperti yang dibahas di seluruh Bagian 2, tantangan utama dari *Supervised Learning* adalah untuk menggeneralisasi dari data pelatihan ke sampel baru. Generalisasi menjadi jauh lebih sulit secara eksponensial seiring bertambahnya dimensi data. Kita menemui akar penyebab dari kesulitan-kesulitan ini sebagai kutukan dimensi di Bab 13, [*Unsupervised Learning: From Data-Driven Risk Factors to Hierarchical Risk Parity*](../13_unsupervised_learning).

### Otomatisasi ekstraksi fitur: DL sebagai pembelajaran representasi

Banyak tugas AI seperti pengenalan gambar atau ucapan membutuhkan pengetahuan tentang dunia. Salah satu tantangan utamanya adalah menyandikan pengetahuan ini sehingga komputer dapat memanfaatkannya. Selama beberapa dekade, pengembangan sistem *ML* membutuhkan keahlian ranah yang cukup besar untuk mengubah data mentah (seperti piksel gambar) menjadi representasi internal yang dapat digunakan algoritma pembelajaran untuk mendeteksi atau mengklasifikasikan pola.

### Bagaimana DL berhubungan dengan machine learning dan kecerdasan buatan

AI memiliki sejarah panjang, setidaknya merujuk kembali ke tahun 1950-an sebagai bidang akademik dan jauh lebih lama lagi sebagai subjek penyelidikan manusia, tetapi telah mengalami beberapa gelombang pasang surut antusiasme sejak saat itu (lihat [*The Quest for Artificial Intelligence*](https://ai.stanford.edu/~nilsson/QAI/qai.pdf), Nilsson, 2009 untuk survei mendalam).
- *ML* adalah subbidang penting dengan sejarah panjang dalam disiplin ilmu terkait seperti statistik dan menjadi menonjol pada tahun 1980-an.
- DL adalah salah satu bentuk pembelajaran representasi dan merupakan subbidang dari *ML* itu sendiri.

## Contoh kode: Merancang jaringan saraf

Untuk mendapatkan pemahaman yang lebih baik tentang cara kerja NN, notebook [01_build_and_train_feedforward_nn](build_and_train_feedforward_nn.ipynb) merumuskan arsitektur maju sederhana dan penghitungan propagasi maju menggunakan aljabar matriks dan mengimplementasikannya menggunakan Numpy, padanan Python untuk aljabar linear.

<p align="center">
<img src="https://i.imgur.com/UKCr9zi.png" width="85%">
</p>

### Pilihan desain utama

Beberapa pilihan desain NN menyerupai pilihan untuk model *Supervised Learning* lainnya. Misalnya, hasil didikte oleh jenis masalah *ML* seperti regresi, klasifikasi, atau peringkat (*ranking*). Mendapati hasilnya, kita perlu memilih fungsi biaya untuk mengukur keberhasilan dan kegagalan prediksi, serta algoritma yang mengoptimalkan parameter jaringan untuk meminimalkan biaya.

Pilihan khusus NN mencakup jumlah lapisan dan *node* per lapisan, koneksi antar *node* dari lapisan yang berbeda, dan jenis fungsi aktivasi.

### Cara meregulasi jaringan saraf dalam

Sisi negatif dari kapasitas NN untuk mendekati fungsi sewenang-wenang adalah risiko *Overfitting* yang sangat meningkat. Perlindungan terbaik terhadap *Overfitting* adalah melatih model pada kumpulan data yang lebih besar. Augmentasi data, misalnya dengan membuat versi gambar yang sedikit dimodifikasi, adalah pendekatan alternatif yang ampuh. Pembangkitan data pelatihan keuangan sintetis untuk tujuan ini adalah area penelitian aktif yang akan kita bahas di [Bab 21](../21_gans_for_synthetic_time_series).

### Berlatih lebih cepat: Optimasi untuk deep learning

*Backprop* mengacu pada penghitungan gradien dari fungsi biaya terhadap parameter internal yang ingin kita perbarui dan penggunaan informasi ini untuk memperbarui nilai parameter. Gradien berguna karena menunjukkan arah perubahan parameter yang menyebabkan peningkatan maksimal dalam fungsi biaya. Oleh karena itu, menyesuaikan parameter sesuai dengan gradien negatif menghasilkan pengurangan biaya yang optimal, setidaknya untuk wilayah yang sangat dekat dengan sampel yang diamati. Lihat Ruder (2016) untuk tinjauan luar biasa tentang algoritma optimasi penurunan gradien (*gradient descent*) utama.

- [*Gradient Checking & Advanced Optimization*](http://ufldl.stanford.edu/wiki/index.php/Gradient_checking_and_advanced_optimization), Unsupervised Feature Learning and Deep Learning, Stanford University.
- [*An overview of gradient descent optimization algorithms*](http://ruder.io/optimizing-gradient-descent/index.html#momentum), Sebastian Ruder, 2016.

## Pustaka Deep Learning Populer

Saat ini, pustaka DL yang paling populer adalah [TensorFlow](https://www.tensorflow.org/) (didukung oleh Google) dan [PyTorch](https://pytorch.org/) (didukung oleh Facebook).

Pengembangan sangat aktif dengan PyTorch di versi 1.4 dan TensorFlow di 2.2 per Maret 2020. TensorFlow 2.0 mengadopsi [Keras](https://keras.io/) sebagai antarmuka utamanya, secara efektif menggabungkan kedua pustaka menjadi satu.
Opsi tambahan meliputi:
- [Microsoft Cognitive Toolkit (CNTK)](https://github.com/Microsoft/CNTK).
- [Caffe](http://caffe.berkeleyvision.org/).
- [Thenao](http://www.deeplearning.net/software/theano/), dikembangkan di University of Montreal sejak 2007.
- [Apache MXNet](https://mxnet.apache.org/), digunakan oleh Amazon.
- [Chainer](https://chainer.org/), dikembangkan oleh perusahaan Jepang Preferred Networks.
- [Torch](http://torch.ch/), menggunakan Lua, dasar bagi PyTorch.
- [Deeplearning4J](https://deeplearning4j.org/), menggunakan Java.

### Cara Memanfaatkan Optimasi GPU

Semua pustaka *Deep Learning* populer mendukung penggunaan GPU, dan beberapa juga memungkinkan pelatihan paralel pada banyak GPU. Jenis GPU yang paling umum diproduksi oleh NVIDIA, dan konfigurasi memerlukan instalasi serta pengaturan lingkungan CUDA. Proses ini terus berkembang dan dapat menjadi sedikit menantang tergantung pada lingkungan komputasi Anda.

Cara yang lebih mudah untuk memanfaatkan GPU adalah melalui platform virtualisasi Docker. Ada banyak citra yang tersedia yang dapat Anda jalankan dalam kontainer lokal yang dikelola oleh Docker yang menghindari banyak konflik driver dan versi yang mungkin Anda temui jika tidak. Tensorflow menyediakan citra Docker di situs webnya yang juga dapat digunakan dengan Keras.

- [*Which GPU(s) to Get for Deep Learning: My Experience and Advice for Using GPUs in Deep Learning*](http://timdettmers.com/2018/11/05/which-gpu-for-deep-learning/), Tim Dettmers.
- [*A Full Hardware Guide to Deep Learning*](http://timdettmers.com/2018/12/16/deep-learning-hardware-guide/), Tim Dettmers.

### Cara menggunakan Tensorboard

Tensorboard adalah alat visualisasi hebat yang disertakan dengan TensorFlow. Ini mencakup serangkaian alat visualisasi untuk menyederhanakan pemahaman, debugging, dan optimasi jaringan saraf.

Anda dapat menggunakannya untuk memvisualisasikan grafik komputasi, memplot berbagai metrik eksekusi dan kinerja, dan bahkan memvisualisasikan data gambar yang diproses oleh jaringan. Ia juga memungkinkan perbandingan berbagai putaran pelatihan.
Saat Anda menjalankan notebook `how_to_use_keras`, dan dengan TensorFlow terinstal, Anda dapat meluncurkan Tensorboard dari baris perintah:

```python
tensorboard --logdir=/jalur_lengkap_ke_log_anda ## contoh: ./tensorboard
```
- [*TensorBoard: Visualizing Learning*](https://www.tensorflow.org/guide/summaries_and_tensorboard).

### Contoh kode: cara menggunakan PyTorch

Pytorch telah dikembangkan di grup Facebook AI Research yang dipimpin oleh Yann LeCunn dan versi alfa pertamanya dirilis pada September 2016. Ia menyediakan integrasi mendalam dengan pustaka Python seperti Numpy yang dapat digunakan untuk memperluas fungsionalitasnya, akselerasi GPU yang kuat, dan diferensiasi otomatis menggunakan sistem `autograd`-nya. Ia menyediakan kontrol yang lebih granular daripada Keras melalui API tingkat lebih rendah dan utamanya digunakan sebagai platform penelitian *Deep Learning* tetapi juga dapat menggantikan NumPy sambil mengaktifkan komputasi GPU.

Ia menggunakan eksekusi *eager*, sebagai kebalikan dari grafik komputasi statis yang digunakan oleh, misalnya, Theano atau TensorFlow. Alih-alih mendefinisikan dan mengompilasi jaringan di awal untuk eksekusi yang cepat namun statis, ia mengandalkan paket `autograd` untuk diferensiasi otomatis operasi *Tensor*, yaitu, ia menghitung gradien 'secara langsung' sehingga struktur jaringan dapat dimodifikasi secara parsial dengan lebih mudah. Ini disebut *define-by-run*, yang berarti bahwa propagasi balik ditentukan oleh bagaimana kode Anda berjalan, yang pada gilirannya menyiratkan bahwa setiap iterasi tunggal bisa berbeda. Dokumentasi PyTorch menyediakan tutorial terperinci tentang hal ini.

Notebook [*how_to_use_pytorch*](03_how_to_use_pytorch.ipynb) mengilustrasikan cara menggunakan rilis 1.4.

- [Dokumentasi PyTorch](https://pytorch.org/docs).
- [Tutorial PyTorch](https://pytorch.org/tutorials).
- [Ekosistem PyTorch](https://pytorch.org/ecosystem).
    - [AllenNLP](https://allennlp.org/), platform NLP mutakhir yang dikembangkan oleh Allen Institute for Artificial Intelligence.
    - [Flair](https://github.com/zalandoresearch/flair), kerangka kerja sederhana untuk NLP mutakhir yang dikembangkan di Zalando.
    - [fst.ai](http://www.fast.ai/), menyederhanakan pelatihan NN menggunakan praktik terbaik modern; menawarkan pelatihan daring.

### Contoh kode: Cara menggunakan TensorFlow

TensorFlow telah menjadi pustaka *Deep Learning* terkemuka tak lama setelah dirilis pada September 2015, satu tahun sebelum PyTorch. TensorFlow 2.0 bertujuan untuk menyederhanakan API yang telah berkembang semakin kompleks seiring waktu dengan menjadikan Keras API, yang telah terintegrasi ke dalam TensorFlow sebagai bagian dari paket `contrib` sejak 2017 sebagai antarmuka utamanya, dan mengadopsi eksekusi *eager*. Fokus utamanya tetap pada implementasi yang kuat di berbagai platform tetapi akan membuatnya lebih mudah untuk bereksperimen dan melakukan riset.

Notebook [*how_to_use_tensorflow*](04_how_to_use_tensorflow.ipynb) mengilustrasikan cara menggunakan rilis 2.0.

- [TensorFlow.org](https://www.tensorflow.org/).
- [*Standardizing on Keras: Guidance on High-level APIs in TensorFlow 2.0*](https://medium.com/tensorflow/standardizing-on-keras-guidance-on-high-level-apis-in-tensorflow-2-0-bad2b04c819a).
- [TensorFlow.js](https://js.tensorflow.org/), Pustaka JavaScript untuk melatih dan menyebarkan model *ML* di peramban dan di Node.js.

## Contoh kode: Mengoptimalkan jaringan saraf untuk strategi trading long-short

Dalam praktiknya, kita perlu mengeksplorasi variasi opsi desain untuk arsitektur NN dan bagaimana kita melatihnya dari yang telah kita uraikan sebelumnya karena kita tidak pernah bisa yakin dari awal konfigurasi mana yang paling sesuai dengan data.

Contoh kode ini mengeksplorasi berbagai arsitektur untuk jaringan saraf maju sederhana guna memprediksi imbal hasil saham harian menggunakan kumpulan data yang dikembangkan di [Bab 12](../12_gradient_boosting_machines) (lihat notebook [*preparing_the_model_data*](../12_gradient_boosting_machines/04_preparing_the_model_data.ipynb)).

Untuk tujuan ini, kita akan mendefinisikan fungsi yang mengembalikan model TensorFlow berdasarkan beberapa parameter input arsitektural dan memvalidasi silang desain alternatif menggunakan `MultipleTimeSeriesCV` yang kita perkenalkan di Bab 7. Untuk menilai kualitas sinyal dari prediksi model, kita membangun strategi *Long-Short* berbasis peringkat sederhana berdasarkan ensembel model yang berkinerja terbaik selama periode validasi silang dalam sampel (*in-sample*). Untuk membatasi risiko penemuan palsu, kita kemudian mengevaluasi kinerja strategi ini untuk periode pengujian luar sampel (*out-of-sample*).

### Mengoptimalkan arsitektur NN

Notebook `how_to_optimize_a_NN_architecure` (sebenarnya merujuk ke notebook TensorFlow) mengeksplorasi berbagai opsi untuk membangun Jaringan Saraf maju sederhana guna memprediksi imbal hasil aset. Untuk mengembangkan strategi trading kita, kita menggunakan imbal hasil saham harian untuk 995 saham AS selama periode delapan tahun dari 2010 hingga 2017.

### Backtesting strategi long-short berdasarkan sinyal ensembel

Untuk menerjemahkan model NN kita menjadi strategi trading, kita menghasilkan prediksi, mengevaluasi kualitas sinyal mereka, membuat aturan yang menentukan cara berdagang berdasarkan prediksi ini, dan melakukan *Backtesting* kinerja strategi yang menerapkan aturan ini.

Notebook [*backtesting_with_zipline*](05_backtesting_with_zipline.ipynb) berisi contoh kode untuk bagian ini.
