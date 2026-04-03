# Generative Adversarial Nets untuk Data Deret Waktu Sintetis

Bab ini memperkenalkan *generative adversarial networks* (GAN). GAN melatih jaringan generator dan diskriminator dalam pengaturan kompetitif sehingga generator belajar menghasilkan sampel yang tidak dapat dibedakan oleh diskriminator dari kelas data pelatihan tertentu. Tujuannya adalah untuk menghasilkan model generatif yang mampu menghasilkan sampel sintetis yang mewakili kelas ini.

Meskipun paling populer dengan data gambar, GAN juga telah digunakan untuk menghasilkan data deret waktu sintetis dalam domain medis. Eksperimen selanjutnya dengan data keuangan mengeksplorasi apakah GAN dapat menghasilkan lintasan harga alternatif yang berguna untuk pelatihan *ML* atau *Backtesting* strategi. Kita mereplikasi makalah *Time-Series GAN* NeurIPS 2019 untuk mengilustrasikan pendekatan tersebut dan mendemonstrasikan hasilnya.

<p align="center">
<img src="https://i.imgur.com/W1Rp89K.png" width="60%">
</p>

## Konten

1. [Generative adversarial networks untuk data sintetis](#generative-adversarial-networks-for-synthetic-data)
    * [Membandingkan model generatif dan diskriminatif](#comparing-generative-and-discriminative-models)
    * [Pelatihan adversarial: permainan tipu muslihat zero-sum](#adversarial-training-a-zero-sum-game-of-trickery)
2. [Contoh kode: Cara membangun GAN menggunakan TensorFlow 2](#code-example-how-to-build-a-gan-using-tensorflow-2)
3. [Contoh kode: TimeGAN: Pelatihan Adversarial untuk Data Keuangan Sintetis](#code-example-timegan-adversarial-training-for-synthetic-financial-data)
    * [Mempelajari proses pembangkitan data melintasi fitur dan waktu](#learning-the-data-generation-process-across-features-and-time)
    * [Menggabungkan pelatihan adversarial dan terawasi dengan embedding deret waktu](#combining-adversarial-and-supervised-training-with-time-series-embedding)
    * [Empat komponen arsitektur TimeGAN](#the-four-components-of-the-timegan-architecture)
    * [Mengimplementasikan TimeGAN menggunakan TensorFlow 2](#implementing-timegan-using-tensorflow-2)
    * [Mengevaluasi kualitas data deret waktu sintetis](#evaluating-the-quality-of-synthetic-time-series-data)
4. [Sumber Daya](#resources)
    * [Cara kerja GAN](#how-gans-work)
    * [Implementasi](#implementation)
    * [Evolusi cepat dari 'kebun binatang' arsitektur GAN](#the-rapid-evolution-of-the-gan-architecture-zoo)
    * [Aplikasi](#applications)

## Generative adversarial networks untuk data sintetis

Buku ini sebagian besar berfokus pada algoritma *Supervised Learning* yang menerima data input dan memprediksi hasil, yang dapat kita bandingkan dengan kebenaran dasar (*ground truth*) untuk mengevaluasi kinerjanya. Algoritma semacam itu juga disebut model diskriminatif karena mereka belajar membedakan antara nilai output yang berbeda.
*Generative adversarial networks* (GAN) adalah contoh model generatif seperti *variational autoencoder* yang kita temui di [bab terakhir](../20_autoencoders_for_conditional_risk_factors).

### Membandingkan model generatif dan diskriminatif

Model diskriminatif belajar cara membedakan hasil y, mendapi data input X. Dengan kata lain, mereka mempelajari probabilitas hasil mendapi data: p(y | X). Model generatif, di sisi lain, mempelajari distribusi bersama dari input dan hasil p(y, X).

Meskipun model generatif dapat digunakan sebagai model diskriminatif menggunakan Aturan Bayes untuk menghitung kelas mana yang paling mungkin (lihat [Bab 10](../10_bayesian_machine_learning)), sering kali lebih disukai untuk menyelesaikan masalah prediksi secara langsung daripada dengan menyelesaikan tantangan generatif yang lebih umum terlebih dahulu.

### Pelatihan adversarial: permainan tipu muslihat zero-sum

Inovasi utama GAN adalah cara baru untuk mempelajari distribusi probabilitas pembangkit data. Algoritma ini menyiapkan permainan kompetitif, atau adversarial, antara dua jaringan saraf yang disebut generator dan diskriminator.

<p align="center">
<img src="https://i.imgur.com/0vuUsY0.png" width="80%">
</p>

## Contoh kode: Cara membangun GAN menggunakan TensorFlow 2

Untuk mengilustrasikan implementasi *generative adversarial network* menggunakan Python, kita menggunakan contoh *deep convolutional GAN* (DCGAN) yang dibahas sebelumnya di bagian ini untuk mensintesis gambar dari kumpulan data fashion MNIST yang pertama kali kita temui di Bab 13.

Notebook [*deep_convolutional_generative_adversarial_network*](01_deep_convolutional_generative_adversarial_network.ipynb) mengilustrasikan implementasi GAN menggunakan Python. Notebook ini menggunakan contoh DCGAN untuk mensintesis gambar dari kumpulan data fashion MNIST.

## Contoh kode: TimeGAN: Pelatihan Adversarial untuk Data Keuangan Sintetis

Menghasilkan data deret waktu sintetis menimbulkan tantangan khusus di atas dan di luar tantangan yang dihadapi saat merancang GAN untuk gambar.
Selain distribusi variabel pada titik tertentu, seperti nilai piksel atau harga berbagai saham, model generatif untuk data deret waktu juga harus mempelajari dinamika temporal yang membentuk bagaimana satu urutan pengamatan mengikuti urutan lainnya (lihat juga pembahasan di Bab 9: [Model Deret Waktu untuk Ramalan Volatilitas dan Arbitrase Statistik](../09_time_series_models)).

[Penelitian](https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks.pdf) baru-baru ini yang sangat menjanjikan oleh Yoon, Jarrett, dan van der Schaar, yang dipresentasikan di NeurIPS pada Desember 2019, memperkenalkan kerangka kerja [*Time-Series Generative Adversarial Network*](https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks.pdf) (TimeGAN) baru yang bertujuan untuk memperhitungkan korelasi temporal dengan menggabungkan pelatihan terawasi dan tidak terawasi.
Model ini mempelajari ruang *embedding* deret waktu sambil mengoptimalkan tujuan terawasi dan adversarial yang mendorongnya untuk mematuhi dinamika yang diamati saat mengambil sampel dari data historis selama pelatihan.
Para penulis menguji model tersebut pada berbagai deret waktu, termasuk harga saham historis, dan menemukan bahwa kualitas data sintetis secara signifikan mengungguli alternatif yang tersedia.

### Mempelajari proses pembangkitan data melintasi fitur dan waktu

Model generatif yang sukses untuk data deret waktu perlu menangkap distribusi fitur lintas penampang (*cross-sectional*) pada setiap titik waktu dan hubungan memanjang (*longitudinal*) di antara fitur-fitur ini seiring waktu.
Dinyatakan dalam konteks gambar yang baru saja kita bahas, model tidak hanya perlu mempelajari seperti apa gambar yang realistis, tetapi juga bagaimana satu gambar berevolusi dari gambar berikutnya seperti dalam video.

### Menggabungkan pelatihan adversarial dan terawasi dengan embedding deret waktu

Upaya sebelumnya dalam menghasilkan data deret waktu seperti (conditional) GAN rekuren mengandalkan jaringan saraf rekuren (RNN, lihat Bab 19, [RNN untuk Deret Waktu Multivariat dan Analisis Sentimen](../19_recurrent_neural_nets)) dalam peran generator dan diskriminator.

TimeGAN secara eksplisit memasukkan sifat autoregresif dari deret waktu dengan menggabungkan kerugian adversarial tanpa pengawasan pada urutan nyata dan sintetis yang akrab dari contoh DCGAN dengan kerugian bertahap yang diawasi sehubungan dengan data asli.
Tujuannya adalah untuk memberi imbalan kepada model karena mempelajari distribusi transisi dari satu titik waktu ke titik berikutnya yang ada dalam data historis.

### Empat komponen arsitektur TimeGAN

Arsitektur TimeGAN menggabungkan jaringan adversarial dengan *autoencoder* dan dengan demikian memiliki empat komponen jaringan sebagaimana digambarkan dalam Gambar 21.4:
*Autoencoder*: jaringan *embedding* dan pemulihan (*recovery*).
Jaringan Adversarial: komponen generator urutan dan diskriminator urutan.
<p align="center">
<img src="https://i.imgur.com/WqoXbr8.png" width="80%">
</p>

### Mengimplementasikan TimeGAN menggunakan TensorFlow 2

Dalam bagian ini, kita mengimplementasikan arsitektur TimeGAN yang baru saja dijelaskan. Para penulis menyediakan kode sampel menggunakan TensorFlow 1 yang kita porting ke TensorFlow 2. Membangun dan melatih TimeGAN membutuhkan beberapa langkah:
1. Memilih dan menyiapkan input deret waktu nyata dan acak.
2. Membuat komponen model TimeGAN utama.
3. Mendefinisikan berbagai fungsi kerugian dan langkah pelatihan yang digunakan selama tiga fase pelatihan.
4. Menjalankan pengulangan pelatihan dan mencatat hasilnya.
5. Menghasilkan deret waktu sintetis dan mengevaluasi hasilnya.

Notebook [*TimeGAN_TF2*](02_TimeGAN_TF2.ipynb) menunjukkan cara mengimplementasikan langkah-langkah ini.

### Mengevaluasi kualitas data deret waktu sintetis

Para penulis TimeGAN menilai kualitas data yang dihasilkan sehubungan dengan tiga kriteria praktis:
1. **Keragaman** (*Diversity*): distribusi sampel sintetis harus secara kasar cocok dengan data nyata.
2. **Fidelitas** (*Fidelity*): deret sampel tidak boleh dapat dibedakan dari data nyata, dan
3. **Kegunaan** (*Usefulness*): data sintetis harus sama gunanya dengan padanan nyatanya untuk menyelesaikan tugas prediktif.

Para penulis menerapkan tiga metode untuk mengevaluasi apakah data sintetis tersebut benar-benar menunjukkan karakteristik ini:
1. **Visualisasi**: untuk penilaian keragaman kualitatif, kita menggunakan pengurangan dimensi (analisis komponen utama (PCA) dan t-SNE, lihat Bab 13) untuk memeriksa secara visual seberapa dekat distribusi sampel sintetis menyerupai data asli.
2. **Skor Diskriminatif**: untuk penilaian kuantitatif fidelitas, kesalahan pengujian dari pengklasifikasi deret waktu seperti LSTM 2-lapis (lihat Bab 18) memungkinkan kita mengevaluasi apakah deret waktu nyata dan sintetis dapat dibedakan atau, pada kenyataannya, tidak dapat dibedakan.
3. **Skor Prediktif**: untuk ukuran kegunaan kuantitatif, kita dapat membandingkan kesalahan pengujian model prediksi urutan yang dilatih pada, sebaliknya, data nyata atau sintetis untuk memprediksi langkah waktu berikutnya bagi data nyata.

Notebook [*evaluating_synthetic_data*](03_evaluating_synthetic_data.ipynb) berisi contoh kode yang relevan.

## Sumber Daya

### Cara kerja GAN

- [*NIPS 2016 Tutorial: Generative Adversarial Networks*](https://arxiv.org/pdf/1701.00160.pdf), Ian Goodfellow, 2017.
- [*Why is unsupervised learning important?*](https://www.quora.com/Why-is-unsupervised-learning-important), Yoshua Bengio di Quora, 2018.
- [*GAN Lab: Understanding Complex Deep Generative Models using Interactive Visual Experimentation*](https://www.groundai.com/project/gan-lab-understanding-complex-deep-generative-models-using-interactive-visual-experimentation/), Minsuk Kahng dkk, Jan. 2019.
- [*Generative Adversarial Networks*](https://arxiv.org/abs/1406.2661), Ian Goodfellow dkk, 2014.
- [*Generative Adversarial Networks: an Overview*](https://arxiv.org/pdf/1710.07035.pdf), Antonia Creswell dkk, 2017.
- [*Generative Models*](https://blog.openai.com/generative-models/), OpenAI Blog.

### Implementasi

- [*Deep Convolutional Generative Adversarial Network*](https://www.tensorflow.org/tutorials/generative/dcgan).
- [*CycleGAN*](https://www.tensorflow.org/tutorials/generative/cyclegan).
- [Keras-GAN](https://github.com/eriklindernoren/Keras-GAN).
- [PyTorch-GAN](https://github.com/eriklindernoren/PyTorch-GAN).

### Evolusi cepat dari 'kebun binatang' arsitektur GAN

- [*Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks (DCGAN)*](https://arxiv.org/pdf/1511.06434.pdf), Luke Metz dkk, 2016.
- [*Conditional Generative Adversarial Net*](https://arxiv.org/pdf/1411.1784.pdf), Medhi Mirza dan Simon Osindero, 2014.
- [*Infogan: Interpretable Representation Learning by Information Maximizing Generative Adversarial Nets*](https://arxiv.org/pdf/1606.03657.pdf), Xi Chen dkk, 2016.
- [*Stackgan: Text to Photo-realistic Image Synthesis with Stacked Generative Adversarial Networks*](https://arxiv.org/pdf/1612.03242.pdf), Shaoting Zhang dkk, 2016.
- [*Photo-realistic Single Image Super-resolution Using a Generative Adversarial Network*](https://arxiv.org/pdf/1609.04802.pdf), Alejando Acosta dkk, 2016.
- [*Unpaired Image-to-image Translation Using Cycle-consistent Adversarial Networks*](https://arxiv.org/pdf/1703.10593.pdf), Juan-Yan Zhu dkk, 2018.
- [*Learning What and Where to Draw*](https://arxiv.org/abs/1610.02454), Scott Reed dkk, 2016.
- [*Fantastic GANs and where to find them*](http://guimperarnau.com/blog/2017/03/Fantastic-GANs-and-where-to-find-them).

### Aplikasi

- [*Real-valued (Medical) Time Series Generation with Recurrent Conditional GANs*](https://arxiv.org/abs/1706.02633), Cristóbal Esteban dkk, 2016.
- [*MAD-GAN: Multivariate Anomaly Detection for Time Series Data with Generative Adversarial Networks*](https://arxiv.org/pdf/1901.04997.pdf), Dan Li dkk, 2019.
- [*GAN — Some cool applications*](https://medium.com/@jonathan_hui/gan-some-cool-applications-of-gans-4c9ecca35900), Jonathan Hui, 2018.
- [gans-awesome-applications](https://github.com/nashory/gans-awesome-applications), daftar kurasi aplikasi GAN yang mengagumkan.
