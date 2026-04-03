# Alur Kerja Machine Learning

Bab ini memulai bagian ke-2 dari buku ini di mana kita mengilustrasikan bagaimana Anda dapat menggunakan berbagai model *Machine Learning* (*ML*) yang diawasi (*supervised*) dan tidak diawasi (*unsupervised*) untuk trading. Kami akan menjelaskan asumsi dan kasus penggunaan masing-masing model sebelum kami mendemonstrasikan aplikasi yang relevan menggunakan berbagai pustaka Python. Kategori model yang akan kita bahas di bagian 2-4 meliputi:

- Model linear untuk regresi dan klasifikasi data penampang (*cross-section*), deret waktu (*time series*), dan data panel.
- Model aditif tergeneralisasi (*generalized additive models*), termasuk model berbasis pohon non-linear, seperti pohon keputusan (*decision trees*).
- Model ensembel, termasuk *Random Forest* dan mesin *Gradient Boosting*.
- Metode linear dan non-linear tidak diawasi untuk pengurangan dimensi (*dimensionality reduction*) dan pengelompokan (*clustering*).
- Model jaringan saraf (*neural network*), termasuk arsitektur rekuren (*recurrent*) dan konvolusional.
- Model *Reinforcement Learning*.

Kami akan menerapkan model-model ini pada sumber data pasar, fundamental, dan alternatif yang diperkenalkan di bagian pertama buku ini. Kami akan membangun materi yang telah dibahas sejauh ini dengan mendemonstrasikan cara menyematkan model-model ini dalam strategi trading yang menerjemahkan sinyal model menjadi perdagangan, cara mengoptimalkan portofolio, dan cara mengevaluasi kinerja strategi.

Ada beberapa aspek yang dimiliki oleh banyak model ini dan aplikasinya. Bab ini mencakup aspek-aspek umum ini sehingga kita dapat fokus pada penggunaan spesifik model di bab-bab berikutnya. Hal ini mencakup tujuan utama mempelajari hubungan fungsional dari data dengan mengoptimalkan fungsi tujuan atau fungsi kerugian (*loss function*). Hal ini juga mencakup metode pengukuran kinerja model yang terkait erat.

Kami membedakan antara pembelajaran tidak diawasi (*unsupervised*) dan diawasi (*supervised*) serta menguraikan kasus penggunaan untuk *Algorithmic Trading*. Kami membandingkan masalah regresi dan klasifikasi yang diawasi, penggunaan pembelajaran diawasi untuk inferensi statistik hubungan antara input dan output data dengan penggunaannya untuk prediksi output masa depan. Kami juga mengilustrasikan bagaimana kesalahan prediksi disebabkan oleh bias atau variansi model, atau karena rasio *noise-to-signal* yang tinggi dalam data. Yang terpenting, kami menyajikan metode untuk mendiagnosis sumber kesalahan seperti *Overfitting* dan meningkatkan kinerja model Anda.

Jika Anda sudah cukup akrab dengan *ML*, jangan ragu untuk melompat ke depan dan langsung mempelajari cara menggunakan model *ML* untuk menghasilkan dan menggabungkan *Alpha Factor* untuk strategi *Algorithmic Trading*.

## Konten

1. [Cara kerja machine learning dari data](#how-machine-learning-from-data-works)
    * [Tantangan utama: Menemukan algoritma yang tepat untuk tugas yang diberikan](#the-key-challenge-finding-the-right-algorithm-for-the-given-task)
    * [Supervised Learning: mengajarkan tugas melalui contoh](#supervised-learning-teaching-a-task-by-example)
    * [Unsupervised learning: Menjelajahi data untuk mengidentifikasi pola yang berguna](#unsupervised-learning-exploring-data-to-identify-useful-patterns)
        - [Kasus penggunaan untuk strategi perdagangan: Dari manajemen risiko hingga pemrosesan teks](#use-cases-for-trading-strategies-from-risk-management-to-text-processing)
    * [Reinforcement learning: Belajar dengan melakukan, satu langkah demi satu langkah](#reinforcement-learning-learning-by-doing-one-step-at-a-time)
2. [Alur Kerja Machine Learning](#the-machine-learning-workflow)
    * [Contoh Kode: Alur kerja ML dengan K-nearest neighbors](#code-example-ml-workflow-with-k-nearest-neighbors)
3. [Membingkai masalah: sasaran & metrik](#frame-the-problem-goals--metrics)
4. [Mengumpulkan & menyiapkan data](#collect--prepare-the-data)
5. [Cara menjelajahi, mengekstrak, dan merekayasa fitur](#how-to-explore-extract-and-engineer-features)
    * [Contoh Kode: Informasi Bersama (Mutual Information)](#code-example-mutual-information)
6. [Memilih algoritma ML](#select-an-ml-algorithm)
7. [Mendesain dan menyetel model](#design-and-tune-the-model)
    * [Contoh Kode: Bias-Variance Trade-Off](#code-example-bias-variance-trade-off)
8. [Cara menggunakan validasi silang (cross-validation) untuk pemilihan model](#how-to-use-cross-validation-for-model-selection)
    * [Contoh Kode: Cara mengimplementasikan cross-validation di Python](#code-example-how-to-implement-cross-validation-in-python)
9. [Penyetelan parameter dengan scikit-learn](#parameter-tuning-with-scikit-learn)
    * [Contoh Kode: Kurva Pembelajaran dan Validasi dengan yellowbricks](#code-example-learning-and-validation-curves-with-yellowbricks)
    * [Contoh Kode: Penyetelan parameter menggunakan GridSearchCV dan pipeline](#code-example-parameter-tuning-using-gridsearchcv-and-pipeline)
10. [Tantangan dengan validasi silang di bidang keuangan](#challenges-with-cross-validation-in-finance)
    * [Purging, embargoing, dan combinatorial CV](#purging-embargoing-and-combinatorial-cv)

## Cara kerja machine learning dari data

Banyak definisi *ML* berkisar pada deteksi otomatis pola yang bermakna dalam data. Dua contoh utama meliputi:
- Pelopor AI Arthur Samuelson mendefinisikan *ML* pada tahun 1959 sebagai subbidang ilmu komputer yang memberi komputer kemampuan untuk belajar tanpa diprogram secara eksplisit.
- Tom Mitchell, salah satu pemimpin saat ini di bidang tersebut, menetapkan masalah pembelajaran yang terumuskan dengan baik secara lebih spesifik pada tahun 1998: program komputer belajar dari pengalaman sehubungan dengan suatu tugas dan ukuran kinerja apakah kinerja tugas tersebut meningkat seiring dengan pengalaman (Mitchell, 1997).

Pengalaman disajikan kepada algoritma dalam bentuk data pelatihan (*training data*). Perbedaan utama dengan upaya sebelumnya dalam membangun mesin yang memecahkan masalah adalah bahwa aturan yang digunakan algoritma untuk membuat keputusan dipelajari dari data sebagai lawan dari diprogram oleh manusia seperti yang terjadi, misalnya, untuk sistem pakar yang menonjol pada 1980-an.

Buku teks yang direkomendasikan yang mencakup berbagai algoritma dan aplikasi umum meliputi:
- [*An Introduction to Statistical Learning*](http://faculty.marshall.usc.edu/gareth-james/ISL/), James dkk (2013)
- [*The Elements of Statistical Learning: Data Mining, Inference, and Prediction*](https://web.stanford.edu/~hastie/ElemStatLearn/), Hastie, Tibshirani, dan Friedman (2009)
- [*Pattern Recognition and Machine Learning*](https://www.microsoft.com/en-us/research/uploads/prod/2006/01/Bishop-Pattern-Recognition-and-Machine-Learning-2006.pdf), Bishop (2006)
- [*Machine Learning*](http://www.cs.cmu.edu/~tom/mlbook.html), Mitchell (1997).

### Tantangan utama: Menemukan algoritma yang tepat untuk tugas yang diberikan

Tantangan utama pembelajaran otomatis adalah mengidentifikasi pola dalam data pelatihan yang bermakna saat menggeneralisasi pembelajaran model ke data baru. Ada sejumlah besar pola potensial yang dapat diidentifikasi oleh model, sementara data pelatihan hanya merupakan sampel dari kumpulan fenomena yang lebih besar yang mungkin ditemui algoritma saat melakukan tugas di masa depan.

### Supervised Learning: mengajarkan tugas melalui contoh

*Supervised Learning* adalah jenis *ML* yang paling umum digunakan. Kami akan mendedikasikan sebagian besar bab dalam buku ini untuk aplikasi dalam kategori ini. Istilah diawasi (*supervised*) menyiratkan adanya variabel hasil yang memandu proses pembelajaran—yaitu, variabel tersebut mengajarkan algoritma solusi yang benar untuk tugas yang ada. *Supervised Learning* bertujuan untuk menangkap hubungan fungsional input-output dari sampel individu yang mencerminkan hubungan ini dan untuk menerapkan pembelajarannya dengan membuat pernyataan yang valid tentang data baru.

### Unsupervised learning: Menjelajahi data untuk mengidentifikasi pola yang berguna

Saat memecahkan masalah pembelajaran tidak diawasi (*unsupervised learning*), kita hanya mengamati fitur dan tidak memiliki pengukuran hasilnya. Alih-alih memprediksi hasil masa depan atau menyimpulkan hubungan antar variabel, algoritma tidak diawasi bertujuan untuk mengidentifikasi struktur dalam input yang memungkinkan representasi baru dari informasi yang terkandung dalam data.

#### Kasus penggunaan untuk strategi perdagangan: Dari manajemen risiko hingga pemrosesan teks
Ada banyak kasus penggunaan trading untuk pembelajaran tidak diawasi yang akan kita bahas di bab-bab selanjutnya:
- Mengelompokkan sekuritas dengan karakteristik risiko dan imbal hasil yang serupa (lihat [paritas risiko hierarkis di Bab 13](../13_unsupervised_learning/04_hierarchical_risk_parity)).
- Menemukan sejumlah kecil faktor risiko yang mendorong kinerja sejumlah besar sekuritas menggunakan analisis komponen utama (*principal component analysis*) atau *autoencoders* ([Bab 20](../20_autoencoders_for_conditional_risk_factors)).
- Mengidentifikasi topik laten dalam sekumpulan dokumen (misalnya, transkrip panggilan laba) yang mencakup aspek terpenting dari dokumen tersebut ([Bab 15](../15_topic_modeling)).

### Reinforcement learning: Belajar dengan melakukan, satu langkah demi satu langkah

*Reinforcement learning* (RL) adalah jenis ketiga dari *ML*. Ini berpusat pada agen yang perlu memilih tindakan pada setiap langkah waktu berdasarkan informasi yang disediakan oleh lingkungan. Agen tersebut bisa berupa mobil yang mengemudi sendiri, program yang memainkan permainan papan atau video game, atau strategi perdagangan yang beroperasi di pasar sekuritas tertentu.

Anda dapat menemukan pengenalan yang sangat baik di [Sutton dan Barto](http://www.incompleteideas.net/book/the-book-2nd.html), 2018.

## Alur Kerja Machine Learning

Mengembangkan solusi *ML* memerlukan pendekatan sistematis untuk memaksimalkan peluang keberhasilan sambil berjalan secara efisien. Penting juga untuk membuat prosesnya transparan dan dapat direplikasi untuk memfasilitasi kolaborasi, pemeliharaan, dan penyempurnaan selanjutnya.

Prosesnya bersifat iteratif secara keseluruhan, dan upaya pada berbagai tahap akan bervariasi sesuai dengan proyeknya. Namun demikian, proses ini umumnya mencakup langkah-langkah berikut:

1. Bingkai masalah, identifikasi metrik target, dan tentukan keberhasilan.
2. Cari, bersihkan, dan validasi data.
3. Pahami data Anda dan hasilkan fitur-fitur informatif.
4. Pilih satu atau lebih algoritma *Machine Learning* yang sesuai dengan data Anda.
5. Latih, uji, dan selaraskan model Anda.
6. Gunakan model Anda untuk memecahkan masalah asli.

### Contoh Kode: Alur kerja ML dengan K-nearest neighbors

Notebook [*machine_learning_workflow*](01_machine_learning_workflow.ipynb) berisi beberapa contoh yang mengilustrasikan alur kerja *Machine Learning* menggunakan kumpulan data sederhana harga rumah.

- Dokumentasi [sklearn](http://scikit-learn.org/stable/documentation.html)
- K-nearest neighbors [tutorial](https://www.datacamp.com/community/tutorials/k-nearest-neighbor-classification-scikit-learn) and [visualisasi](http://vision.stanford.edu/teaching/cs231n-demos/knn/)

## Membingkai masalah: sasaran & metrik

Titik awal untuk setiap latihan *Machine Learning* adalah kasus penggunaan akhir yang ingin dituju. Kadang-kadang, tujuannya adalah inferensi statistik untuk mengidentifikasi hubungan antar variabel atau bahkan hubungan kausal. Namun, yang paling sering, tujuannya adalah prediksi langsung dari hasil untuk menghasilkan sinyal perdagangan.

## Mengumpulkan & menyiapkan data

Kami membahas pencarian data pasar dan fundamental di [Bab 2](../02_market_and_fundamental_data), dan untuk data alternatif di [Bab 3](../03_alternative_data). Kami akan terus bekerja dengan berbagai contoh sumber-sumber ini saat kami mengilustrasikan penerapan berbagai model di bab-bab selanjutnya.

## Cara menjelajahi, mengekstrak, dan merekayasa fitur

Memahami distribusi variabel individu dan hubungan di antara hasil dan fitur adalah dasar untuk memilih algoritma yang sesuai. Ini biasanya dimulai dengan visualisasi seperti plot sebar (*scatter plots*), seperti yang diilustrasikan dalam notebook pendamping (dan ditunjukkan pada gambar berikut), tetapi juga mencakup evaluasi numerik mulai dari metrik linear, seperti korelasi, hingga statistik non-linear, seperti koefisien korelasi peringkat Spearman yang kita temui saat memperkenalkan *Information Coefficient*. Ini juga mencakup ukuran teori informasi, seperti informasi bersama (*mutual information*).

### Contoh Kode: Informasi Bersama (Mutual Information)

Notebook [*mutual_information*](02_mutual_information.ipynb) menerapkan teori informasi pada data keuangan yang kita buat dalam notebook [*feature_engineering*](../04_alpha_factor_research/00_data/feature_engineering.ipynb), di bab [*Alpha Factors – Research and Evaluation*](../04_alpha_factor_research).

## Memilih algoritma ML

Sisa dari buku ini akan memperkenalkan beberapa keluarga model, mulai dari model linear, yang membuat asumsi yang cukup kuat tentang sifat hubungan fungsional antara variabel input dan output, hingga jaringan saraf dalam (*deep neural networks*), yang membuat sangat sedikit asumsi.

## Mendesain dan menyetel model

Proses *ML* mencakup langkah-langkah untuk mendiagnosis dan mengelola kompleksitas model berdasarkan estimasi kesalahan generalisasi model. Estimasi yang tidak bias memerlukan prosedur yang sehat dan efisien secara statistik, serta metrik kesalahan yang selaras dengan jenis variabel output, yang juga menentukan apakah kita berurusan dengan masalah regresi, klasifikasi, atau peringkat.

### Contoh Kode: Bias-Variance Trade-Off

Kesalahan yang dibuat model *ML* saat memprediksi hasil untuk data input baru dapat dipecah menjadi bagian yang dapat dikurangi (*reducible*) dan tidak dapat dikurangi (*irreducible*). Bagian yang tidak dapat dikurangi disebabkan oleh variasi acak (*noise*) dalam data yang tidak terukur, seperti variabel relevan yang hilang atau variasi alami.

Notebook [*bias_variance*](03_bias_variance.ipynb) mendemonstrasikan *Overfitting* dengan mendekati fungsi kosinus menggunakan polinomial yang semakin kompleks dan mengukur kesalahan dalam sampel. Notebook ini mengambil 10 sampel acak dengan beberapa tambahan *noise* (n = 30) untuk mempelajari polinomial dengan berbagai kompleksitas. Setiap kali, model memprediksi titik data baru dan kami menangkap kesalahan kuadrat rata-rata (*mean-squared error*) untuk prediksi ini, serta deviasi standar dari kesalahan ini. Notebook tersebut dilanjutkan untuk mengilustrasikan dampak *Overfitting* versus *Underfitting* dengan mencoba mempelajari pendekatan deret Taylor dari fungsi kosinus derajat sembilan dengan beberapa tambahan *noise*. Dalam diagram berikut, kami mengambil sampel acak dari fungsi yang sebenarnya dan menyesuaikan polinomial yang *underfit*, *overfit*, dan memberikan tingkat fleksibilitas yang kira-kira benar.

## Cara menggunakan validasi silang (cross-validation) untuk pemilihan model

Ketika beberapa model kandidat (yaitu, algoritma) tersedia untuk kasus penggunaan Anda, tindakan memilih salah satu dari mereka disebut masalah pemilihan model. Pemilihan model bertujuan untuk mengidentifikasi model yang akan menghasilkan kesalahan prediksi terendah mendapati data baru.

### Contoh Kode: Cara mengimplementasikan cross-validation di Python

Skrip [*cross_validation*](04_cross_validation.py) mengilustrasikan berbagai opsi untuk membagi data menjadi set pelatihan dan pengujian dengan menunjukkan bagaimana indeks dari kumpulan data tiruan dengan sepuluh observasi ditetapkan ke set pelatihan dan pengujian.

## Penyetelan parameter dengan scikit-learn

Pemilihan model biasanya melibatkan validasi silang berulang dari kinerja luar sampel model menggunakan algoritma yang berbeda (seperti regresi linear dan *Random Forest*) atau konfigurasi yang berbeda. Konfigurasi yang berbeda dapat melibatkan perubahan pada hiperparameter atau penyertaan atau pengecualian variabel yang berbeda.

### Contoh Kode: Kurva Pembelajaran dan Validasi dengan yellowbricks

Notebook [*machine_learning_workflow*](01_machine_learning_workflow.ipynb) mendemonstrasikan penggunaan teknik pemilihan model.

- Dokumentasi visualisasi Machine Learning [Yellowbrick](http://www.scikit-yb.org/en/latest/)

### Contoh Kode: Penyetelan parameter menggunakan GridSearchCV dan pipeline

Karena penyetelan hiperparameter adalah bahan utama dari alur kerja *Machine Learning*, ada alat untuk mengotomatiskan proses ini. Pustaka sklearn menyertakan antarmuka `GridSearchCV` yang memvalidasi silang semua kombinasi parameter secara paralel, menangkap hasilnya, dan secara otomatis melatih model menggunakan pengaturan parameter yang berkinerja terbaik selama validasi silang pada seluruh kumpulan data.

Dalam praktiknya, set pelatihan dan validasi sering kali memerlukan beberapa pemrosesan sebelum validasi silang. Scikit-learn menawarkan `Pipeline` untuk juga mengotomatiskan langkah pemrosesan fitur yang diperlukan dalam penyetelan hiperparameter otomatis yang difasilitasi oleh `GridSearchCV`.

Contoh implementasi dalam notebook `machine_learning_workflow.ipynb` yang disertakan untuk melihat alat-alat ini beraksi.

Notebook [*machine_learning_workflow*](01_machine_learning_workflow.ipynb) juga mendemonstrasikan penggunaan alat-alat ini.

## Tantangan dengan validasi silang di bidang keuangan

Asumsi utama untuk metode validasi silang yang dibahas sejauh ini adalah distribusi independen dan identik (iid) dari sampel yang tersedia untuk pelatihan.
Untuk data keuangan, hal ini seringkali tidak terjadi. Sebaliknya, data keuangan tidak terdistribusi secara independen maupun identik karena korelasi serial dan deviasi standar yang bervariasi waktu, yang juga dikenal sebagai heteroskedastisitas.

### Purging, embargoing, dan combinatorial CV

Untuk data keuangan, label seringkali diturunkan dari titik data yang tumpang tindih karena imbal hasil dihitung dari harga dalam beberapa periode. Dalam konteks strategi perdagangan, hasil prediksi model, yang mungkin menyiratkan pengambilan posisi dalam suatu aset, mungkin hanya diketahui kemudian, ketika keputusan ini dievaluasi—misalnya, ketika posisi ditutup.

Risiko yang dihasilkan termasuk bocornya informasi dari set pengujian ke dalam set pelatihan, kemungkinan besar mengarah pada kinerja yang meningkat secara artifisial yang perlu diatasi dengan memastikan bahwa semua data adalah data titik waktu (*point-in-time*)—yaitu, benar-benar tersedia dan diketahui pada saat digunakan sebagai input untuk model. Beberapa metode telah diusulkan oleh Marcos Lopez de Prado dalam [*Advances in Financial Machine Learning*](https://www.amazon.com/Advances-Financial-Machine-Learning-Marcos/dp/1119482089) untuk mengatasi tantangan data keuangan ini untuk validasi silang:

- Purging: Hilangkan titik data pelatihan di mana evaluasi terjadi setelah prediksi titik data titik waktu dalam set validasi untuk menghindari bias tinjauan ke masa depan.
- Embargoing: Lebih lanjut hilangkan sampel pelatihan yang mengikuti periode pengujian.
