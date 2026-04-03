# Machine Learning for Trading: Dari Ide ke Eksekusi

*Algorithmic Trading* mengandalkan program komputer yang mengeksekusi algoritma untuk mengotomatiskan sebagian atau seluruh elemen strategi perdagangan. **Algoritma** adalah urutan langkah atau aturan yang dirancang untuk mencapai suatu tujuan. Algoritma dapat mengambil banyak bentuk dan memfasilitasi optimasi di seluruh proses investasi, mulai dari pembuatan ide hingga alokasi aset, eksekusi perdagangan, dan manajemen risiko.

***Machine Learning*** (*ML*) melibatkan algoritma yang mempelajari aturan atau pola dari data untuk mencapai tujuan seperti meminimalkan kesalahan prediksi. Contoh-contoh dalam buku ini akan mengilustrasikan bagaimana algoritma *ML* dapat mengekstraksi informasi dari data untuk mendukung atau mengotomatiskan aktivitas investasi utama. Aktivitas ini termasuk mengamati pasar dan menganalisis data untuk membentuk ekspektasi tentang masa depan dan memutuskan penempatan pesanan beli atau jual, serta mengelola portofolio yang dihasilkan untuk menghasilkan imbal hasil yang menarik relatif terhadap risikonya.

Pada akhirnya, tujuan dari manajemen investasi aktif adalah untuk menghasilkan *alpha*, yang didefinisikan sebagai imbal hasil portofolio yang melebihi tolok ukur (*benchmark*) yang digunakan untuk evaluasi. **Hukum dasar manajemen aktif** menyatakan bahwa kunci untuk menghasilkan *alpha* adalah memiliki prakiraan imbal hasil yang akurat dikombinasikan dengan kemampuan untuk bertindak berdasarkan prakiraan tersebut (Grinold 1989; Grinold dan Kahn 2000).

Hukum tersebut mendefinisikan ***Information Ratio*** (*IR*) untuk mengekspresikan nilai manajemen aktif sebagai rasio perbedaan imbal hasil antara portofolio dan tolok ukur terhadap volatilitas imbal hasil tersebut. Lebih lanjut, hukum tersebut memperkirakan *IR* sebagai produk dari:
- ***Information Coefficient*** (*IC*), yang mengukur kualitas prakiraan sebagai korelasi peringkat mereka dengan hasil akhirnya.
- Akar kuadrat dari ***breadth of a strategy*** yang dinyatakan sebagai jumlah taruhan independen pada prakiraan tersebut.

Persaingan investor canggih di pasar keuangan menyiratkan bahwa membuat prediksi yang tepat untuk menghasilkan *alpha* memerlukan informasi yang unggul, baik melalui akses ke data yang lebih baik, kemampuan yang lebih unggul untuk memprosesnya, atau keduanya. Di sinilah *ML* berperan: aplikasi **ML for Trading (ML4T)** biasanya bertujuan untuk menggunakan berbagai data yang mendiversifikasi dengan lebih efisien untuk menghasilkan prakiraan yang lebih baik dan lebih dapat ditindaklanjuti, sehingga meningkatkan kualitas keputusan dan hasil investasi.

Secara historis, *Algorithmic Trading* dlu didefinisikan secara lebih sempit sebagai otomatisasi eksekusi perdagangan untuk meminimalkan biaya yang ditawarkan oleh sisi jual (*sell-side*). Buku ini mengambil perspektif yang lebih komprehensif karena penggunaan algoritma secara umum dan *ML* secara khusus telah berdampak pada rentang aktivitas yang lebih luas mulai dari menghasilkan ide dan mengekstraksi sinyal dari data hingga alokasi aset, penentuan ukuran posisi (*position-sizing*), serta pengujian dan evaluasi strategi.

Bab ini membahas tren industri yang telah menyebabkan munculnya *ML* sebagai sumber keunggulan kompetitif dalam industri investasi. Kami juga akan melihat di mana posisi *ML* dalam proses investasi untuk memungkinkan strategi *Algorithmic Trading*.

## Konten

1. [Kebangkitan ML dalam industri investasi](#kebangkitan-ml-dalam-industri-investasi)
    * [Dari perdagangan elektronik ke high-frequency trading](#dari-perdagangan-elektronik-ke-high-frequency-trading)
    * [Factor investing dan dana smart beta](#factor-investing-dan-dana-smart-beta)
    * [Pionir algoritmik mengungguli manusia](#pionir-algoritmik-mengungguli-manusia)
        - [Dana berbasis ML menarik $1 triliun AUM](#dana-berbasis-ml-menarik-1-triliun-aum)
        - [Munculnya dana quantamental](#munculnya-dana-quantamental)
    * [ML dan data alternatif](#ml-dan-data-alternatif)
2. [Mendesain dan mengeksekusi strategi berbasis ML](#mendesain-dan-mengeksekusi-strategi-berbasis-ml)
    * [Mencari sumber dan mengelola data](#mencari-sumber-dan-mengelola-data)
    * [Dari riset alpha factor ke manajemen portofolio](#dari-riset-alpha-factor-ke-manajemen-portofolio)
    * [Backtesting strategi](#backtesting-strategi)
3. [ML for trading dalam praktik: strategi dan kasus penggunaan](#ml-for-trading-dalam-praktik-strategi-dan-kasus-penggunaan)
    * [Evolusi strategi algoritmik](#evolusi-strategi-algoritmik)
    * [Kasus penggunaan ML untuk trading](#kasus-penggunaan-ml-untuk-trading)
        - [Data mining untuk ekstraksi fitur dan wawasan](#data-mining-untuk-ekstraksi-fitur-dan-wawasan)
        - [Supervised learning untuk pembuatan dan agregasi alpha factor](#supervised-learning-untuk-pembuatan-dan-agregasi-alpha-factor)
        - [Alokasi aset](#alokasi-aset)
        - [Menguji ide perdagangan](#menguji-ide-perdagangan)
        - [Reinforcement learning](#reinforcement-learning)
4. [Sumber Daya & Referensi](#sumber-daya--referensi)
    * [Penelitian Akademik](#penelitian-akademik)
    * [Berita Industri](#berita-industri)
    * [Buku](#buku)
        - [Machine Learning](#machine-learning)
    * [Kursus](#kursus)
    * [Kompetisi ML & Trading](#kompetisi-ml--trading)
    * [Pustaka Python](#pustaka-python)

## Kebangkitan ML dalam industri investasi

Industri investasi telah berkembang pesat selama beberapa dekade terakhir dan terus berlanjut di tengah persaingan yang meningkat, kemajuan teknologi, dan lingkungan ekonomi yang menantang. Bagian ini meninjau tren utama yang telah membentuk lingkungan investasi secara keseluruhan dan konteks untuk *Algorithmic Trading* serta penggunaan *ML* secara lebih spesifik.

Tren yang telah mendorong *Algorithmic Trading* dan *ML* ke posisi terkemuka saat ini meliputi:
- Perubahan dalam mikrostruktur pasar, seperti penyebaran perdagangan elektronik dan integrasi pasar lintas kelas aset dan geografi.
- Pengembangan strategi investasi yang dibingkai dalam bentuk paparan faktor risiko (*risk-factor exposure*), sebagai kebalikan dari kelas aset.
- Revolusi dalam kekuatan komputasi, pembuatan dan manajemen data, serta metode statistik, termasuk terobosan dalam *Deep Learning*.
- Performa unggul dari para pionir dalam *Algorithmic Trading* relatif terhadap investor manusia yang menggunakan diskresi.

Selain itu, krisis keuangan tahun 2001 dan 2008 telah memengaruhi cara investor melakukan diversifikasi dan manajemen risiko. Salah satu hasilnya adalah munculnya instrumen investasi pasif biaya rendah dalam bentuk *Exchange-Traded Funds* (*ETFs*). Di tengah imbal hasil rendah dan volatilitas rendah setelah krisis 2008 yang memicu pembelian aset skala besar oleh bank sentral terkemuka, investor yang sadar biaya mengalihkan lebih dari $3,5 triliun dari reksa dana yang dikelola secara aktif ke *ETFs* yang dikelola secara pasif.

Tekanan persaingan juga tercermin dalam biaya *hedge fund* yang lebih rendah, turun dari biaya manajemen tahunan tradisional sebesar 2 persen dan bagi hasil keuntungan 20 persen menjadi rata-rata masing-masing 1,48 persen dan 17,4 persen pada tahun 2017.

### Dari perdagangan elektronik ke high-frequency trading

Perdagangan elektronik telah maju secara dramatis dalam hal kemampuan, volume, cakupan kelas aset, dan geografi sejak jaringan mulai merutekan harga ke terminal komputer pada tahun 1960-an.

- [Dark Pool Trading & Finance](https://www.cfainstitute.org/en/advocacy/issues/dark-pools), CFA Institute
- [Dark Pools in Equity Trading: Policy Concerns and Recent Developments](https://crsreports.congress.gov/product/pdf/R/R43739), Congressional Research Service, 2014
- [High Frequency Trading: Overview of Recent Developments](https://fas.org/sgp/crs/misc/R44443.pdf), Congressional Research Service, 2016

### Factor investing dan dana smart beta

Imbal hasil yang diberikan oleh suatu aset adalah fungsi dari ketidakpastian atau risiko yang terkait dengan investasi keuangan tersebut. Investasi saham menyiratkan, misalnya, menanggung risiko bisnis perusahaan, dan investasi obligasi menyiratkan menanggung risiko gagal bayar (*default*).

Sejauh karakteristik risiko tertentu memprediksi imbal hasil, mengidentifikasi dan memprakirakan perilaku faktor risiko ini menjadi fokus utama saat merancang strategi investasi. Hal ini menghasilkan sinyal perdagangan yang berharga dan merupakan kunci untuk hasil manajemen aktif yang unggul. Pemahaman industri tentang faktor risiko telah berkembang sangat pesat seiring waktu dan telah berdampak pada bagaimana *ML* digunakan untuk *Algorithmic Trading*.

Faktor-faktor yang menjelaskan imbal hasil di atas dan melampaui CAPM dimasukkan ke dalam gaya investasi yang memiringkan portofolio untuk mendukung satu atau lebih faktor, dan aset mulai bermigrasi ke portofolio berbasis faktor. Krisis keuangan 2008 menggarisbawahi bagaimana label kelas aset bisa sangat menyesatkan dan menciptakan rasa diversifikasi palsu ketika investor tidak melihat risiko faktor yang mendasarinya, karena kelas aset jatuh bersama-sama.

Selama beberapa dekade terakhir, investasi faktor kuantitatif telah berkembang dari pendekatan sederhana berdasarkan dua atau tiga gaya menjadi produk *smart* atau *exotic beta* multifaktor. Dana *smart beta* telah melampaui $1 triliun *AUM* pada tahun 2017, memberikan bukti atas popularitas strategi investasi hibrida yang menggabungkan manajemen aktif dan pasif. Dana *smart beta* mengambil strategi pasif tetapi memodifikasinya sesuai dengan satu atau lebih faktor, seperti saham yang lebih murah atau menyaringnya menurut pembayaran dividen, untuk menghasilkan imbal hasil yang lebih baik. Pertumbuhan ini bertepatan dengan meningkatnya kritik terhadap biaya tinggi yang dibebankan oleh manajer aktif tradisional serta pengawasan yang lebih ketat terhadap performa mereka.

Penemuan yang berkelanjutan dan prakiraan yang sukses dari faktor risiko yang, baik secara individu maupun dalam kombinasi dengan faktor risiko lainnya, secara signifikan berdampak pada imbal hasil aset masa depan lintas kelas aset adalah pendorong utama lonjakan *ML* dalam industri investasi dan akan menjadi tema utama di seluruh buku ini.

### Pionir algoritmik mengungguli manusia

Rekam jejak dan pertumbuhan *Assets Under Management* (*AUM*) dari perusahaan-perusahaan yang mempelopori *Algorithmic Trading* telah memainkan peran kunci dalam menghasilkan minat investor dan upaya industri selanjutnya untuk mereplikasi kesuksesan mereka.

Strategi sistematis yang sebagian besar atau eksklusif mengandalkan pengambilan keputusan algoritmik paling terkenal diperkenalkan oleh matematikawan James Simons yang mendirikan Renaissance Technologies pada tahun 1982 dan membangunnya menjadi perusahaan kuantitatif terkemuka. Medallion Fund yang rahasia, yang tertutup bagi orang luar, telah menghasilkan estimasi imbal hasil tahunan sebesar 35% sejak 1982.

DE Shaw, Citadel, dan Two Sigma, tiga dari *hedge fund* kuantitatif paling menonjol yang menggunakan strategi sistematis berbasis algoritma, naik ke posisi 20 besar performa sepanjang masa untuk pertama kalinya pada tahun 2017 dalam hal total dolar yang dihasilkan untuk investor, setelah biaya, dan sejak didirikan.

#### Dana berbasis ML menarik $1 triliun AUM

Morgan Stanley memperkirakan pada tahun 2017 bahwa strategi algoritmik telah tumbuh sebesar 15% per tahun selama enam tahun terakhir dan mengendalikan sekitar $1,5 triliun di antara *hedge fund*, reksa dana, dan *ETFs* *smart beta*. Laporan lain menunjukkan industri *hedge fund* kuantitatif akan segera melampaui $1 triliun *AUM*, hampir menggandakan ukurannya sejak 2010 di tengah arus keluar dari *hedge fund* tradisional. Sebaliknya, total modal industri *hedge fund* mencapai $3,21 triliun menurut laporan riset *Hedge Fund* global terbaru.

- [Global Algorithmic Trading Market to Surpass US$ 21,685.53 Million by 2026](https://www.bloomberg.com/press-releases/2019-02-05/global-algorithmic-trading-market-to-surpass-us-21-685-53-million-by-2026)
- [The stockmarket is now run by computers, algorithms and passive managers](https://www.economist.com/briefing/2019/10/05/the-stockmarket-is-now-run-by-computers-algorithms-and-passive-managers), Economist, 5 Okt 2019

#### Munculnya dana quantamental

Dua pendekatan berbeda telah berkembang dalam manajemen investasi aktif: investasi sistematis (atau kuantitas) dan diskresi. Pendekatan sistematis mengandalkan algoritma untuk pendekatan yang dapat diulang dan didorong oleh data untuk mengidentifikasi peluang investasi di banyak sekuritas; sebaliknya, pendekatan diskresi melibatkan analisis mendalam terhadap sejumlah kecil sekuritas. Kedua pendekatan ini menjadi lebih mirip karena manajer fundamental mengambil lebih banyak pendekatan yang didorong oleh ilmu data (*data science*).

Bahkan trader fundamental sekarang mempersenjatai diri dengan teknik kuantitatif, menyumbang $55 miliar dari aset sistematis, menurut Barclays. Agnostik terhadap perusahaan tertentu, dana kuantitatif memperdagangkan pola dan dinamika di seluruh cakupan sekuritas yang luas. *Quant* sekarang menyumbang sekitar 17% dari total aset *hedge fund*, data yang dikumpulkan oleh Barclays menunjukkan.

### ML dan data alternatif

*Hedge fund* telah lama mencari *alpha* melalui keunggulan informasi dan kemampuan untuk mengungkap sinyal baru yang tidak berkorelasi. Secara historis, ini mencakup hal-hal seperti survei kepemilikan terhadap pembeli, atau pemilih menjelang pemilihan atau referendum. Terkadang, penggunaan orang dalam perusahaan, dokter, dan jaringan ahli untuk memperluas pengetahuan tentang tren industri atau perusahaan melanggar garis hukum: serangkaian penuntutan terhadap trader, manajer portofolio, dan analis karena menggunakan informasi orang dalam setelah tahun 2010 telah mengguncang industri ini.

Sebaliknya, keunggulan informasi dari mengeksploitasi sumber data konvensional dan alternatif menggunakan *ML* tidak terkait dengan jaringan ahli dan industri atau akses ke manajemen perusahaan, melainkan kemampuan untuk mengumpulkan data dalam jumlah besar dan menganalisisnya secara waktu nyata (*real-time*).

Tiga tren telah merevolusi penggunaan data dalam strategi *Algorithmic Trading* dan dapat lebih menggeser industri investasi dari gaya diskresi ke kuantitatif:
- Peningkatan eksponensial dalam jumlah data digital.
- Peningkatan kekuatan komputasi dan kapasitas penyimpanan data dengan biaya lebih rendah.
- Kemajuan dalam metode *ML* untuk menganalisis kumpulan data yang kompleks.

- [Can We Predict the Financial Markets Based on Google's Search Queries?](https://onlinelibrary.wiley.com/doi/abs/10.1002/for.2446), Perlin, dkk, 2016, Journal of Forecasting

## Mendesain dan mengeksekusi strategi berbasis ML

*ML* dapat memberikan nilai tambah pada berbagai langkah dalam siklus hidup strategi trading, dan mengandalkan infrastruktur serta sumber daya data utama. Oleh karena itu, buku ini bertujuan untuk membahas bagaimana teknik *ML* masuk ke dalam proses yang lebih luas dalam merancang, mengeksekusi, dan mengevaluasi strategi.

Strategi *Algorithmic Trading* digerakkan oleh kombinasi *Alpha Factor* yang mengubah satu atau beberapa sumber data menjadi sinyal yang pada gilirannya memprediksi imbal hasil aset di masa depan dan memicu pesanan beli atau jual. Bab 2, Data Pasar dan Fundamental dan Bab 3, Data Alternatif untuk Keuangan membahas pencarian sumber dan manajemen data, bahan mentah dan pendorong tunggal paling penting dari strategi trading yang sukses.

[Bab 4, Riset Alpha Factor](../04_alpha_factor_research) menguraikan proses yang secara metodologis sehat untuk mengelola risiko penemuan palsu yang meningkat seiring dengan jumlah data. [Bab 5, Evaluasi Strategi](../05_strategy_evaluation) menyediakan konteks untuk eksekusi dan pengukuran performa strategi trading.

Sub-bagian berikut menguraikan langkah-langkah ini, yang akan kita bahas secara mendalam di seluruh buku ini.

### Mencari sumber dan mengelola data

Evolusi drastis ketersediaan data dalam hal volume, variasi, dan kecepatan adalah pelengkap utama bagi penerapan *ML* pada trading, yang pada gilirannya telah mendorong pengeluaran industri untuk akuisisi sumber data baru. Namun, pasokan data yang berkembang pesat memerlukan pemilihan dan manajemen yang cermat untuk mengungkap potensi nilainya, termasuk langkah-langkah berikut:

1. Mengidentifikasi dan mengevaluasi sumber data pasar, fundamental, dan alternatif yang mengandung sinyal *alpha* yang tidak meluruh terlalu cepat.
2. Menerapkan atau mengakses infrastruktur data berbasis *cloud* yang dapat diskalakan dan alat bantu analitik seperti Hadoop atau Spark untuk memfasilitasi akses data yang cepat dan fleksibel.
3. Mengelola dan mengkurasi data secara cermat untuk menghindari *look-ahead bias* dengan menyesuaikannya ke frekuensi yang diinginkan berdasarkan titik waktu (*point-in-time*). Ini berarti data harus mencerminkan hanya informasi yang tersedia dan diketahui pada saat tertentu. Algoritma *ML* yang dilatih pada data historis yang terdistorsi hampir pasti akan gagal selama perdagangan langsung.

Kita akan membahas aspek-aspek ini dalam rincian praktis di Bab 2, Data Pasar dan Fundamental: Sumber dan Teknik, serta Bab 3, Data Alternatif untuk Keuangan: Kategori dan Kasus Penggunaan.

### Dari riset alpha factor ke manajemen portofolio

*Alpha Factor* dirancang untuk mengekstrak sinyal dari data guna memprediksi imbal hasil aset untuk semesta investasi tertentu selama cakrawala perdagangan. Sebuah faktor mengambil satu nilai untuk setiap aset saat dievaluasi, tetapi dapat menggabungkan satu atau beberapa variabel input. Prosesnya melibatkan langkah-langkah yang diuraikan dalam gambar berikut:

Fase Riset dari alur kerja strategi trading mencakup desain, evaluasi, dan kombinasi *Alpha Factor*. *ML* memainkan peran besar dalam proses ini karena kompleksitas faktor telah meningkat seiring investor bereaksi terhadap peluruhan sinyal dari faktor yang lebih sederhana dan data yang jauh lebih kaya yang tersedia saat ini.

*Alpha Factor* memancarkan sinyal masuk dan keluar yang mengarah pada pesanan beli atau jual, dan eksekusi pesanan menghasilkan kepemilikan portofolio. Profil risiko dari posisi individu berinteraksi untuk menciptakan profil risiko portofolio tertentu. Manajemen portofolio melibatkan optimasi bobot posisi untuk mencapai risiko dan imbal hasil portofolio yang diinginkan serta profil yang selaras dengan tujuan investasi secara keseluruhan. Proses ini sangat dinamis untuk memasukkan data pasar yang terus berkembang.

### Backtesting strategi

Penggabungan ide investasi ke dalam strategi algoritmik memerlukan pengujian ekstensif dengan pendekatan ilmiah yang mencoba menolak ide tersebut berdasarkan performanya dalam skenario pasar *out-of-sample* alternatif. Pengujian mungkin melibatkan data simulasi untuk menangkap skenario yang dianggap mungkin tetapi tidak tercermin dalam data historis.

## ML for trading dalam praktik: strategi dan kasus penggunaan

Dalam praktiknya, kita menerapkan *ML* pada trading dalam konteks strategi khusus untuk memenuhi tujuan bisnis tertentu. Dalam bagian ini, kita menjelaskan secara singkat bagaimana strategi trading telah berevolusi dan mendiversifikasi, serta menguraikan contoh dunia nyata dari aplikasi *ML*, menyoroti bagaimana kaitannya dengan konten yang dibahas dalam buku ini.

### Evolusi strategi algoritmik

Strategi kuantitatif telah berevolusi dan menjadi lebih canggih dalam tiga gelombang:

1. Pada tahun 1980-an dan 1990-an, sinyal sering muncul dari penelitian akademik dan menggunakan input tunggal atau sangat sedikit yang diturunkan dari data pasar dan fundamental. AQR, salah satu *hedge fund* kuantitatif terbesar saat ini, didirikan pada tahun 1998 untuk menerapkan strategi tersebut dalam skala besar. Sinyal-sinyal ini sekarang sebagian besar telah dikomoditaskan dan tersedia sebagai *ETF*, seperti strategi *mean-reversion* dasar.
2. Pada tahun 2000-an, investasi berbasis faktor menjamur berdasarkan karya pionir Eugene Fama dan Kenneth French serta yang lainnya. Dana menggunakan algoritma untuk mengidentifikasi aset yang terpapar faktor risiko seperti nilai (*value*) atau momentum untuk mencari peluang arbitrase. Penarikan dana selama masa awal krisis keuangan memicu *quant quake* pada Agustus 2007 yang menjalar melalui industri dana berbasis faktor. Strategi ini sekarang juga tersedia sebagai dana *smart beta* *long-only* yang memiringkan portofolio menurut kumpulan faktor risiko tertentu.
3. Era ketiga didorong oleh investasi dalam kemampuan *ML* dan data alternatif untuk menghasilkan sinyal yang menguntungkan bagi strategi trading yang dapat diulang. Peluruhan faktor (*factor decay*) adalah tantangan besar: kelebihan imbal hasil dari anomali baru telah terbukti turun seperempat dari penemuan hingga publikasi, dan lebih dari 50 persen setelah publikasi karena persaingan dan kepadatan (*crowding*).

Hari ini, trader mengejar berbagai tujuan berbeda saat menggunakan algoritma untuk mengeksekusi aturan:
- Algoritma eksekusi perdagangan yang bertujuan untuk mencapai harga yang menguntungkan.
- Perdagangan jangka pendek yang bertujuan untuk mendapatkan keuntungan dari pergerakan harga kecil, misalnya karena arbitrase.
- Strategi perilaku yang bertujuan untuk mengantisipasi perilaku peserta pasar lainnya.
- Strategi trading berdasarkan prediksi harga dan imbal hasil absolut serta relatif.

### Kasus penggunaan ML untuk trading

*ML* mengekstrak sinyal dari berbagai data pasar, fundamental, dan alternatif, serta dapat diterapkan di semua langkah proses strategi *Algorithmic Trading*. Aplikasi utama meliputi:
- *Data mining* untuk mengidentifikasi pola, mengekstrak fitur, dan menghasilkan wawasan.
- *Supervised Learning* untuk menghasilkan faktor risiko atau *alphas* dan menciptakan ide perdagangan.
- Agregasi sinyal individu ke dalam sebuah strategi.
- Alokasi aset sesuai profil risiko yang dipelajari oleh suatu algoritma.
- Pengujian dan evaluasi strategi, termasuk melalui penggunaan data sintetis.
- Penyempurnaan strategi yang interaktif dan otomatis menggunakan *Reinforcement Learning*.

Kami secara singkat menyoroti beberapa aplikasi ini dan mengidentifikasi di mana kami akan mendemonstrasikan penggunaannya di bab-bab selanjutnya.

#### Data mining untuk ekstraksi fitur dan wawasan

Evaluasi yang hemat biaya terhadap kumpulan data besar dan kompleks memerlukan deteksi sinyal dalam skala besar. Ada beberapa contoh di seluruh buku ini:
- **Teori Informasi** membantu memperkirakan konten sinyal dari fitur kandidat sehingga berguna untuk mengekstraksi input yang paling berharga untuk model *ML*. Di Bab 4, Financial Feature Engineering: Bagaimana Meneliti Alpha Factor, kita menggunakan informasi timbal balik (*mutual information*) untuk membandingkan nilai potensial dari fitur individu bagi algoritma *Supervised Learning* guna memprediksi imbal hasil aset. Bab 18 di De Prado (2018) memperkirakan konten informasi dari deret harga sebagai dasar untuk memutuskan antara strategi trading alternatif.
- ***Unsupervised Learning*** menyediakan berbagai metode untuk mengidentifikasi struktur dalam data guna mendapatkan wawasan atau membantu menyelesaikan tugas hilir. Kami memberikan beberapa contoh: 
    - Di Bab 13, [Unsupervised Learning: Dari Faktor Risiko Berbasis Data ke Paritas Risiko Hierarkis](../13_unsupervised_learning/README.md), kami memperkenalkan pengelompokan (*clustering*) dan pengurangan dimensi untuk menghasilkan fitur dari kumpulan data berdimensi tinggi. 
    - Di Bab 15, [Topic Modeling untuk Panggilan Laba dan Berita Keuangan](../15_topic_modeling/README.md), kami menerapkan model probabilitas Bayesian untuk merangkum data teks keuangan.
    - Di Bab 20: [Autoencoders untuk Faktor Risiko Bersyarat](../20_autoencoders_for_conditional_risk_factors), kami menggunakan *Deep Learning* untuk mengekstrak faktor risiko non-linear yang dikondisikan pada karakteristik aset dan memprediksi imbal hasil saham berdasarkan [Kelly dkk.](https://www.aqr.com/Insights/Research/Working-Paper/Autoencoder-Asset-Pricing-Models) (2020).
- **Transparansi Model**: kami menekankan cara khusus model untuk mendapatkan wawasan tentang kekuatan prediktif variabel individu dan memperkenalkan pendekatan teori permainan baru yang disebut *SHapley Additive exPlanations* (*SHAP*). Kami menerapkannya pada *Gradient Boosting Machines* dengan sejumlah besar variabel input di Bab 12, Boosting Strategi Trading Anda dan Lampiran.

#### Supervised learning untuk pembuatan dan agregasi alpha factor

Rasional yang paling umum untuk menerapkan *ML* pada trading adalah untuk mendapatkan prediksi fundamental aset, pergerakan harga, atau kondisi pasar. Sebuah strategi dapat memanfaatkan beberapa algoritma *ML* yang saling membangun satu sama lain:

- **Model Hilir** dapat menghasilkan sinyal di tingkat portofolio dengan mengintegrasikan prediksi tentang prospek aset individu, ekspektasi pasar modal, dan korelasi antar sekuritas. 
- Atau, prediksi *ML* dapat memberikan informasi kepada **perdagangan diskresi** seperti dalam pendekatan quantamental yang diuraikan sebelumnya.

Prediksi *ML* juga dapat **menargetkan faktor risiko tertentu**, seperti nilai atau volatilitas, atau menerapkan pendekatan teknis, seperti pengikut tren (*trend-following*) atau pembalikan ke rata-rata (*mean reversion*):
- Di Bab 3, [Data Alternatif untuk Keuangan: Kategori dan Kasus Penggunaan](../03_alternative_data/README.md), kami mengilustrasikan cara bekerja dengan data fundamental untuk membuat input bagi model penilaian berbasis *ML*.
- Di Bab 14, [Data Teks untuk Trading: Analisis Sentimen](../14_working_with_text_data/README.md), Bab 15, [Topic Modeling untuk Panggilan Laba dan Berita Keuangan](../15_topic_modeling/README.md), dan Bab 16, [Mengekstrak Fitur yang Lebih Baik: Word Embeddings untuk Panggilan Laba dan Pengajuan SEC](../16_word_embeddings/README.md), kami menggunakan data alternatif pada ulasan bisnis yang dapat digunakan untuk memproyeksikan pendapatan bagi sebuah perusahaan sebagai input untuk latihan penilaian.
- Di Bab 9, [Dari Prakiraan Volatilitas ke Arbitrase Statistik: Model Deret Waktu](../09_time_series_models/README.md), kami mendemonstrasikan cara meramalkan variabel makro sebagai input bagi ekspektasi pasar dan cara meramalkan faktor risiko seperti volatilitas.
- Di Bab 19, [RNN untuk Trading: Deret Imbal Hasil Multivariat dan Data Teks](../19_recurrent_neural_nets/README.md), kami memperkenalkan *Recurrent Neural Networks* yang mencapai performa unggul dengan data deret waktu non-linear.

#### Alokasi aset
*ML* telah digunakan untuk mengalokasikan portofolio berdasarkan model pohon keputusan yang menghitung bentuk paritas risiko hierarkis. Sebagai hasilnya, karakteristik risiko didorong oleh pola dalam harga aset daripada oleh kelas aset dan mencapai karakteristik risiko-imbal hasil yang unggul.

- Di Bab 5, [Optimasi Portofolio dan Evaluasi Kinerja](../05_strategy_evaluation/README.md), dan Bab 13, [Unsupervised Learning: Dari Faktor Risiko Berbasis Data ke Paritas Risiko Hierarkis](../13_unsupervised_learning/README.md), kami mengilustrasikan bagaimana pengelompokan hierarkis mengekstrak kelas risiko berbasis data yang lebih mencerminkan pola korelasi daripada definisi kelas aset konvensional (lihat Bab 16 dalam De Prado, 2018).

#### Menguji ide perdagangan

*Backtesting* adalah langkah kritis untuk memilih strategi *Algorithmic Trading* yang sukses. Validasi silang menggunakan data sintetis adalah teknik *ML* utama untuk menghasilkan hasil *out-of-sample* yang dapat diandalkan ketika dikombinasikan dengan metode yang tepat untuk mengoreksi pengujian ganda. Sifat deret waktu dari data keuangan memerlukan modifikasi pada pendekatan standar untuk menghindari *look-ahead bias* atau mengkontaminasi data yang digunakan untuk pelatihan, validasi, dan pengujian. Selain itu, terbatasnya ketersediaan data historis telah memunculkan pendekatan alternatif yang menggunakan data sintetis:
Kami akan mendemonstrasikan berbagai metode untuk menguji model *ML* menggunakan pasar, fundamental, dan alternatif yang mendapatkan estimasi yang sehat dari kesalahan *out-of-sample*.
Di Bab 21, [*Generative Adversarial Networks* untuk Data Pelatihan Sintetis](../21_gans_for_synthetic_time_series/README.md), kami menyajikan *Generative Adversarial Networks* (*GANs*) yang mampu menghasilkan data sintetis berkualitas tinggi.

#### Reinforcement learning

Perdagangan terjadi di pasar yang kompetitif dan interaktif. *Reinforcement Learning* bertujuan untuk melatih agen agar mempelajari fungsi kebijakan berdasarkan imbalan (*rewards*); ini sering dianggap sebagai salah satu area paling menjanjikan dalam *ML* keuangan. Lihat, misal, Hendricks dan Wilcox (2014) serta Nevmyvaka, Feng, dan Kearns (2006) untuk aplikasi pada eksekusi perdagangan.
- Di Bab 22, [*Deep Reinforcement Learning*: Membangun Agen Trading](../22_deep_reinforcement_learning/README.md), kami menyajikan algoritma penguatan utama seperti *Q-learning* untuk mendemonstrasikan pelatihan algoritma penguatan untuk trading menggunakan lingkungan OpenAI Gym.

## Sumber Daya & Referensi

### Penelitian Akademik

- [Hukum dasar manajemen aktif](http://jpm.iijournals.com/content/15/3/30), Richard C. Grinold, The Journal of Portfolio Management Spring 1989, 15 (3) 30-37
- [Hubungan antara imbal hasil dan nilai pasar saham biasa](https://www.sciencedirect.com/science/article/pii/0304405X81900180), Rolf Banz, Journal of Financial Economics, Maret 1981
- [*The Arbitrage Pricing Theory: Some Empirical Results*](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.1981.tb00444.x), Marc Reinganum, Journal of Finance, 1981
- [*The Relationship between Earnings' Yield, Market Value and Return for NYSE Common Stock*](https://pdfs.semanticscholar.org/26ab/311756099c8f8c4e528083c9b90ff154f98e.pdf), Sanjoy Basu, Journal of Financial Economics, 1982
- [Menjembatani perpecahan dalam peramalan pasar keuangan: pemelajar mesin vs. ekonom keuangan](http://www.sciencedirect.com/science/article/pii/S0957417416302585), Expert Systems with Applications, 2016 
- [Peramalan Deret Waktu Keuangan dengan Deep Learning: Tinjauan Literatur Sistematis: 2005-2019](http://arxiv.org/abs/1911.13288), arXiv:1911.13288 [cs, q-fin, stat], 2019 
- [Penetapan Harga Aset Empiris melalui Machine Learning](https://doi.org/10.1093/rfs/hhaa009), The Review of Financial Studies, 2020 
- [Karakteristik yang Memberikan Informasi Independen tentang Imbal Hasil Saham Bulanan AS Rata-rata](http://academic.oup.com/rfs/article/30/12/4389/3091648), The Review of Financial Studies, 2017 
- [Karakteristik adalah kovarians: Model risiko dan imbal hasil yang seragam](http://www.sciencedirect.com/science/article/pii/S0304405X19301151), Journal of Financial Economics, 2019 
- [Estimasi dan Inferensi Efek Perlakuan Heterogen menggunakan Random Forests](https://doi.org/10.1080/01621459.2017.1319839), Journal of the American Statistical Association, 2018 
- [Studi Empiris Algoritma Machine Learning untuk Strategi Trading Harian Saham](https://www.hindawi.com/journals/mpe/2019/7816154/), Mathematical Problems in Engineering, 2019 
- [Memprediksi indeks pasar saham menggunakan perpaduan teknik machine learning](http://www.sciencedirect.com/science/article/pii/S0957417414006551), Expert Systems with Applications, 2015 
- [Memprediksi pergerakan indeks harga saham menggunakan Persiapan Data Deterministik Tren dan teknik machine learning](http://www.sciencedirect.com/science/article/pii/S0957417414004473), Expert Systems with Applications, 2015 
- [*Deep Learning* untuk Limit Order Books](http://arxiv.org/abs/1601.01987), arXiv:1601.01987 [q-fin], 2016 
- [Trading melalui Klasifikasi Gambar](http://arxiv.org/abs/1907.10046), arXiv:1907.10046 [cs, q-fin], 2019 
- [Tinjauan algorithmic trading](http://doi.org/10.1145/2500117), Communications of the ACM, 2013 
- [Menilai dampak algorithmic trading pada pasar: Pendekatan simulasi](https://www.econstor.eu/handle/10419/43250), 2008 
- [*The Efficient Market Hypothesis and Its Critics*](http://www.aeaweb.org/articles?id=10.1257/089533003321164958), Journal of Economic Perspectives, 2003 
- [Pendekatan Teori Penetapan Harga Arbitrase untuk Perencanaan Portofolio Strategis](https://doi.org/10.2469/faj.v40.n3.14), Financial Analysts Journal, 1984 

### Berita Industri

- [Kebangkitan Hedge Fund yang Memiliki Kecerdasan Buatan](https://www.wired.com/2016/01/the-rise-of-the-artificially-intelligent-hedge-fund/#comments), Wired, 25-01-2016
- [Jaringan Kuantitas Sumber Terbuka Mengalokasikan Paling Banyak ke Algoritma Tunggal](https://www.bloomberg.com/news/articles/2018-08-02/crowd-sourced-quant-network-allocates-most-ever-to-single-algo), Bloomberg, 08-02-2018
- [Pelajaran Goldman Sachs dari 'quant quake'](https://www.ft.com/content/fdfd5e78-0283-11e7-aa5b-6bb07f5c8e12), Financial Times, 03-08-2017
- [Pelajaran dari Quant Quake bergaung satu dekade kemudian](https://www.ft.com/content/a7a04d4c-83ed-11e7-94e2-c5b903247afd), Financial Times, 18-08-2017
- [Dana smart beta melampaui $1tn dalam aset](https://www.ft.com/content/bb0d1830-e56b-11e7-8b99-0191e45377ec), Financial Times, 27-12-2017
- [BlackRock bertaruh pada algoritma untuk mengalahkan manajer dana](https://www.ft.com/content/e689a67e-2911-11e8-b27e-cc62a39d57a0), Financial Times, 20-03-2018
- [Smart beta: apa yang ada dalam sebuah nama?](https://www.ft.com/content/d1bdabaa-a9f0-11e7-ab66-21cc87a2edde), Financial Times, 27-11-2017
- [Hedge fund yang digerakkan komputer bergabung dengan industri berperforma terbaik](https://www.ft.com/content/9981c870-e79a-11e6-967b-c88452263daf), Financial Times, 01-02-2017
- [Quants Menguasai Daftar Hedge Fund 100 Alpha](https://www.institutionalinvestor.com/article/b1505pmf2v2hg3/quants-rule-alphas-hedge-fund-100-list), Institutional Investor, 26-06-2017
- [Quants Menjalankan Wall Street Sekarang](https://www.wsj.com/articles/the-quants-run-wall-street-now-1495389108), Wall Street Journal, 21-05-2017
- ['Kami Tidak Mempekerjakan MBA': Pemenang Hedge Fund Baru Akan Mengolah Kumpulan Data yang Lebih Baik](https://www.cbinsights.com/research/algorithmic-hedge-fund-trading-winners/), cbinsights, 28-06-2018
- [Kecerdasan Buatan: Memadukan Teknologi dan Penilaian Manusia?](https://blogs.cfainstitute.org/investor/2017/09/25/artificial-intelligence-fusing-technology-and-human-judgment/), CFA Institute, 25-09-2017
- [Rasa Hedge Fund Baru yang Panas Adalah 'Quantamental'](https://www.bloomberg.com/news/articles/2017-08-25/the-hot-new-hedge-fund-flavor-is-quantamental-quicktake-q-a), Bloomberg, 25-08-2017
- [Robot Memakan Makan Siang Manajer Uang](https://www.bloomberg.com/news/articles/2017-06-20/robots-are-eating-money-managers-lunch), Bloomberg, 20-06-2017
- [Kebangkitan Robot: Di Dalam Hedge Fund dengan Pertumbuhan Tercepat di Dunia](https://www.bloomberg.com/news/articles/2017-06-20/rise-of-robots-inside-the-world-s-fastest-growing-hedge-funds), Bloomberg, 20-06-2017
- [Ketika Silicon Valley datang ke Wall Street](https://www.ft.com/content/ba5dc7ca-b3ef-11e7-aa26-bb002965bce8), Financial Times, 28-10-2017
- [BlackRock memperkuat riset tentang kecerdasan buatan](https://www.ft.com/content/4f5720ce-1552-11e8-9376-4a6390addb44), Financial Times, 19-02-2018
- [AQR mengeksplorasi penggunaan ‘big data’ meskipun ada keraguan di masa lalu](https://www.ft.com/content/3a8f69f2-df34-11e7-a8a4-0a1e63a52f9c), Financial Times, 12-12-2017
- [Two Sigma naik pesat ke puncak dunia hedge fund kuantitas](https://www.ft.com/content/dcf8077c-b823-11e7-9bfb-4a9c83ffa852), Financial Times, 24-10-2017
- [Kecerdasan buatan (AI) di bidang keuangan - enam peringatan dari bankir sentral](https://www.bundesbank.de/en/press/speeches/artificial-intelligence--ai--in-finance--six-warnings-from-a-central-banker-711602), Deutsche Bundesbank, 27-02-2018
- [Fintech: Mencari super-algo](https://www.ft.com/content/5eb91614-bee5-11e5-846f-79b0e3d20eaf), Financial Times, 20-01-2016
- [100 Hedge Fund Teratas Barron’s](https://www.barrons.com/articles/top-100-hedge-funds-1524873705)
- [Bagaimana high-frequency trading menabrak penghalang kecepatan](https://www.ft.com/content/d81f96ea-d43c-11e7-a303-9060cb1e5f44), FT, 01-01-2018

### Buku

- [*Advances in Financial Machine Learning*](https://www.wiley.com/en-us/Advances+in+Financial+Machine+Learning-p-9781119482086), Marcos Lopez de Prado, 2018
- [*Quantresearch*](http://www.quantresearch.info/index.html) oleh Marcos López de Prado
- [*Quantitative Trading*](http://epchan.blogspot.com/), Ernest Chan
- [*Machine Learning in Finance*](https://www.springer.com/gp/book/9783030410674), Dixon, Matthew F., Halperin, Igor, Bilokon, Paul, Springer, 2020

#### Machine Learning

- [*Machine Learning*](http://www.cs.cmu.edu/~tom/mlbook.html), Tom Mitchell, McGraw Hill, 1997
- [*An Introduction to Statistical Learning*](http://www-bcf.usc.edu/~gareth/ISL/), Gareth James dkk.
    - Referensi luar biasa untuk konsep-konsep dasar machine learning, tersedia gratis secara daring.
- [*Bayesian Reasoning and Machine Learning*](http://web4.cs.ucl.ac.uk/staff/D.Barber/textbook/091117.pdf), Barber, D., Cambridge University Press, 2012 (versi terbaru tersedia di situs web penulis)

### Kursus

- [*Algorithmic Trading*](http://personal.stevens.edu/~syang14/fe670.htm), Prof. Steve Yang, Stevens Institute of Technology
- [*Machine Learning*](https://www.coursera.org/learn/machine-learning), Andrew Ng, Coursera
- [*Deep Learning Specialization*](http://deeplearning.ai/), Andrew Ng
    - Kursus pendahuluan deep learning dari Andrew Ng
- *Machine Learning for Trading Specialization*, [Coursera](https://www.coursera.org/specializations/machine-learning-trading)
- *Machine Learning for Trading*, Georgia Tech CS 7646, [Udacity](https://www.udacity.com/course/machine-learning-for-trading--ud501)
- *Introduction to Machine Learning for Trading*, [Quantinsti](https://quantra.quantinsti.com/course/introduction-to-machine-learning-for-trading)

### Kompetisi ML & Trading

- [IEEE Investment Ranking Challenge](https://www.crowdai.org/challenges/ieee-investment-ranking-challenge)
- [Two Sigma Financial Modeling Challenge](https://www.kaggle.com/c/two-sigma-financial-modeling)
- [Two Sigma: Using News to Predict Stock Movements](https://www.kaggle.com/c/two-sigma-financial-news)
- [The Winton Stock Market Challenge](https://www.kaggle.com/c/the-winton-stock-market-challenge)
- [Algorithmic Trading Challenge](https://www.kaggle.com/c/AlgorithmicTradingChallenge)
   
### Pustaka Python

- matplotlib [dokumentasi](https://github.com/matplotlib/matplotlib)
- numpy [dokumentasi](https://github.com/numpy/numpy)
- pandas [dokumentasi](https://github.com/pydata/pandas)
- scipy [dokumentasi](https://github.com/scipy/scipy)
- scikit-learn [dokumentasi](https://scikit-learn.org/stable/user_guide.html)
- LightGBM [dokumentasi](https://lightgbm.readthedocs.io/en/latest/)
- CatBoost [dokumentasi](https://catboost.ai/docs/concepts/about.html)
- TensorFlow [dokumentasi](https://www.tensorflow.org/guide)
- PyTorch [dokumentasi](https://pytorch.org/docs/stable/index.html)
- Machine Learning Financial Laboratory (mlfinlab) [dokumentasi](https://mlfinlab.readthedocs.io/en/latest/)
- seaborn [dokumentasi](https://github.com/mwaskom/seaborn)
- statsmodels [dokumentasi](https://github.com/statsmodels/statsmodels)
- [Meningkatkan numpy: Mengapa BLAS Penting](http://markus-beuckelmann.de/blog/boosting-numpy-blas.html)
