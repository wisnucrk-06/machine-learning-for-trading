# Deep Reinforcement Learning: Membangun Agen Trading

*Reinforcement Learning* (RL) adalah pendekatan komputasi untuk pembelajaran terarah tujuan yang dilakukan oleh seorang agen yang berinteraksi dengan lingkungan yang biasanya stokastik di mana agen memiliki informasi yang tidak lengkap tentangnya. RL bertujuan untuk mengotomatisasi bagaimana agen membuat keputusan untuk mencapai tujuan jangka panjang dengan mempelajari nilai status dan tindakan dari sinyal imbalan (*reward*). Tujuan akhirnya adalah untuk menurunkan kebijakan (*policy*) yang menyandikan aturan perilaku dan memetakan status ke tindakan.

Bab ini menunjukkan cara merumuskan masalah RL dan cara menerapkan berbagai metode solusi. Ini mencakup metode berbasis model (*model-based*) dan bebas model (*model-free*), memperkenalkan lingkungan [OpenAI Gym](https://gym.openai.com/), dan menggabungkan *Deep Learning* dengan RL untuk melatih agen yang menavigasi lingkungan yang kompleks. Terakhir, kami akan menunjukkan kepada Anda cara mengadaptasi RL ke *Algorithmic Trading* dengan memodelkan agen yang berinteraksi dengan pasar keuangan sambil mencoba mengoptimalkan fungsi tujuan.

#### Daftar isi

1. [Elemen kunci dari sistem reinforcement learning](#key-elements-of-a-reinforcement-learning-system)
    * [Kebijakan (Policy): menerjemahkan status menjadi tindakan](#the-policy-translating-states-into-actions)
    * [Imbalan (Rewards): belajar dari tindakan](#rewards-learning-from-actions)
    * [Fungsi nilai: keputusan optimal untuk jangka panjang](#the-value-function-optimal-decisions-for-the-long-run)
    * [Lingkungan (Environment)](#the-environment)
    * [Komponen sistem RL interaktif](#components-of-interactive-rl-system)
2. [Cara menyelesaikan masalah RL](#how-to-solve-rl-problems)
    * [Contoh kode: pemrograman dinamis – iterasi nilai dan kebijakan](#code-example-dynamic-programming--value-and-policy-iteration)
    * [Contoh kode: Q-Learning](#code-example-q-learning)
3. [Deep Reinforcement Learning](#deep-reinforcement-learning)
    * [Aproksimasi fungsi nilai dengan jaringan saraf](#value-function-approximation-with-neural-networks)
    * [Algoritma Deep Q-learning dan ekstensinya](#the-deep-q-learning-algorithm-and-extensions)
    * [Open AI Gym – lingkungan Lunar Lander](#the-open-ai-gym--the-lunar-lander-environment)
    * [Contoh kode: Double Deep Q-Learning menggunakan Tensorflow](#code-example-double-deep-q-learning-using-tensorflow)
4. [Contoh kode: deep RL untuk trading dengan TensorFlow 2 dan OpenAI Gym](#code-example-deep-rl-for-trading-with-tensorflow-2-and-openai-gym)
    * [Cara Merancang lingkungan trading OpenAI](#how-to-design-an-openai-trading-environment)
    * [Cara membangun agen Deep Q-learning untuk pasar saham](#how-to-build-a-deep-q-learning-agent-for-the-stock-market)
5. [Sumber Daya](#resources)
    * [Algoritma RL](#rl-algorithms)
    * [Aplikasi Investasi](#investment-applications)

## Elemen kunci dari sistem reinforcement learning

Masalah RL memiliki beberapa elemen yang membedakannya dari pengaturan *ML* yang telah kita bahas sejauh ini. Dua bagian berikut menguraikan fitur-fitur utama yang diperlukan untuk mendefinisikan dan menyelesaikan masalah RL dengan mempelajari kebijakan yang mengotomatisasi keputusan.
Kita akan menggunakan notasi dan secara umum mengikuti [*Reinforcement Learning: An Introduction*](https://web.stanford.edu/class/psych209/Readings/SuttonBartoIPRLBook2ndEd.pdf) (Sutton dan Barto 2018) dan [Kursus UCL tentang RL](https://www.davidsilver.uk/teaching/) karya David Silver yang direkomendasikan untuk studi lebih lanjut di luar ringkasan singkat yang dimungkinkan oleh cakupan bab ini.

Masalah RL bertujuan untuk mengoptimalkan keputusan agen berdasarkan fungsi tujuan vis-a-vis lingkungan.

### Kebijakan (Policy): menerjemahkan status menjadi tindakan
Pada titik waktu mana pun, kebijakan mendefinisikan perilaku agen. Ia memetakan status apa pun yang mungkin ditemui agen ke satu atau beberapa tindakan. Dalam lingkungan dengan jumlah status dan tindakan yang terbatas, kebijakan dapat berupa tabel pencarian (*lookup table*) sederhana yang diisi selama pelatihan.

### Imbalan (Rewards): belajar dari tindakan

Sinyal imbalan adalah nilai tunggal yang dikirimkan lingkungan kepada agen pada setiap langkah waktu. Tujuan agen biasanya adalah memaksimalkan total imbalan yang diterima dari waktu ke waktu. Imbalan juga bisa menjadi fungsi stokastik dari status dan tindakan. Mereka biasanya didiskon untuk memfasilitasi konvergensi dan mencerminkan peluruhan nilai terhadap waktu.

### Fungsi nilai: keputusan optimal untuk jangka panjang

Imbalan memberikan umpan balik langsung pada tindakan. Namun, menyelesaikan masalah RL membutuhkan keputusan yang menciptakan nilai dalam jangka panjang. Di sinilah fungsi nilai berperan: ia merangkum utilitas status atau tindakan dalam status tertentu dalam hal imbalan jangka panjang mereka.

### Lingkungan (Environment)

Lingkungan menyajikan informasi tentang statusnya kepada agen, menetapkan imbalan untuk tindakan, dan mentransisikan agen ke status baru sesuai dengan distribusi probabilitas yang mungkin diketahui atau tidak diketahui oleh agen.
Lingkungan mungkin dapat diamati sepenuhnya atau sebagian, dan mungkin juga berisi agen lain. Desain lingkungan biasanya memerlukan upaya desain awal yang signifikan untuk memfasilitasi pembelajaran berorientasi tujuan oleh agen selama pelatihan.

Masalah RL berbeda berdasarkan kompleksitas ruang status dan tindakan mereka yang bisa berupa diskrit atau kontinu. Yang terakhir membutuhkan *ML* untuk mendekati hubungan fungsional antara status, tindakan, dan nilai mereka. Mereka juga mengharuskan kita untuk menggeneralisasi dari subset status dan tindakan yang dialami oleh agen selama pelatihan.

### Komponen sistem RL interaktif

Komponen sistem RL biasanya meliputi:
- Pengamatan oleh agen terhadap status lingkungan.
- Sekumpulan tindakan yang tersedia bagi agen.
- Kebijakan yang mengatur keputusan agen.

Selain itu, lingkungan memancarkan sinyal imbalan yang mencerminkan status baru yang dihasilkan dari tindakan agen. Pada intinya, agen biasanya mempelajari fungsi nilai yang membentuk penilaiannya atas tindakan. Agen memiliki fungsi tujuan untuk memproses sinyal imbalan dan menerjemahkan penilaian nilai menjadi kebijakan yang optimal.

## Cara menyelesaikan masalah RL

Metode RL bertujuan untuk belajar dari pengalaman tentang cara mengambil tindakan yang mencapai tujuan jangka panjang. Untuk tujuan ini, agen dan lingkungan berinteraksi melalui urutan langkah waktu diskrit melalui antarmuka tindakan, pengamatan status, dan imbalan yang kita jelaskan di bagian sebelumnya.

Ada banyak pendekatan untuk menyelesaikan masalah RL yang menyiratkan pencarian aturan untuk perilaku optimal agen:

- Metode **pemrograman dinamis** (*dynamic programming* - DP) membuat asumsi yang sering kali tidak realistis tentang pengetahuan lengkap tentang lingkungan, tetapi merupakan landasan konseptual untuk sebagian besar pendekatan lainnya.
- Metode **Monte Carlo** (MC) belajar tentang lingkungan serta biaya dan manfaat dari berbagai keputusan dengan mengambil sampel seluruh urutan status-tindakan-imbalan.
- Pembelajaran **perbedaan temporal** (*temporal difference* - TD) secara signifikan meningkatkan efisiensi sampel dengan belajar dari urutan yang lebih pendek. Untuk tujuan ini, ia mengandalkan *bootstrapping*, yang didefinisikan sebagai penyempurnaan estimasinya berdasarkan estimasi sebelumnya sendiri.

Pendekatan untuk ruang status dan/atau tindakan kontinu sering kali memanfaatkan *ML* untuk mendekati fungsi nilai atau kebijakan. Oleh karena itu, mereka mengintegrasikan *Supervised Learning*, dan khususnya, metode *Deep Learning* yang kita bahas dalam beberapa bab terakhir. Namun, metode ini menghadapi tantangan yang berbeda dalam konteks RL:
- Sinyal imbalan tidak secara langsung mencerminkan konsep target, seperti sampel berlabel.
- Distribusi pengamatan bergantung pada tindakan agen dan kebijakan yang merupakan subjek dari proses pembelajaran itu sendiri.

### Contoh kode: pemrograman dinamis – iterasi nilai dan kebijakan

MDP terbatas adalah kerangka kerja sederhana namun fundamental. Bagian ini memperkenalkan lintasan imbal hasil yang ingin dioptimalkan oleh agen, dan mendefinisikan fungsi kebijakan serta nilai yang digunakan untuk merumuskan masalah optimasi dan persamaan Bellman yang membentuk dasar bagi metode solusi.

Notebook [*gridworld_dynamic_programming*](01_gridworld_dynamic_programming.ipynb) menerapkan Iterasi Nilai dan Kebijakan pada lingkungan mainan yang terdiri dari kisi 3 x 4.

### Contoh kode: Q-Learning

Q-learning adalah terobosan awal RL ketika dikembangkan oleh Chris Watkins untuk [tesis PhD](http://www.cs.rhul.ac.uk/~chrisw/thesis.html)-nya pada tahun 1989. Ia memperkenalkan pemrograman dinamis inkremental untuk mengendalikan MDP tanpa mengetahui atau memodelkan matriks transisi dan imbalan yang kita gunakan untuk iterasi nilai dan kebijakan di bagian sebelumnya. Bukti konvergensi menyusul tiga tahun kemudian oleh [Watkins dan Dayan](http://www.gatsby.ucl.ac.uk/~dayan/papers/wd92.html).

Q-learning secara langsung mengoptimalkan fungsi nilai-tindakan, q, untuk mendekati q*. Pembelajaran berlanjut secara *off-policy*, yaitu, algoritma tidak perlu memilih tindakan berdasarkan kebijakan yang tersirat oleh fungsi nilai saja. Namun, konvergensi mengharuskan semua pasangan status-tindakan terus diperbarui sepanjang proses pelatihan. Cara mudah untuk memastikan ini adalah dengan menggunakan kebijakan ε-*greedy*.

Algoritma Q-learning terus meningkatkan fungsi nilai status-tindakan setelah inisialisasi acak untuk sejumlah episode tertentu. Pada setiap langkah waktu, ia memilih tindakan berdasarkan kebijakan ε-*greedy*, dan menggunakan tingkat pembelajaran (*learning rate*), α, untuk memperbarui fungsi nilai berdasarkan imbalan dan perkiraan fungsi nilai saat ini untuk status berikutnya.

Notebook [*gridworld_q_learning*](02_gridworld_q_learning.ipynb) mendemonstrasikan cara membangun agen Q-learning menggunakan kisi status 3 x 4 dari bagian sebelumnya.

## Deep Reinforcement Learning

Bagian ini mengadaptasi Q-Learning ke status dan tindakan kontinu di mana kita tidak dapat menggunakan solusi tabular yang hanya mengisi *Array* dengan nilai status-tindakan. Sebaliknya, kita akan melihat cara mendekati fungsi nilai-status optimal menggunakan jaringan saraf untuk membangun jaringan Q dalam (*deep Q network*) dengan berbagai penyempurnaan untuk mempercepat konvergensi. Kita kemudian akan melihat bagaimana kita dapat menggunakan [OpenAI Gym](http://gym.openai.com/docs/) untuk menerapkan algoritma tersebut pada lingkungan [Lunar Lander](https://gym.openai.com/envs/LunarLander-v2).

### Aproksimasi fungsi nilai dengan jaringan saraf

Seperti di bidang lain, jaringan saraf dalam telah menjadi populer untuk mendekati fungsi nilai. Namun, *ML* menghadapi tantangan yang berbeda dalam konteks RL di mana data dihasilkan oleh interaksi model dengan lingkungan menggunakan kebijakan (yang mungkin acak):
- Dengan status kontinu, agen akan gagal mengunjungi sebagian besar status dan, oleh karena itu, perlu melakukan generalisasi.
- *Supervised Learning* bertujuan untuk menggeneralisasi dari sampel-sampel yang didistribusikan secara independen dan identik (i.i.d) yang representatif dan berlabel benar. Dalam konteks RL, hanya ada satu sampel per langkah waktu sehingga pembelajaran perlu terjadi secara daring (*online*).
- Sampel dapat sangat berkorelasi ketika status sekuensi serupa dan distribusi perilaku di seluruh status dan tindakan tidak stasioner, tetapi berubah sebagai hasil dari pembelajaran agen.

### Algoritma Deep Q-learning dan ekstensinya

*Deep Q learning* memperkirakan nilai tindakan yang tersedia untuk status tertentu menggunakan jaringan saraf dalam. Ini diperkenalkan oleh Deep Mind dalam [*Playing Atari with Deep Reinforcement Learning*](https://www.cs.toronto.edu/~vmnih/docs/dqn.pdf) (2013), di mana agen RL belajar bermain game semata-mata dari input piksel.

Algoritma *Deep Q-learning* mendekati fungsi nilai-tindakan, q, dengan mempelajari sekumpulan bobot, θ, dari *Deep Q Network* (DQN) multi-lapisan yang memetakan status ke tindakan.

Beberapa inovasi telah meningkatkan akurasi dan kecepatan konvergensi *Deep Q-Learning*, yaitu:
- **Pengulangan pengalaman** (*Experience replay*) menyimpan sejarah transisi status, tindakan, imbalan, dan status berikutnya serta mengambil sampel mini-batch secara acak dari pengalaman ini untuk memperbarui bobot jaringan pada setiap langkah waktu sebelum agen memilih tindakan ε-*greedy*. Ini meningkatkan efisiensi sampel, mengurangi autokorelasi sampel, dan membatasi umpan balik karena bobot saat ini menghasilkan sampel pelatihan yang dapat menyebabkan minima lokal atau divergensi.
- **Jaringan target yang berubah lambat** memperlemah loop umpan balik dari parameter jaringan saat ini pada pembaruan bobot jaringan saraf. Juga diciptakan oleh Deep Mind dalam [*Human-level control through deep reinforcement learning*](https://web.stanford.edu/class/psych209/Readings/MnihEtAlHassibis15NatureControlDeepRL.pdf) (2015), metode ini menggunakan jaringan target yang berubah lambat yang memiliki arsitektur yang sama dengan jaringan Q, tetapi bobotnya hanya diperbarui secara berkala. Jaringan target menghasilkan prediksi nilai status berikutnya yang digunakan untuk memperbarui estimasi Jaringan Q tentang nilai status saat ini.
- **Double deep Q-learning** mengatasi bias dari *Deep Q-Learning* yang cenderung melebih-lebihkan (*overestimate*) nilai tindakan karena ia sengaja mengambil sampel nilai tindakan tertinggi. Bias ini dapat berdampak negatif pada proses pembelajaran dan kebijakan yang dihasilkan jika tidak diterapkan secara seragam, seperti yang ditunjukkan oleh Hado van Hasselt dalam [*Deep Reinforcement Learning with Double Q-learning*](https://arxiv.org/abs/1509.06461) (2015). Untuk memisahkan estimasi nilai tindakan dari pemilihan tindakan, *Double Deep Q-Learning* (DDQN) menggunakan bobot dari satu jaringan untuk memilih tindakan terbaik mendapi status berikutnya, dan bobot dari jaringan lain untuk memberikan estimasi nilai tindakan yang sesuai.

### Open AI Gym – lingkungan Lunar Lander

[OpenAI Gym](https://gym.openai.com/) adalah platform RL yang menyediakan lingkungan standar untuk menguji dan mengukur tolok ukur algoritma RL menggunakan Python. Platform ini juga dimungkinkan untuk diperluas dan didaftarkan lingkungan kustom.

Lingkungan [Lunar Lander](https://gym.openai.com/envs/LunarLander-v2) (LL) mengharuskan agen untuk mengontrol gerakannya dalam dua dimensi, berdasarkan ruang tindakan diskrit dan pengamatan status berdimensi rendah yang mencakup posisi, orientasi, dan kecepatan. Pada setiap langkah waktu, lingkungan menyediakan pengamatan status baru dan imbalan positif atau negatif. Setiap episode terdiri dari hingga 1.000 langkah waktu.

### Contoh kode: Double Deep Q-Learning menggunakan Tensorflow

Notebook [*lunar_lander_deep_q_learning*](03_lunar_lander_deep_q_learning.ipynb) mengimplementasikan agen DDQN yang menggunakan TensorFlow dan lingkungan Lunar Lander dari Open AI Gym.

## Contoh kode: deep RL untuk trading dengan TensorFlow 2 dan OpenAI Gym

Untuk melatih agen trading, kita perlu menciptakan lingkungan pasar yang menyediakan harga dan informasi lainnya, menawarkan tindakan yang terkait dengan perdagangan, dan melacak portofolio untuk memberi imbalan kepada agen sebagaimana mestinya.

### Cara Merancang lingkungan trading OpenAI

OpenAI Gym memungkinkan desain, registrasi, dan penggunaan lingkungan yang mematuhi arsitekturnya, sebagaimana dijelaskan dalam [dokumentasinya](https://github.com/openai/gym/tree/master/gym/envs#how-to-create-new-environments-for-gym).
- File [trading_env.py](trading_env.py) mengimplementasikan contoh yang mengilustrasikan cara membuat kelas yang mengimplementasikan metode `step()` dan `reset()` yang diperlukan.

Lingkungan trading terdiri dari tiga kelas yang berinteraksi untuk memfasilitasi aktivitas agen:
 1. Kelas `DataSource` memuat deret waktu, menghasilkan beberapa fitur, dan memberikan pengamatan terbaru kepada agen pada setiap langkah waktu.
 2. `TradingSimulator` melacak posisi, perdagangan dan biaya, serta kinerjanya. Ia juga mengimplementasikan dan mencatat hasil dari strategi tolok ukur beli-dan-tahan (*buy-and-hold*).
 3. `TradingEnvironment` itu sendiri mengatur prosesnya.

### Cara membangun agen Deep Q-learning untuk pasar saham

Notebook [*q_learning_for_trading*](04_q_learning_for_trading.ipynb) mendemonstrasikan cara mengatur permainan sederhana dengan serangkaian opsi terbatas, status berdimensi relatif rendah, dan parameter lain yang dapat dengan mudah dimodifikasi serta diperluas untuk melatih agen *Deep Q-Learning* yang digunakan dalam [*lunar_lander_deep_q_learning*](03_lunar_lander_deep_q_learning.ipynb).

<p align="center">
<img src="https://i.imgur.com/lg0ofbZ.png" width="60%">
</p>

## Sumber Daya

- [*Reinforcement Learning: An Introduction, 2nd edition*](http://incompleteideas.net/book/RLbook2018.pdf), Richard S. Sutton dan Andrew G. Barto, 2018.
- [Kursus University College of London tentang Reinforcement Learning](http://www0.cs.ucl.ac.uk/staff/d.silver/web/Teaching.html), David Silver, 2015.
- [Implementasi Algoritma Reinforcement Learning](https://github.com/dennybritz/reinforcement-learning), Denny Britz.

### Algoritma RL

- Q Learning
    - [*Learning from Delayed Rewards*](http://www.cs.rhul.ac.uk/~chrisw/thesis.html), Tesis PhD, Chris Watkins, 1989.
    - [Q-Learning](http://www.gatsby.ucl.ac.uk/~dayan/papers/wd92.html), Machine Learning, 1992.
- Deep Q Networks
    - [*Playing Atari with Deep Reinforcement Learning*](https://www.cs.toronto.edu/~vmnih/docs/dqn.pdf), Mnih dkk, 2013.
- Asynchronous Advantage Actor-Critic (A2C/A3C)
    - [*Asynchronous Methods for Deep Reinforcement Learning*](https://arxiv.org/abs/1602.01783), Mnih, V. dkk. 2016.
- Proximal Policy Optimization (PPO)
    - [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347), Schulman dkk, 2017.
- Trust Region Policy Optimization (TRPO)
    - [*Trust Region Policy Optimization*](https://arxiv.org/abs/1502.05477), Schulman dkk, 2015.
- Deep Deterministic Policy Gradient (DDPG)
    - [*Continuous control with deep reinforcement learning*](https://arxiv.org/abs/1509.02971), Lillicrap dkk, 2015.
- Twin Delayed DDPG (TD3)
    - [*Addressing Function Approximation Error in Actor-Critic Methods*](https://arxiv.org/abs/1802.09477), Fujimoto dkk, 2018.
- Soft Actor-Critic (SAC)
    - [*Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor*](https://arxiv.org/abs/1801.01290), Haarnoja dkk, 2018.
- Categorical 51-Atom DQN (C51)
    - [*A Distributional Perspective on Reinforcement Learning*](https://arxiv.org/abs/1707.06887), Bellemare, dkk 2017.

### Aplikasi Investasi
- [*A Deep Reinforcement Learning Framework for the Financial Portfolio Management Problem*](https://arxiv.org/abs/1706.10059), Zhengyao Jiang, Dixing Xu, Jinjun Liang 2017.
- [PGPortfolio](https://github.com/ZhengyaoJiang/PGPortfolio); repositori GitHub terkait.
- [*Financial Trading as a Game: A Deep Reinforcement Learning Approach*](https://arxiv.org/pdf/1807.02787.pdf), Huang, Chien-Yi, 2018.
- [*Order placement with Reinforcement Learning*](https://github.com/mjuchli/ctc-executioner).
- [Q-Trader](https://github.com/edwardhdlu/q-trader).
