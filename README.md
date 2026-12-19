# Sokoban Fruit Fly

This project implements a Sokoban Reinforcement Learning agent whose observations are
encoded by the **FlyEM MaleCNS v1.0** *Drosophila melanogaster* connectome (`gs://flyem-male-cns`,
Janelia FlyEM / Google Research) and whose four-action linear policy is trained with
on-policy REINFORCE and an internal value baseline.

By default (`-network-mode connectome`), the agent uses the frozen `FLYGRAPH2` biological
connectome (`data/connectome/graph.bin` and `meta.json`): 164,606 traced neurons,
neurotransmitter-signed synaptic weights, R1-R6 & R8 photoreceptor sensor pools, and 1,024
readout neurons (512 descending + 512 VNC motor). An optional `-network-mode lightweight`
flag falls back to a seeded random LIF spiking network. In both modes, only the policy and
value baseline learn.

## Run

```text
go test ./...
go vet ./...
go run ./cmd/fly games
go run ./cmd/fly download -raw-dir data/raw
go run ./cmd/fly build -raw-dir data/raw -graph-dir data/connectome
go run ./cmd/fly features -level level01
go run ./cmd/fly train -episodes 100 -output-dir results
go run ./cmd/fly eval -output-dir results
go run ./cmd/fly play -output-dir results
go run ./cmd/fly web -addr :8080
```

Level bawaan yang tersedia adalah `level01` sampai `level12`. Gunakan `-level` atau
`-levels` untuk memilih satu level, beberapa level (dipisahkan koma), atau `all` saat
training, evaluasi, inspeksi fitur, atau bermain. Ukuran papan dibaca secara dinamis
mengikuti masing-masing level (tidak diinisialisasi statis):

```text
go run ./cmd/fly train -level level03
go run ./cmd/fly train -levels level01,level02,level03 -episodes 300 -output-dir results
go run ./cmd/fly train -levels all -episodes 600 -output-dir results
go run ./cmd/fly eval -levels all -output-dir results
go run ./cmd/fly play -level level05 -output-dir results
```

The MaleCNS v1.0 connectome tables (about 1.1 GB) can be downloaded and compiled into
`data/connectome/graph.bin` + `meta.json` directly from this repository:

```text
go run ./cmd/fly download -raw-dir data/raw
go run ./cmd/fly build -raw-dir data/raw -graph-dir data/connectome
go run ./cmd/fly features -level level01
go run ./cmd/fly train -level level01 -episodes 100 -output-dir results
```

The downloader validates the remote size, writes to a temporary file, and only publishes
a completed file. Existing files with the expected size are skipped. `fly build` streams
the three MaleCNS Feather tables into the `FLYGRAPH2` sparse graph format.

Training writes `training.csv`, `training.json`, and `checkpoint.json`, while `fly eval`
writes the full 5-indicator report to `evaluation.json`. The command line currently uses
the built-in levels in `internal/games/sokoban/levels.go`; the matching text copies are in
`data/levels`.

### Web UI Interaktif (`fly web`)

Project ini juga menyediakan antarmuka web lokal (`internal/web`) untuk bermain secara
manual maupun mengamati dan mengevaluasi agen RL langsung dari browser:

```text
go run ./cmd/fly web -addr :8080
```

Buka `http://localhost:8080` untuk mengakses:

- **Main Manual**: bermain Sokoban langsung menggunakan keyboard (`↑↓←→` / `WASD`), `Z`
  untuk undo, `R` untuk reset, `[` / `]` untuk berpindah level, deteksi deadlock, serta
  tombol **Saran Agen RL**.
- **Nonton Agen RL**: menjalankan checkpoint secara otomatis atau per langkah lengkap
  dengan visualisasi probabilitas empat aksi (`UP`, `DOWN`, `LEFT`, `RIGHT`), estimasi
  `Value V(s)`, jumlah neuron aktif, dan waktu inferensi.
- **Evaluasi Model (5 Indikator) & Training**: menjalankan evaluasi 12 level dengan split
  `Train`/`Unseen`, melihat ringkasan 5 indikator evaluasi, serta melatih ulang model pada
  mode `lightweight` maupun `connectome` lengkap dengan kurva reward training.

## Reinforcement Learning

Project ini menggunakan **on-policy REINFORCE** untuk melatih policy linear pada
lingkungan Sokoban. Jaringan retina dan spiking network (baik mode `lightweight`
maupun `connectome`) bersifat frozen. Parameter yang dipelajari hanya bobot dan bias
policy empat aksi serta linear value baseline.

### Aturan dan Reward

Satu episode dimulai dari posisi awal level dan berakhir ketika level selesai,
terjadi deadlock, tidak ada aksi legal, atau jumlah langkah mencapai `-max-steps`.
Pada setiap langkah:

- Aksi yang menabrak dinding atau mendorong box ke posisi yang tidak valid dianggap
  tidak legal dan dikeluarkan dari kandidat policy.
- Langkah yang legal tetapi tidak memindahkan pemain mendapat reward `-2`.
- Langkah legal yang memindahkan pemain mendapat reward `-1`.
- Menyelesaikan level memberikan reward tambahan `+100`.
- Deadlock memberikan penalti tambahan `-10`.
- Episode yang mencapai batas langkah tanpa selesai ditandai sebagai timeout.

Dengan demikian, agent didorong untuk menyelesaikan level dengan langkah sesedikit
mungkin dan menghindari deadlock. Reward yang digunakan adalah reward episode yang
dihasilkan oleh implementasi saat ini; tidak ada reward shaping tambahan dari file
konfigurasi.

### State yang Diberikan kepada Agen

State adalah gambaran kondisi papan pada satu waktu tertentu. Informasi ini
digunakan agen untuk menentukan aksi berikutnya. State terdiri dari:

- posisi pemain (*player*);
- posisi seluruh box;
- susunan dinding yang membatasi area permainan; dan
- posisi target yang harus ditempati box.

Dinding dan target merupakan bagian tetap dari level, sedangkan posisi pemain dan box
berubah setelah setiap aksi. Karena itu, state berikutnya diperoleh setelah agen
memilih aksi dan lingkungan menjalankan aturan pergerakan Sokoban. Agen tidak menerima
solusi, urutan langkah, atau informasi tentang langkah masa depan; agen hanya
menggunakan kondisi papan saat ini.

Secara visual, level menggunakan simbol berikut:

- `#` untuk dinding;
- `.` untuk target kosong;
- `$` untuk box;
- `@` untuk pemain;
- `*` untuk box yang berada di atas target; dan
- `+` untuk pemain yang berada di atas target.

Sebelum diproses oleh jaringan, state tidak diberikan kepada policy dalam bentuk
karakter atau tampilan teks. State diubah menjadi empat channel biner berukuran sama
dengan papan:

1. channel dinding menandai sel yang merupakan dinding;
2. channel target menandai sel tujuan;
3. channel box menandai posisi setiap box; dan
4. channel pemain menandai posisi pemain.

Setiap sel pada channel bernilai aktif jika objek terkait berada di sel tersebut dan
tidak aktif jika objek tidak berada di sana. Dengan representasi terpisah ini, box
yang berada di atas target tetap dapat dikenali sebagai box sekaligus target, begitu
juga pemain yang berada di atas target. Informasi empat channel kemudian dikodekan
oleh retina dan frozen spiking network menjadi feature vector yang digunakan policy.

Contoh state dari level yang tersedia:

**Contoh 1: kondisi awal `level01`**

```text
#####
# @ #
# $ #
# . #
#####
```

Pada state ini, pemain berada di baris 2 kolom 3, box berada di baris 3 kolom 3,
dan target berada di baris 4 kolom 3. Dinding mengelilingi area permainan. Jika aksi
`Down` dipilih, pemain mendorong box ke bawah sehingga state berikutnya menjadi:

```text
#####
#   #
# @ #
# * #
#####
```

Simbol `*` menunjukkan box telah berada di atas target. Level selesai karena seluruh
box sudah menempati target. Pada representasi channel, posisi dinding tetap sama,
channel target tetap aktif di baris 4 kolom 3, channel box menjadi aktif di posisi
yang sama, dan channel pemain berpindah dari baris 2 kolom 3 ke baris 3 kolom 3.

**Contoh 2: kondisi awal `level02`**

```text
######
# .  #
# $$ #
# . @#
######
```

Level ini memiliki dua box dan dua target. Pemain berada di baris 4 kolom 5,
sedangkan target berada di baris 2 kolom 2 dan baris 4 kolom 2. Dua box berada
berdampingan di baris 3 kolom 3-4. Pada state ini, channel box memiliki dua sel aktif
dan channel target memiliki dua sel aktif.

**Contoh 3: box dan pemain berada di atas target**

```text
#####
#   #
# * #
# + #
#####
```

State ini menunjukkan dua kondisi khusus yang dipisahkan oleh channel: `*` berarti
sel tersebut aktif pada channel target dan channel box, sedangkan `+` berarti sel
tersebut aktif pada channel target dan channel pemain. Dengan demikian, jaringan
tidak kehilangan informasi tentang objek yang menempati target.

### Proses Pengambilan Keputusan

Untuk setiap state, proses pengambilan keputusan adalah:

1. State Sokoban diubah menjadi empat channel input: wall, target, box, dan player.
2. Retina meneruskan input ke frozen spiking network. Aktivitas spike yang
   dihasilkan menjadi feature vector berdimensi tetap.
3. Policy menghitung logit untuk empat aksi dengan `z = W x + b`.
4. Logit aksi ilegal dimask, lalu logit aksi legal diubah menjadi probabilitas
   menggunakan masked softmax yang stabil secara numerik.
5. Saat training, satu aksi dipilih secara stochastic berdasarkan probabilitas
   policy. Saat `eval` dan `play`, aksi legal dengan probabilitas terbesar dipilih
   secara greedy.

### Proses Pembelajaran

Pembelajaran dilakukan secara bertahap melalui sejumlah episode. Pada awal setiap
episode, lingkungan mengembalikan agent ke kondisi awal level. Agent kemudian
berinteraksi dengan papan: membaca kondisi saat ini, memilih aksi, menerima reward,
dan berpindah ke kondisi berikutnya. Selama fase ini, pemilihan aksi bersifat
stochastic, sehingga aksi dengan probabilitas lebih besar lebih sering dipilih,
tetapi aksi legal lainnya tetap dapat dicoba. Mekanisme ini memberi kesempatan agent
untuk mengeksplorasi strategi yang berbeda.

Setiap episode menyimpan urutan kondisi, aksi, dan reward yang dialami agent. Setelah
episode berakhir, seluruh reward digunakan untuk menilai kualitas keputusan-keputusan
sebelumnya. Reward masa depan diberi bobot yang semakin kecil berdasarkan discount
factor. Nilai default discount factor adalah `0.99`, sehingga hasil jangka panjang,
termasuk keberhasilan menyelesaikan level, tetap berpengaruh kuat terhadap pembaruan
policy.

Project ini menggunakan value baseline untuk memperkirakan hasil yang diharapkan dari
setiap kondisi. Perbedaan antara hasil aktual dan perkiraan tersebut disebut
*advantage*. Jika advantage positif, keputusan yang diambil dianggap lebih baik dari
perkiraan dan probabilitasnya dinaikkan. Jika advantage negatif, probabilitas
keputusan tersebut diturunkan. Baseline juga diperbarui agar semakin akurat dalam
memperkirakan hasil episode berikutnya.

Pembaruan parameter dilakukan setelah satu episode selesai, bukan setelah setiap
langkah. Learning rate mengatur besar perubahan policy dan baseline pada setiap
pembaruan. Jaringan retina dan jaringan spiking tetap beku; proses pembelajaran hanya
mengubah policy empat aksi dan value baseline. Seed yang sama membuat inisialisasi
jaringan ringan dan pengambilan keputusan stochastic dapat diulang secara konsisten.

### Proses Evaluasi

Evaluasi digunakan untuk mengukur kemampuan policy yang sudah dilatih tanpa mengubah
parameternya. Sistem memuat checkpoint hasil training, menggunakan level dan
konfigurasi jaringan yang dipilih, lalu menjalankan episode dari kondisi awal.
Berbeda dari training, evaluasi tidak melakukan eksplorasi dan tidak memperbarui
policy. Pada setiap kondisi, agent memilih aksi legal dengan probabilitas tertinggi,
sehingga hasil evaluasi menunjukkan perilaku terbaik yang dipilih oleh checkpoint.

Selama evaluasi, sistem mencatat apakah setiap level berhasil diselesaikan, mengalami
deadlock, atau mencapai batas langkah (`timeout`), beserta total reward, jumlah langkah,
waktu inferensi, dan status apakah level tersebut termasuk data latih (`seen_in_training`).
Laporan evaluasi lengkap dicetak dalam format JSON dan disimpan otomatis ke
`<output-dir>/evaluation.json`.

#### Indikator Evaluasi Model

Evaluator (`internal/eval`) mengukur kinerja model menggunakan lima indikator utama:

| Indikator | Field JSON | Pengukuran |
| --- | --- | --- |
| **Tingkat keberhasilan** | `success_rate` | Persentase level evaluasi yang berhasil diselesaikan (`solved_levels / total_levels × 100%`). |
| **Efisiensi langkah** | `step_efficiency` | Rata-rata jumlah langkah sampai tujuan tercapai pada level yang berhasil diselesaikan (`avg_steps_solved`), dilengkapi `min_steps_solved`, `max_steps_solved`, dan `avg_steps_all`. |
| **Konvergensi** | `convergence` | Jumlah episode yang dibutuhkan hingga performa stabil berdasarkan *rolling success rate* (window otomatis 5–20 episode) yang bertahan dalam toleransi `±5%` terhadap performa akhir (`episodes_to_converge`, `converged`, `status`). |
| **Efektivitas pelatihan** | `training_effectiveness` | Perubahan tingkat keberhasilan selama training (`delta_success_pct = final_success_pct - initial_success_pct` antara 20% episode awal dan 20% episode akhir), dilengkapi tren empat fase/kuartil (`phase_success_rates_pct`) dan perubahan rata-rata reward (`delta_avg_reward`). |
| **Generalisasi** | `generalization` | Keberhasilan pada level yang belum pernah digunakan selama training (`unseen_success_rate_pct`, `unseen_solved / unseen_total`, `unseen_avg_steps_solved`) dibandingkan level training (`seen_success_rate_pct`) beserta selisihnya (`generalization_gap_pct`). |

Untuk menghitung indikator **konvergensi**, **efektivitas pelatihan**, dan **generalisasi**,
`fly eval` secara otomatis membaca `<output-dir>/training.json` dan mendeteksi daftar
level yang pernah dipakai saat training. Contoh pengukuran lengkap termasuk generalisasi
(latih pada 6 level default lalu evaluasi pada seluruh 12 level):

```text
go run ./cmd/fly train -network-mode lightweight -levels level01,level02,level03,level04,level06,level08 -episodes 600 -max-steps 80 -learning-rate 0.01 -output-dir results/lightweight
go run ./cmd/fly eval -network-mode lightweight -levels all -max-steps 80 -output-dir results/lightweight
```

Opsi tambahan pada `fly eval`:

- `-train-levels`: menentukan manual daftar level training (dipisahkan koma) jika ingin
  meng-override deteksi otomatis dari `training.json`.
- `-training-metrics`: path khusus menuju file `training.json`.
- `-convergence-window`: ukuran *rolling window* untuk deteksi konvergensi (`0` = otomatis).
- `-convergence-tolerance`: toleransi stabilitas dalam persentase poin (default `5.0`).
- `-save-report`: menyimpan laporan JSON ke `<output-dir>/evaluation.json` (default `true`).

Perbandingan antarhasil evaluasi hanya bermakna jika level, seed, jumlah neuron,
network mode, dan checkpoint digunakan secara konsisten. Dengan cara ini, perubahan
hasil dapat dikaitkan dengan policy yang dilatih, bukan dengan perubahan konfigurasi
lingkungan atau encoder.

## Architecture

`Sokoban state -> retina encoder -> frozen LIF network -> activity vector -> masked
linear policy -> action`. The environment validates box/target counts, supports
`# . $ @ * +`, detects corner deadlocks, and enforces a configurable episode limit.

For a transition, REINFORCE uses `A_t = G_t - V(s_t)`. The policy gradient is
`-A_t * grad(log pi(a_t|s_t))`; the value head is trained toward the discounted
return. Illegal actions are excluded before softmax.

## Limitations

Connectome mode (`-network-mode connectome`) is enabled by default in `configs/default.json`
and requires a built `FLYGRAPH2` graph (`data/connectome/graph.bin` and `meta.json`);
`-network-mode lightweight` provides a fast random LIF fallback for rapid multi-level
experimentation. Training and evaluation metrics are execution outputs and are not
pre-filled with experimental claims.
