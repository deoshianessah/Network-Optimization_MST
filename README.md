# Optimasi Topologi Jaringan Distribusi Kabel Listrik (PLN → UNS)

Proyek Riset Operasi untuk memodelkan jaringan distribusi kabel listrik sebagai graf tak berarah berbobot (*undirected weighted graph*) dan mencari topologi paling hemat menggunakan algoritma **Minimum Spanning Tree (MST)**: **Prim** dan **Kruskal**.

---

## Struktur Proyek

| File | Deskripsi |
| :--- | :--- |
| `data.txt` | Data jaringan awal berformat CSV 3 kolom (`Node_Awal, Node_Tujuan, Jarak_km`) yang memuat **16 simpul** (`PLN (V1)` hingga `Gerbang Depan UNS (V16)`) dan **23 segmen kabel**. |
| `mst_logic.py` | Modul backend berisi `NODE_COORDINATES`, kelas `UnionFind`, serta kelas `MSTOptimizer` untuk parsing data, simulasi gangguan, algoritma Prim & Kruskal, *benchmarking*, dan evaluasi metrik jaringan. |
| `app.py` | Antarmuka web interaktif berbasis **Streamlit** dan **Plotly** untuk visualisasi topologi sebelum/sesudah optimasi, simulasi gangguan segmen, tabel perbandingan metrik, log iterasi, serta ekspor CSV. |
| `requirements.txt` | Daftar dependensi Python (`streamlit`, `plotly`, `pandas`). |

---

## Alur Program

```mermaid
flowchart TD
    A["1. Input Data Graf (data.txt / Upload / Text Area)"] --> B["2. Parsing CSV & Pemodelan Graf (MSTOptimizer)"]
    B --> C["3. Simulasi Gangguan Opsional (set_edge_broken / set_node_broken)"]
    C --> D["4a. Algoritma Prim (heapq)"]
    C --> E["4b. Algoritma Kruskal (UnionFind)"]
    D --> F["5. Benchmark Waktu & Evaluasi Metrik (evaluate_network)"]
    E --> F
    F --> G["6. Dashboard Streamlit: KPI, Grafik Side-by-Side, Tabel, & Ekspor CSV"]
```

Secara rinci, alur kerja aplikasi berjalan dalam tahapan berikut:

1. **Pembacaan & Pemodelan Data (`MSTOptimizer.load_from_file` / `load_from_text`)**
   - Membaca baris data `Node_Awal, Node_Tujuan, Jarak_km` sambil mengabaikan baris kosong serta baris komentar/metadata yang diawali `#` atau `[`.
   - Membangun daftar simpul (`nodes`), daftar sisi (`edges`), serta *adjacency list* (`adj`) untuk graf tak berarah berbobot.
   - Memetakan setiap simpul ke koordinat tetap `NODE_COORDINATES` (dengan opsi `flip_y=True` pada `get_coordinates()` agar orientasi atas-bawah sesuai peta).

2. **Simulasi Gangguan (Opsional)**
   - Melalui sidebar (`Simulasi Pemutusan Segmen Kabel`) atau metode `set_edge_broken()` / `set_node_broken()`, pengguna dapat memutus jalur tertentu.
   - Sistem otomatis menyaring subgraf aktif yang tersisa, memeriksa keterhubungan jaringan, dan menghitung ulang MST beserta jalur alternatifnya.

3. **Komputasi MST & Benchmark (`run_prim`, `run_kruskal`, `benchmark`)**
   - **Algoritma Prim (`run_prim`)**: Memulai ekspansi pohon dari simpul awal terpilih (default `"PLN (V1)"`) menggunakan *priority queue* (`heapq`) dengan kompleksitas $O(E \log V)$.
   - **Algoritma Kruskal (`run_kruskal`)**: Mengurutkan sisi dari bobot terkecil lalu menggabungkan himpunan simpul menggunakan *Disjoint Set* (`UnionFind`) dengan kompleksitas $O(E \log E)$.
   - Keduanya menghasilkan daftar sisi MST terpilih, total bobot (km), dan log iterasi langkah ke-$1$ hingga ke-$(n-1)$.
   - **`benchmark(iterations)`**: Mengukur rata-rata waktu komputasi Prim dan Kruskal dalam milidetik (`ms`) menggunakan `time.perf_counter()`.

4. **Evaluasi Jaringan Lengkap (`evaluate_network`)**
   - Menghitung total panjang kabel awal ($W_{\text{awal}}$), panjang kabel MST ($W_{\text{MST}}$), selisih penghematan ($\Delta W$), efisiensi reduksi (%), estimasi biaya kabel dan penghematan dalam Rupiah (`harga_kabel_per_meter`), bilangan siklomatik ($\mu = |E| - |V| + 1$), rasio redundansi (%), serta daftar sisi redundan sebagai rekomendasi jalur cadangan (*fault recovery*).
   - Pada konfigurasi default `data.txt` (harga kabel Rp 85.000/m), jaringan awal sepanjang **28,645 km** (23 segmen) dioptimasi menjadi **12,756 km** (15 segmen) — menghemat **15,889 km** (**55,47%**) atau sekitar **Rp 1.350.565.000**, dengan **8 sisi redundan** (**34,78%**).

5. **Visualisasi & Ekspor (`app.py`)**
   - Menampilkan **4 KPI Cards**, dua grafik Plotly berdampingan (**Topologi Jaringan Awal** vs **Topologi Hasil Optimasi MST**), **Tabel Rekapitulasi Evaluasi**, 3 tab rincian (**Iterasi Prim**, **Iterasi Kruskal**, **Jalur Cadangan**), serta tombol unduh hasil ke file `.csv`.

---

## Cara Menjalankan

### 1. Prasyarat
- **Python 3.10+** (direkomendasikan menggunakan Python yang terpasang di sistem, misalnya `C:\Python314\python.exe`).

### 2. Instalasi Dependensi
Masuk ke direktori proyek lalu pasang paket yang dibutuhkan:

```powershell
cd "D:\0. KULIAH\SEMESTER 5\RISOP\PROJECT\Network-Optimization_MST"
pip install -r requirements.txt
```

*(Jika di Windows terdapat beberapa versi Python, pastikan menggunakan Python yang sama dengan tempat dependensi dipasang, misalnya `C:\Python314\python.exe -m pip install -r requirements.txt`.)*

### 3. Menjalankan Aplikasi Web (Streamlit)
Jalankan perintah berikut dari dalam folder `Network-Optimization_MST`:

```powershell
streamlit run app.py
```

Setelah dijalankan, Streamlit akan membuka dashboard di browser pada alamat lokal (umumnya `http://localhost:8501`).

### 4. Contoh Penggunaan Modul Backend Secara Langsung (Opsional)
Jika ingin memanggil logika optimasi langsung dari skrip Python:

```python
from mst_logic import MSTOptimizer

optimizer = MSTOptimizer("data.txt")
hasil = optimizer.evaluate_network(harga_kabel_per_meter=85000, iterations=1000)

print("Panjang Awal (km):", hasil["total_panjang_awal_km"])
print("Panjang MST (km):", hasil["total_panjang_mst_km"])
print("Penghematan (km):", hasil["selisih_penghematan_km"])
print("Efisiensi (%):", hasil["efisiensi_reduksi_persen"])
```
