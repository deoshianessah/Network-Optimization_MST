"""
uji_skenario.py
Menjalankan ulang seluruh pengujian yang dipakai pada Bab IV laporan:
  Skenario 1 : kondisi normal (Prim dari V1, harga Rp 85.000/m, 1000 iterasi benchmark)
  Skenario 2 : memutus 23 segmen satu per satu, hitung ulang MST dan keterhubungan
  Skenario 3 : benchmark 7 pengujian x 1000 iterasi
  Tambahan   : enumerasi seluruh kombinasi 15 sisi dari 23 sisi untuk mengecek keunikan MST

Cara pakai (dari folder yang sama dengan mst_logic.py dan data.txt):
    python uji_skenario.py
    python uji_skenario.py --lewati-enumerasi     (lebih cepat, tanpa cek keunikan)

Catatan: angka waktu (Skenario 3) akan sedikit berbeda pada setiap komputer dan setiap kali dijalankan.
"""
import argparse
import os
import re
import sys
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mst_logic import MSTOptimizer

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.txt")
HARGA_PER_METER = 85000
ITERASI = 1000
PENGULANGAN = 7


def kode(nama):
    """Ambil kode simpul, misalnya 'Patung Wisnu (V2)' menjadi 'V2'."""
    return re.search(r"\((V\d+)\)", nama).group(1)


def idn(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def skenario_1():
    print("=" * 70)
    print("SKENARIO 1: KONDISI NORMAL")
    print("=" * 70)
    o = MSTOptimizer(DATA)
    r = o.evaluate_network(HARGA_PER_METER, ITERASI)
    print(f"Jumlah simpul                : {len(o.nodes)}")
    print(f"Jumlah sisi                  : {len(o.edges)}")
    print(f"Panjang kabel awal           : {idn(r['total_panjang_awal_km'])} km")
    print(f"Panjang kabel MST            : {idn(r['total_panjang_mst_km'])} km")
    print(f"Penghematan                  : {idn(r['selisih_penghematan_km'])} km")
    print(f"Efisiensi reduksi            : {idn(r['efisiensi_reduksi_persen'], 2)} %")
    print(f"Biaya awal                   : Rp {r['biaya_awal_rp']:,.0f}".replace(",", "."))
    print(f"Biaya MST                    : Rp {r['biaya_mst_rp']:,.0f}".replace(",", "."))
    print(f"Penghematan biaya            : Rp {r['penghematan_biaya_rp']:,.0f}".replace(",", "."))
    print(f"Jumlah sisi redundan         : {len(r['sisi_redundan'])}")
    prim = {frozenset((kode(u), kode(v))) for u, v, _ in r["mst_edges_prim"]}
    kruskal = {frozenset((kode(u), kode(v))) for u, v, _ in r["mst_edges_kruskal"]}
    print(f"Sisi MST Prim = Kruskal      : {prim == kruskal}")
    print("\nIterasi Prim:")
    for s in r["log_prim"]:
        print(f"  {s['Langkah']:>2}. {kode(s['Simpul Asal'])} -> {kode(s['Simpul Tujuan'])}"
              f"  {idn(s['Bobot (km)'])} km  (kumulatif {idn(s['Bobot Kumulatif (km)'])})")
    return o, r, prim


def skenario_2(o, prim):
    print("\n" + "=" * 70)
    print("SKENARIO 2: MEMUTUS 23 SEGMEN SATU PER SATU")
    print("=" * 70)
    print(f"{'Segmen':<12}{'Jenis':<10}{'Keterhubungan':<22}{'MST baru (km)':>14}{'Selisih (km)':>14}")
    for u, v, w in o.edges:
        o2 = MSTOptimizer(DATA)
        o2.set_edge_broken(u, v, True)
        ev = o2.evaluate_network(HARGA_PER_METER, 10)
        jenis = "MST" if frozenset((kode(u), kode(v))) in prim else "Redundan"
        nama = f"{kode(u)} dan {kode(v)}"
        if not ev["is_connected"]:
            print(f"{nama:<12}{jenis:<10}{'Terpisah, ' + str(ev['jumlah_komponen']) + ' komponen':<22}"
                  f"{'-':>14}{'-':>14}")
        else:
            selisih = ev["total_panjang_mst_km"] - 12.756
            print(f"{nama:<12}{jenis:<10}{'Tetap terhubung':<22}"
                  f"{idn(ev['total_panjang_mst_km']):>14}{selisih:>+14.3f}")


def skenario_3():
    print("\n" + "=" * 70)
    print(f"SKENARIO 3: BENCHMARK {PENGULANGAN} PENGUJIAN x {ITERASI} ITERASI")
    print("=" * 70)
    o = MSTOptimizer(DATA)
    hasil = []
    print(f"{'Uji':<6}{'Prim (ms)':>12}{'Kruskal (ms)':>14}{'Prim lebih cepat':>20}")
    for i in range(PENGULANGAN):
        b = o.benchmark(ITERASI)
        hasil.append((b["prim_avg_ms"], b["kruskal_avg_ms"]))
        print(f"{i + 1:<6}{b['prim_avg_ms']:>12.6f}{b['kruskal_avg_ms']:>14.6f}"
              f"{b['kruskal_avg_ms'] / b['prim_avg_ms']:>17.2f} kali")
    pm = sum(h[0] for h in hasil) / len(hasil)
    km = sum(h[1] for h in hasil) / len(hasil)
    print(f"{'Rata2':<6}{pm:>12.6f}{km:>14.6f}{km / pm:>17.2f} kali")


def enumerasi(o, bobot_mst=12.756):
    print("\n" + "=" * 70)
    print("CEK KEUNIKAN MST (ENUMERASI SEMUA KOMBINASI 15 SISI DARI 23 SISI)")
    print("=" * 70)
    edges = [(kode(u), kode(v), w) for u, v, w in o.edges]
    n = len(o.nodes)

    def pohon(pilih):
        induk = {}

        def cari(x):
            while induk.get(x, x) != x:
                induk[x] = induk.get(induk[x], induk[x])
                x = induk[x]
            return x

        for i in pilih:
            a, b = cari(edges[i][0]), cari(edges[i][1])
            if a == b:
                return False
            induk[a] = b
        return True

    total = cocok = 0
    for pilih in combinations(range(len(edges)), n - 1):
        total += 1
        if abs(sum(edges[i][2] for i in pilih) - bobot_mst) < 1e-6 and pohon(pilih):
            cocok += 1
    print(f"Kombinasi diperiksa                    : {total:,}".replace(",", "."))
    print(f"Pohon rentang dengan bobot {idn(bobot_mst)} km : {cocok}")
    print("MST bersifat unik" if cocok == 1 else "MST TIDAK unik")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lewati-enumerasi", action="store_true")
    args = ap.parse_args()
    o, r, prim = skenario_1()
    skenario_2(o, prim)
    skenario_3()
    if not args.lewati_enumerasi:
        enumerasi(o)
