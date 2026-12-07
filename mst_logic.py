"""
Modul backend pemodelan graf, pembacaan data, dan optimasi Minimum Spanning Tree (MST)
untuk proyek Riset Operasi: Optimasi Topologi Jaringan Distribusi Kabel Listrik (PLN ke UNS).
"""

from __future__ import annotations

import heapq
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import pandas as pd

Edge = Tuple[str, str, float]
Coord = Tuple[int, int]

NODE_COORDINATES: Dict[str, Coord] = {
    "PLN (V1)": (30, 450),
    "Patung Wisnu (V2)": (130, 400),
    "Lampu Merah Girimulyo (V3)": (210, 300),
    "Bahagia Bersama Kopi (V4)": (260, 550),
    "Tugu Adipura (V5)": (320, 150),
    "Jalan Raya Solo (V6)": (370, 300),
    "Perempatan Jalan Raya Solo - Jalan Kapten Piere Tendean (V7)": (540, 350),
    "Simpang Nusukan (V8)": (500, 250),
    "Pertigaan Jalan Kapten Piere Tendean Ki Mangun Sarkoro (V9)": (460, 50),
    "Perempatan Ngemplak (V10)": (630, 380),
    "Pertigaan Jalan A.Yani - Jalan Tentara Pelajar (V11)": (710, 380),
    "Pertigaan Patung Semar (V12)": (730, 500),
    "Panggung (V13)": (810, 500),
    "Lampu Merah Dr Oen (V14)": (790, 380),
    "Tugu Tembengan (V15)": (880, 420),
    "Gerbang Depan UNS (V16)": (930, 550),
}


class UnionFind:
    """Struktur data Disjoint Set Union (Union-Find) dengan path compression dan union by rank."""

    def __init__(self, elements: List[str]) -> None:
        self.parent: Dict[str, str] = {elem: elem for elem in elements}
        self.rank: Dict[str, int] = {elem: 0 for elem in elements}

    def find(self, item: str) -> str:
        """Mencari representatif (root) dari himpunan yang memuat `item`."""
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        # Path compression iteratif agar tidak terkena batas rekursi
        curr = item
        while curr != root:
            nxt = self.parent[curr]
            self.parent[curr] = root
            curr = nxt
        return root

    def union(self, u: str, v: str) -> bool:
        """Menggabungkan himpunan `u` dan `v`. Mengembalikan True jika berhasil digabung."""
        root_u = self.find(u)
        root_v = self.find(v)
        if root_u == root_v:
            return False

        if self.rank[root_u] < self.rank[root_v]:
            self.parent[root_u] = root_v
        elif self.rank[root_u] > self.rank[root_v]:
            self.parent[root_v] = root_u
        else:
            self.parent[root_v] = root_u
            self.rank[root_u] += 1
        return True


class MSTOptimizer:
    """
    Pengelola graf tak berarah berbobot serta solver algoritma Prim & Kruskal
    untuk optimasi topologi jaringan distribusi kabel listrik.
    """

    NODE_COORDINATES: Dict[str, Coord] = NODE_COORDINATES

    def __init__(self, filepath: Optional[Union[str, Path]] = None) -> None:
        self.nodes: List[str] = []
        self._node_set: Set[str] = set()
        self.edges: List[Edge] = []
        self.adj: Dict[str, List[Tuple[str, float]]] = defaultdict(list)

        self.broken_nodes: Set[str] = set()
        self.broken_edges: Set[Tuple[str, str]] = set()
        self.node_coordinates: Dict[str, Coord] = dict(NODE_COORDINATES)

        if filepath is not None:
            self.load_from_file(filepath)

    @staticmethod
    def _edge_key(u: str, v: str) -> Tuple[str, str]:
        """Menghasilkan kunci kanonik tak berarah untuk sisi (u, v)."""
        return (u, v) if u <= v else (v, u)

    def _reset_graph(self) -> None:
        self.nodes.clear()
        self._node_set.clear()
        self.edges.clear()
        self.adj = defaultdict(list)
        self.broken_nodes.clear()
        self.broken_edges.clear()

    def _add_node(self, node_id: str) -> None:
        if node_id not in self._node_set:
            self._node_set.add(node_id)
            self.nodes.append(node_id)

    def load_from_file(self, filepath: Union[str, Path]) -> "MSTOptimizer":
        """Membaca data graf dari file teks berformat CSV 3 kolom."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"File data tidak ditemukan: {path}")
        raw_text = path.read_text(encoding="utf-8")
        return self.load_from_text(raw_text)

    def load_from_text(self, raw_text: str) -> "MSTOptimizer":
        """
        Mem-parsing teks berformat `Node_Awal, Node_Tujuan, Jarak_km`.
        Mengabaikan baris kosong dan baris metadata yang diawali `[` atau `#`.
        """
        self._reset_graph()

        for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("["):
                continue

            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 3:
                raise ValueError(
                    f"Format tidak valid pada baris {line_no}: '{raw_line}'. "
                    "Harus berformat 'Node_Awal, Node_Tujuan, Jarak_km'."
                )

            u, v, weight_str = parts
            if not u or not v:
                raise ValueError(f"Nama simpul kosong pada baris {line_no}: '{raw_line}'.")

            try:
                weight = float(weight_str)
            except ValueError as exc:
                raise ValueError(
                    f"Bobot jarak tidak valid pada baris {line_no}: '{weight_str}'."
                ) from exc

            if weight < 0:
                raise ValueError(f"Bobot jarak negatif pada baris {line_no}: {weight}.")

            self._add_node(u)
            self._add_node(v)
            self.edges.append((u, v, weight))
            self.adj[u].append((v, weight))
            if u != v:
                self.adj[v].append((u, weight))

        return self

    def get_coordinates(self, flip_y: bool = False, max_y: int = 600) -> Dict[str, Coord]:
        """
        Mengembalikan koordinat simpul. Jika `flip_y=True`, sumbu Y dibalik
        menggunakan `max_y - y` agar orientasi atas-bawah sesuai peta.
        """
        if not flip_y:
            return dict(self.node_coordinates)
        return {
            node: (x, max_y - y)
            for node, (x, y) in self.node_coordinates.items()
        }

    # ------------------------------------------------------------------
    # Fitur Simulasi Gangguan (Pemutusan Simpul / Jalur)
    # ------------------------------------------------------------------
    def set_node_broken(self, node_id: str, is_broken: bool = True) -> None:
        """Menandai atau memulihkan simpul (gardu) yang mengalami gangguan."""
        if node_id not in self._node_set:
            raise ValueError(f"Simpul '{node_id}' tidak ditemukan dalam graf.")
        if is_broken:
            self.broken_nodes.add(node_id)
        else:
            self.broken_nodes.discard(node_id)

    def set_edge_broken(self, u: str, v: str, is_broken: bool = True) -> None:
        """Menandai atau memulihkan sisi (jalur kabel) yang terputus."""
        key = self._edge_key(u, v)
        edge_exists = any(self._edge_key(eu, ev) == key for eu, ev, _ in self.edges)
        if not edge_exists:
            raise ValueError(f"Sisi '{u} <-> {v}' tidak ditemukan dalam graf.")
        if is_broken:
            self.broken_edges.add(key)
        else:
            self.broken_edges.discard(key)

    def reset_disruptions(self) -> None:
        """Memulihkan seluruh simpul dan sisi yang ditandai terganggu."""
        self.broken_nodes.clear()
        self.broken_edges.clear()

    def get_active_nodes(self) -> List[str]:
        """Mengembalikan daftar simpul yang aktif (tidak dalam status gangguan)."""
        return [node for node in self.nodes if node not in self.broken_nodes]

    def get_active_edges(self) -> List[Edge]:
        """Mengembalikan daftar sisi yang aktif (simpul ujung & sisi tidak terganggu)."""
        return [
            (u, v, w)
            for u, v, w in self.edges
            if u not in self.broken_nodes
            and v not in self.broken_nodes
            and self._edge_key(u, v) not in self.broken_edges
        ]

    def _build_active_adj(
        self, active_nodes: List[str], active_edges: List[Edge]
    ) -> Dict[str, List[Tuple[str, float]]]:
        active_adj: Dict[str, List[Tuple[str, float]]] = {n: [] for n in active_nodes}
        for u, v, w in active_edges:
            active_adj[u].append((v, w))
            if u != v:
                active_adj[v].append((u, w))
        return active_adj

    def _count_components(self, active_nodes: List[str], active_edges: List[Edge]) -> int:
        if not active_nodes:
            return 0
        uf = UnionFind(active_nodes)
        for u, v, _ in active_edges:
            uf.union(u, v)
        return len({uf.find(n) for n in active_nodes})

    @staticmethod
    def _format_step(step_num: int, u: str, v: str, weight: float, cumulative: float) -> Dict[str, Any]:
        return {
            "Langkah": step_num,
            "Simpul Asal": u,
            "Simpul Tujuan": v,
            "Bobot (km)": round(weight, 6),
            "Bobot Kumulatif (km)": round(cumulative, 6),
        }

    # ------------------------------------------------------------------
    # Algoritma Prim & Kruskal
    # ------------------------------------------------------------------
    def _prim_core(
        self, start_node: str, active_nodes: List[str], active_adj: Dict[str, List[Tuple[str, float]]]
    ) -> Tuple[List[Edge], float, List[Dict[str, Any]]]:
        visited: Set[str] = {start_node}
        min_heap: List[Tuple[float, str, str]] = []
        for neighbor, weight in active_adj[start_node]:
            heapq.heappush(min_heap, (weight, start_node, neighbor))

        mst_edges: List[Edge] = []
        steps: List[Dict[str, Any]] = []
        total_weight = 0.0
        target_nodes_count = len(active_nodes)

        while min_heap and len(visited) < target_nodes_count:
            weight, u, v = heapq.heappop(min_heap)
            if v in visited:
                continue

            visited.add(v)
            mst_edges.append((u, v, weight))
            total_weight = round(total_weight + weight, 6)
            steps.append(self._format_step(len(mst_edges), u, v, weight, total_weight))

            for next_neighbor, next_weight in active_adj[v]:
                if next_neighbor not in visited:
                    heapq.heappush(min_heap, (next_weight, v, next_neighbor))

        return mst_edges, round(total_weight, 6), steps

    def run_prim(
        self, start_node: str = "PLN (V1)", as_dataframe: bool = False
    ) -> Tuple[List[Edge], float, Union[List[Dict[str, Any]], pd.DataFrame]]:
        """
        Menjalankan algoritma Prim menggunakan priority queue (`heapq`).

        Returns:
            Tuple berisi:
            - mst_edges: Daftar sisi MST terpilih [(u, v, weight), ...]
            - total_weight: Total panjang kabel MST (km)
            - log: List of dict atau DataFrame langkah iterasi ke-1 s.d. selesai
        """
        if not self._node_set:
            empty_log: Union[List[Dict[str, Any]], pd.DataFrame] = (
                pd.DataFrame(columns=["Langkah", "Simpul Asal", "Simpul Tujuan", "Bobot (km)", "Bobot Kumulatif (km)"])
                if as_dataframe
                else []
            )
            return [], 0.0, empty_log

        active_nodes = self.get_active_nodes()
        if start_node not in self._node_set:
            if start_node == "PLN (V1)" and active_nodes:
                start_node = active_nodes[0]
            else:
                raise ValueError(f"Simpul awal '{start_node}' tidak ditemukan dalam graf.")

        if start_node in self.broken_nodes or not active_nodes:
            empty_log = (
                pd.DataFrame(columns=["Langkah", "Simpul Asal", "Simpul Tujuan", "Bobot (km)", "Bobot Kumulatif (km)"])
                if as_dataframe
                else []
            )
            return [], 0.0, empty_log

        active_edges = self.get_active_edges()
        active_adj = self._build_active_adj(active_nodes, active_edges)
        mst_edges, total_weight, steps = self._prim_core(start_node, active_nodes, active_adj)

        log: Union[List[Dict[str, Any]], pd.DataFrame] = pd.DataFrame(steps) if as_dataframe else steps
        return mst_edges, total_weight, log

    def _kruskal_core(
        self, active_nodes: List[str], active_edges: List[Edge]
    ) -> Tuple[List[Edge], float, List[Dict[str, Any]]]:
        sorted_edges = sorted(active_edges, key=lambda edge: (edge[2], edge[0], edge[1]))
        uf = UnionFind(active_nodes)

        mst_edges: List[Edge] = []
        steps: List[Dict[str, Any]] = []
        total_weight = 0.0
        max_edges = max(0, len(active_nodes) - 1)

        for u, v, weight in sorted_edges:
            if uf.union(u, v):
                mst_edges.append((u, v, weight))
                total_weight = round(total_weight + weight, 6)
                steps.append(self._format_step(len(mst_edges), u, v, weight, total_weight))
                if len(mst_edges) == max_edges:
                    break

        return mst_edges, round(total_weight, 6), steps

    def run_kruskal(
        self, as_dataframe: bool = False
    ) -> Tuple[List[Edge], float, Union[List[Dict[str, Any]], pd.DataFrame]]:
        """
        Menjalankan algoritma Kruskal menggunakan struktur data `UnionFind`.

        Returns:
            Tuple berisi:
            - mst_edges: Daftar sisi MST terpilih [(u, v, weight), ...]
            - total_weight: Total panjang kabel MST (km)
            - log: List of dict atau DataFrame langkah iterasi ke-1 s.d. selesai
        """
        active_nodes = self.get_active_nodes()
        if not active_nodes:
            empty_log: Union[List[Dict[str, Any]], pd.DataFrame] = (
                pd.DataFrame(columns=["Langkah", "Simpul Asal", "Simpul Tujuan", "Bobot (km)", "Bobot Kumulatif (km)"])
                if as_dataframe
                else []
            )
            return [], 0.0, empty_log

        active_edges = self.get_active_edges()
        mst_edges, total_weight, steps = self._kruskal_core(active_nodes, active_edges)

        log: Union[List[Dict[str, Any]], pd.DataFrame] = pd.DataFrame(steps) if as_dataframe else steps
        return mst_edges, total_weight, log

    # ------------------------------------------------------------------
    # Benchmark & Evaluasi Jaringan Lengkap
    # ------------------------------------------------------------------
    def benchmark(self, iterations: int = 1000, start_node: str = "PLN (V1)") -> Dict[str, Any]:
        """
        Mengukur rata-rata waktu komputasi algoritma Prim vs. Kruskal dalam milidetik (ms)
        menggunakan `time.perf_counter()`.
        """
        if iterations <= 0:
            raise ValueError("Jumlah iterasi benchmark harus lebih dari 0.")

        active_nodes = self.get_active_nodes()
        active_edges = self.get_active_edges()
        active_adj = self._build_active_adj(active_nodes, active_edges)

        resolved_start = start_node
        if resolved_start not in self._node_set and resolved_start == "PLN (V1)" and active_nodes:
            resolved_start = active_nodes[0]
        elif resolved_start not in self._node_set and self._node_set:
            raise ValueError(f"Simpul awal '{start_node}' tidak ditemukan dalam graf.")

        can_run_prim = bool(active_nodes) and resolved_start not in self.broken_nodes

        t0 = time.perf_counter()
        if can_run_prim:
            for _ in range(iterations):
                self._prim_core(resolved_start, active_nodes, active_adj)
        prim_total_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        if active_nodes:
            for _ in range(iterations):
                self._kruskal_core(active_nodes, active_edges)
        kruskal_total_ms = (time.perf_counter() - t1) * 1000.0

        prim_avg_ms = prim_total_ms / iterations
        kruskal_avg_ms = kruskal_total_ms / iterations

        if prim_avg_ms < kruskal_avg_ms:
            faster = "Prim"
            speedup = kruskal_avg_ms / prim_avg_ms if prim_avg_ms > 0 else float("inf")
        elif kruskal_avg_ms < prim_avg_ms:
            faster = "Kruskal"
            speedup = prim_avg_ms / kruskal_avg_ms if kruskal_avg_ms > 0 else float("inf")
        else:
            faster = "Setara"
            speedup = 1.0

        return {
            "iterations": iterations,
            "prim_total_ms": round(prim_total_ms, 6),
            "kruskal_total_ms": round(kruskal_total_ms, 6),
            "prim_avg_ms": round(prim_avg_ms, 6),
            "kruskal_avg_ms": round(kruskal_avg_ms, 6),
            "faster_algorithm": faster,
            "speedup_ratio": round(speedup, 4),
        }

    def evaluate_network(
        self,
        harga_kabel_per_meter: float = 85000,
        iterations: int = 1000,
        start_node: str = "PLN (V1)",
    ) -> Dict[str, Any]:
        """
        Menghitung seluruh metrik evaluasi jaringan distribusi listrik (MST vs. jaringan awal),
        termasuk penghematan kabel & biaya, efisiensi reduksi, bilangan siklomatik, daftar sisi
        redundan (backup paths), kompleksitas teoretis, serta benchmark waktu komputasi.
        """
        active_nodes = self.get_active_nodes()
        active_edges = self.get_active_edges()

        v_count = len(active_nodes)
        e_count = len(active_edges)
        num_components = self._count_components(active_nodes, active_edges)
        is_connected = v_count > 0 and num_components == 1

        w_awal = round(sum(w for _, _, w in active_edges), 6)

        prim_edges, w_prim, prim_log = self.run_prim(start_node=start_node, as_dataframe=False)
        kruskal_edges, w_kruskal, kruskal_log = self.run_kruskal(as_dataframe=False)

        # Gunakan Kruskal sebagai referensi forest/tree global saat membandingkan sisi redundan
        # (pada graf terhubung, w_prim == w_kruskal)
        w_mst = w_prim if is_connected else w_kruskal
        reference_mst_edges = prim_edges if is_connected else kruskal_edges

        delta_w = round(w_awal - w_mst, 6)
        efisiensi_persen = round((1.0 - (w_mst / w_awal)) * 100.0, 4) if w_awal > 0 else 0.0

        biaya_awal_rp = round(w_awal * 1000.0 * harga_kabel_per_meter, 2)
        biaya_mst_rp = round(w_mst * 1000.0 * harga_kabel_per_meter, 2)
        penghematan_biaya_rp = round(delta_w * 1000.0 * harga_kabel_per_meter, 2)

        # Bilangan siklomatik: mu = |E| - |V| + 1 (untuk graf terhubung; + c secara umum)
        cyclomatic_standard = e_count - v_count + 1 if v_count > 0 else 0
        cyclomatic_general = e_count - v_count + num_components if v_count > 0 else 0

        # Identifikasi sisi redundan (sisi aktif yang tidak terpilih pada MST)
        remaining_mst_keys: Dict[Tuple[Tuple[str, str], float], int] = defaultdict(int)
        for u, v, w in reference_mst_edges:
            remaining_mst_keys[(self._edge_key(u, v), w)] += 1

        redundant_edges_raw: List[Edge] = []
        for u, v, w in active_edges:
            edge_sig = (self._edge_key(u, v), w)
            if remaining_mst_keys.get(edge_sig, 0) > 0:
                remaining_mst_keys[edge_sig] -= 1
            else:
                redundant_edges_raw.append((u, v, w))

        redundant_edges_sorted = sorted(redundant_edges_raw, key=lambda edge: (edge[2], edge[0], edge[1]))
        redundant_edges_detail = [
            {
                "Simpul Asal": u,
                "Simpul Tujuan": v,
                "Bobot (km)": round(w, 6),
                "Estimasi Biaya (Rp)": round(w * 1000.0 * harga_kabel_per_meter, 2),
            }
            for u, v, w in redundant_edges_sorted
        ]

        rasio_redundansi_persen = (
            round((len(redundant_edges_detail) / e_count) * 100.0, 4) if e_count > 0 else 0.0
        )

        bench = self.benchmark(iterations=iterations, start_node=start_node)

        return {
            "jumlah_simpul": v_count,
            "jumlah_sisi_awal": e_count,
            "jumlah_komponen": num_components,
            "is_connected": is_connected,
            "total_panjang_awal_km": w_awal,
            "total_panjang_mst_prim_km": w_prim,
            "total_panjang_mst_kruskal_km": w_kruskal,
            "total_panjang_mst_km": w_mst,
            "selisih_penghematan_km": delta_w,
            "efisiensi_reduksi_persen": efisiensi_persen,
            "harga_kabel_per_meter": harga_kabel_per_meter,
            "biaya_awal_rp": biaya_awal_rp,
            "biaya_mst_rp": biaya_mst_rp,
            "penghematan_biaya_rp": penghematan_biaya_rp,
            "bilangan_siklomatik": cyclomatic_standard if is_connected else cyclomatic_general,
            "jumlah_sisi_redundan": len(redundant_edges_detail),
            "rasio_redundansi_persen": rasio_redundansi_persen,
            "sisi_redundan": redundant_edges_detail,
            "kompleksitas_teoretis": {
                "Prim": "O(E log V)",
                "Kruskal": "O(E log E)",
            },
            "waktu_komputasi_ms": {
                "Prim": bench["prim_avg_ms"],
                "Kruskal": bench["kruskal_avg_ms"],
            },
            "benchmark": bench,
            "mst_edges_prim": prim_edges,
            "mst_edges_kruskal": kruskal_edges,
            "log_prim": prim_log,
            "log_kruskal": kruskal_log,
            "broken_nodes": sorted(self.broken_nodes),
            "broken_edges": [list(edge) for edge in sorted(self.broken_edges)],
        }
