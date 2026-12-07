"""
Antarmuka web interaktif berbasis Streamlit untuk proyek Riset Operasi:
Optimasi Topologi Jaringan Distribusi Kabel Listrik (PLN ke UNS) menggunakan
algoritma Prim dan Kruskal (Minimum Spanning Tree).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from mst_logic import Edge, MSTOptimizer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = BASE_DIR / "data.txt"

st.set_page_config(
    page_title="Optimasi Jaringan Kabel Listrik PLN–UNS (MST)",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(248, 250, 252, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.3);
        border-radius: 10px;
        padding: 14px 16px;
    }
    .report-subtitle {
        color: #64748b;
        font-size: 0.98rem;
        margin-top: -8px;
        margin-bottom: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_rupiah(value: float) -> str:
    """Memformat angka menjadi format mata uang Rupiah Indonesia."""
    return f"Rp {value:,.0f}".replace(",", ".")


def extract_node_code(node_name: str) -> str:
    """Mengambil kode ringkas simpul seperti 'V1'..'V16' dari nama lokasi lengkap."""
    match = re.search(r"\((V\d+)\)", node_name)
    if match:
        return match.group(1)
    return node_name[:4].strip()


def resolve_coordinates(
    nodes: List[str], optimizer: MSTOptimizer
) -> Dict[str, Tuple[float, float]]:
    """
    Mengambil koordinat tetap dari `NODE_COORDINATES` dengan sumbu Y dibalik
    agar orientasi peta sesuai atas-bawah, serta fallback melingkar untuk simpul kustom.
    """
    coords: Dict[str, Tuple[float, float]] = {
        k: (float(x), float(y))
        for k, (x, y) in optimizer.get_coordinates(flip_y=True, max_y=600).items()
    }
    missing = [n for n in nodes if n not in coords]
    if missing:
        cx, cy, radius = 480.0, 300.0, 220.0
        total = len(missing)
        for idx, node in enumerate(missing):
            angle = (2.0 * math.pi * idx) / max(1, total)
            coords[node] = (cx + radius * math.cos(angle), cy + radius * math.sin(angle))
    return coords


def edge_key(u: str, v: str) -> Tuple[str, str]:
    """Menghasilkan kunci kanonik tak berarah untuk pencocokan sisi."""
    return (u, v) if u <= v else (v, u)


def _compute_label_positions(
    labeled_edges: List[Tuple[Edge, str, str]],
    coords: Dict[str, Tuple[float, float]],
    all_nodes: List[str],
) -> List[Tuple[float, float, float, float, Edge, str, str]]:
    """
    Menghitung posisi label bobot sisi pada ruang piksel agar seluruh kode
    simpul (V1..V16) dan label jarak tetap terbaca jelas tanpa saling menutupi.
    """
    if not labeled_edges:
        return []

    node_pts = [coords[n] for n in all_nodes]
    all_x = [p[0] for p in node_pts] or [0.0, 960.0]
    all_y = [p[1] for p in node_pts] or [0.0, 600.0]
    span_x = max(100.0, (max(all_x) - min(all_x)) + 150.0)
    span_y = max(100.0, (max(all_y) - min(all_y)) + 120.0)

    # Estimasi skala piksel area plot kolom setengah lebar (~440x490 px)
    px_x = 440.0 / span_x
    px_y = 490.0 / span_y

    state: List[List[float]] = []
    for idx, (edge, _, _) in enumerate(labeled_edges):
        u, v, _ = edge
        x0, y0 = coords[u]
        x1, y1 = coords[v]
        mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        pdx, pdy = (x1 - x0) * px_x, (y1 - y0) * px_y
        plen = math.hypot(pdx, pdy) or 1.0
        sign = 1.0 if idx % 2 == 0 else -1.0
        nx_px, ny_px = (-pdy / plen) * sign, (pdx / plen) * sign
        state.append([mx + (nx_px * 26.0) / px_x, my + (ny_px * 26.0) / px_y, mx, my])

    # Jarak bebas minimum dalam piksel: badge (~48x16 px) terhadap node (r~12 px) & sesama badge
    node_rx_px, node_ry_px = 40.0, 24.0
    lbl_rx_px, lbl_ry_px = 56.0, 22.0

    for _ in range(250):
        for i, (lx, ly, mx, my) in enumerate(state):
            fx_px = ((mx - lx) * px_x) * 0.035
            fy_px = ((my - ly) * px_y) * 0.035

            # Tolak menjauh dari seluruh lingkaran simpul
            for nx_p, ny_p in node_pts:
                dx_px = (lx - nx_p) * px_x
                dy_px = (ly - ny_p) * px_y
                ox = node_rx_px - abs(dx_px)
                oy = node_ry_px - abs(dy_px)
                if ox > 0 and oy > 0:
                    if ox < oy:
                        fx_px += (1.0 if dx_px >= 0 else -1.0) * ox * 0.55
                    else:
                        fy_px += (1.0 if dy_px >= 0 else -1.0) * oy * 0.55

            # Tolak menjauh dari label sisi lain
            for j, (ox_d, oy_d, _, _) in enumerate(state):
                if i == j:
                    continue
                dx_px = (lx - ox_d) * px_x
                dy_px = (ly - oy_d) * px_y
                ox = lbl_rx_px - abs(dx_px)
                oy = lbl_ry_px - abs(dy_px)
                if ox > 0 and oy > 0:
                    if ox < oy:
                        fx_px += (1.0 if dx_px >= 0 else -1.0) * ox * 0.45
                    else:
                        fy_px += (1.0 if dy_px >= 0 else -1.0) * oy * 0.45

            state[i][0] += fx_px / px_x
            state[i][1] += fy_px / px_y

    return [
        (lx, ly, mx, my, edge, label_color, border_color)
        for (lx, ly, mx, my), (edge, label_color, border_color) in zip(state, labeled_edges)
    ]


def build_network_figure(
    title: str,
    nodes: List[str],
    coords: Dict[str, Tuple[float, float]],
    primary_edges: List[Edge],
    primary_label: str,
    primary_color: str,
    primary_width: float,
    redundant_edges: Optional[List[Edge]] = None,
    broken_edges: Optional[List[Edge]] = None,
) -> go.Figure:
    """Membangun visualisasi topologi graf interaktif menggunakan Plotly."""
    fig = go.Figure()

    def add_edge_layer(
        edges_list: List[Edge],
        name: str,
        color: str,
        width: float,
        dash: str,
        status_text: str,
    ) -> None:
        if not edges_list:
            return

        x_lines: List[Optional[float]] = []
        y_lines: List[Optional[float]] = []
        mid_x: List[float] = []
        mid_y: List[float] = []
        mid_hovers: List[str] = []

        for u, v, w in edges_list:
            x0, y0 = coords[u]
            x1, y1 = coords[v]
            x_lines.extend([x0, x1, None])
            y_lines.extend([y0, y1, None])
            mid_x.append((x0 + x1) / 2.0)
            mid_y.append((y0 + y1) / 2.0)
            mid_hovers.append(
                f"<b>{u} ↔ {v}</b><br>Panjang Kabel: {w:.3f} km<br>Status: {status_text}"
            )

        fig.add_trace(
            go.Scatter(
                x=x_lines,
                y=y_lines,
                mode="lines",
                name=name,
                line=dict(color=color, width=width, dash=dash),
                hoverinfo="skip",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=mid_x,
                y=mid_y,
                mode="markers",
                marker=dict(size=12, color="rgba(0,0,0,0)"),
                hovertext=mid_hovers,
                hoverinfo="text",
                showlegend=False,
            )
        )

    # 1. Layer sisi redundan (garis putus-putus abu-abu) jika diaktifkan
    if redundant_edges:
        add_edge_layer(
            redundant_edges,
            name="Sisi Redundan (Cadangan)",
            color="#94A3B8",
            width=1.8,
            dash="dash",
            status_text="Dieliminasi (Jalur Cadangan)",
        )

    # 2. Layer sisi terputus akibat simulasi gangguan
    if broken_edges:
        add_edge_layer(
            broken_edges,
            name="Segmen Terputus (Simulasi)",
            color="#EF4444",
            width=2.4,
            dash="dot",
            status_text="Terputus (Simulasi Gangguan)",
        )

    # 3. Layer sisi utama (Jaringan Awal atau MST aktif)
    add_edge_layer(
        primary_edges,
        name=primary_label,
        color=primary_color,
        width=primary_width,
        dash="solid",
        status_text=primary_label,
    )

    # 4. Layer simpul: PLN (Merah), UNS (Biru), Simpul lain (Oranye)
    node_groups = [
        ("Sumber PLN (V1)", "#DC2626", 24, lambda n: n == "PLN (V1)"),
        ("Tujuan UNS (V16)", "#2563EB", 24, lambda n: n == "Gerbang Depan UNS (V16)"),
        (
            "Simpul Persimpangan",
            "#F97316",
            20,
            lambda n: n not in {"PLN (V1)", "Gerbang Depan UNS (V16)"},
        ),
    ]

    for group_name, marker_color, marker_size, predicate in node_groups:
        group_nodes = [n for n in nodes if predicate(n)]
        if not group_nodes:
            continue

        fig.add_trace(
            go.Scatter(
                x=[coords[n][0] for n in group_nodes],
                y=[coords[n][1] for n in group_nodes],
                mode="markers+text",
                name=group_name,
                text=[extract_node_code(n) for n in group_nodes],
                textposition="middle center",
                textfont=dict(size=8.5, color="#FFFFFF", family="Arial Black, sans-serif"),
                hovertext=[
                    f"<b>{n}</b><br>Kode: {extract_node_code(n)}<br>"
                    f"Koordinat: ({coords[n][0]:.0f}, {coords[n][1]:.0f})"
                    for n in group_nodes
                ],
                hoverinfo="text",
                marker=dict(
                    size=marker_size,
                    color=marker_color,
                    line=dict(color="#FFFFFF", width=2),
                ),
            )
        )

    # 5. Label jarak berbentuk badge rapi anti-tumpuk di atas seluruh node & garis
    edges_to_label: List[Tuple[Edge, str, str]] = [
        (edge, "#0F172A", "rgba(148, 163, 184, 0.7)") for edge in primary_edges
    ]
    if broken_edges:
        edges_to_label.extend(
            (edge, "#DC2626", "rgba(239, 68, 68, 0.7)") for edge in broken_edges
        )

    placed_labels = _compute_label_positions(edges_to_label, coords, nodes)
    for lx, ly, mx, my, (_, _, w), text_color, border_color in placed_labels:
        dist_label = f"{w:.3f}".rstrip("0").rstrip(".") + " km"
        fig.add_annotation(
            x=mx,
            y=my,
            xref="x",
            yref="y",
            ax=lx,
            ay=ly,
            axref="x",
            ayref="y",
            text=dist_label,
            showarrow=True,
            arrowhead=0,
            arrowwidth=1,
            arrowcolor="rgba(100, 116, 139, 0.55)",
            font=dict(size=8.5, color=text_color),
            bgcolor="rgba(255, 255, 255, 0.90)",
            bordercolor=border_color,
            borderwidth=1,
            borderpad=1.5,
        )

    all_x = [coords[n][0] for n in nodes] + [item[0] for item in placed_labels]
    all_y = [coords[n][1] for n in nodes] + [item[1] for item in placed_labels]
    if not all_x:
        all_x = [0.0, 960.0]
    if not all_y:
        all_y = [0.0, 600.0]
    pad_x = 75.0
    pad_y = 60.0

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#0F172A"), x=0.02, y=0.96),
        plot_bgcolor="#F8FAFC",
        paper_bgcolor="#FFFFFF",
        height=600,
        margin=dict(l=12, r=12, t=48, b=60),
        hovermode="closest",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.02,
            xanchor="center",
            x=0.5,
            font=dict(size=10, color="#1E293B"),
        ),
        xaxis=dict(
            range=[min(all_x) - pad_x, max(all_x) + pad_x],
            showgrid=False,
            zeroline=False,
            showticklabels=False,
        ),
        yaxis=dict(
            range=[min(all_y) - pad_y, max(all_y) + pad_y],
            showgrid=False,
            zeroline=False,
            showticklabels=False,
        ),
    )
    return fig


def build_evaluation_table(eval_res: dict, harga_kabel: float) -> pd.DataFrame:
    """Menyusun tabel perbandingan komprehensif Jaringan Awal vs. Prim vs. Kruskal."""
    rows = [
        {
            "Metrik Evaluasi": "Jumlah Simpul Aktif (|V|)",
            "Jaringan Awal": f"{eval_res['jumlah_simpul']}",
            "Algoritma Prim": f"{eval_res['jumlah_simpul']}",
            "Algoritma Kruskal": f"{eval_res['jumlah_simpul']}",
        },
        {
            "Metrik Evaluasi": "Jumlah Sisi Terpakai (|E|)",
            "Jaringan Awal": f"{eval_res['jumlah_sisi_awal']}",
            "Algoritma Prim": f"{len(eval_res['mst_edges_prim'])}",
            "Algoritma Kruskal": f"{len(eval_res['mst_edges_kruskal'])}",
        },
        {
            "Metrik Evaluasi": "Total Panjang Kabel (km)",
            "Jaringan Awal": f"{eval_res['total_panjang_awal_km']:.3f} km",
            "Algoritma Prim": f"{eval_res['total_panjang_mst_prim_km']:.3f} km",
            "Algoritma Kruskal": f"{eval_res['total_panjang_mst_kruskal_km']:.3f} km",
        },
        {
            "Metrik Evaluasi": "Estimasi Biaya Kabel (Rp)",
            "Jaringan Awal": format_rupiah(eval_res["biaya_awal_rp"]),
            "Algoritma Prim": format_rupiah(
                eval_res["total_panjang_mst_prim_km"] * 1000.0 * harga_kabel
            ),
            "Algoritma Kruskal": format_rupiah(
                eval_res["total_panjang_mst_kruskal_km"] * 1000.0 * harga_kabel
            ),
        },
        {
            "Metrik Evaluasi": "Penghematan Kabel (ΔW km)",
            "Jaringan Awal": "0.000 km",
            "Algoritma Prim": f"{eval_res['total_panjang_awal_km'] - eval_res['total_panjang_mst_prim_km']:.3f} km",
            "Algoritma Kruskal": f"{eval_res['total_panjang_awal_km'] - eval_res['total_panjang_mst_kruskal_km']:.3f} km",
        },
        {
            "Metrik Evaluasi": "Efisiensi Reduksi Kabel (%)",
            "Jaringan Awal": "0.00%",
            "Algoritma Prim": (
                f"{(1.0 - eval_res['total_panjang_mst_prim_km'] / eval_res['total_panjang_awal_km']) * 100.0:.2f}%"
                if eval_res["total_panjang_awal_km"] > 0
                else "0.00%"
            ),
            "Algoritma Kruskal": (
                f"{(1.0 - eval_res['total_panjang_mst_kruskal_km'] / eval_res['total_panjang_awal_km']) * 100.0:.2f}%"
                if eval_res["total_panjang_awal_km"] > 0
                else "0.00%"
            ),
        },
        {
            "Metrik Evaluasi": "Bilangan Siklomatik / Sisi Redundan (μ)",
            "Jaringan Awal": f"{eval_res['bilangan_siklomatik']} sisi",
            "Algoritma Prim": f"{eval_res['jumlah_sisi_redundan']} dieliminasi",
            "Algoritma Kruskal": f"{eval_res['jumlah_sisi_redundan']} dieliminasi",
        },
        {
            "Metrik Evaluasi": "Rasio Redundansi (%)",
            "Jaringan Awal": f"{eval_res['rasio_redundansi_persen']:.2f}%",
            "Algoritma Prim": f"{eval_res['rasio_redundansi_persen']:.2f}%",
            "Algoritma Kruskal": f"{eval_res['rasio_redundansi_persen']:.2f}%",
        },
        {
            "Metrik Evaluasi": "Kompleksitas Waktu Teoretis",
            "Jaringan Awal": "-",
            "Algoritma Prim": eval_res["kompleksitas_teoretis"]["Prim"],
            "Algoritma Kruskal": eval_res["kompleksitas_teoretis"]["Kruskal"],
        },
        {
            "Metrik Evaluasi": f"Rata-Rata Waktu Komputasi ({eval_res['benchmark']['iterations']}x)",
            "Jaringan Awal": "-",
            "Algoritma Prim": f"{eval_res['waktu_komputasi_ms']['Prim']:.6f} ms",
            "Algoritma Kruskal": f"{eval_res['waktu_komputasi_ms']['Kruskal']:.6f} ms",
        },
    ]
    return pd.DataFrame(rows)


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Sidebar Pengaturan
    # ------------------------------------------------------------------
    st.sidebar.header("⚙️ Pengaturan Jaringan & Simulasi")

    data_mode = st.sidebar.radio(
        "Sumber Data Topologi",
        options=[
            "Muat File Lokal (data.txt)",
            "Unggah File (.txt / .csv)",
            "Edit Langsung (Text Area)",
        ],
    )

    optimizer = MSTOptimizer()
    default_raw_text = (
        DEFAULT_DATA_PATH.read_text(encoding="utf-8")
        if DEFAULT_DATA_PATH.exists()
        else ""
    )

    try:
        if data_mode == "Muat File Lokal (data.txt)":
            if not DEFAULT_DATA_PATH.exists():
                st.error(f"File lokal tidak ditemukan di `{DEFAULT_DATA_PATH}`.")
                st.stop()
            optimizer.load_from_file(DEFAULT_DATA_PATH)
        elif data_mode == "Unggah File (.txt / .csv)":
            uploaded = st.sidebar.file_uploader(
                "Unggah daftar sisi (Node_Awal, Node_Tujuan, Jarak_km)",
                type=["txt", "csv"],
            )
            if uploaded is None:
                st.info("Silakan unggah file `.txt` atau `.csv` di sidebar untuk memulai analisis.")
                st.stop()
            raw_uploaded = uploaded.getvalue().decode("utf-8")
            optimizer.load_from_text(raw_uploaded)
        else:
            edited_text = st.sidebar.text_area(
                "Daftar Sisi Graf (CSV 3 Kolom)",
                value=default_raw_text,
                height=220,
                help="Format: Node_Awal, Node_Tujuan, Jarak_km. Baris diawali # atau [ diabaikan.",
            )
            optimizer.load_from_text(edited_text)
    except Exception as exc:
        st.error(f"Gagal mem-parsing data jaringan: {exc}")
        st.stop()

    if not optimizer.nodes or not optimizer.edges:
        st.warning("Graf kosong. Pastikan minimal terdapat satu sisi valid pada data masukan.")
        st.stop()

    default_start_idx = (
        optimizer.nodes.index("PLN (V1)") if "PLN (V1)" in optimizer.nodes else 0
    )
    start_node = st.sidebar.selectbox(
        "Simpul Awal Algoritma Prim",
        options=optimizer.nodes,
        index=default_start_idx,
    )

    harga_kabel_per_meter = st.sidebar.number_input(
        "Estimasi Harga Kabel per Meter (Rp)",
        min_value=0,
        value=85000,
        step=5000,
        format="%d",
    )

    benchmark_iterations = st.sidebar.slider(
        "Jumlah Iterasi Benchmark Waktu",
        min_value=100,
        max_value=2000,
        value=1000,
        step=100,
    )

    st.sidebar.divider()
    st.sidebar.subheader("🛠️ Visualisasi & Simulasi Gangguan")

    show_redundant_edges = st.sidebar.checkbox(
        "Tampilkan garis putus-putus sisi redundan pada grafik MST",
        value=True,
    )

    edge_options = ["Tidak Ada (Jaringan Normal)"] + [
        f"{u} ↔ {v} ({w:.3f} km)" for u, v, w in optimizer.edges
    ]
    broken_choice_idx = st.sidebar.selectbox(
        "Simulasi Pemutusan Segmen Kabel",
        options=range(len(edge_options)),
        format_func=lambda idx: edge_options[idx],
    )

    broken_edges_list: List[Edge] = []
    broken_edge_keys: Set[Tuple[str, str]] = set()
    if broken_choice_idx > 0:
        bu, bv, bw = optimizer.edges[broken_choice_idx - 1]
        optimizer.set_edge_broken(bu, bv, True)
        broken_edges_list.append((bu, bv, bw))
        broken_edge_keys.add(edge_key(bu, bv))

    # ------------------------------------------------------------------
    # Jalankan Evaluasi Jaringan
    # ------------------------------------------------------------------
    eval_res = optimizer.evaluate_network(
        harga_kabel_per_meter=float(harga_kabel_per_meter),
        iterations=int(benchmark_iterations),
        start_node=start_node,
    )
    coords = resolve_coordinates(optimizer.nodes, optimizer)

    # ------------------------------------------------------------------
    # 2. Layout Utama
    # ------------------------------------------------------------------
    st.title("⚡ Optimasi Topologi Jaringan Distribusi Kabel Listrik (PLN → UNS)")
    st.markdown(
        '<div class="report-subtitle">'
        "Pemodelan Graf Tak Berarah Berbobot &amp; Perbandingan Algoritma Prim vs. Kruskal (Minimum Spanning Tree)"
        "</div>",
        unsafe_allow_html=True,
    )

    if broken_edges_list:
        bu, bv, bw = broken_edges_list[0]
        if eval_res["is_connected"]:
            st.warning(
                f"**Simulasi Gangguan Aktif:** Segmen **{bu} ↔ {bv} ({bw:.3f} km)** diputus. "
                "Jaringan tetap terhubung melalui jalur alternatif MST yang dihitung ulang otomatis."
            )
        else:
            st.error(
                f"**Simulasi Gangguan Aktif:** Segmen **{bu} ↔ {bv} ({bw:.3f} km)** diputus. "
                f"Jaringan terpecah menjadi **{eval_res['jumlah_komponen']} komponen terpisah** "
                "(tidak ada jalur cadangan yang menghubungkan seluruh simpul)."
            )

    # KPI Cards (4 Metrik Utama)
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.metric(
            label="Panjang Kabel Awal (W_awal)",
            value=f"{eval_res['total_panjang_awal_km']:.3f} km",
            delta=f"{eval_res['jumlah_sisi_awal']} segmen aktif | {eval_res['jumlah_simpul']} simpul",
            delta_color="off",
        )
    with kpi2:
        st.metric(
            label="Panjang Kabel MST (W_MST)",
            value=f"{eval_res['total_panjang_mst_km']:.3f} km",
            delta=f"{len(eval_res['mst_edges_prim'])} segmen MST terpilih",
            delta_color="off",
        )
    with kpi3:
        st.metric(
            label="Penghematan Kabel (ΔW)",
            value=f"{eval_res['selisih_penghematan_km']:.3f} km",
            delta=f"{eval_res['efisiensi_reduksi_persen']:.2f}% efisiensi reduksi",
        )
    with kpi4:
        st.metric(
            label="Bilangan Siklomatik (μ)",
            value=f"{eval_res['bilangan_siklomatik']} sisi",
            delta=f"{eval_res['jumlah_sisi_redundan']} redundan ({eval_res['rasio_redundansi_persen']:.2f}%)",
            delta_color="off",
        )

    st.caption(
        f"💰 **Estimasi Biaya Kabel ({format_rupiah(harga_kabel_per_meter)}/m):** "
        f"Awal = **{format_rupiah(eval_res['biaya_awal_rp'])}** | "
        f"MST = **{format_rupiah(eval_res['biaya_mst_rp'])}** | "
        f"Penghematan = **{format_rupiah(eval_res['penghematan_biaya_rp'])}**"
    )

    st.divider()

    # Visualisasi Graf Interaktif Berdampingan (Side-by-Side)
    st.subheader("🗺️ Visualisasi Perbandingan Topologi Jaringan")

    active_initial_edges = [
        (u, v, w) for u, v, w in optimizer.edges if edge_key(u, v) not in broken_edge_keys
    ]
    mst_edges_active: List[Edge] = eval_res["mst_edges_prim"]
    redundant_edges_for_plot: List[Edge] = (
        [
            (
                item["Simpul Asal"],
                item["Simpul Tujuan"],
                float(item["Bobot (km)"]),
            )
            for item in eval_res["sisi_redundan"]
        ]
        if show_redundant_edges
        else []
    )

    col_left, col_right = st.columns(2)
    with col_left:
        fig_initial = build_network_figure(
            title="Topologi Jaringan Awal (Semua Segmen)",
            nodes=optimizer.nodes,
            coords=coords,
            primary_edges=active_initial_edges,
            primary_label="Jalur Distribusi Awal",
            primary_color="#3B82F6",
            primary_width=2.3,
            redundant_edges=None,
            broken_edges=broken_edges_list,
        )
        st.plotly_chart(fig_initial, width="stretch")

    with col_right:
        fig_mst = build_network_figure(
            title=f"Topologi Hasil Optimasi MST (Start: {extract_node_code(start_node)})",
            nodes=optimizer.nodes,
            coords=coords,
            primary_edges=mst_edges_active,
            primary_label="Jalur Terpilih MST",
            primary_color="#16A34A",
            primary_width=3.8,
            redundant_edges=redundant_edges_for_plot,
            broken_edges=broken_edges_list,
        )
        st.plotly_chart(fig_mst, width="stretch")

    st.divider()

    # Tabel Rekapitulasi Evaluasi
    st.subheader("📊 Tabel Rekapitulasi Evaluasi Jaringan")
    eval_df = build_evaluation_table(eval_res, float(harga_kabel_per_meter))
    st.dataframe(eval_df, width="stretch", hide_index=True)

    # Tab Rincian Iterasi & Jalur Cadangan
    st.subheader("📋 Rincian Langkah Iterasi & Jalur Cadangan")
    df_prim = pd.DataFrame(eval_res["log_prim"])
    df_kruskal = pd.DataFrame(eval_res["log_kruskal"])
    df_redundant = pd.DataFrame(eval_res["sisi_redundan"])

    tab_prim, tab_kruskal, tab_backup = st.tabs(
        [
            "Iterasi Algoritma Prim",
            "Iterasi Algoritma Kruskal",
            "Jalur Cadangan (Sisi Redundan)",
        ]
    )

    with tab_prim:
        st.caption(
            f"Simpul awal: **{start_node}** | Total iterasi: **{len(df_prim)}** | "
            f"Total panjang MST: **{eval_res['total_panjang_mst_prim_km']:.3f} km**"
        )
        st.dataframe(df_prim, width="stretch", hide_index=True)

    with tab_kruskal:
        st.caption(
            f"Diurutkan dari bobot terkecil (Disjoint Set / Union-Find) | Total iterasi: **{len(df_kruskal)}** | "
            f"Total panjang MST: **{eval_res['total_panjang_mst_kruskal_km']:.3f} km**"
        )
        st.dataframe(df_kruskal, width="stretch", hide_index=True)

    with tab_backup:
        st.caption(
            f"Terdapat **{eval_res['jumlah_sisi_redundan']}** sisi redundan (μ = {eval_res['bilangan_siklomatik']}) "
            "yang dieliminasi dan direkomendasikan sebagai jalur cadangan (*fault recovery*)."
        )
        if df_redundant.empty:
            st.info("Tidak ada sisi redundan pada konfigurasi jaringan saat ini.")
        else:
            st.dataframe(df_redundant, width="stretch", hide_index=True)

    st.divider()

    # Fitur Ekspor (.csv)
    st.subheader("📥 Ekspor Laporan ke CSV")
    exp_col1, exp_col2, exp_col3 = st.columns(3)

    with exp_col1:
        st.download_button(
            label="Unduh Rekapitulasi Evaluasi (.csv)",
            data=eval_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="rekapitulasi_evaluasi_mst.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with exp_col2:
        st.download_button(
            label="Unduh Daftar Sisi MST - Prim (.csv)",
            data=df_prim.to_csv(index=False).encode("utf-8-sig"),
            file_name="daftar_sisi_mst_prim.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with exp_col3:
        st.download_button(
            label="Unduh Daftar Sisi MST - Kruskal (.csv)",
            data=df_kruskal.to_csv(index=False).encode("utf-8-sig"),
            file_name="daftar_sisi_mst_kruskal.csv",
            mime="text/csv",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
