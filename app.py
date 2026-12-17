"""
Dashboard Streamlit: NNTW + Simulated Annealing untuk VRPTW (dataset Solomon).

Jalankan dari folder cklipci:
    streamlit run app.py
"""
import os
import glob
import json
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from vrptw import VRPTWInstance
from nntw import _raw_nntw, eliminate_unnecessary_routes
from sa import SimulatedAnnealingVRPTW
from config import SA_PARAMS
from main import BKS_MAP
from main_r import BKS_MAP_R

BASE = os.path.dirname(os.path.abspath(__file__))
BKS = {**BKS_MAP, **BKS_MAP_R}
DATASETS = list(BKS.keys())
KELOMPOK_INFO = {
    "C1": "Berkelompok, jendela waktu sempit, kapasitas 200",
    "C2": "Berkelompok, jendela waktu lebar, kapasitas 700",
    "R1": "Acak, jendela waktu sempit, kapasitas 200",
    "R2": "Acak, jendela waktu lebar, kapasitas 1000",
}

st.set_page_config(page_title="VRPTW: NNTW + SA", layout="wide")


# ---------------------------------------------------------------- data loading
def p(*parts):
    return os.path.join(BASE, *parts)


def data_path(name):
    folder = "solomon_clean" if name.startswith("C") else "solomon_r_clean"
    return p("data", folder, f"{name}.csv")


@st.cache_resource
def get_instance(name):
    return VRPTWInstance(data_path(name))


@st.cache_data
def _read_rekap(path, mtime):
    # mtime ikut jadi kunci cache -> kalau file CSV diperbarui, data dibaca ulang
    return pd.read_csv(path)


def load_rekap():
    path = p("output_multirun", "rekap_multirun.csv")
    return _read_rekap(path, os.path.getmtime(path))


@st.cache_data
def load_runs():
    rows = [json.load(open(f)) for f in glob.glob(p("output_multirun", "runs", "*.json"))]
    return {(r["dataset"], r["seed"]): r for r in rows}


def parse_route_txt(path):
    """File rute memakai CUSTNO dataset (depot = 1) -> indeks internal = CUSTNO - 1."""
    if not os.path.exists(path):
        return None
    lines = open(path).read().splitlines()
    return [[int(x) - 1 for x in l.split("| ")[-1].split(" -> ")[1:-1]]
            for l in lines if l.startswith("Truk")]


@st.cache_data
def load_stage_routes(name):
    folder = "output_results" if name.startswith("C") else "output_results_r"
    return {
        "NNTW Murni": parse_route_txt(p(folder, "routes", f"{name}_rute_nntw_murni.txt")),
        "NNTW + Eliminasi Rute": parse_route_txt(p(folder, "routes", f"{name}_rute_awal.txt")),
    }


def best_run(runs, name):
    cand = [r for (n, _), r in runs.items() if n == name and r["valid"]]
    return min(cand, key=lambda r: (r["vehicles"], r["distance"]))


def fmt(x, d=2):
    """Format angka gaya Indonesia: 1.234,56"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


# ---------------------------------------------------------------- plotting
def route_figure(inst, routes, title, height=560):
    fig = go.Figure()
    colors = px.colors.qualitative.Dark24 + px.colors.qualitative.Light24
    for k, r in enumerate(routes):
        path = [0] + r + [0]
        valid, dist, _ = inst.evaluate_route(r)
        load = sum(inst.demand[n] for n in r)
        fig.add_trace(go.Scatter(
            x=[inst.x[n] for n in path], y=[inst.y[n] for n in path],
            mode="lines+markers",
            line=dict(width=2, color=colors[k % len(colors)]),
            marker=dict(size=7),
            name=f"Truk {k + 1}",
            text=[("Depot" if n == 0 else f"Pelanggan {n}") for n in path],
            customdata=[[inst.demand[n], inst.ready_time[n], inst.due_time[n]] for n in path],
            hovertemplate=(f"<b>Truk {k + 1}</b> ({len(r)} pelanggan, muatan {load:.0f}/{inst.capacity:.0f}, "
                           f"jarak {dist:.2f})<br>%{{text}}<br>Permintaan: %{{customdata[0]:.0f}}"
                           "<br>Jendela waktu: [%{customdata[1]:.0f}, %{customdata[2]:.0f}]<extra></extra>"),
        ))
    fig.add_trace(go.Scatter(
        x=[inst.x[0]], y=[inst.y[0]], mode="markers", name="Depot",
        marker=dict(symbol="square", size=16, color="red", line=dict(width=1, color="black")),
        hovertemplate=f"<b>Depot</b><br>Buka: [0, {inst.due_time[0]:.0f}]<extra></extra>",
    ))
    fig.update_layout(title=title, height=height, xaxis_title="Koordinat X", yaxis_title="Koordinat Y",
                      legend=dict(font=dict(size=10)), margin=dict(l=10, r=10, t=50, b=10))
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def convergence_summary(history, init_dist):
    """Kapan jarak terbaik akhir pertama kali tercapai (dihitung dari data lengkap)."""
    it = np.array(history["iteration"])
    best = np.array(history["best_cost"])
    final = best[-1]
    beda = np.where(np.abs(best - final) > 1e-9)[0]
    idx = beda[-1] + 1 if len(beda) else 0
    return dict(start=init_dist, final=final, reach_iter=int(it[idx]), total_iter=int(it[-1]))


def convergence_figure(history, init_dist, bks_dist=None, detail=False, max_points=3000):
    it = np.array(history["iteration"])
    best = np.array(history["best_cost"])

    # Garis jarak terbaik digambar dari titik-titik perubahannya saja (tepat, tidak ada yang terlewat)
    ch = np.concatenate(([0], np.where(np.diff(best) != 0)[0] + 1, [len(best) - 1]))
    bx = np.concatenate(([0], it[ch]))
    by = np.concatenate(([init_dist], best[ch]))

    fig = go.Figure()
    shown = list(by)
    if detail:
        step = max(1, len(it) // max_points)
        curr = np.array(history["current_cost"])[::step]
        temp = np.array(history["temperature"])[::step]
        fig.add_trace(go.Scatter(x=it[::step], y=curr, name="Jarak solusi sekarang",
                                 line=dict(width=1, color="#9ecae1")))
        fig.add_trace(go.Scatter(x=it[::step], y=temp, name="Suhu (T)", yaxis="y2",
                                 line=dict(width=1.5, dash="dot", color="#d62728")))
        shown += list(curr)
    fig.add_trace(go.Scatter(x=bx, y=by, name="Jarak terbaik", line=dict(width=3, color="#08519c", shape="hv")))
    if bks_dist:
        fig.add_trace(go.Scatter(x=[0, it[-1]], y=[bks_dist, bks_dist], name=f"BKS ({fmt(bks_dist)})",
                                 mode="lines", line=dict(width=1.5, dash="dash", color="#31a354")))
        shown.append(bks_dist)

    lo, hi = min(shown), max(shown)
    pad = max((hi - lo) * 0.08, 2)
    layout = dict(height=430, xaxis_title="Iterasi", yaxis_title="Total jarak",
                  yaxis=dict(range=[lo - pad, hi + pad]),
                  legend=dict(orientation="h", y=1.12), margin=dict(l=10, r=10, t=40, b=10))
    if detail:
        layout["yaxis2"] = dict(title="Suhu (T)", overlaying="y", side="right", showgrid=False)
    fig.update_layout(**layout)
    return fig


def metric_row(inst_name, veh, dist):
    b = BKS[inst_name]
    sel = veh - b["veh"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah truk", veh, delta=f"{sel:+d} dari BKS" if sel else "= BKS", delta_color="inverse")
    c2.metric("Total jarak", fmt(dist))
    c3.metric("BKS", f"{b['veh']} truk / {fmt(b['dist'])}")
    gap = round((round(dist, 2) - b["dist"]) / b["dist"] * 100, 4) + 0.0
    c4.metric("Gap jarak thd BKS", f"{fmt(gap)}%",
              help=None if sel == 0 else "Jumlah truk berbeda dengan BKS. Gap negatif bukan berarti lebih baik, "
                                         "karena BKS dinilai dari jumlah truk dulu, baru jarak.")


# ---------------------------------------------------------------- UI
st.title("Optimasi Rute VRPTW dengan NNTW dan Simulated Annealing")
st.caption("Dataset benchmark Solomon (C1, C2, R1, R2), 100 pelanggan per instans. "
           "Solusi terbaik dipilih secara hierarkis: jumlah truk paling sedikit, lalu jarak terpendek.")

try:
    rekap = load_rekap()
    runs = load_runs()
except FileNotFoundError:
    st.error("Hasil multi-run belum ada. Jalankan `python3 multirun.py` lalu `python3 rekap_multirun.py`.")
    st.stop()

tab1, tab2, tab4 = st.tabs(["Ringkasan", "Peta Rute", "Jalankan Langsung"])

# ================================================================ TAB 1
with tab1:
    n_run = int(rekap["Jumlah Run"].max())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah instans", len(rekap))
    c2.metric("Run per instans", n_run)
    c3.metric("Instans dengan truk = BKS", f"{(rekap['Selisih Truk Terbaik thd BKS'] == 0).sum()} / {len(rekap)}")
    c4.metric("Instans mencapai BKS (gap 0%)", f"{((rekap['Gap Terbaik thd BKS (%)'] == 0) & (rekap['Selisih Truk Terbaik thd BKS'] == 0)).sum()} / {len(rekap)}")

    st.subheader("Ringkasan per kelompok")
    ring = []
    for grp, g in rekap.groupby("Kelompok", sort=False):
        ring.append({
            "Kelompok": grp,
            "Karakteristik": KELOMPOK_INFO[grp],
            "Instans": len(g),
            "Truk NNTW Murni": int(g["Truk NNTW Murni"].sum()),
            "Truk NNTW+Eliminasi": int(g["Truk NNTW+Eliminasi"].sum()),
            "Truk SA Terbaik": int(g["Truk SA Terbaik"].sum()),
            "Truk BKS": int(g["Truk BKS"].sum()),
            "Instans Truk = BKS": f"{(g['Selisih Truk Terbaik thd BKS'] == 0).sum()}/{len(g)}",
            "Mencapai BKS": f"{((g['Gap Terbaik thd BKS (%)'] == 0) & (g['Selisih Truk Terbaik thd BKS'] == 0)).sum()}/{len(g)}",
            "Rata-rata Penghematan (%)": round(g["Penghematan Terbaik (%)"].mean(), 2),
            "Rata-rata Waktu (menit)": round(g["Rata-rata Waktu (detik)"].mean() / 60, 1),
        })
    ring = pd.DataFrame(ring)
    st.dataframe(ring, hide_index=True, width="stretch")

    left, right = st.columns(2)
    with left:
        long = ring.melt(id_vars="Kelompok",
                         value_vars=["Truk NNTW Murni", "Truk NNTW+Eliminasi", "Truk SA Terbaik", "Truk BKS"],
                         var_name="Tahap", value_name="Total truk")
        fig = px.bar(long, x="Kelompok", y="Total truk", color="Tahap", barmode="group",
                     title="Total jumlah truk per tahap", text="Total truk",
                     color_discrete_sequence=["#bdbdbd", "#6baed6", "#08519c", "#31a354"])
        fig.update_layout(height=420, legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")
    with right:
        d = rekap.copy()
        d["Selisih truk"] = d["Selisih Truk Terbaik thd BKS"].map({0: "= BKS", 1: "+1 truk", 2: "+2 truk"})
        fig = px.bar(d, x="Dataset", y="Penghematan Terbaik (%)", color="Selisih truk",
                     title="Penghematan jarak SA dari NNTW+Eliminasi (solusi terbaik)",
                     color_discrete_map={"= BKS": "#31a354", "+1 truk": "#fd8d3c", "+2 truk": "#e6550d"})
        fig.update_layout(height=420, legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(fig, width="stretch")

    st.subheader("Tabel hasil per instans")
    pilih = st.multiselect("Tampilkan kelompok", ["C1", "C2", "R1", "R2"], default=["C1", "C2", "R1", "R2"])
    tabel = rekap[rekap["Kelompok"].isin(pilih)].copy()
    tabel["Rata-rata Jarak ± Std"] = [
        f"{fmt(m)} ± {fmt(sd)}" if n > 1 else f"{fmt(m)} (hanya 1 run)"
        for m, sd, n in zip(tabel["Rata-rata Jarak (Truk = Terbaik)"], tabel["Std Jarak (Truk = Terbaik)"],
                            tabel["Run dgn Truk = Terbaik"])]
    tabel["Run Truk = BKS"] = [f"{k}/{n}" for k, n in zip(tabel["Run dgn Truk = BKS"], tabel["Jumlah Run"])]
    kolom = ["Dataset", "Kelompok", "Truk NNTW Murni", "Jarak NNTW Murni", "Truk NNTW+Eliminasi",
             "Jarak NNTW+Eliminasi", "Truk SA Terbaik", "Jarak SA Terbaik", "Penghematan Terbaik (%)",
             "Truk BKS", "Jarak BKS", "Selisih Truk Terbaik thd BKS", "Gap Terbaik thd BKS (%)",
             "Rata-rata Truk", "Rata-rata Jarak ± Std", "Run Truk = BKS", "Rata-rata Waktu (detik)"]
    st.dataframe(tabel[kolom], hide_index=True, width="stretch")
    st.caption("Kolom 'SA Terbaik' adalah hasil terbaik dari 5 run (truk paling sedikit, lalu jarak terpendek). "
               "Gap negatif terjadi pada instans yang memakai truk lebih banyak dari BKS, jadi bukan berarti lebih baik; "
               "baca bersama kolom Selisih Truk. "
               "'Rata-rata Jarak ± Std' dihitung dari run yang jumlah truknya sama dengan hasil terbaik. "
               "Hasil setiap seed dapat dilihat di tab Peta Rute.")

# ================================================================ TAB 2
with tab2:
    c1, c2 = st.columns([1, 2])
    with c1:
        name = st.selectbox("Pilih dataset", DATASETS, key="peta_ds")
        bandingkan = st.toggle("Bandingkan dua tahap berdampingan", value=True)
    inst = get_instance(name)
    stages = load_stage_routes(name)
    br = best_run(runs, name)
    seeds = sorted(s for (n, s) in runs if n == name)
    pilihan = ["NNTW Murni", "NNTW + Eliminasi Rute", "SA Terbaik"] + [f"SA seed {s}" for s in seeds]

    def routes_for(label):
        if label == "SA Terbaik":
            return br["routes"]
        if label.startswith("SA seed"):
            return runs[(name, int(label.split()[-1]))]["routes"]
        return stages[label]

    st.caption(f"{name}: {KELOMPOK_INFO[name[:2]].lower()}. Arahkan kursor ke titik untuk melihat detail pelanggan. "
               "Klik nama truk di legenda untuk menyembunyikan/menampilkan rutenya.")

    if bandingkan:
        a, b = st.columns(2)
        for col, default, key in [(a, 0, "kiri"), (b, 2, "kanan")]:
            with col:
                lab = st.selectbox("Tahap", pilihan, index=default, key=f"tahap_{key}")
                rts = routes_for(lab)
                if rts is None:
                    st.warning("File rute untuk tahap ini belum ada.")
                    continue
                _, dist, veh = inst.evaluate_solution(rts)
                metric_row(name, veh, dist)
                st.plotly_chart(route_figure(inst, rts, f"{lab}: {veh} truk, {fmt(dist)}", height=520),
                                width="stretch", key=f"fig_{key}")
    else:
        lab = st.selectbox("Tahap", pilihan, index=2)
        rts = routes_for(lab)
        _, dist, veh = inst.evaluate_solution(rts)
        metric_row(name, veh, dist)
        st.plotly_chart(route_figure(inst, rts, f"{lab}: {veh} truk, {fmt(dist)}", height=650),
                        width="stretch")

    with st.expander("Lihat daftar rute (teks)"):
        lab = st.selectbox("Tahap", pilihan, index=2, key="teks_tahap")
        rts = routes_for(lab)
        if rts:
            rows = []
            for k, r in enumerate(rts, 1):
                _, dist, _ = inst.evaluate_route(r)
                rows.append({"Truk": k, "Jumlah pelanggan": len(r),
                             "Muatan": f"{sum(inst.demand[n] for n in r):.0f} / {inst.capacity:.0f}",
                             "Jarak": round(dist, 2),
                             "Urutan": "0 → " + " → ".join(map(str, r)) + " → 0"})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("Nomor pelanggan mengikuti penomoran Solomon (depot = 0, pelanggan = 1–100).")

# ================================================================ TAB 4
with tab4:
    st.subheader("Jalankan NNTW + SA secara langsung")
    st.caption("Algoritma dijalankan saat ini juga. Dengan parameter penelitian, dataset C1/R1 butuh ±3–5 menit, "
               "C2/R2 ±10–20 menit. Gunakan **mode demo cepat** untuk presentasi singkat.")

    st.caption("Saran dataset untuk demo: C103, C109, atau R1 (misalnya R105). Pada dataset ini perbaikan oleh SA "
               "terlihat bertahap. Pada C101, solusi awal sudah dekat dengan BKS sehingga grafiknya hampir datar.")

    c1, c2, c3 = st.columns(3)
    with c1:
        name4 = st.selectbox("Dataset", DATASETS, index=DATASETS.index("C103"), key="run_ds")
    with c2:
        seed4 = st.number_input("Seed", min_value=0, max_value=100000, value=42, step=1)
    with c3:
        mode = st.radio("Parameter", ["Parameter penelitian", "Mode demo cepat"], index=1)

    params = dict(SA_PARAMS)
    params["seed"] = int(seed4)
    if mode == "Mode demo cepat":
        params.update(alpha=0.95, max_iter_per_temp=100)
        st.info("Mode demo cepat: alpha = 0,95 dan 100 iterasi per suhu (±9× lebih cepat). "
                "Hasilnya bisa lebih buruk daripada hasil penelitian.")
    with st.expander("Lihat parameter yang dipakai"):
        st.json(params)

    if st.button("Jalankan", type="primary"):
        inst = get_instance(name4)
        status = st.status("Menjalankan...", expanded=True)
        t0 = time.time()
        status.write("1/3 Membangun rute awal dengan NNTW...")
        raw = _raw_nntw(inst)
        _, raw_d, raw_v = inst.evaluate_solution(raw)
        status.write(f"   NNTW murni: {raw_v} truk, {fmt(raw_d)}")
        status.write("2/3 Eliminasi rute...")
        init = eliminate_unnecessary_routes(inst, raw)
        _, init_d, init_v = inst.evaluate_solution(init)
        status.write(f"   NNTW + Eliminasi: {init_v} truk, {fmt(init_d)}")
        status.write("3/3 Optimasi Simulated Annealing (mohon tunggu)...")
        sa = SimulatedAnnealingVRPTW(inst, **params)
        best_routes, _, history, elapsed = sa.optimize(init, verbose=False)
        valid, dist, veh = inst.evaluate_solution(best_routes)
        status.update(label=f"Selesai dalam {time.time() - t0:.1f} detik", state="complete", expanded=False)

        st.session_state["hasil_run"] = dict(name=name4, seed=int(seed4), mode=mode, raw=raw, init=init,
                                             init_d=init_d, init_v=init_v, best=best_routes, history=history,
                                             elapsed=elapsed, valid=valid, veh=veh, dist=dist)

    h = st.session_state.get("hasil_run")
    if h:
        inst = get_instance(h["name"])
        st.markdown(f"#### Hasil {h['name']}, seed {h['seed']} ({h['mode'].lower()})")
        st.caption(f"Waktu SA {fmt(h['elapsed'], 1)} detik. "
                   f"Solusi {'valid (memenuhi semua batasan)' if h['valid'] else 'TIDAK valid'}.")
        metric_row(h["name"], h["veh"], h["dist"])

        st.markdown("**Grafik konvergensi**")
        detail = st.checkbox("Tampilkan detail proses SA (jarak solusi sekarang dan suhu)", value=False)
        st.plotly_chart(convergence_figure(h["history"], h["init_d"], BKS[h["name"]]["dist"], detail=detail),
                        width="stretch")
        s = convergence_summary(h["history"], h["init_d"])
        b = BKS[h["name"]]
        kalimat = (f"SA mulai dari jarak {fmt(s['start'])} ({h['init_v']} truk) dan memperoleh hasil akhir "
                   f"{fmt(s['final'])} ({h['veh']} truk) pada iterasi ke-{fmt(s['reach_iter'], 0)} "
                   f"dari {fmt(s['total_iter'], 0)}.")
        if h["veh"] == b["veh"] and round(s["final"], 2) == b["dist"]:
            kalimat += " Hasil ini sama dengan BKS."
        elif h["veh"] == b["veh"]:
            kalimat += f" Jumlah truk sama dengan BKS, selisih jarak {fmt((round(s['final'], 2) - b['dist']) / b['dist'] * 100)}%."
        else:
            kalimat += f" Jumlah truk {h['veh'] - b['veh']} lebih banyak dari BKS."
        st.caption(kalimat)
        if detail:
            st.caption("Garis biru muda adalah solusi yang sedang dipegang SA. Saat suhu (garis merah) masih tinggi, "
                       "SA kadang menerima solusi yang lebih buruk agar tidak terjebak. Saat suhu rendah, SA hanya "
                       "menerima perbaikan. Lonjakan suhu di tengah adalah siklus pemanasan ulang (reheating).")
        a, b = st.columns(2)
        with a:
            _, d0, v0 = inst.evaluate_solution(h["init"])
            st.plotly_chart(route_figure(inst, h["init"], f"Sebelum SA (NNTW + Eliminasi): {v0} truk, {fmt(d0)}", 500),
                            width="stretch", key="run_before")
        with b:
            st.plotly_chart(route_figure(inst, h["best"], f"Sesudah SA: {h['veh']} truk, {fmt(h['dist'])}", 500),
                            width="stretch", key="run_after")
