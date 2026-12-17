"""
Merangkum hasil multi-run (output_multirun/runs/*.json).

Aturan:
- Solusi TERBAIK dipilih secara hierarkis: truk paling sedikit, lalu jarak terpendek.
- Gap jarak thd BKS selalu dihitung. Jika jumlah truk berbeda dengan BKS,
  gap negatif bukan berarti lebih baik (lihat kolom Selisih Truk).
- Rata-rata jarak "sebanding" hanya dihitung dari run yang jumlah truknya sama
  dengan solusi terbaik (supaya tidak mencampur jumlah truk yang berbeda).

Output (folder output_multirun/):
- semua_run.csv          : 1 baris per (dataset, seed)
- rekap_multirun.csv     : 1 baris per dataset, semua kolom lengkap
- tabel_bab5.xlsx        : sheet siap pakai untuk laporan
    1_Hasil_Terbaik      : NNTW murni, NNTW+Eliminasi, SA terbaik vs BKS
    2_Konsistensi        : rata-rata, std, terburuk, rata-rata waktu
    3_Ringkasan_Kelompok : ringkasan per kelompok C1, C2, R1, R2
    4_Semua_Run          : detail 200 run
"""
import os
import glob
import json
import statistics as st

import pandas as pd

from main import BKS_MAP
from main_r import BKS_MAP_R

BKS = {**BKS_MAP, **BKS_MAP_R}
OUT = "output_multirun"


def gap_pct(dist, bks_dist):
    # BKS ditulis 2 desimal -> jarak dibulatkan 2 desimal dulu; +0.0 mengubah -0.0 jadi 0.0
    return round(round((round(dist, 2) - bks_dist) / bks_dist * 100, 4) + 0.0, 2)


def load_nntw_raw():
    """Ambil kolom NNTW murni dari tabel run seed 42 (NNTW tidak acak, jadi sama di semua run)."""
    raw = {}
    for csv in ["output_results/rekap_hasil_c1_c2.csv", "output_results_r/rekap_hasil_r1_r2.csv"]:
        d = pd.read_csv(csv)
        for _, r in d.iterrows():
            raw[r["Dataset"]] = (int(r["Truk NNTW Murni"]), float(r["Jarak NNTW Murni"]))
    return raw


def main():
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "runs", "*.json")))]
    if not rows:
        print("Belum ada hasil run.")
        return

    semua = pd.DataFrame([{k: v for k, v in r.items() if k != "routes"} for r in rows])
    semua = semua.sort_values(["dataset", "seed"]).reset_index(drop=True)

    invalid = semua[~semua["valid"]]
    if len(invalid):
        print("PERINGATAN: ada run yang TIDAK valid (diabaikan dari rekap):")
        print(invalid[["dataset", "seed"]].to_string(index=False))

    nntw_raw = load_nntw_raw()
    rekap = []
    for name, g in semua[semua["valid"]].groupby("dataset", sort=False):
        b = BKS[name]
        g = g.sort_values(["vehicles", "distance"])
        best, worst = g.iloc[0], g.iloc[-1]
        n = len(g)

        # Semua seed yang menghasilkan solusi terbaik (bisa seri)
        tie = g[(g["vehicles"] == best["vehicles"]) & (g["distance"].round(2) == round(best["distance"], 2))]
        seeds_best = "semua" if len(tie) == n else ", ".join(str(s) for s in sorted(tie["seed"]))

        # Run yang jumlah truknya sama dengan solusi terbaik -> rata-rata jarak yang sebanding
        same = g[g["vehicles"] == best["vehicles"]]["distance"].tolist()
        d_all = g["distance"].tolist()

        init_v, init_d = int(best["init_vehicles"]), float(best["init_distance"])
        raw_v, raw_d = nntw_raw.get(name, (None, None))
        sel_best = int(best["vehicles"]) - b["veh"]

        rekap.append({
            "Dataset": name,
            "Kelompok": name[:2],
            "Jumlah Run": n,
            # --- solusi awal ---
            "Truk NNTW Murni": raw_v,
            "Jarak NNTW Murni": raw_d,
            "Truk NNTW+Eliminasi": init_v,
            "Jarak NNTW+Eliminasi": round(init_d, 2),
            # --- SA terbaik ---
            "Truk SA Terbaik": int(best["vehicles"]),
            "Jarak SA Terbaik": round(best["distance"], 2),
            "Seed Terbaik": seeds_best,
            "Penghematan Terbaik (%)": round((init_d - best["distance"]) / init_d * 100, 2),
            # --- BKS ---
            "Truk BKS": b["veh"],
            "Jarak BKS": b["dist"],
            "Selisih Truk Terbaik thd BKS": sel_best,
            "Gap Terbaik thd BKS (%)": gap_pct(best["distance"], b["dist"]),
            # --- konsistensi ---
            "Rata-rata Truk": round(g["vehicles"].mean(), 2),
            "Run dgn Truk = Terbaik": len(same),
            "Rata-rata Jarak (Truk = Terbaik)": round(st.mean(same), 2),
            "Std Jarak (Truk = Terbaik)": round(st.stdev(same), 2) if len(same) > 1 else 0.0,
            "Rata-rata Jarak (Semua Run)": round(st.mean(d_all), 2),
            "Penghematan Rata-rata (%)": round((init_d - st.mean(d_all)) / init_d * 100, 2),
            "Gap Rata-rata thd BKS (%)": gap_pct(st.mean(d_all), b["dist"]),
            "Run dgn Truk = BKS": int((g["vehicles"] == b["veh"]).sum()),
            "Truk Terburuk": int(worst["vehicles"]),
            "Jarak Terburuk": round(worst["distance"], 2),
            "Rata-rata Waktu (detik)": round(g["time_sec"].mean(), 2),
            "Std Waktu (detik)": round(g["time_sec"].std(), 2) if n > 1 else 0.0,
        })

    order = {nm: i for i, nm in enumerate(BKS)}
    rekap = pd.DataFrame(rekap).sort_values("Dataset", key=lambda s: s.map(order)).reset_index(drop=True)

    # ---------- Ringkasan per kelompok ----------
    ring = []
    for grp, g in rekap.groupby("Kelompok", sort=False):
        ring.append({
            "Kelompok": grp,
            "Jumlah Instans": len(g),
            "Total Truk NNTW Murni": int(g["Truk NNTW Murni"].sum()),
            "Total Truk NNTW+Eliminasi": int(g["Truk NNTW+Eliminasi"].sum()),
            "Total Truk SA Terbaik": int(g["Truk SA Terbaik"].sum()),
            "Total Truk BKS": int(g["Truk BKS"].sum()),
            "Instans Truk = BKS": int((g["Selisih Truk Terbaik thd BKS"] == 0).sum()),
            "Instans Mencapai BKS (Gap 0%)": int(((g["Gap Terbaik thd BKS (%)"] == 0)
                                                   & (g["Selisih Truk Terbaik thd BKS"] == 0)).sum()),
            "Rata-rata Gap Terbaik (%)": round(g["Gap Terbaik thd BKS (%)"].mean(), 2),
            "Rata-rata Gap Terbaik, Truk = BKS (%)": round(
                g.loc[g["Selisih Truk Terbaik thd BKS"] == 0, "Gap Terbaik thd BKS (%)"].mean(), 2),
            "Rata-rata Penghematan Terbaik (%)": round(g["Penghematan Terbaik (%)"].mean(), 2),
            "Rata-rata Penghematan Rata-rata (%)": round(g["Penghematan Rata-rata (%)"].mean(), 2),
            "Rata-rata Waktu (detik)": round(g["Rata-rata Waktu (detik)"].mean(), 2),
        })
    ring = pd.DataFrame(ring)

    # ---------- Simpan ----------
    semua.to_csv(os.path.join(OUT, "semua_run.csv"), index=False)
    rekap.to_csv(os.path.join(OUT, "rekap_multirun.csv"), index=False)

    t1 = rekap[["Dataset", "Kelompok", "Truk NNTW Murni", "Jarak NNTW Murni",
                "Truk NNTW+Eliminasi", "Jarak NNTW+Eliminasi",
                "Truk SA Terbaik", "Jarak SA Terbaik", "Penghematan Terbaik (%)",
                "Truk BKS", "Jarak BKS", "Selisih Truk Terbaik thd BKS", "Gap Terbaik thd BKS (%)"]]
    t2 = rekap[["Dataset", "Kelompok", "Jumlah Run", "Rata-rata Truk", "Run dgn Truk = BKS",
                "Run dgn Truk = Terbaik", "Rata-rata Jarak (Truk = Terbaik)", "Std Jarak (Truk = Terbaik)",
                "Rata-rata Jarak (Semua Run)", "Penghematan Rata-rata (%)", "Gap Rata-rata thd BKS (%)",
                "Truk Terburuk", "Jarak Terburuk", "Seed Terbaik",
                "Rata-rata Waktu (detik)", "Std Waktu (detik)"]]
    detail = semua.rename(columns={
        "dataset": "Dataset", "seed": "Seed", "valid": "Valid",
        "init_vehicles": "Truk NNTW+Eliminasi", "init_distance": "Jarak NNTW+Eliminasi",
        "vehicles": "Truk SA", "distance": "Jarak SA", "time_sec": "Waktu (detik)"})
    detail["Jarak SA"] = detail["Jarak SA"].round(2)
    detail["Jarak NNTW+Eliminasi"] = detail["Jarak NNTW+Eliminasi"].round(2)

    xlsx = os.path.join(OUT, "tabel_bab5.xlsx")
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        t1.to_excel(w, sheet_name="1_Hasil_Terbaik", index=False)
        t2.to_excel(w, sheet_name="2_Konsistensi", index=False)
        ring.to_excel(w, sheet_name="3_Ringkasan_Kelompok", index=False)
        detail.to_excel(w, sheet_name="4_Semua_Run", index=False)
        # Lebar kolom otomatis + baris judul dibekukan
        for ws in w.book.worksheets:
            ws.freeze_panes = "B2"
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 8), 32)

    pd.set_option("display.width", 250)
    print("=== 1. HASIL TERBAIK ===");        print(t1.to_string(index=False))
    print("\n=== 2. KONSISTENSI ===");        print(t2.to_string(index=False))
    print("\n=== 3. RINGKASAN KELOMPOK ===");  print(ring.to_string(index=False))
    print("Catatan: gap negatif terjadi bila truk lebih banyak dari BKS; itu bukan berarti lebih baik.")
    print(f"\nTersimpan: {OUT}/rekap_multirun.csv, {OUT}/semua_run.csv, {xlsx}")


if __name__ == "__main__":
    main()
