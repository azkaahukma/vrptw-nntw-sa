import os
import glob
import pandas as pd
from vrptw import VRPTWInstance
from nntw import _raw_nntw, eliminate_unnecessary_routes
from sa import SimulatedAnnealingVRPTW
from visualize import plot_routes, plot_convergence, save_routes_txt
from config import SA_PARAMS

# Best Known Solutions (BKS) Resmi Standar SINTEF / Solomon Benchmark (R1 & R2)
BKS_MAP_R = {
    'R101': {"veh": 19, "dist": 1650.80},
    'R102': {"veh": 17, "dist": 1486.12},
    'R103': {"veh": 13, "dist": 1292.68},
    'R104': {"veh": 9,  "dist": 1007.31},
    'R105': {"veh": 14, "dist": 1377.11},
    'R106': {"veh": 12, "dist": 1252.03},
    'R107': {"veh": 10, "dist": 1104.66},
    'R108': {"veh": 9,  "dist": 960.88},
    'R109': {"veh": 11, "dist": 1194.73},
    'R110': {"veh": 10, "dist": 1118.84},
    'R111': {"veh": 10, "dist": 1096.73},
    'R112': {"veh": 9,  "dist": 982.14},
    'R201': {"veh": 4,  "dist": 1252.37},
    'R202': {"veh": 3,  "dist": 1191.70},
    'R203': {"veh": 3,  "dist": 939.50},
    'R204': {"veh": 2,  "dist": 825.52},
    'R205': {"veh": 3,  "dist": 994.43},
    'R206': {"veh": 3,  "dist": 906.14},
    'R207': {"veh": 2,  "dist": 890.61},
    'R208': {"veh": 2,  "dist": 726.82},
    'R209': {"veh": 3,  "dist": 909.16},
    'R210': {"veh": 3,  "dist": 939.37},
    'R211': {"veh": 2,  "dist": 885.71}
}

def run_experiment_single_r(filepath, output_dir="output_results_r"):
    os.makedirs(output_dir, exist_ok=True)
    fig_dir = os.path.join(output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    instance = VRPTWInstance(filepath)
    name = instance.name
    bks = BKS_MAP_R.get(name, {'veh': 10, 'dist': 0.0})

    print(f"\n{'='*70}")
    print(f"  EKSPERIMEN: {name} (Kapasitas: {instance.capacity} | Target BKS: {bks['veh']} Truk, {bks['dist']} km)")
    print(f"{'='*70}")

    # 1. Tahap Konstruksi + Route Elimination
    print("-> Menghasilkan Rute Awal (NNTW + Route Elimination)...")
    # 1a. NNTW murni (sebelum eliminasi rute)
    raw_routes = _raw_nntw(instance)
    _, raw_cost, raw_vehicles = instance.evaluate_solution(raw_routes)
    print(f"   [NNTW Murni]  Kendaraan: {raw_vehicles} | Total Jarak: {raw_cost:.2f}")
    # 1b. Eliminasi rute -> solusi awal yang masuk ke SA
    init_routes = eliminate_unnecessary_routes(instance, raw_routes)
    _, init_cost, init_vehicles = instance.evaluate_solution(init_routes)
    print(f"   [NNTW+Elim.]  Kendaraan: {init_vehicles} | Total Jarak: {init_cost:.2f}")

    # 2. Simpan Gambar Rute Awal
    plot_routes(
        instance, 
        init_routes, 
        title=f"Rute Awal NNTW - {name} (Truk: {init_vehicles}, Jarak: {init_cost:.2f})",
        filename=os.path.join(fig_dir, f"{name}_rute_awal.png")
    )

    # 3. Tahap Optimasi (Simulated Annealing Hierarkis)
    print("-> Menjalankan Optimasi Simulated Annealing...")
    sa = SimulatedAnnealingVRPTW(instance, **SA_PARAMS)
    best_routes, best_cost, history, elapsed_time = sa.optimize(init_routes, verbose=False)
    _, final_cost, final_vehicles = instance.evaluate_solution(best_routes)

    improvement_pct = ((init_cost - final_cost) / init_cost) * 100.0 if init_cost > 0 else 0.0
    # BKS bersifat hierarkis (truk dulu, baru jarak), jadi gap jarak
    # hanya adil dibandingkan kalau jumlah truknya SAMA dengan BKS.
    selisih_truk = final_vehicles - bks['veh']
    if bks['dist'] > 0 and selisih_truk == 0:
        # BKS ditulis 2 desimal, jadi jarak hasil juga dibulatkan 2 desimal sebelum dibandingkan
        gap_bks_pct = ((round(final_cost, 2) - bks['dist']) / bks['dist']) * 100.0
        gap_bks_pct = round(gap_bks_pct, 4) + 0.0  # ubah -0.0 jadi 0.0
    else:
        gap_bks_pct = None
    gap_txt = f"{gap_bks_pct:.2f}%" if gap_bks_pct is not None else f"n/a (selisih truk {selisih_truk:+d})"

    print(f"   [Solusi SA]   Kendaraan: {final_vehicles} (Target BKS: {bks['veh']}) | Total Jarak: {final_cost:.2f}")
    print(f"   [Performa]    Penghematan SA: {improvement_pct:.2f}% | Gap thd BKS: {gap_txt} | Waktu: {elapsed_time:.2f} dtk")

    # 4. Simpan Gambar Rute Akhir & Konvergensi
    plot_routes(
        instance, 
        best_routes, 
        title=f"Rute Optimal SA - {name} (Truk: {final_vehicles}, Jarak: {final_cost:.2f})",
        filename=os.path.join(fig_dir, f"{name}_rute_optimal_sa.png")
    )
    plot_convergence(
        history, 
        title=f"Konvergensi SA - {name}",
        filename=os.path.join(fig_dir, f"{name}_konvergensi_sa.png")
    )

    # 5. Simpan daftar rute (teks) untuk lampiran / pengecekan ulang
    route_dir = os.path.join(output_dir, "routes")
    save_routes_txt(instance, raw_routes, os.path.join(route_dir, f"{name}_rute_nntw_murni.txt"))
    save_routes_txt(instance, init_routes, os.path.join(route_dir, f"{name}_rute_awal.txt"))
    save_routes_txt(instance, best_routes, os.path.join(route_dir, f"{name}_rute_optimal_sa.txt"))

    return {
        'Dataset': name,
        'Tipe': 'R1' if name.startswith('R1') else 'R2',
        'Kapasitas': instance.capacity,
        'Jml TPS': instance.num_nodes - 1,
        'Truk NNTW Murni': raw_vehicles,
        'Jarak NNTW Murni': round(raw_cost, 2),
        'Truk Awal (NNTW+Eliminasi)': init_vehicles,
        'Jarak Awal (NNTW+Eliminasi)': round(init_cost, 2),
        'Truk Optimal (SA)': final_vehicles,
        'Jarak Optimal (SA)': round(final_cost, 2),
        'Penghematan (%)': round(improvement_pct, 2),
        'Truk BKS': bks['veh'],
        'Jarak BKS': bks['dist'],
        'Selisih Truk thd BKS': selisih_truk,
        'Gap thd BKS (%)': round(gap_bks_pct, 2) if gap_bks_pct is not None else None,
        'Waktu Komputasi (detik)': round(elapsed_time, 2)
    }

def run_all_r():
    dataset_dir = "data/solomon_r_clean"
    files = sorted(glob.glob(os.path.join(dataset_dir, "R*.csv")))

    print(f"Ditemukan {len(files)} dataset R1 dan R2 di folder {dataset_dir}.")
    results = []

    for f in files:
        res = run_experiment_single_r(f)
        results.append(res)

    df_results = pd.DataFrame(results)
    output_csv = "output_results_r/rekap_hasil_r1_r2.csv"
    df_results.to_csv(output_csv, index=False)
    
    print("\n" + "="*85)
    print("           RINGKASAN HASIL R1 & R2 DENGAN KOMPARASI BKS (BAB 4 SKRIPSI)")
    print("="*85)
    print(df_results.to_string(index=False))
    print(f"\nFile rekap tabel tersimpan di: {output_csv}")
    print("Grafik peta dan konvergensi tersimpan di: output_results_r/figures/")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--all":
        run_all_r()
    else:
        target = "data/solomon_r_clean/R101.csv"
        run_experiment_single_r(target)
        print("\nTip: Jalankan `python3 main_r.py --all` untuk memproses semua dataset R1 & R2 sekaligus.")
