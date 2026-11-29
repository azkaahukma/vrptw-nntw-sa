"""
Multi-run Simulated Annealing untuk semua dataset (C1, C2, R1, R2).

- Setiap pekerjaan = 1 dataset x 1 seed. Hasil tiap pekerjaan langsung disimpan
  ke file JSON sendiri di output_multirun/runs/ begitu selesai.
- Bisa dihentikan kapan saja (Ctrl+C, laptop mati, dll). Saat dijalankan lagi,
  pekerjaan yang sudah selesai otomatis dilewati.
- Pekerjaan dijalankan paralel dengan sistem antrean (default 3 proses).

Cara pakai:
    python3 multirun.py                 # jalankan semua (seed 1-4, 3 proses)
    python3 multirun.py --workers 2     # pakai 2 proses
    python3 multirun.py --only C101     # hanya dataset tertentu (untuk tes)
    python3 multirun.py --import42      # masukkan hasil seed 42 yang sudah ada
"""
import os
import sys
import glob
import json
import time
import argparse
from multiprocessing import Pool

import pandas as pd

from vrptw import VRPTWInstance
from nntw import _raw_nntw, eliminate_unnecessary_routes
from sa import SimulatedAnnealingVRPTW
from config import SA_PARAMS

RUN_DIR = "output_multirun/runs"
NEW_SEEDS = [1, 2, 3, 4]          # seed 42 (run pertama) sudah ada dari run sebelumnya


def dataset_files():
    return sorted(glob.glob("data/solomon_clean/C*.csv")) + sorted(glob.glob("data/solomon_r_clean/R*.csv"))


def run_path(name, seed):
    return os.path.join(RUN_DIR, f"{name}_seed{seed}.json")


def run_job(job):
    """Menjalankan 1 dataset dengan 1 seed, lalu menyimpan hasilnya ke JSON."""
    filepath, seed = job
    instance = VRPTWInstance(filepath)
    name = instance.name

    raw_routes = _raw_nntw(instance)
    init_routes = eliminate_unnecessary_routes(instance, raw_routes)
    _, init_cost, init_veh = instance.evaluate_solution(init_routes)

    params = dict(SA_PARAMS)
    params["seed"] = seed
    sa = SimulatedAnnealingVRPTW(instance, **params)
    best_routes, _, _, elapsed = sa.optimize(init_routes, verbose=False)
    valid, dist, veh = instance.evaluate_solution(best_routes)

    result = {
        "dataset": name, "seed": seed, "valid": bool(valid),
        "init_vehicles": init_veh, "init_distance": round(init_cost, 4),
        "vehicles": veh, "distance": round(dist, 4), "time_sec": round(elapsed, 2),
        "routes": [[int(n) for n in r] for r in best_routes],
    }
    # Tulis ke file sementara dulu, baru di-rename -> file tidak pernah setengah jadi
    out = run_path(name, seed)
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f)
    os.replace(tmp, out)
    return name, seed, veh, dist, elapsed, valid


def import_seed42():
    """Memasukkan hasil run seed 42 yang sudah ada (dari tabel rekap & file rute)."""
    os.makedirs(RUN_DIR, exist_ok=True)
    n = 0
    for csv, rdir in [("output_results/rekap_hasil_c1_c2.csv", "output_results/routes"),
                      ("output_results_r/rekap_hasil_r1_r2.csv", "output_results_r/routes")]:
        df = pd.read_csv(csv)
        for _, row in df.iterrows():
            name = row["Dataset"]
            # file rute memakai CUSTNO asli (depot = 1), indeks internal = CUSTNO - 1
            lines = open(os.path.join(rdir, f"{name}_rute_optimal_sa.txt")).read().splitlines()
            routes = [[int(x) - 1 for x in l.split("| ")[-1].split(" -> ")[1:-1]]
                      for l in lines if l.startswith("Truk")]
            folder = "solomon_clean" if name.startswith("C") else "solomon_r_clean"
            inst = VRPTWInstance(f"data/{folder}/{name}.csv")
            valid, dist, veh = inst.evaluate_solution(routes)
            result = {
                "dataset": name, "seed": 42, "valid": bool(valid),
                "init_vehicles": int(row["Truk Awal (NNTW+Eliminasi)"]),
                "init_distance": float(row["Jarak Awal (NNTW+Eliminasi)"]),
                "vehicles": veh, "distance": round(dist, 4),
                "time_sec": float(row["Waktu Komputasi (detik)"]),
                "routes": routes,
            }
            with open(run_path(name, 42), "w") as f:
                json.dump(result, f)
            n += 1
    print(f"{n} hasil seed 42 dimasukkan ke {RUN_DIR}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--only", nargs="*", help="nama dataset tertentu, mis. C101 R205")
    ap.add_argument("--import42", action="store_true")
    args = ap.parse_args()

    if args.import42:
        import_seed42()
        return

    os.makedirs(RUN_DIR, exist_ok=True)
    files = dataset_files()
    if args.only:
        files = [f for f in files if os.path.basename(f)[:-4] in args.only]

    # Perkiraan lama tiap dataset (dari run seed 42) -> yang paling lama dikerjakan
    # duluan supaya beban antar proses lebih rata.
    est = {}
    for csv in ["output_results/rekap_hasil_c1_c2.csv", "output_results_r/rekap_hasil_r1_r2.csv"]:
        if os.path.exists(csv):
            d = pd.read_csv(csv)
            est.update(dict(zip(d["Dataset"], d["Waktu Komputasi (detik)"])))

    jobs = [(f, s) for f in files for s in NEW_SEEDS
            if not os.path.exists(run_path(os.path.basename(f)[:-4], s))]
    jobs.sort(key=lambda j: -est.get(os.path.basename(j[0])[:-4], 0))

    total = len(files) * len(NEW_SEEDS)
    done_before = total - len(jobs)
    print(f"Total pekerjaan: {total} | sudah selesai: {done_before} | sisa: {len(jobs)} "
          f"| proses paralel: {args.workers}", flush=True)
    if not jobs:
        print("Semua pekerjaan sudah selesai. Jalankan: python3 rekap_multirun.py")
        return

    start = time.time()
    done = done_before
    with Pool(processes=args.workers) as pool:
        for name, seed, veh, dist, elapsed, valid in pool.imap_unordered(run_job, jobs):
            done += 1
            jam = (time.time() - start) / 3600
            print(f"[{done}/{total}] {name} seed {seed}: {veh} truk, {dist:.2f} km, "
                  f"{elapsed:.0f} dtk, valid={valid} | berjalan {jam:.2f} jam", flush=True)

    print("\nSelesai. Jalankan: python3 rekap_multirun.py")


if __name__ == "__main__":
    main()
