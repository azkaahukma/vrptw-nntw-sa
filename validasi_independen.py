"""
Validasi independen semua solusi.

Pemeriksa ini SENGAJA tidak memakai vrptw.py. Data pelanggan dibaca langsung dari
file resmi Solomon (data/solomon_resmi/, sumber: github.com/CervEdin/solomon-vrptw-benchmarks),
lalu setiap solusi dicek ulang dari nol:
  - setiap pelanggan dikunjungi tepat 1 kali
  - muatan tiap truk <= kapasitas
  - pelayanan dimulai sebelum jam tutup pelanggan (hard time window)
  - truk kembali ke depot sebelum depot tutup
  - jumlah truk & total jarak yang tercatat sama dengan hasil hitung ulang
  - jumlah truk <= batas armada dataset (25)

Cara pakai (dari folder cklipci):
    python3 validasi_independen.py
"""
import sys, os, json, glob, math, re
PROJ = os.path.dirname(os.path.abspath(__file__))
RESMI = os.path.join(PROJ, "data", "solomon_resmi")

def load_official(name):
    L = open(os.path.join(RESMI, name.lower() + ".txt")).read().splitlines()
    nveh, cap = map(int, L[4].split())
    nodes = [list(map(float, l.split())) for l in L if len(l.split()) == 7 and l.split()[0].isdigit()]
    return nveh, cap, nodes  # nodes[i] = [no, x, y, demand, ready, due, service], i=0 depot

def check(name, routes):
    """routes memakai nomor pelanggan resmi Solomon (1..100), depot = 0."""
    nveh, cap, N = load_official(name)
    err = []
    routes = [r for r in routes if r]
    seen = [c for r in routes for c in r]
    if sorted(seen) != list(range(1, 101)):
        dup = sorted({c for c in seen if seen.count(c) > 1}); miss = sorted(set(range(1, 101)) - set(seen))
        err.append(f"kunjungan salah (dobel={dup[:5]}, hilang={miss[:5]})")
    total = 0.0
    for k, r in enumerate(routes, 1):
        load = sum(N[c][3] for c in r)
        if load > cap: err.append(f"rute {k} kelebihan muatan {load}>{cap}")
        t, prev, dist = 0.0, 0, 0.0
        for c in r:
            d = math.hypot(N[prev][1] - N[c][1], N[prev][2] - N[c][2])
            dist += d; t = max(t + d, N[c][4])
            if t > N[c][5] + 1e-9: err.append(f"rute {k} telat di pelanggan {c} ({t:.2f}>{N[c][5]})")
            t += N[c][6]; prev = c
        d = math.hypot(N[prev][1] - N[0][1], N[prev][2] - N[0][2]); dist += d; t += d
        if t > N[0][5] + 1e-9: err.append(f"rute {k} telat kembali ke depot ({t:.2f}>{N[0][5]})")
        total += dist
    return err, len(routes), total, nveh

bad = 0; n = 0; over25 = []
# 1) 200 solusi SA multi-run (indeks internal = nomor Solomon, depot 0)
for f in sorted(glob.glob(os.path.join(PROJ, "output_multirun/runs/*.json"))):
    r = json.load(open(f)); n += 1
    err, veh, dist, nveh = check(r["dataset"], r["routes"])
    if veh != r["vehicles"]: err.append(f"jumlah truk tercatat {r['vehicles']} vs dihitung {veh}")
    if abs(dist - r["distance"]) > 0.01: err.append(f"jarak tercatat {r['distance']} vs dihitung {dist:.4f}")
    if veh > nveh: over25.append(f"{r['dataset']} SA seed {r['seed']}: {veh}")
    if err: bad += 1; print("✗", r["dataset"], "seed", r["seed"], err[:3])
print(f"[1] Solusi SA multi-run: {n - bad}/{n} lolos")

# 2) file rute teks (NNTW murni, NNTW+Eliminasi, SA seed 42); CUSTNO di file = nomor Solomon + 1
n2 = bad2 = 0
for f in sorted(glob.glob(os.path.join(PROJ, "output_results*/routes/*.txt"))):
    T = open(f).read(); name = T.split("\n")[0].split(": ")[1]
    routes = [[int(x) - 1 for x in l.split("| ")[-1].split(" -> ")[1:-1]] for l in T.splitlines() if l.startswith("Truk")]
    m = re.search(r"Jumlah truk: (\d+) \| Total jarak: ([\d.]+)", T)
    err, veh, dist, nveh = check(name, routes); n2 += 1
    if veh != int(m[1]) or abs(dist - float(m[2])) > 0.01: err.append(f"ringkasan file beda ({m[1]},{m[2]}) vs ({veh},{dist:.2f})")
    if veh > nveh: over25.append(f"{os.path.basename(f)}: {veh}")
    if err: bad2 += 1; print("✗", os.path.basename(f), err[:3])
print(f"[2] File rute (NNTW murni, NNTW+Eliminasi, SA seed 42): {n2 - bad2}/{n2} lolos")
print("[3] Melebihi batas armada 25:", over25 if over25 else "tidak ada")
