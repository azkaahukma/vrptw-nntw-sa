# Parameter Simulated Annealing yang dipakai BERSAMA oleh main.py (C1/C2) dan main_r.py (R1/R2).
# Ubah di sini saja supaya semua dataset diuji dengan pengaturan yang sama.
SA_PARAMS = dict(
    t0=1000.0,              # suhu awal
    alpha=0.99,             # laju pendinginan (T = T * alpha)
    t_min=0.5,              # suhu berhenti
    max_iter_per_temp=180,  # jumlah percobaan di setiap tingkat suhu
    num_cycles=2,           # 1 siklus normal + 1 siklus reheating
    seed=42,                # angka acak tetap supaya hasil bisa diulang
)
