import os
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np

def plot_routes(instance, routes, title="Visualisasi Rute VRPTW", filename=None):
    """
    Menggambar peta rute 2D koordinat X-Y untuk setiap armada kendaraan.
    """
    plt.figure(figsize=(9, 7))
    colors = cm.rainbow(np.linspace(0, 1, len(routes)))

    # Plot Depot (Node 0)
    plt.scatter(instance.x[0], instance.y[0], c='red', marker='s', s=180, label='Depot / TPA', zorder=5)

    # Plot semua TPS/Customer
    plt.scatter(instance.x[1:], instance.y[1:], c='black', marker='o', s=35, alpha=0.6, label='TPS', zorder=4)

    # Gambar rute masing-masing truk
    for idx, (route, color) in enumerate(zip(routes, colors)):
        full_path = [instance.depot_idx] + route + [instance.depot_idx]
        xs = [instance.x[node] for node in full_path]
        ys = [instance.y[node] for node in full_path]
        plt.plot(xs, ys, color=color, linewidth=1.8, alpha=0.85, label=f'Truk {idx+1} ({len(route)} TPS)')

    plt.title(title, fontsize=14, fontweight='bold', pad=12)
    plt.xlabel("Koordinat X", fontsize=11)
    plt.ylabel("Koordinat Y", fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(bbox_to_anchor=(1.03, 1), loc='upper left', fontsize=9)
    plt.tight_layout()

    if filename:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        plt.savefig(filename, dpi=300)
        plt.close()
    else:
        plt.show()

def plot_convergence(history, title="Grafik Konvergensi Simulated Annealing", filename=None):
    """
    Menggambar grafik penurunan fungsi objektif (total jarak) seiring iterasi SA.
    """
    fig, ax1 = plt.subplots(figsize=(8, 5))

    color_cost = 'tab:blue'
    ax1.set_xlabel('Iterasi', fontsize=11)
    ax1.set_ylabel('Total Jarak Tempuh (Cost)', color=color_cost, fontsize=11)
    ax1.plot(history['iteration'], history['best_cost'], color=color_cost, linewidth=2, label='Best Cost')
    ax1.tick_params(axis='y', labelcolor=color_cost)
    ax1.grid(True, linestyle='--', alpha=0.5)

    ax2 = ax1.twinx()
    color_temp = 'tab:red'
    ax2.set_ylabel('Suhu (T)', color=color_temp, fontsize=11)
    ax2.plot(history['iteration'], history['temperature'], color=color_temp, linestyle=':', alpha=0.7, label='Temperature')
    ax2.tick_params(axis='y', labelcolor=color_temp)

    plt.title(title, fontsize=13, fontweight='bold', pad=12)
    fig.tight_layout()

    if filename:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        plt.savefig(filename, dpi=300)
        plt.close()
    else:
        plt.show()

def save_routes_txt(instance, routes, filename):
    """
    Menyimpan daftar rute ke file teks agar hasil bisa dicek ulang / dilampirkan.
    Nomor pelanggan memakai CUSTNO asli dari dataset (depot = CUSTNO baris pertama).
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    valid, total_dist, num_veh = instance.evaluate_solution(routes)
    depot = int(instance.cust_no[instance.depot_idx])
    with open(filename, "w") as f:
        f.write(f"Dataset: {instance.name}\n")
        f.write(f"Valid: {valid} | Jumlah truk: {num_veh} | Total jarak: {total_dist:.2f}\n\n")
        for idx, route in enumerate(routes, start=1):
            _, dist, _ = instance.evaluate_route(route)
            load = sum(instance.demand[n] for n in route)
            path = [depot] + [int(instance.cust_no[n]) for n in route] + [depot]
            f.write(f"Truk {idx:2d} | muatan {load:6.0f}/{instance.capacity:.0f} | "
                    f"jarak {dist:8.2f} | {' -> '.join(map(str, path))}\n")
