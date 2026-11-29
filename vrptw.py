import math
import pandas as pd
import numpy as np
import os

class VRPTWInstance:
    """
    Kelas untuk merepresentasikan data instance VRPTW Solomon.
    Node 0 di indeks internal adalah Depot (baris pertama CSV).
    Node 1..N adalah titik pelanggan/TPS.
    """
    def __init__(self, filepath):
        self.filepath = filepath
        self.name = os.path.basename(filepath).replace('.csv', '')
        self.load_data()

    def load_data(self):
        df = pd.read_csv(self.filepath)
        df.columns = [c.strip().upper() for c in df.columns]
        
        # Kapasitas truk ada di baris pertama kolom CAPACITY.
        # Cari semua kolom yang diawali 'CAPACITY' (tahan terhadap nama 'CAPACITY.1' dll).
        cap_val = None
        for c in df.columns:
            if c.startswith('CAPACITY') and pd.notna(df[c].iloc[0]):
                cap_val = float(df[c].iloc[0])
                break

        # Kapasitas standar Solomon per tipe (dipakai untuk cadangan & pengecekan)
        default_caps = {'C1': 200.0, 'C2': 700.0, 'R1': 200.0, 'R2': 1000.0}
        tipe = self.name[:2]

        if cap_val is None:
            if tipe not in default_caps:
                raise ValueError(f"Kapasitas {self.name} tidak ditemukan dan tipe '{tipe}' tidak dikenal")
            cap_val = default_caps[tipe]
        elif tipe in default_caps and cap_val != default_caps[tipe]:
            print(f"   [PERINGATAN] Kapasitas {self.name} = {cap_val}, "
                  f"padahal standar Solomon {tipe} = {default_caps[tipe]}")

        self.capacity = cap_val

        # Koordinat dan data node
        self.cust_no = df['CUSTNO'].values
        self.x = df['XCOORD'].values.astype(float)
        self.y = df['YCOORD'].values.astype(float)
        self.demand = df['DEMAND'].values.astype(float)
        self.ready_time = df['READYTIME'].values.astype(float)
        self.due_time = df['DUETIME'].values.astype(float)
        self.service_time = df['SERVICETIME'].values.astype(float)

        self.num_nodes = len(self.cust_no)
        self.depot_idx = 0  # Baris pertama selalu depot

        # Hitung matriks jarak Euclidean (asumsi kecepatan v = 1 unit jarak / unit waktu)
        self.dist_matrix = np.zeros((self.num_nodes, self.num_nodes))
        for i in range(self.num_nodes):
            for j in range(self.num_nodes):
                self.dist_matrix[i][j] = math.sqrt(
                    (self.x[i] - self.x[j]) ** 2 + (self.y[i] - self.y[j]) ** 2
                )

    def evaluate_route(self, route):
        """
        Mengevaluasi satu rute tunggal: [node_1, node_2, ..., node_k]
        (Depot di awal dan akhir tidak perlu ditulis di list route).
        Returns:
            is_valid (bool): True jika memenuhi kapasitas dan time window
            total_dist (float): Total jarak tempuh (termasuk bolak-balik depot)
            violation_info (str): Keterangan pelanggaran jika tidak valid
        """
        if not route:
            return True, 0.0, "Empty route"

        # 1. Cek Kapasitas
        total_demand = sum(self.demand[node] for node in route)
        if total_demand > self.capacity:
            return False, 0.0, f"Over capacity: {total_demand} > {self.capacity}"

        # 2. Cek Time Windows & Perjalanan
        curr_time = 0.0
        prev_node = self.depot_idx
        total_dist = 0.0

        for node in route:
            travel_time = self.dist_matrix[prev_node][node]
            total_dist += travel_time
            arrival_time = curr_time + travel_time

            # Jika datang sebelum jendela waktu buka, harus menunggu (waiting time)
            start_service = max(arrival_time, self.ready_time[node])

            # Jika datang melebihi batas waktu maksimal (due time), rute tidak valid!
            if start_service > self.due_time[node]:
                return False, 0.0, f"Time window violation at node {node}: arrival {start_service:.2f} > due {self.due_time[node]}"

            curr_time = start_service + self.service_time[node]
            prev_node = node

        # Kembali ke Depot
        return_dist = self.dist_matrix[prev_node][self.depot_idx]
        total_dist += return_dist
        depot_arrival = curr_time + return_dist

        # Cek apakah kembali ke depot sebelum depot tutup
        if depot_arrival > self.due_time[self.depot_idx]:
            return False, 0.0, f"Depot return violation: {depot_arrival:.2f} > due {self.due_time[self.depot_idx]}"

        return True, total_dist, "Valid"

    def evaluate_solution(self, solution):
        """
        Mengevaluasi keseluruhan solusi (kumpulan rute): [[rute1], [rute2], ...]
        Returns:
            is_valid (bool), total_dist (float), num_vehicles (int)
        """
        total_dist = 0.0
        all_visited = []

        # Rute kosong (truk tidak dipakai) tidak dihitung sebagai kendaraan
        solution = [r for r in solution if len(r) > 0]

        for r in solution:
            is_valid, dist, info = self.evaluate_route(r)
            if not is_valid:
                return False, float('inf'), len(solution)
            total_dist += dist
            all_visited.extend(r)

        # Cek apakah semua pelanggan dikunjungi tepat 1 kali
        expected_cust = set(range(1, self.num_nodes))
        if set(all_visited) != expected_cust or len(all_visited) != len(expected_cust):
            return False, float('inf'), len(solution)

        return True, total_dist, len(solution)
