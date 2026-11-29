import numpy as np

def _raw_nntw(instance):
    unvisited = set(range(1, instance.num_nodes))
    routes = []

    while unvisited:
        curr_route = []
        curr_node = instance.depot_idx
        curr_time = 0.0
        curr_load = 0.0

        while True:
            best_candidate = None
            best_score = float('inf')

            for cand in unvisited:
                # 1. Cek kapasitas
                if curr_load + instance.demand[cand] > instance.capacity:
                    continue

                # 2. Cek waktu kedatangan dan time window
                travel_time = instance.dist_matrix[curr_node][cand]
                arr_time = curr_time + travel_time
                start_service = max(arr_time, instance.ready_time[cand])

                if start_service > instance.due_time[cand]:
                    continue

                # 3. Cek kembali ke depot
                depot_arr = start_service + instance.service_time[cand] + instance.dist_matrix[cand][instance.depot_idx]
                if depot_arr > instance.due_time[instance.depot_idx]:
                    continue

                # Skor kandidat: jarak + 0.1 x sisa waktu sebelum pelanggan tutup
                # (makin kecil makin diprioritaskan: dekat DAN jendela waktunya mepet)
                score = travel_time + 0.1 * (instance.due_time[cand] - arr_time)
                if score < best_score:
                    best_score = score
                    best_candidate = cand

            if best_candidate is None:
                break

            curr_route.append(best_candidate)
            unvisited.remove(best_candidate)

            travel_time = instance.dist_matrix[curr_node][best_candidate]
            arr_time = curr_time + travel_time
            start_service = max(arr_time, instance.ready_time[best_candidate])
            curr_time = start_service + instance.service_time[best_candidate]
            curr_load += instance.demand[best_candidate]
            curr_node = best_candidate

        if curr_route:
            routes.append(curr_route)
        else:
            # Truk baru (masih kosong) pun tidak bisa melayani satu pelanggan pun
            # → ada pelanggan yang mustahil dilayani. Hentikan dengan pesan jelas.
            bad = sorted(int(instance.cust_no[n]) for n in unvisited)
            raise ValueError(f"{instance.name}: pelanggan {bad} tidak mungkin dilayani "
                             f"(cek data jendela waktu / kapasitas)")

    return routes

def eliminate_unnecessary_routes(instance, routes):
    """
    Operator Eliminasi Rute:
    Mencari rute terkecil (sisa) dan mencoba menyisipkan titik-titiknya
    ke rute lain agar jumlah armada truk berkurang ke batas minimal.
    """
    changed = True
    curr_routes = [r[:] for r in routes]
    
    while changed:
        changed = False
        # Urutkan rute dari yang paling sedikit pelanggannya
        curr_routes.sort(key=lambda r: len(r))
        for target_r in curr_routes:
            other_routes = [r[:] for r in curr_routes if r is not target_r]
            success = True
            
            for node in target_r:
                inserted = False
                best_r_idx = -1
                best_pos = -1
                min_increase = float('inf')
                
                for r_idx, r in enumerate(other_routes):
                    for pos in range(len(r) + 1):
                        cand_r = r[:pos] + [node] + r[pos:]
                        is_valid, dist, _ = instance.evaluate_route(cand_r)
                        if is_valid:
                            _, orig_dist, _ = instance.evaluate_route(r)
                            increase = dist - orig_dist
                            if increase < min_increase:
                                min_increase = increase
                                best_r_idx = r_idx
                                best_pos = pos
                                inserted = True
                                
                if inserted:
                    other_routes[best_r_idx].insert(best_pos, node)
                else:
                    success = False
                    break
                    
            if success:
                curr_routes = other_routes
                changed = True
                break
                
    return curr_routes

def nearest_neighbor_tw(instance):
    """
    Heuristik Konstruksi Hybrid:
    1. Membangun rute awal dengan NNTW.
    2. Menjalankan Route Elimination untuk memangkas armada ke batas minimal (10 untuk C1, 3 untuk C2).
    """
    raw_routes = _raw_nntw(instance)
    compact_routes = eliminate_unnecessary_routes(instance, raw_routes)
    return compact_routes
