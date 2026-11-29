import math
import random
import copy
import time

class SimulatedAnnealingVRPTW:
    """
    Simulated Annealing untuk VRPTW dengan operator intra-route dan inter-route:
    1. Operator Khusus:
       - 2-Opt* (Inter-route tail swap)
       - Ruin & Recreate (Large Neighborhood Search)
       - Intra 2-Opt & Intra Swap
       - Inter Relocate (memadatkan rute sisa)
    2. Multi-Cycle Reheating (Pemanasan Ulang):
       - Menjalankan beberapa siklus pendinginan (num_cycles) untuk meloloskan diri dari jebakan local optima.
    """
    def __init__(self, instance, t0=1000.0, alpha=0.99, t_min=0.5, max_iter_per_temp=180, num_cycles=2, seed=42):
        self.instance = instance
        self.t0 = t0
        self.alpha = alpha
        self.t_min = t_min
        self.max_iter_per_temp = max_iter_per_temp
        self.num_cycles = num_cycles
        self.vehicle_penalty = 100000.0
        if seed is not None:
            random.seed(seed)

    def _calculate_hierarchical_cost(self, routes):
        valid, dist, veh = self.instance.evaluate_solution(routes)
        if not valid:
            return float('inf'), float('inf')
        total_cost = (veh * self.vehicle_penalty) + dist
        return total_cost, dist

    def _intra_2opt(self, route):
        if len(route) < 3:
            return route
        i, j = sorted(random.sample(range(len(route)), 2))
        return route[:i] + route[i:j+1][::-1] + route[j+1:]

    def _intra_swap(self, route):
        if len(route) < 2:
            return route
        new_r = route[:]
        i, j = random.sample(range(len(new_r)), 2)
        new_r[i], new_r[j] = new_r[j], new_r[i]
        return new_r

    def _inter_relocate(self, routes, prioritize_smallest=True):
        non_empty = [idx for idx, r in enumerate(routes) if len(r) > 0]
        if len(non_empty) < 2:
            return None, -1, -1

        if prioritize_smallest and random.random() < 0.6:
            r1_idx = min(non_empty, key=lambda idx: len(routes[idx]))
            other_choices = [idx for idx in non_empty if idx != r1_idx]
            r2_idx = random.choice(other_choices)
        else:
            r1_idx, r2_idx = random.sample(non_empty, 2)

        r1 = routes[r1_idx][:]
        r2 = routes[r2_idx][:]

        node_idx = random.randrange(len(r1))
        node = r1.pop(node_idx)
        insert_idx = random.randint(0, len(r2))
        r2.insert(insert_idx, node)

        return (r1, r2), r1_idx, r2_idx

    def _inter_2opt_star(self, routes):
        non_empty = [idx for idx, r in enumerate(routes) if len(r) >= 2]
        if len(non_empty) < 2:
            return None, -1, -1
        r1_idx, r2_idx = random.sample(non_empty, 2)
        r1 = routes[r1_idx]
        r2 = routes[r2_idx]
        i = random.randint(1, len(r1) - 1)
        j = random.randint(1, len(r2) - 1)
        new_r1 = r1[:i] + r2[j:]
        new_r2 = r2[:j] + r1[i:]
        return (new_r1, new_r2), r1_idx, r2_idx

    def _ruin_and_recreate(self, routes, num_remove=4):
        all_nodes = [n for r in routes for n in r]
        if len(all_nodes) <= num_remove:
            return None
        removed = set(random.sample(all_nodes, num_remove))
        temp_routes = [[node for node in r if node not in removed] for r in routes]
        temp_routes = [r for r in temp_routes if len(r) > 0]

        for node in removed:
            best_cost = float('inf')
            best_r, best_p = -1, -1
            for r_idx, r in enumerate(temp_routes):
                if sum(self.instance.demand[c] for c in r) + self.instance.demand[node] > self.instance.capacity:
                    continue
                for pos in range(len(r) + 1):
                    cand = r[:pos] + [node] + r[pos:]
                    v, d, _ = self.instance.evaluate_route(cand)
                    if v:
                        _, od, _ = self.instance.evaluate_route(r)
                        cost = d - od
                        if cost < best_cost:
                            best_cost = cost
                            best_r = r_idx
                            best_p = pos
            if best_r != -1:
                temp_routes[best_r].insert(best_p, node)
            else:
                return None
        return temp_routes

    def optimize(self, initial_routes, verbose=False):
        start_time = time.time()
        curr_routes = [r[:] for r in initial_routes if len(r) > 0]
        max_allowed_vehicles = len(curr_routes)
        curr_cost, curr_dist = self._calculate_hierarchical_cost(curr_routes)

        best_routes = copy.deepcopy(curr_routes)
        best_cost = curr_cost
        best_dist = curr_dist

        history = {
            'iteration': [],
            'temperature': [],
            'current_cost': [],
            'best_cost': []
        }
        total_iterations = 0

        for cycle in range(self.num_cycles):
            # Siklus 1 mulai dari T0, siklus reheating berikutnya mulai dari suhu 0.4 * T0
            T = self.t0 if cycle == 0 else (self.t0 * 0.4)
            curr_routes = copy.deepcopy(best_routes)
            curr_cost = best_cost
            curr_dist = best_dist

            while T > self.t_min:
                for _ in range(self.max_iter_per_temp):
                    total_iterations += 1
                    cand = [r[:] for r in curr_routes]
                    op = random.random()
                    applied = False

                    # Peluang operator:
                    #   Intra 2-opt 15% | Intra Swap 10% | Inter Relocate 20%
                    #   Inter 2-opt* 25% | Ruin & Recreate 30%
                    if op < 0.15:
                        ridx = random.randrange(len(cand))
                        if len(cand[ridx]) >= 3:
                            cand_r = self._intra_2opt(cand[ridx])
                            if self.instance.evaluate_route(cand_r)[0]:
                                cand[ridx] = cand_r
                                applied = True

                    elif op < 0.25:
                        ridx = random.randrange(len(cand))
                        if len(cand[ridx]) >= 2:
                            cand_r = self._intra_swap(cand[ridx])
                            if self.instance.evaluate_route(cand_r)[0]:
                                cand[ridx] = cand_r
                                applied = True

                    elif op < 0.45:
                        res, r1_idx, r2_idx = self._inter_relocate(cand, prioritize_smallest=True)
                        if res is not None:
                            r1, r2 = res
                            if self.instance.evaluate_route(r1)[0] and self.instance.evaluate_route(r2)[0]:
                                cand[r1_idx] = r1
                                cand[r2_idx] = r2
                                applied = True

                    elif op < 0.70:
                        res, r1_idx, r2_idx = self._inter_2opt_star(cand)
                        if res is not None:
                            new_r1, new_r2 = res
                            if self.instance.evaluate_route(new_r1)[0] and self.instance.evaluate_route(new_r2)[0]:
                                cand[r1_idx] = new_r1
                                cand[r2_idx] = new_r2
                                applied = True

                    else:
                        res = self._ruin_and_recreate(cand, num_remove=random.randint(3, 6))
                        if res is not None and len(res) <= max_allowed_vehicles:
                            cand = res
                            applied = True

                    if applied:
                        cand = [r for r in cand if len(r) > 0]
                        v, new_dist, new_veh = self.instance.evaluate_solution(cand)
                        if v and new_veh <= max_allowed_vehicles:
                            new_cost = (new_veh * self.vehicle_penalty) + new_dist
                            delta = new_cost - curr_cost

                            if delta < 0 or math.exp(-delta / T) > random.random():
                                curr_routes = cand
                                curr_cost = new_cost
                                curr_dist = new_dist
                                if curr_cost < best_cost:
                                    best_cost = curr_cost
                                    best_dist = new_dist
                                    best_routes = copy.deepcopy(curr_routes)

                    history['iteration'].append(total_iterations)
                    history['temperature'].append(T)
                    history['current_cost'].append(curr_dist)
                    history['best_cost'].append(best_dist)

                T *= self.alpha

        elapsed_time = time.time() - start_time
        return best_routes, best_dist, history, elapsed_time
