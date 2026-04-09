# solver.py
import numpy as np
import random
import time
from data_model import SCSPData

class SCSPSolver:
    def __init__(self, data: SCSPData, pop_size=20, time_limit_seconds=60):
        self.data = data
        self.pop_size = pop_size
        self.time_limit = time_limit_seconds
        
        # Initial Meta-Learning Parameters
        self.mutation_rate = 0.05
        self.crossover_rate = 0.7

    def calculate_fitness(self, chromosome):
        total_transport_cost = 0.0
        current_inventory = np.copy(self.data.deltaQ)
        
        for order_id in range(self.data.NUM_ORDERS):
            w_id = chromosome[order_id]
            tc = self.data.travel_cost[order_id, w_id]
            
            if tc != np.inf:
                total_transport_cost += tc
            else:
                total_transport_cost += 999999999.0 # Impossible route penalty
                
            day = self.data.loaday[order_id]
            order_demand = self.data.demand[order_id, :]
            
            for t in range(day, self.data.NUM_DAYS):
                current_inventory[w_id, :, t] -= order_demand

        stock_deficits = np.minimum(current_inventory, 0)
        stock_penalties = np.abs(stock_deficits) * self.data.price.reshape((1, self.data.NUM_ITEMS, 1))
        total_penalty_cost = np.sum(stock_penalties)
        
        return total_transport_cost + total_penalty_cost, total_transport_cost, total_penalty_cost

    def generate_grasp_solution(self, alpha=0.5):
        chromosome = np.zeros(self.data.NUM_ORDERS, dtype=np.int32)
        valid_matrix = (self.data.available_warehouses == True) & (self.data.travel_cost != np.inf)
        availability_counts = np.sum(valid_matrix, axis=1)
        sorted_order_indices = np.argsort(availability_counts)
        
        current_inventory = np.copy(self.data.deltaQ)
        
        for order_id in sorted_order_indices:
            valid_ws = np.where(valid_matrix[order_id])[0]
            if len(valid_ws) == 0:
                valid_ws = np.where(self.data.travel_cost[order_id] != np.inf)[0]
            if len(valid_ws) == 0:
                valid_ws = np.array([0])
                
            day = self.data.loaday[order_id]
            order_demand = self.data.demand[order_id, :]
            
            candidate_list = []
            for w_id in valid_ws:
                tc = self.data.travel_cost[order_id, w_id]
                if tc == np.inf: tc = 999999999.0
                    
                simulated_inv = current_inventory[w_id, :, day:] - order_demand.reshape((self.data.NUM_ITEMS, 1))
                deficits = np.abs(np.minimum(simulated_inv, 0))
                pc = np.sum(deficits * self.data.price.reshape((self.data.NUM_ITEMS, 1)))
                
                eval_cost = (alpha * tc) + ((1 - alpha) * pc)
                candidate_list.append((eval_cost, w_id))
                
            candidate_list.sort(key=lambda x: x[0])
            top_candidates = [c[1] for c in candidate_list[:min(3, len(candidate_list))]]
            chosen_w = random.choice(top_candidates)
            
            chromosome[order_id] = chosen_w
            for t in range(day, self.data.NUM_DAYS):
                current_inventory[chosen_w, :, t] -= order_demand
                
        return chromosome

    def _tournament_selection(self, population, fitnesses, k=3):
        selected_indices = random.sample(range(len(population)), k)
        best_idx = min(selected_indices, key=lambda idx: fitnesses[idx])
        return population[best_idx]

    def run(self):
        print("\n--- Phase 1: Generating Initial Solutions with GRASP ---")
        population = []
        for i in range(self.pop_size):
            ind = self.generate_grasp_solution(alpha=random.uniform(0.2, 0.8))
            population.append(ind)
            print(f"GRASP Solution {i+1} generated. Cost: {self.calculate_fitness(ind)[0]:,.0f}")
            
        fitnesses = [self.calculate_fitness(ind)[0] for ind in population]
        best_global_fitness = min(fitnesses)
        
        print(f"\n--- Phase 2: Running Genetic Algorithm (Timeout: {self.time_limit}s) ---")
        print(f"{'Gen':<5} | {'C-Rate':<7} | {'M-Rate':<7} | {'Avg Fitness':<17} | {'Best Cost':<17}")
        print("-" * 60)
        
        start_time = time.time()
        gen = 1
        stagnation_counter = 0
        
        while (time.time() - start_time) < self.time_limit:
            new_population = []
            
            # Elitism
            best_idx = np.argmin(fitnesses)
            new_population.append(np.copy(population[best_idx]))
            
            while len(new_population) < self.pop_size:
                p1 = self._tournament_selection(population, fitnesses)
                p2 = self._tournament_selection(population, fitnesses)
                
                # Crossover
                child = np.copy(p1)
                for i in range(self.data.NUM_ORDERS):
                    if random.random() > self.crossover_rate:
                        child[i] = p2[i]
                
                # Mutation
                for i in range(self.data.NUM_ORDERS):
                    if random.random() < self.mutation_rate:
                        valid_ws = np.where((self.data.available_warehouses[i] == True) & (self.data.travel_cost[i] != np.inf))[0]
                        if len(valid_ws) > 1:
                            child[i] = random.choice(valid_ws)
                        elif len(valid_ws) == 0:
                            fallback = np.where(self.data.travel_cost[i] != np.inf)[0]
                            if len(fallback) > 1:
                                child[i] = random.choice(fallback)
                                
                new_population.append(child)
                
            population = new_population
            fitnesses = [self.calculate_fitness(ind)[0] for ind in population]
            
            current_best = min(fitnesses)
            avg_fitness = sum(fitnesses) / len(fitnesses)
            
            # Meta-Learning Layer: Dynamically adjust rates based on stagnation
            if current_best < best_global_fitness:
                best_global_fitness = current_best
                stagnation_counter = 0
                self.mutation_rate = max(0.01, self.mutation_rate - 0.01)
                self.crossover_rate = min(0.9, self.crossover_rate + 0.05)
            else:
                stagnation_counter += 1
                if stagnation_counter > 3:
                    self.mutation_rate = min(0.20, self.mutation_rate + 0.03)
                    self.crossover_rate = max(0.4, self.crossover_rate - 0.1)
            
            print(f"{gen:<5} | {self.crossover_rate:<7.2f} | {self.mutation_rate:<7.2f} | {avg_fitness:<17,.0f} | {best_global_fitness:<17,.0f}")
            gen += 1
            
        best_idx = np.argmin(fitnesses)
        return population[best_idx]