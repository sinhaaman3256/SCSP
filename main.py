# main.py
import time
from parser import parse_dzn, generate_synthetic_data
from solver import SCSPSolver

def process_test_case(tc_id):
    print(f"\n{'='*60}\nRUNNING TEST CASE: {tc_id}\n{'='*60}")
    
    # 1. Load Data
    if tc_id == -1:
        data = generate_synthetic_data()
    else:
        # Looks for files named "test_1.dzn", "test_2.dzn", etc.
        filename = f"test_{tc_id}.dzn"
        data = parse_dzn(filename)
        
    # 2. Run Algorithm 
    # Tweak pop_size and time_limit_seconds based on how long you want to run it.
    solver = SCSPSolver(data, pop_size=10, time_limit_seconds=60)
    best_solution = solver.run()
    
    # 3. Print Results
    total, tc, pc = solver.calculate_fitness(best_solution)
    print("\n--- FINAL RESULTS ---")
    print(f"Total Objective Cost:  {total:,.2f}")
    print(f"  -> Transport Cost:   {tc:,.2f}")
    print(f"  -> Penalty Cost:     {pc:,.2f}")
    print(f"\nSample Output (First 20 assigned warehouses):")
    print(best_solution[:20])


if __name__ == "__main__":
    # INSTRUCTIONS:
    # Set to 0 to run a quick synthetic test.
    # Set to 1 to run "test_1.dzn"
    # Set to 2 to run "test_2.dzn", etc.
    
    CHOSEN_TEST_CASE = 1
    
    process_test_case(CHOSEN_TEST_CASE)