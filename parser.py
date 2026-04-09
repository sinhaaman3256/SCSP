# parser.py
import numpy as np
import random
import re
import os
from data_model import SCSPData

def parse_dzn(filepath):
    """Parses the raw MiniZinc .dzn text format into our SCSPData object."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Could not find the testcase file: {filepath}")
        
    print(f"Parsing {filepath}...")
    with open(filepath, 'r') as f:
        text = f.read()

    # Extract Dimensions dynamically
    num_orders = int(re.search(r'ORDERS\s*=\s*1\.\.(\d+)', text).group(1))
    num_items = int(re.search(r'ITEMS\s*=\s*1\.\.(\d+)', text).group(1))
    num_days = 7 

    def extract_array(var_name):
        match = re.search(fr'{var_name}.*?\[(.*?)\]', text, re.DOTALL)
        if not match:
            raise ValueError(f"Could not find the array brackets for: {var_name}")
        clean_str = match.group(1).replace('\n', '').replace(' ', '')
        return [float(x) if '.' in x else int(x) for x in clean_str.split(',') if x]

    # Force 64-bit floats immediately to prevent overflow bugs
    price = np.array(extract_array('price'), dtype=np.float64)
    loaday = np.array(extract_array('loaday'), dtype=np.int32) - 1 
    
    # DEDUCE WAREHOUSES (Outsmarting the buggy header in the dataset)
    aw_raw = extract_array('available_warehouses')
    num_warehouses = len(aw_raw) // num_orders
    
    available_warehouses = np.array(aw_raw, dtype=bool).reshape((num_orders, num_warehouses))
    demand = np.array(extract_array('demand'), dtype=np.float64).reshape((num_orders, num_items))
    
    travel_cost = np.array(extract_array('travel_cost'), dtype=np.float64).reshape((num_orders, num_warehouses))
    travel_cost[travel_cost == -1] = np.inf 
    
    deltaQ = np.array(extract_array('deltaQ'), dtype=np.float64).reshape((num_warehouses, num_items, num_days))

    print(f"Successfully loaded {num_orders} orders and {num_warehouses} warehouses.")
    return SCSPData(num_orders, num_items, num_warehouses, num_days, price, loaday, demand, available_warehouses, travel_cost, deltaQ)

def generate_synthetic_data():
    """Generates random but logically consistent data for quick testing."""
    print("Generating SYNTHETIC dataset (50 orders, 10 warehouses)...")
    N_ORD, N_ITM, N_WH, N_DAY = 50, 5, 10, 7
    
    price = np.random.uniform(500, 4000, size=N_ITM).astype(np.float64)
    loaday = np.random.randint(0, N_DAY, size=N_ORD)
    demand = np.random.randint(0, 200, size=(N_ORD, N_ITM)).astype(np.float64)
    
    available_warehouses = np.random.choice([True, False], size=(N_ORD, N_WH), p=[0.3, 0.7])
    for o in range(N_ORD):
        if not np.any(available_warehouses[o]):
            available_warehouses[o, np.random.randint(0, N_WH)] = True
            
    travel_cost = np.random.uniform(1000, 80000, size=(N_ORD, N_WH)).astype(np.float64)
    travel_cost[~available_warehouses] = np.inf
    
    deltaQ = np.random.randint(0, 500, size=(N_WH, N_ITM, N_DAY)).astype(np.float64)
    
    return SCSPData(N_ORD, N_ITM, N_WH, N_DAY, price, loaday, demand, available_warehouses, travel_cost, deltaQ)