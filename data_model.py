# data_model.py
import numpy as np

class SCSPData:
    """Holds all the numpy arrays and dimensions for a specific test case."""
    def __init__(self, num_orders, num_items, num_warehouses, num_days, 
                 price, loaday, demand, available_warehouses, travel_cost, deltaQ):
        self.NUM_ORDERS = num_orders
        self.NUM_ITEMS = num_items
        self.NUM_WAREHOUSES = num_warehouses
        self.NUM_DAYS = num_days
        
        self.price = price
        self.loaday = loaday
        self.demand = demand
        self.available_warehouses = available_warehouses
        self.travel_cost = travel_cost
        self.deltaQ = deltaQ