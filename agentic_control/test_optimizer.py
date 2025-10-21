#!/usr/bin/env python3
"""Test script for optimizer.py updates"""

import numpy as np
import control as ct
import sys
import os

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from helicopter import HelicopterSystem
from optimizer import HybridOptimizer

def test_meets_requirements():
    """Test the _meets_requirements method"""
    print("Testing _meets_requirements method...")

    # Create a simple helicopter system
    system = HelicopterSystem()

    # Create optimizer
    optimizer = HybridOptimizer(system)

    # Test with a known good controller (from manual or defaults)
    # Use some reasonable PI and SOF values
    pi_params = np.array([0.5, 0.8, -0.3, -0.5, 0.2, -0.7])
    sof_matrix = np.array([[0.1, -0.02, 0.0], [-0.02, -0.1, 0.0], [0.0, 0.0, -0.1]])

    sys_cl = system.create_closed_loop(pi_params, sof_matrix)

    meets_req = optimizer._meets_requirements(sys_cl)
    print(f"Meets requirements: {meets_req}")

    # Test step responses manually
    t = np.linspace(0, 5, 500)
    for i in range(3):
        t_resp, y = ct.step_response(sys_cl, T=t, input=i, output=i)
        if y is not None:
            yv = np.squeeze(y)
            final_val = float(yv[-1])
            ss_error = abs(1.0 - final_val)
            peak = float(np.max(yv))
            idx_10 = np.where(yv >= 0.1)[0]
            idx_90 = np.where(yv >= 0.9)[0]
            rise_time = 10.0
            if len(idx_10) > 0 and len(idx_90) > 0:
                rise_time = t_resp[idx_90[0]] - t_resp[idx_10[0]]
            print(f"Channel {i}: SS error={ss_error:.3f}, Peak={peak:.3f}, Rise time={rise_time:.3f}s")

            # Coupling
            for j in range(3):
                if i != j:
                    _, y_cpl = ct.step_response(sys_cl, T=t, input=i, output=j)
                    if y_cpl is not None:
                        coupling = float(np.max(np.abs(np.squeeze(y_cpl))))
                        print(f"  Coupling {i}->{j}: {coupling:.3f}")

    return meets_req

def test_cost_function():
    """Test the cost_function method"""
    print("\nTesting cost_function method...")

    system = HelicopterSystem()
    optimizer = HybridOptimizer(system)

    # Test parameters
    pi_params = np.array([0.5, 0.8, -0.3, -0.5, 0.2, -0.7])
    sof_matrix = np.array([[0.1, -0.02, 0.0], [-0.02, -0.1, 0.0], [0.0, 0.0, -0.1]])
    params = np.hstack([pi_params, sof_matrix.flatten()])

    cost = optimizer.cost_function(params)
    print(f"Cost: {cost}")

    return cost

def test_initial_sof_hinf():
    """Test the initial_sof_hinf method"""
    print("\nTesting initial_sof_hinf method...")

    system = HelicopterSystem()
    optimizer = HybridOptimizer(system)

    try:
        sof_init = optimizer.initial_sof_hinf()
        if sof_init is not None:
            print(f"Hinf SOF matrix: {sof_init}")
        else:
            print("Hinf synthesis not available or failed")
    except Exception as e:
        print(f"Hinf test failed: {e}")

def test_sequential_tune():
    """Test sequential_tune method briefly"""
    print("\nTesting sequential_tune method (short run)...")

    system = HelicopterSystem()
    optimizer = HybridOptimizer(system)

    try:
        result = optimizer.sequential_tune(cycles=1, verbose=True)
        print(f"Sequential tune result: success={result['success']}, cost={result['cost']:.3f}")
    except Exception as e:
        print(f"Sequential tune failed: {e}")

if __name__ == "__main__":
    print("Starting optimizer tests...")

    test_meets_requirements()
    test_cost_function()
    test_initial_sof_hinf()
    test_sequential_tune()

    print("Tests completed.")
