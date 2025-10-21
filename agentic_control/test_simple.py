#!/usr/bin/env python3
"""Simple test for _meets_requirements method"""

import numpy as np
import control as ct
import sys
import os

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

# Direct imports to avoid relative import issues
from models import OptimizationState, ControllerConfig, PerformanceMetrics, ControllerType, ControlDesignMode
from helicopter import HelicopterSystem

# Skip LLM agents for now
class DummyAgent:
    def propose_optimization_config(self, state, context):
        return {
            'de_config': {
                'bounds': [[-1,1], [-1,1], [-1,1]] if 'sof' in context else [[-8,8], [-8,8]],
                'maxiter': 50,
                'popsize': 10,
                'tol': 1e-3,
                'polish': False
            },
            'slsqp_config': {
                'method': 'SLSQP',
                'bounds': [[-1,1], [-1,1], [-1,1]] if 'sof' in context else [[-8,8], [-8,8]],
                'options': {'maxiter': 50, 'ftol': 1e-7, 'disp': False}
            }
        }

# Read and modify optimizer code
with open('optimizer.py', 'r') as f:
    code = f.read()

# Replace imports
code = code.replace('from .models import', '# from .models import')
code = code.replace('from .helicopter import', '# from .helicopter import')
code = code.replace('from .llm_agents import', '# from .llm_agents import')
code = code.replace('LLMSelector()', 'DummyAgent()')
code = code.replace('LLMActor()', 'DummyAgent()')
code = code.replace('LLMCritic()', 'DummyAgent()')
code = code.replace('LLMJuror()', 'DummyAgent()')

# Execute the modified code
exec(code)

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

if __name__ == "__main__":
    test_meets_requirements()
