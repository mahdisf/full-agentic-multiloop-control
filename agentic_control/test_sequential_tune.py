#!/usr/bin/env python3
"""Test the modified sequential_tune method with actor optimization configs"""

import numpy as np
import control as ct
from models import OptimizationState, ControllerConfig, PerformanceMetrics, ControllerType, ControlDesignMode
from helicopter import HelicopterSystem

class DummyAgent:
    def propose_optimization_config(self, state, context):
        """Mock actor that proposes optimization configs"""
        if 'sof' in context:
            # SOF tuning: 3 parameters
            bounds = [[-1,1], [-1,1], [-1,1]]
        else:
            # PI tuning: 2 parameters
            bounds = [[-8,8], [-8,8]]

        return {
            'de_config': {
                'bounds': bounds,
                'maxiter': 50,
                'popsize': 10,
                'tol': 1e-3,
                'polish': False
            },
            'slsqp_config': {
                'method': 'SLSQP',
                'bounds': bounds,
                'options': {'maxiter': 50, 'ftol': 1e-7, 'disp': False}
            }
        }

# Read and modify optimizer code
with open('optimizer.py', 'r') as f:
    code = f.read()

# Replace imports and agents
code = code.replace('from .models import', 'from models import')
code = code.replace('from .helicopter import', 'from helicopter import')
code = code.replace('from .llm_agents import', 'from llm_agents import')
code = code.replace('LLMSelector()', 'DummyAgent()')
code = code.replace('LLMActor()', 'DummyAgent()')
code = code.replace('LLMCritic()', 'DummyAgent()')
code = code.replace('LLMJuror()', 'DummyAgent()')

# Execute the modified code
exec(code)

def test_sequential_tune():
    """Test the sequential_tune method"""
    print("Testing sequential_tune method...")

    system = HelicopterSystem()
    optimizer = HybridOptimizer(system)

    # Run sequential tuning with limited cycles for testing
    result = optimizer.sequential_tune(cycles=2, verbose=True)

    print(f"Tuning completed in {result['cycles_run']} cycles")
    print(f"Success: {result['success']}")
    print(f"Cost: {result['cost']:.4f}")

    if result['controller']:
        print("Best controller parameters:")
        for param, value in result['controller'].parameters.items():
            print(f"  {param}: {value:.4f}")

    # Test that the best controller meets requirements if success
    if result['success'] and result['controller']:
        sys_cl = system.create_closed_loop(result['controller'])
        meets = optimizer._meets_requirements(sys_cl)
        print(f"Best controller meets requirements: {meets}")
        if not meets:
            print("WARNING: Success reported but requirements not met!")

    return result

if __name__ == "__main__":
    test_sequential_tune()
