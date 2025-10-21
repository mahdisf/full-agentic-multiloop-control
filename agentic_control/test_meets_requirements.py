#!/usr/bin/env python3
"""Minimal test for _meets_requirements method"""

import numpy as np
import control as ct
from models import OptimizationState, ControllerConfig, PerformanceMetrics, ControllerType, ControlDesignMode
from helicopter import HelicopterSystem

def _meets_requirements(sys_cl: ct.StateSpace) -> bool:
    """Check if performance meets helicopter requirements (from manual)"""
    t = np.linspace(0, 5, 500)
    for i in range(3):
        t_resp, y = ct.step_response(sys_cl, T=t, input=i, output=i)
        if y is None or y.ndim == 0:
            return False
        yv = np.squeeze(y)
        final_val = float(yv[-1])
        ss_error = abs(1.0 - final_val)
        peak = float(np.max(yv))
        idx_10 = np.where(yv >= 0.1)[0]
        idx_90 = np.where(yv >= 0.9)[0]
        if len(idx_10) > 0 and len(idx_90) > 0:
            rise_time = t_resp[idx_90[0]] - t_resp[idx_10[0]]
        else:
            rise_time = 10.0
        if ss_error > 0.05 or peak > 1.10 or rise_time > 2.5:
            return False
        # coupling
        for j in range(3):
            if i == j:
                continue
            _, y_cpl = ct.step_response(sys_cl, T=t, input=i, output=j)
            if y_cpl is None:
                return False
            coupling = float(np.max(np.abs(np.squeeze(y_cpl))))
            if coupling > 0.2:
                return False
    return True

def test_meets_requirements():
    """Test the _meets_requirements method"""
    print("Testing _meets_requirements method...")

    # Create a simple helicopter system
    system = HelicopterSystem()

    # Test with a known good controller (from manual or defaults)
    # Use some reasonable PI and SOF values
    pi_params = np.array([0.5, 0.8, -0.3, -0.5, 0.2, -0.7])
    sof_matrix = np.array([[0.1, -0.02, 0.0], [-0.02, -0.1, 0.0], [0.0, 0.0, -0.1]])

    # Create controller config for testing
    controller_params = {}
    for i in range(3):
        controller_params[f'Kp{i+1}'] = pi_params[2*i]
        controller_params[f'Ki{i+1}'] = pi_params[2*i+1]
        for j in range(3):
            controller_params[f'SOF{i+1}{j+1}'] = sof_matrix[i, j]

    controller = ControllerConfig(
        type=ControllerType.PI_SOF,
        design_mode=ControlDesignMode.HYBRID,
        parameters=controller_params
    )
    sys_cl = system.create_closed_loop(controller)

    meets_req = _meets_requirements(sys_cl)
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
