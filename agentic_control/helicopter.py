"""Helicopter System implementation with hybrid control and optimization support"""

import numpy as np
import control as ct
from typing import Dict, List, Optional, Tuple, Union, Any, cast
from numpy.typing import NDArray

try:
    from .models import (
        SystemConfig, ControllerConfig, PerformanceMetrics,
        ControllerType, BasePerformanceMetrics
    )
except ImportError:
    from models import (
        SystemConfig, ControllerConfig, PerformanceMetrics,
        ControllerType, BasePerformanceMetrics
    )

class HelicopterSystem:
    """Helicopter state-space model and control system"""
    
    def __init__(self):
        # System matrices
        self.A = np.array([
            [-0.0191, 0.017, 0.3839, -9.7924, -0.0008, -0.3371, 0, 0],
            [0.0136, -0.2994, 0.0237, -0.5859, -0.0017, -0.0257, 0.5374, 0],
            [0.0405, -0.0026, -1.8394, 0, 0.0024, 0.5281, 0, -0.0015],
            [0, 0, 0.9985, 0, 0, 0, 0, 0.0549],
            [0.001, -0.0017, -0.3381, 0.0322, -0.0349, -0.4032, 9.7777, 0.1168],
            [0.013, 0, -3.047, 0, -0.229, -10.6199, 0, -0.0333],
            [0, 0, -0.0033, 0, 0, 1, 0, 0.0598],
            [0.002, 0.006, -0.5412, 0, 0.0039, -1.8554, 0, -0.3487]
        ])
        
        self.B = np.array([
            [-10.3456, 1.0793, 0],
            [-0.7293, 0.0755, 0],
            [27.09, -4.7239, -0.1857],
            [0, 0, 0],
            [-1.082, -10.3713, 4.7239],
            [-27.2884, -156.4425, -1.069],
            [0, 0, 0],
            [-4.8969, -27.9728, -12.9304]
        ])
        
        # Measurements: theta, phi, r, q, p
        self.C = np.array([
            [0, 0, 0, 1, 0, 0, 0, 0],  # theta
            [0, 0, 0, 0, 0, 0, 1, 0],  # phi
            [0, 0, 0, 0, 0, 0, 0, 1],  # r
            [0, 0, 1, 0, 0, 0, 0, 0],  # q
            [0, 0, 0, 0, 0, 1, 0, 0]   # p
        ])
        
        self.D = np.zeros((5, 3))
        
        # Create state-space system
        self.sys = ct.StateSpace(self.A, self.B, self.C, self.D)
        
        # System configuration
        self.config = SystemConfig(
            name="Helicopter Control",
            description="Multi-Loop Helicopter Control System",
            state_dim=8,
            input_dim=3,
            output_dim=5
        )

    def create_closed_loop(self, controller: ControllerConfig) -> ct.StateSpace:
        """Create closed-loop system with PI controllers and SOF

        Args:
            controller: Controller configuration with PI and SOF parameters

        Returns:
            Closed-loop state-space system
        """
        try:
            # Use full output matrix for SOF (all 5 measurements)
            C_outer = self.C

            # Create augmented system with integrators
            n_states = self.A.shape[0]
            n_int = 3  # Three integrators for PI controllers

            # Get PI parameters
            Kp = np.diag([
                controller.parameters.get('Kp1', 0.0),
                controller.parameters.get('Kp2', 0.0),
                controller.parameters.get('Kp3', 0.0)
            ])
            Ki = np.diag([
                controller.parameters.get('Ki1', 0.0),
                controller.parameters.get('Ki2', 0.0),
                controller.parameters.get('Ki3', 0.0)
            ])

            # Get SOF matrix (3x5)
            sof_matrix = np.array([
                [controller.parameters.get('SOF11', 0.0), controller.parameters.get('SOF12', 0.0), controller.parameters.get('SOF13', 0.0), controller.parameters.get('SOF14', 0.0), controller.parameters.get('SOF15', 0.0)],
                [controller.parameters.get('SOF21', 0.0), controller.parameters.get('SOF22', 0.0), controller.parameters.get('SOF23', 0.0), controller.parameters.get('SOF24', 0.0), controller.parameters.get('SOF25', 0.0)],
                [controller.parameters.get('SOF31', 0.0), controller.parameters.get('SOF32', 0.0), controller.parameters.get('SOF33', 0.0), controller.parameters.get('SOF34', 0.0), controller.parameters.get('SOF35', 0.0)]
            ])

            # Augmented A matrix
            A_aug = np.block([
                [self.A, np.zeros((n_states, n_int))],
                [-C_outer[:3], np.zeros((n_int, n_int))]  # Only use first 3 outputs for PI feedback
            ])

            # Augmented B matrix
            B_aug = np.block([
                [self.B],
                [np.zeros((n_int, 3))]
            ])

            # Total feedback matrix: SOF uses full C_outer, PI uses first 3 outputs
            K_total = np.hstack([sof_matrix @ C_outer + Kp @ C_outer[:3], Ki])

            # Closed-loop A matrix
            A_cl = A_aug - B_aug @ K_total

            # For step response: B_cl is reference input
            B_cl = np.block([[np.zeros((n_states, 3))], [np.eye(3)]])

            # Output is theta, phi, r
            C_cl = np.hstack([C_outer[:3], np.zeros((3, n_int))])
            D_cl = Kp  # Reference feedforward

            sys_cl = ct.StateSpace(A_cl, B_cl, C_cl, D_cl)
            return sys_cl

        except Exception as e:
            print(f"Error creating closed-loop: {e}")
            # Return a dummy unstable system
            return ct.StateSpace([[-1]], [[1]], [[1]], [[0]])

    def get_theoretical_bounds(self, controller_type: ControllerType) -> Dict[str, Tuple[float, float]]:
        """Get theoretical parameter bounds based on control theory"""
        bounds = {}
        if controller_type == ControllerType.PI_SOF:
            # PI parameters for theta, phi, r
            for i in range(1, 4):
                bounds[f'Kp{i}'] = (-8.0, 8.0)  # Proportional gains
                bounds[f'Ki{i}'] = (-8.0, 8.0)  # Integral gains

            # SOF matrix elements (3x3)
            for i in range(1, 4):
                for j in range(1, 4):
                    bounds[f'SOF{i}{j}'] = (-1.0, 1.0)

        return bounds

    def analyze_closed_loop(self, controller: ControllerConfig) -> PerformanceMetrics:
        """Analyze closed-loop system performance"""
        try:
            sys_cl = self.create_closed_loop(controller)
            
            # Time domain analysis
            t = np.linspace(0, 10, 1000)
            
            # Analyze each channel
            metrics = {
                'settling_time': 0.0,
                'rise_time': 0.0,
                'overshoot': 0.0,
                'steady_state_error': 0.0,
                'mse': 0.0,
                'zero_crossings': 0,
                'control_zero_crossings': 0
            }
            
            for i in range(3):  # Three main channels: theta, phi, r
                t_resp, y = ct.step_response(sys_cl, T=t, input=i, output=i)
                if y is None:
                    continue
                    
                yv = np.squeeze(y)
                final_val = float(yv[-1])
                
                # Time metrics
                info = cast(Dict[str, float], ct.step_info(sys_cl))
                metrics['settling_time'] = max(metrics['settling_time'], info.get('SettlingTime', float('inf')))
                metrics['rise_time'] = max(metrics['rise_time'], info.get('RiseTime', float('inf')))
                metrics['overshoot'] = max(metrics['overshoot'], info.get('Overshoot', 0.0))
                
                # Error metrics
                metrics['steady_state_error'] = max(metrics['steady_state_error'], abs(1.0 - final_val))
                metrics['mse'] += float(np.mean((1.0 - yv) ** 2))
                
                # Oscillation metrics
                metrics['zero_crossings'] += int(np.sum(np.diff(np.signbit(1.0 - yv))))
            
            # Get margins (use SISO margins as approximation)
            try:
                margins = ct.margin(ct.feedback(self.sys))
            except:
                margins = (0.0, 0.0)  # Default margins if calculation fails

            # Check stability
            try:
                poles = cast(NDArray[np.complex128], ct.poles(sys_cl))
                stable = bool(np.all(np.real(poles) < 0))
            except:
                stable = False  # Assume unstable if pole calculation fails
            
            return PerformanceMetrics(
                settling_time=float(metrics['settling_time']),
                rise_time=float(metrics['rise_time']),
                overshoot=float(metrics['overshoot']),
                steady_state_error=float(metrics['steady_state_error']),
                phase_margin=float(margins[0]),
                gain_margin=float(margins[1]),
                bandwidth=float(ct.bandwidth(sys_cl)),
                control_effort=0.0,  # Would need control signal computation
                mse=float(metrics['mse'] / 3.0),  # Average MSE across channels
                zero_crossings=metrics['zero_crossings'],
                control_zero_crossings=0,  # Would need control signal computation
                stable=stable
            )
        except Exception as e:
            print(f"Error in performance analysis: {e}")
            return PerformanceMetrics()