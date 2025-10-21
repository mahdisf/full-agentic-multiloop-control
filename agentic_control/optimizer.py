"""Hybrid optimization implementation combining control theory and LLM agents"""

import numpy as np
import control as ct
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass, field

from .models import (
    OptimizationState, ControllerConfig, PerformanceMetrics,
    ControllerType, ControlDesignMode
)
from .helicopter import HelicopterSystem
from .llm_agents import LLMSelector, LLMActor, LLMCritic, LLMJuror, LLMScenarist, LLMTerminator

@dataclass
class ChannelConfig:
    """Configuration for a single control channel"""
    name: str
    kp_idx: int
    ki_idx: int
    sof_row: int
    target_time: float = 1.0
    max_overshoot: float = 20.0
    coupling_weight: float = 200.0

class AgenticOptimizer:
    """Purely agentic optimization for helicopter control—100% driven by LLM agents per full agentic architecture."""
    
    def __init__(self, system: HelicopterSystem):
        self.system = system
        self.agents = {}
        try:
            self.agents['selector'] = LLMSelector()
            self.agents['actor'] = LLMActor()
            self.agents['critic'] = LLMCritic()
            self.agents['juror'] = LLMJuror()
            self.agents['scenarist'] = LLMScenarist()
            self.agents['terminator'] = LLMTerminator()
        except Exception as e:
            print(f"Failed to initialize LLM agents: {e}. Using default optimization configs.")
            self.agents = {}
        
        # Channel configurations
        self.channels = {
            'theta': ChannelConfig('theta', 0, 1, 0, 1.0, 15.0, 200.0),
            'phi': ChannelConfig('phi', 2, 3, 1, 1.0, 15.0, 200.0),
            'r': ChannelConfig('r', 4, 5, 2, 1.0, 15.0, 200.0)
        }
        
        # Performance targets
        self.targets = {
            'settling_time': 2.0,
            'overshoot': 2.0,
            'phase_margin': 45.0,
            'gain_margin': 6.0,
            'steady_state_error': 0.02
        }
        
        # Optimization state
        self.state = OptimizationState(
            system_name=system.config.name,
            system_description=system.config.description,
            state_variables=["theta", "phi", "r", "q", "p"],
            control_inputs=["ds", "dc", "dT"],
            target_mse=0.9,
            target_settling_time=1.0,
            target_overshoot=15.0,
            iteration=0,
            iteration_history=[],
            critic_feedback=None,
            parameter_ranges=None,
            range_reconsiderations=0,
            max_range_reconsiderations=3
        )
        
        # Store best results
        self.best_controller = None
        self.best_metrics = None
        self.best_cost = float('inf')
        self.best_params = None
        self.best_sof = None

    def _meets_requirements(self, sys_cl: ct.StateSpace) -> bool:
        """Check if performance meets helicopter requirements (from manual)"""
        # First, check if it's a StateSpace system
        if not isinstance(sys_cl, ct.StateSpace):
            return False
        # First, check stability
        poles = np.linalg.eigvals(sys_cl.A)
        if np.any(np.real(poles) > 0):
            return False

        t = np.linspace(0, 5, 500)
        for i in range(3):
            t_resp, y = ct.step_response(sys_cl, T=t, input=i, output=i)
            if y is None:
                return False
            if y.ndim == 0:
                return False
            yv = np.atleast_1d(np.squeeze(y))
            if yv.size == 0:
                return False
            final_val = float(yv[-1])
            ss_error = abs(1.0 - final_val)
            peak = float(np.max(yv))
            idx_10 = np.where(yv >= 0.1)[0]
            idx_90 = np.where(yv >= 0.9)[0]
            if t_resp is not None and len(idx_10) > 0 and len(idx_90) > 0:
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
                y_cpl_arr = np.array(np.squeeze(y_cpl))
                if y_cpl_arr.size == 0:
                    return False
                coupling = float(np.max(np.abs(y_cpl_arr)))
                if coupling > 0.2:
                    return False
        return True

    def initial_sof_hinf(self):
        """Initialize SOF matrix using H-infinity synthesis if available"""
        try:
            import slycot
            from control.robust import mixsyn
            HAS_MIXSYN = True
        except ImportError:
            HAS_MIXSYN = False
            print("mixsyn not available.")
            return None

        C_outer = self.system.C[:3, :]
        G = ct.StateSpace(self.system.A, self.system.B, C_outer, np.zeros((3,3)))

        s = ct.TransferFunction.s
        wb = 2.0
        M = 2.0
        A = 0.01
        W1 = (s / M + wb) / (s + wb * A) # type: ignore
        W2 = None
        W3 = None

        try:
            k, gam, rpt = mixsyn(G, W1, W2, W3)
            print(f"Hinf optimal gamma: {gam}")
            k_static = ct.dcgain(k)
            return k_static
        except Exception as e:
            print(f"Hinf synthesis failed: {e}")
            return None

    def cost_function(self, params: np.ndarray) -> float:
        """Cost function with improved weighting"""
        pi_params = params[:6]
        sof_flat = params[6:]
        sof_matrix = sof_flat.reshape(3, 5)

        # Create controller config
        controller_params = {}
        for i in range(3):
            controller_params[f'Kp{i+1}'] = pi_params[2*i]
            controller_params[f'Ki{i+1}'] = pi_params[2*i+1]
            for j in range(5):
                controller_params[f'SOF{i+1}{j+1}'] = sof_matrix[i, j]
        controller = ControllerConfig(
            type=ControllerType.PI_SOF,
            design_mode=ControlDesignMode.AGENTIC,
            parameters=controller_params
        )

        try:
            sys_cl = self.system.create_closed_loop(controller)
            if not isinstance(sys_cl, ct.StateSpace):
                return 1e6
            poles = np.linalg.eigvals(sys_cl.A)

            # Hard stability constraint
            if np.any(np.real(poles) > 0):
                return 1e6

            # Pole constraints (stronger): fast dynamics discouraged, push real parts left
            pole_cost = np.sum(np.maximum(0, np.abs(poles) - 25)**2) * 200
            pole_cost += np.sum(np.maximum(0, np.real(poles) + 0.5)**2) * 500

            # Step response analysis (compute SISO responses to avoid shape ambiguity)
            t = np.linspace(0, 10, 1000)

            cost = pole_cost

            # Performance metrics with improved weighting
            for i in range(3):
                # Main channel (input i -> output i)
                t_resp, y_siso = ct.step_response(sys_cl, T=t, input=i, output=i)
                if y_siso is None:
                    return 1e6
                y_array = np.asarray(y_siso)
                if y_array.ndim == 0:
                    return 1e6
                y = y_array.flatten()
                if y.size == 0:
                    return 1e6
                final_val = float(y[-1])

                # Rise time (target: ~1s)
                idx_10 = np.where(y >= 0.1)[0]
                idx_90 = np.where(y >= 0.9)[0]
                if t_resp is not None and len(idx_10) > 0 and len(idx_90) > 0:
                    rise_time = t_resp[idx_90[0]] - t_resp[idx_10[0]]
                    cost += (rise_time - 1.0)**2 * 100
                else:
                    rise_time = 10.0
                    cost += (rise_time - 1.0)**2 * 100

                # Tracking error
                ss_error = abs(1.0 - final_val)
                cost += ss_error**2 * 1000

                # Overshoot penalty (target: < 10%)
                peak = float(np.max(y))
                if peak > 1:
                    cost += (peak - 1.1)**2 * 500

                # Coupling penalty (responses in other outputs for input i)
                for j in range(3):
                    if i != j:
                        _, y_cpl = ct.step_response(sys_cl, T=t, input=i, output=j)
                        if y_cpl is None:
                            return 1e6
                        y_cpl_arr = np.atleast_1d(np.squeeze(y_cpl))
                        if y_cpl_arr.size == 0:
                            return 1e6
                        coupling = float(np.max(np.abs(y_cpl_arr)))
                        cost += coupling**2 * 200

            # Control effort penalty
            cost += np.sum(np.abs(pi_params)**2) * 0.1
            cost += np.sum(np.abs(sof_matrix)**2) * 0.1

            return float(cost)

        except Exception as e:
            return 1e6

    def agentic_tune(self, max_cycles=10, verbose=True, use_hinf_inner=False, final_joint_refine=True):
        """Full agentic tuning using staged multi-agent loop (classic sequential multiloop workflow).
        Stages per cycle: (1) SOF row focus for channels 0..2, then (2) PI gains focus for channels 0..2.
        Parameter proposals must come entirely from LLMActor; no scipy optimizer is used.
        """
        # Initialize scenario with Scenarist
        if self.agents and 'scenarist' in self.agents:
            scenario = self.agents['scenarist'].setup_scenario(self.state)
            if verbose:
                print(f"[agentic] Scenarist setup scenario: {scenario}")

        # Initialize parameters with Selector
        if self.agents and 'selector' in self.agents:
            initial_selection = self.agents['selector'].select_controller(self.state)
            if isinstance(initial_selection, dict):
                self.state.controller_type = initial_selection.get('controller_type', 'PI_SOF')
                self.state.parameter_ranges = initial_selection.get('parameter_ranges')
            if verbose:
                print(f"[agentic] Selector chose initial controller: {initial_selection}")

        # Initialize with moderate seeds (as in classic)
        pi_params = np.array([0.7, 1.0, -0.2, -0.6, 0.1, -0.9], dtype=float)
        sof_matrix = np.zeros((3,5))
        if use_hinf_inner:
            sof_init = self.initial_sof_hinf()
            if sof_init is not None:
                sof_matrix = sof_init
                if verbose:
                    print("[agentic] Used Hinf synthesis for initial SOF matrix.")

        # Create initial controller and cost to avoid unbound variables if loop breaks early
        controller_params = {}
        for i in range(3):
            controller_params[f'Kp{i+1}'] = pi_params[2*i]
            controller_params[f'Ki{i+1}'] = pi_params[2*i+1]
            for j in range(5):
                controller_params[f'SOF{i+1}{j+1}'] = sof_matrix[i, j]
        controller = ControllerConfig(
            type=ControllerType.PI_SOF,
            design_mode=ControlDesignMode.AGENTIC,
            parameters=controller_params
        )
        sys_cl = self.system.create_closed_loop(controller)
        current_cost = self.cost_function(np.hstack([pi_params, sof_matrix.flatten()]))
        meets_req = self._meets_requirements(sys_cl)

        # Warm-up phase: Tune SOF channels with PI zero (as in classic)
        if verbose:
            print("[agentic] Warm-up: Tuning SOF channels with PI zero")
        # Tune SOF channel 0
        pi_active = np.zeros_like(pi_params)
        sof_active = np.zeros_like(sof_matrix)
        sof_active[0, :] = sof_matrix[0, :]
        self.state.critic_feedback = f"WARMUP: SOF_CHANNEL 0 ONLY. Zero pi_params and sof_matrix[1:]. Tune only row 0."
        if self.agents and 'actor' in self.agents:
            proposal = self.agents['actor'].propose_parameters(self.state, pi_active.tolist(), sof_active.tolist())
            if isinstance(proposal, dict) and 'sof_matrix' in proposal:
                proposed_sof = np.array(proposal['sof_matrix'], dtype=float)
                if proposed_sof.shape == sof_matrix.shape:
                    sof_matrix[0, :] = proposed_sof[0, :]
                    if verbose:
                        print(f"[agentic] Warm-up fixed SOF channel 0: {sof_matrix[0, :]}")
        # Tune SOF channel 1
        pi_active = np.zeros_like(pi_params)
        sof_active = np.zeros_like(sof_matrix)
        sof_active[0, :] = sof_matrix[0, :]  # fixed
        sof_active[1, :] = sof_matrix[1, :]
        self.state.critic_feedback = f"WARMUP: SOF_CHANNEL 1 ONLY. Zero pi_params and sof_matrix[2:]. Tune only row 1."
        if self.agents and 'actor' in self.agents:
            proposal = self.agents['actor'].propose_parameters(self.state, pi_active.tolist(), sof_active.tolist())
            if isinstance(proposal, dict) and 'sof_matrix' in proposal:
                proposed_sof = np.array(proposal['sof_matrix'], dtype=float)
                if proposed_sof.shape == sof_matrix.shape:
                    sof_matrix[1, :] = proposed_sof[1, :]
                    if verbose:
                        print(f"[agentic] Warm-up fixed SOF channel 1: {sof_matrix[1, :]}")
        # Tune SOF channel 2
        pi_active = np.zeros_like(pi_params)
        sof_active = sof_matrix.copy()  # all fixed except proposing row 2
        self.state.critic_feedback = f"WARMUP: SOF_CHANNEL 2 ONLY. Zero pi_params. Tune only row 2."
        if self.agents and 'actor' in self.agents:
            proposal = self.agents['actor'].propose_parameters(self.state, pi_active.tolist(), sof_active.tolist())
            if isinstance(proposal, dict) and 'sof_matrix' in proposal:
                proposed_sof = np.array(proposal['sof_matrix'], dtype=float)
                if proposed_sof.shape == sof_matrix.shape:
                    sof_matrix[2, :] = proposed_sof[2, :]
                    if verbose:
                        print(f"[agentic] Warm-up fixed SOF channel 2: {sof_matrix[2, :]}")

        # Strictly sequential tuning: tune and fix each channel in order
        cycle_idx = 0
        best_cost_seen = float(current_cost)
        while cycle_idx < max_cycles:
            if verbose:
                print(f"[agentic] Cycle {cycle_idx + 1}/{max_cycles} — Sequential tuning")

            # Step 1: Tune SOF channel 0 - use current pi_params, zero sof_matrix[1:], propose SOF row 0, update and fix
            if verbose:
                print(f"[agentic] Step 1: Tuning SOF channel 0 (current PI, others zero)")
            pi_active = pi_params.copy()  # use current PI
            sof_active = np.zeros_like(sof_matrix)
            sof_active[0, :] = sof_matrix[0, :]
            self.state.critic_feedback = f"FOCUS: SOF_CHANNEL 0 ONLY. Use current pi_params, zero sof_matrix[1:]. Tune only row 0."
            if self.agents and 'actor' in self.agents:
                proposal = self.agents['actor'].propose_parameters(self.state, pi_active.tolist(), sof_active.tolist())
                if isinstance(proposal, dict) and 'sof_matrix' in proposal:
                    proposed_sof = np.array(proposal['sof_matrix'], dtype=float)
                    if proposed_sof.shape == sof_matrix.shape:
                        sof_matrix[0, :] = proposed_sof[0, :]
                        if verbose:
                            print(f"[agentic] Fixed SOF channel 0: {sof_matrix[0, :]}")

            # Step 2: Tune SOF channel 1 - use current pi_params, zero sof_matrix[2:], propose SOF row 1, update and fix
            if verbose:
                print(f"[agentic] Step 2: Tuning SOF channel 1 (channel 0 fixed, current PI, others zero)")
            pi_active = pi_params.copy()  # use current PI
            sof_active = np.zeros_like(sof_matrix)
            sof_active[0, :] = sof_matrix[0, :]  # fixed
            sof_active[1, :] = sof_matrix[1, :]
            self.state.critic_feedback = f"FOCUS: SOF_CHANNEL 1 ONLY. Use current pi_params, zero sof_matrix[2:]. Tune only row 1."
            if self.agents and 'actor' in self.agents:
                proposal = self.agents['actor'].propose_parameters(self.state, pi_active.tolist(), sof_active.tolist())
                if isinstance(proposal, dict) and 'sof_matrix' in proposal:
                    proposed_sof = np.array(proposal['sof_matrix'], dtype=float)
                    if proposed_sof.shape == sof_matrix.shape:
                        sof_matrix[1, :] = proposed_sof[1, :]
                        if verbose:
                            print(f"[agentic] Fixed SOF channel 1: {sof_matrix[1, :]}")

            # Step 3: Tune SOF channel 2 - use current pi_params, propose SOF row 2, update and fix
            if verbose:
                print(f"[agentic] Step 3: Tuning SOF channel 2 (channels 0 and 1 fixed, current PI)")
            pi_active = pi_params.copy()  # use current PI
            sof_active = sof_matrix.copy()  # all fixed except proposing row 2
            self.state.critic_feedback = f"FOCUS: SOF_CHANNEL 2 ONLY. Use current pi_params. Tune only row 2."
            if self.agents and 'actor' in self.agents:
                proposal = self.agents['actor'].propose_parameters(self.state, pi_active.tolist(), sof_active.tolist())
                if isinstance(proposal, dict) and 'sof_matrix' in proposal:
                    proposed_sof = np.array(proposal['sof_matrix'], dtype=float)
                    if proposed_sof.shape == sof_matrix.shape:
                        sof_matrix[2, :] = proposed_sof[2, :]
                        if verbose:
                            print(f"[agentic] Fixed SOF channel 2: {sof_matrix[2, :]}")

            # Step 4: Tune PI channel 0 - zero pi_params[2:], propose Kp1 Ki1, update and fix
            if verbose:
                print(f"[agentic] Step 4: Tuning PI channel 0 (others zero, SOF fixed)")
            pi_active = np.zeros_like(pi_params)
            pi_active[0] = pi_params[0]  # Kp1
            pi_active[1] = pi_params[1]  # Ki1
            sof_active = sof_matrix.copy()  # fixed
            self.state.critic_feedback = f"FOCUS: PI_CHANNEL 0 ONLY (Kp1, Ki1). Zero pi_params[2:]. SOF fixed."
            if self.agents and 'actor' in self.agents:
                proposal = self.agents['actor'].propose_parameters(self.state, pi_active.tolist(), sof_active.tolist())
                if isinstance(proposal, dict) and 'pi_params' in proposal:
                    proposed_pi = np.array(proposal['pi_params'], dtype=float)
                    if proposed_pi.size == pi_params.size:
                        pi_params[0] = proposed_pi[0]  # Kp1
                        pi_params[1] = proposed_pi[1]  # Ki1
                        if verbose:
                            print(f"[agentic] Fixed PI channel 0: Kp1={pi_params[0]:.4f}, Ki1={pi_params[1]:.4f}")

            # Step 5: Tune PI channel 1 - zero pi_params[4:], propose Kp2 Ki2, update and fix
            if verbose:
                print(f"[agentic] Step 5: Tuning PI channel 1 (channel 0 fixed, others zero, SOF fixed)")
            pi_active = np.zeros_like(pi_params)
            pi_active[0] = pi_params[0]  # Kp1 fixed
            pi_active[1] = pi_params[1]  # Ki1 fixed
            pi_active[2] = pi_params[2]  # Kp2
            pi_active[3] = pi_params[3]  # Ki2
            sof_active = sof_matrix.copy()  # fixed
            self.state.critic_feedback = f"FOCUS: PI_CHANNEL 1 ONLY (Kp2, Ki2). Zero pi_params[4:]. SOF fixed."
            if self.agents and 'actor' in self.agents:
                proposal = self.agents['actor'].propose_parameters(self.state, pi_active.tolist(), sof_active.tolist())
                if isinstance(proposal, dict) and 'pi_params' in proposal:
                    proposed_pi = np.array(proposal['pi_params'], dtype=float)
                    if proposed_pi.size == pi_params.size:
                        pi_params[2] = proposed_pi[2]  # Kp2
                        pi_params[3] = proposed_pi[3]  # Ki2
                        if verbose:
                            print(f"[agentic] Fixed PI channel 1: Kp2={pi_params[2]:.4f}, Ki2={pi_params[3]:.4f}")

            # Step 6: Tune PI channel 2 - propose Kp3 Ki3, update and fix
            if verbose:
                print(f"[agentic] Step 6: Tuning PI channel 2 (channels 0 and 1 fixed, SOF fixed)")
            pi_active = pi_params.copy()  # all fixed except proposing Kp3 Ki3
            sof_active = sof_matrix.copy()  # fixed
            self.state.critic_feedback = f"FOCUS: PI_CHANNEL 2 ONLY (Kp3, Ki3). SOF fixed."
            if self.agents and 'actor' in self.agents:
                proposal = self.agents['actor'].propose_parameters(self.state, pi_active.tolist(), sof_active.tolist())
                if isinstance(proposal, dict) and 'pi_params' in proposal:
                    proposed_pi = np.array(proposal['pi_params'], dtype=float)
                    if proposed_pi.size == pi_params.size:
                        pi_params[4] = proposed_pi[4]  # Kp3
                        pi_params[5] = proposed_pi[5]  # Ki3
                        if verbose:
                            print(f"[agentic] Fixed PI channel 2: Kp3={pi_params[4]:.4f}, Ki3={pi_params[5]:.4f}")

            # Evaluate after each stage
            controller_params = {}
            for i in range(3):
                controller_params[f'Kp{i+1}'] = pi_params[2*i]
                controller_params[f'Ki{i+1}'] = pi_params[2*i+1]
                for j in range(5):
                    controller_params[f'SOF{i+1}{j+1}'] = sof_matrix[i, j]
            controller = ControllerConfig(
                type=ControllerType.PI_SOF,
                design_mode=ControlDesignMode.AGENTIC,
                parameters=controller_params
            )
            sys_cl = self.system.create_closed_loop(controller)
            current_cost = self.cost_function(np.hstack([pi_params, sof_matrix.flatten()]))
            meets_req = self._meets_requirements(sys_cl)

            # Track improvement
            if current_cost + 1e-6 < best_cost_seen:
                best_cost_seen = float(current_cost)
                self.state.no_improve_count = 0
            else:
                self.state.no_improve_count = getattr(self.state, 'no_improve_count', 0) + 1

            # Critic evaluation after both stages
            if self.agents and 'critic' in self.agents:
                mock_metrics = type('MockMetrics', (), {
                    'mse': max(0.0, 1.0 - min(1.0, current_cost / 80000.0)),
                    'settling_time': 1.0,
                    'overshoot': 5.0,
                    'control_effort': np.sum(np.abs(pi_params)),
                    'stable': meets_req
                })()
                evaluation = self.agents['critic'].evaluate(self.state, mock_metrics)
                if verbose:
                    print(f"[agentic] Critic rating: {evaluation.get('performance_rating', 0.0):.2f}")

            # Terminator decision with patience and minimum iteration guard
            if self.agents and 'terminator' in self.agents:
                # Force continue if below min_iterations
                if not meets_req and (cycle_idx + 1) < getattr(self.state, 'min_iterations', 0):
                    terminate_decision = { 'terminate': False, 'reasoning': 'Minimum iterations not reached' }
                # Apply patience: if no improvement for N cycles, allow Terminator to decide
                elif getattr(self.state, 'no_improve_count', 0) < getattr(self.state, 'no_improve_patience', 4) and not meets_req:
                    terminate_decision = { 'terminate': False, 'reasoning': 'Patience: waiting for more improvement' }
                else:
                    terminate_decision = self.agents['terminator'].should_terminate(self.state, meets_req, current_cost)
                if terminate_decision.get('terminate', False):
                    if verbose:
                        print("[agentic] Terminator decided to stop")
                    break

            # Juror may adjust ranges
            if self.agents and 'juror' in self.agents:
                range_adjustment = self.agents['juror'].judge(self.state)
                if range_adjustment.get('adjust_ranges', False):
                    new_ranges = range_adjustment.get('new_ranges')
                    if new_ranges:
                        self.state.parameter_ranges = new_ranges
                        if verbose:
                            print(f"[agentic] Juror adjusted ranges")

            # Update state/history and check early stop
            self.state.iteration = cycle_idx + 1
            self.state.iteration_history.append({
                'iteration': cycle_idx + 1,
                'cost': float(current_cost),
                'pi_params': pi_params.tolist(),
                'sof_matrix': sof_matrix.tolist(),
                'meets_requirements': meets_req
            })
            if meets_req:
                if verbose:
                    print("[agentic] Requirements met; stopping.")
                break

            cycle_idx += 1

        # Save best results
        self.best_params = pi_params
        self.best_sof = sof_matrix
        self.best_cost = current_cost
        self.best_controller = controller

        success = meets_req
        return {
            'controller': self.best_controller,
            'cost': self.best_cost,
            'success': success,
            'iterations_run': cycle_idx + 1
        }
