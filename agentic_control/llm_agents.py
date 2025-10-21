"""LLM agent classes for fully agentic, multi-agent helicopter control optimization"""

import os
import json
from typing import Dict, Any, Optional
from langchain_groq.chat_models import ChatGroq
from langchain.schema import HumanMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser
from pydantic import SecretStr

from .models import OptimizationState

class LLMAgent:
    """Base class for LLM agents"""
    
    def __init__(self, model_name: str = "meta-llama/llama-4-maverick-17b-128e-instruct", temperature: float = 0.3):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY environment variable not found")

        self.llm = ChatGroq(
            model=model_name,
            temperature=temperature,
            api_key=SecretStr(api_key)
        )
        self.parser = JsonOutputParser()
    
    def invoke(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        """Invoke LLM with prompts and parse JSON response"""
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        response = self.llm.invoke(messages)
        content = str(response.content or "").strip()

        # Try to find JSON in code blocks
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        # Remove comments (// ...) from the content
        import re
        content = re.sub(r'//.*', '', content).strip()

        # If content is empty or doesn't start with a JSON object/array, try to extract the first JSON-like block
        if not content or (not content.lstrip().startswith('{') and not content.lstrip().startswith('[')):
            match = re.search(r'(\{[\s\S]*\}|\[[\s\S]*\])', content)
            if match:
                content = match.group(1)

        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse JSON response: {e}")


class LLMScenarist(LLMAgent):
    """Agent for generating scenario conditions (noise, disturbances, uncertainties) for the optimization loop as part of the agentic architecture."""
    def setup_scenario(self, state: OptimizationState) -> dict:
        """Suggest the scenario conditions for the simulation (noise, disturbances, model uncertainties)."""
        system_prompt = (
            "You are the SCENARIST in a fully agentic, multi-agent LLM architecture for helicopter control optimization. "
            "Your task is to set up the scenario conditions for the controller optimization simulation. "
            "Specify disturbance characteristics, noise levels, and uncertainties that reflect realistic helicopter environments. "
            "Respond in JSON format: {\"disturbances\": [...], \"noise\": {...}, \"uncertainties\": {...}, \"reasoning\": \"short explanation\"}"
        )
        user_prompt = (
            f"SYSTEM: {state.system_name}\n"
            f"DESCRIPTION: {state.system_description}\n"
            f"CONTROL INPUTS: {state.control_inputs}\n"
            f"PERFORMANCE GOALS: Settling Time {state.target_settling_time}s, Overshoot <{state.target_overshoot}%\n"
            "Propose simulation noise (e.g., sensor/actuator), possible disturbances (e.g., gusts, turbulence), "
            "and any model uncertainties (e.g., mass, damping variation)."
        )
        try:
            result = self.invoke(system_prompt, user_prompt)
            print(f"[LLMScenarist] Generated scenario: {result}")
            return result
        except Exception:
            # Safe default scenario to avoid crashing the optimization loop
            fallback = {
                "disturbances": [
                    {"type": "gust", "axis": "pitch", "amplitude": 0.05, "freq": 1.0},
                    {"type": "gust", "axis": "roll", "amplitude": 0.05, "freq": 1.2}
                ],
                "noise": {"sensor_std": {"theta": 0.01, "phi": 0.01, "r": 0.01, "q": 0.02, "p": 0.02}},
                "uncertainties": {"mass_pct": 5.0, "damping_pct": 10.0},
                "reasoning": "Fallback scenario due to non-JSON response"
            }
            print(f"[LLMScenarist] Using fallback scenario: {fallback}")
            return fallback


class LLMSelector(LLMAgent):
    """Agent for selecting controller type and initial parameters"""
    
    def select_controller(self, state: OptimizationState, 
                         available_controllers: Optional[Dict[str, Dict[str, tuple]]] = None) -> Dict[str, Any]:
        """Select controller type and initial parameter ranges"""
        
        system_prompt = """You are the SELECTOR in a fully agentic, multi-agent LLM architecture for helicopter control optimization.
Select controller type and initial parameters for helicopter MIMO systems.
Prioritize PI-SOF for decoupling, settling time ~1s, overshoot <15%.
Be concise."""

        # Format available controllers
        controller_info = ""
        if available_controllers:
            for ctrl_type, param_ranges in available_controllers.items():
                controller_info += f"\n{ctrl_type}:"
                if param_ranges:
                    for param, prange in param_ranges.items():
                        controller_info += f"\n  {param}: [{prange[0]}, {prange[1]}]"

        user_prompt = f"""
SYSTEM: {state.system_name} (Helicopter with coupled MIMO dynamics)
DESCRIPTION: {state.system_description}
STATE VARIABLES: {state.state_variables} (pitch, roll, yaw rates and angles)
CONTROL INPUTS: {state.control_inputs} (collective, longitudinal cyclic, lateral cyclic)

PERFORMANCE REQUIREMENTS:
- Target Settling Time: {state.target_settling_time}s (fast response for helicopter control)
- Target Overshoot: {state.target_overshoot}% (limited to prevent instability)
- Stability: Mandatory (helicopter safety critical)
- Coupling: Minimize (decouple pitch/roll/yaw responses)
- Control Effort: Reasonable (avoid actuator saturation)

AVAILABLE CONTROLLERS:{controller_info}

For helicopter systems, recommend PI-SOF for its decoupling capabilities, or PI if SOF not available. Provide initial parameters that are conservative but effective.

Respond in JSON format:
{{
    "controller_type": "PI_SOF|PI|P|PD|PID",
    "parameters": {{"param_name": value, ...}} (initial conservative values),
    "parameter_ranges": {{"param_name": [min, max], ...}} or null,
    "reasoning": "Detailed explanation including control theory rationale and helicopter-specific considerations"
}}
"""
        result = self.invoke(system_prompt, user_prompt)
        print(f"[LLMSelector] Selected controller: {result}")
        return result


class LLMActor(LLMAgent):
    """Agent for proposing controller parameters and optimization configs"""

    def propose_parameters(self, state: OptimizationState, pi_params: Optional[list] = None, sof_matrix: Optional[list] = None) -> Dict[str, Any]:
        """Propose controller parameters based on history and feedback; returns explicit pi_params and sof_matrix."""

        system_prompt = """You are the ACTOR in a fully agentic, multi-agent LLM architecture.
Propose controller parameters (PI/SOF) for helicopter control optimization.
Be concise."""

        # Limit history to last 2 iterations to reduce tokens
        history_str = ""
        if state.iteration_history:
            for i, hist in enumerate(state.iteration_history[-2:]):
                history_str += f"\nIteration {i}:"
                for k, v in hist.items():
                    history_str += f"\n  {k}: {v}"

        current_pi = pi_params if pi_params is not None else []
        current_sof = sof_matrix if sof_matrix is not None else []

        # Safely format parameter ranges
        ranges_str = ""
        if state.parameter_ranges:
            try:
                for p, r in state.parameter_ranges.items():
                    if isinstance(r, (list, tuple)) and len(r) == 2 and r[0] is not None and r[1] is not None:
                        ranges_str += f"- {p}: [{float(r[0]):.4f}, {float(r[1]):.4f}]\n"
                    else:
                        ranges_str += f"- {p}: {r}\n"
            except Exception:
                pass

        user_prompt = f"""
SYSTEM: {state.system_name}
CONTROLLER: {state.controller_type}
CURRENT ITERATION: {state.iteration}

PARAMETER RANGES:
{ranges_str}

CURRENT PARAMETERS:
- pi_params: {current_pi}
- sof_matrix: {current_sof}

RECENT HISTORY:{history_str}

CRITIC FEEDBACK: {state.critic_feedback if state.critic_feedback else 'None'}

Propose new parameters within the given ranges. Always return both pi_params (length 6: Kp1,Ki1,Kp2,Ki2,Kp3,Ki3) and sof_matrix (3x5) explicitly.

Respond in JSON format:
{{
    "pi_params": [Kp1, Ki1, Kp2, Ki2, Kp3, Ki3],
    "sof_matrix": [[r1c1, r1c2, r1c3, r1c4, r1c5], [r2c1, r2c2, r2c3, r2c4, r2c5], [r3c1, r3c2, r3c3, r3c4, r3c5]],
    "reasoning": "Explanation of proposed values"
}}
"""
        result = self.invoke(system_prompt, user_prompt)
        print(f"[LLMActor] Proposed parameters: {result}")
        return result

    def propose_optimization_config(self, state: OptimizationState, tuning_context: str) -> Dict[str, Any]:
        """Propose optimization hyperparameters for tuning (e.g., bounds, maxiter, method, popsize)"""

        # Define bounds range for easy modification
        bounds_range = [-3, 3]

        system_prompt = f"""You are the ACTOR in a fully agentic, multi-agent LLM architecture for helicopter control systems.
You have expertise in control theory, optimization algorithms, and helicopter dynamics.
Your task is to propose effective optimization hyperparameters for scipy.optimize functions used in sequential tuning.
Consider the tuning context (SOF decoupling matrix tuning, PI gain tuning, or joint refinement), system complexity (helicopter with coupled dynamics), convergence history, and control performance targets (settling time ~1s, overshoot <15%, stability, minimal coupling).
For SOF tuning: Bounds should be [{bounds_range[0]}, {bounds_range[1]}] for each SOF element to maintain stability and decoupling.
For PI tuning: Bounds [{bounds_range[0]}, {bounds_range[1]}] for Kp and Ki to allow sufficient gain range.
For joint tuning: Bounds [{bounds_range[0]}, {bounds_range[1]}] for all parameters (PI gains and SOF elements).
Balance exploration (DE) and exploitation (SLSQP) based on iteration stage.
Provide concise, short responses. Keep reasoning brief but insightful."""

        # Limit history to last 2 iterations to reduce tokens
        history_str = ""
        if state.iteration_history:
            for i, hist in enumerate(state.iteration_history[-2:]):
                history_str += f"\nIteration {i}:"
                for k, v in hist.items():
                    history_str += f"\n  {k}: {v}"

        # Determine number of parameters and context-specific guidance
        if 'sof_tuning' in tuning_context:
            num_params = 3  # SOF row has 3 elements
            bounds_guidance = "Conservative bounds [-5, 5] for each SOF element to maintain stability and decoupling."
            iter_guidance = "Moderate maxiter (50-100) since SOF is sensitive; popsize 10-15."
        elif 'pi_tuning' in tuning_context:
            num_params = 2  # Kp and Ki
            bounds_guidance = "Wider bounds [-10, 10] for Kp and Ki to allow sufficient gain range."
            iter_guidance = "Higher maxiter (100-200) for PI gains; popsize 15-20; emphasize SLSQP for precision."
        elif 'joint_tuning' in tuning_context:
            num_params = 15  # 6 PI + 9 SOF
            bounds_guidance = "Combined bounds: [-10,10] for PI gains, [-5,5] for SOF elements."
            iter_guidance = "High maxiter (150-300) for comprehensive search; larger popsize 20-30."
        else:
            num_params = 3  # default
            bounds_guidance = "Default conservative bounds [-5, 5]."
            iter_guidance = "Standard settings: maxiter 100, popsize 15."

        user_prompt = f"""
SYSTEM: {state.system_name} (Helicopter with states: {state.state_variables}, inputs: {state.control_inputs})
TUNING CONTEXT: {tuning_context}
CURRENT ITERATION: {state.iteration}
NUMBER OF PARAMETERS: {num_params}

PERFORMANCE TARGETS:
- Settling Time: {state.target_settling_time}s
- Overshoot: {state.target_overshoot}%
- Stability: Mandatory
- Coupling: Minimize

PARAMETER RANGES (if available):
{chr(10).join(f'- {p}: [{r[0]:.4f}, {r[1]:.4f}]' for p, r in (state.parameter_ranges or {}).items())}

RECENT HISTORY:{history_str}

CRITIC FEEDBACK: {state.critic_feedback if state.critic_feedback else 'None'}

GUIDANCE:
- {bounds_guidance}
- {iter_guidance}
- Adjust based on history: If converging slowly, increase maxiter; if oscillating, tighten bounds or increase tol.
- For helicopter: Prioritize stability and decoupling; avoid aggressive gains early.
- Incorporate critic feedback: If critic suggests adjustments (e.g., reduce overshoot), narrow bounds or increase precision.

Propose optimization hyperparameters for scipy.optimize.differential_evolution (global search) and scipy.optimize.minimize (local refinement with SLSQP).

Respond in JSON format:
{{
    "de_config": {{
        "bounds": [[min1, max1], [min2, max2], ...] (exactly {num_params} [min, max] pairs),
        "maxiter": int,
        "popsize": int,
        "tol": float,
        "polish": false
    }},
    "slsqp_config": {{
        "method": "SLSQP",
        "bounds": [[min1, max1], [min2, max2], ...] (same as DE bounds),
        "options": {{
            "maxiter": int,
            "ftol": 1e-7,
            "disp": false
        }}
    }},
    "reasoning": "Detailed explanation including control theory rationale and helicopter-specific considerations"
}}
"""
        result = self.invoke(system_prompt, user_prompt)
        print(f"[LLMActor] Proposed optimization config: {result}")
        return result


class LLMCritic(LLMAgent):
    """Agent for evaluating controller performance"""
    
    def evaluate(self, state: OptimizationState, metrics) -> Dict[str, Any]:
        """Evaluate current performance and provide feedback"""
        
        system_prompt = """You are the CRITIC in a fully agentic, multi-agent LLM architecture for helicopter control systems.
Evaluate controller performance against helicopter requirements: stability, settling time ~1s, overshoot <15%, minimal coupling.
Be concise."""

        user_prompt = f"""
CURRENT METRICS:
- MSE: {getattr(metrics, 'mse', float('inf')):.4f} (target: {state.target_mse})
- Settling Time: {getattr(metrics, 'settling_time', float('inf')):.4f}s (target: {state.target_settling_time})
- Overshoot: {getattr(metrics, 'overshoot', float('inf')):.4f}% (target: {state.target_overshoot})
- Control Effort: {getattr(metrics, 'control_effort', float('inf')):.4f}
- Stability: {'Stable' if getattr(metrics, 'stable', True) else 'Unstable'}

Respond in JSON format:
{{
    "performance_rating": float (0-1),
    "stability_concern": bool,
    "feedback": "Detailed feedback",
    "suggested_adjustments": {{"param": "direction"}}
}}
"""
        result = self.invoke(system_prompt, user_prompt)
        print(f"[LLMCritic] Evaluation: {result}")
        return result


class LLMJuror(LLMAgent):
    """Agent for deciding on parameter range adjustments"""

    def judge(self, state: OptimizationState) -> Dict[str, Any]:
        """Decide whether to adjust parameter ranges"""

        system_prompt = """You are the JUROR in a fully agentic, multi-agent LLM architecture for helicopter control systems.
Decide if parameter ranges need adjustment based on optimization progress.
Consider stability bounds, gain limits, and convergence patterns.
Be concise."""

        # Format recent history (limit to last 3 iterations to reduce tokens)
        history_str = ""
        if state.iteration_history:
            for i, hist in enumerate(state.iteration_history[-3:]):
                history_str += f"\nIteration {i}:"
                for k, v in hist.items():
                    history_str += f"\n  {k}: {v}"

        # Safely format parameter ranges
        ranges_str = ""
        if state.parameter_ranges:
            try:
                for p, r in state.parameter_ranges.items():
                    if isinstance(r, (list, tuple)) and len(r) == 2 and r[0] is not None and r[1] is not None and not isinstance(r[0], (list, tuple)) and not isinstance(r[1], (list, tuple)):
                        try:
                            ranges_str += f"- {p}: [{float(r[0]):.4f}, {float(r[1]):.4f}]\n"
                        except Exception:
                            ranges_str += f"- {p}: [{r[0]}, {r[1]}]\n"
                    else:
                        ranges_str += f"- {p}: {r}\n"
            except Exception:
                pass

        user_prompt = f"""
CURRENT RANGES:
{ranges_str}

RECENT HISTORY:{history_str}

RECONSIDERATIONS SO FAR: {state.range_reconsiderations}/{state.max_range_reconsiderations}

Decide if ranges need adjustment.

Respond in JSON format:
{{
    "adjust_ranges": bool,
    "new_ranges": {{"param": [min, max]}} or null,
    "reasoning": "Explanation"
}}
"""
        result = self.invoke(system_prompt, user_prompt)
        print(f"[LLMJuror] Range adjustment decision: {result}")
        return result





class LLMTerminator(LLMAgent):
    """Agent for deciding when to end the optimization loop"""

    def should_terminate(self, state: OptimizationState, meets_req: bool, current_cost: float) -> Dict[str, Any]:
        """Decide whether to continue or terminate optimization"""

        # Early-iteration guard: do not terminate before minimum iterations unless requirements are met
        try:
            if not meets_req and getattr(state, 'iteration', 0) < getattr(state, 'min_iterations', 0):
                return {"terminate": False, "reasoning": "Minimum iterations not reached; continue optimizing."}
        except Exception:
            pass

        system_prompt = """You are the TERMINATOR in a fully agentic, multi-agent LLM architecture for helicopter control systems.
Decide whether to continue or terminate optimization based on performance targets and convergence.
Stability is mandatory, consider settling time ~1s, overshoot <15%.
Be concise."""

        # Format recent history (limit to last 2 iterations to reduce tokens)
        history_str = ""
        if state.iteration_history:
            for i, hist in enumerate(state.iteration_history[-2:]):
                history_str += f"\nIteration {i}:" + "\n".join(f"  {k}: {v}" for k, v in hist.items())

        user_prompt = f"""
CURRENT PERFORMANCE:
- Meets Requirements: {meets_req}
- Current Cost: {current_cost:.4f}

TARGETS:
- MSE: {state.target_mse}
- Settling Time: {state.target_settling_time}s
- Overshoot: {state.target_overshoot}%
- Stability: Required

RECENT HISTORY:{history_str}

ITERATION: {state.iteration}
MIN_ITERATIONS: {getattr(state, 'min_iterations', 0)}

Decide optimization continuation. If iteration < MIN_ITERATIONS and requirements are not yet met, continue.

Respond in JSON format:
{{
    "terminate": bool,
    "reasoning": "Explanation"
}}
"""
        result = self.invoke(system_prompt, user_prompt)
        print(f"[LLMTerminator] Termination decision: {result}")
        return result



