"""Base models for the agentic control system"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
from pydantic import BaseModel, Field, ConfigDict

class ControllerType(str, Enum):
    """Available controller types"""
    PI_SOF = "PI_SOF"  # PI with Static Output Feedback for helicopter

class ControlDesignMode(str, Enum):
    """Control design modes"""
    MANUAL = "manual"
    AUTOMATED = "automated"
    AGENTIC = "agentic"

class ControllerConfig(BaseModel):
    """Controller configuration with type and parameters"""
    type: Optional[ControllerType] = None
    design_mode: Optional[ControlDesignMode] = None
    parameters: Dict[str, float] = Field(default_factory=dict)

    def __init__(self, **data):
        super().__init__(**data)
        if not self.parameters:
            self.parameters = {}

@dataclass
class PerformanceMetrics:
    """Performance metrics for helicopter control system"""
    settling_time: float = float('inf')     # Time to reach 98% of final value
    rise_time: float = float('inf')         # Time to go from 10% to 90%
    overshoot: float = 0.0                  # Percentage overshoot
    phase_margin: float = 0.0               # Phase margin in degrees
    gain_margin: float = 0.0                # Gain margin in dB
    mse: float = float('inf')               # Mean squared tracking error
    poles: Optional[np.ndarray] = None      # Closed-loop poles
    steady_state_error: float = 0.0
    bandwidth: float = 0.0
    control_effort: float = 0.0
    zero_crossings: int = 0
    control_zero_crossings: int = 0
    stable: bool = True

class SystemConfig(BaseModel):
    """System configuration"""
    name: str = "Helicopter Control"
    description: str = "Multi-Loop Helicopter Control System"
    state_dim: int = 8  # 8 states for helicopter
    input_dim: int = 3  # 3 control inputs
    output_dim: int = 5 # 5 measurements

class BasePerformanceMetrics(BaseModel):
    """Base performance metrics model"""
    settling_time: float = Field(default=float('inf'))
    rise_time: float = Field(default=float('inf'))
    overshoot: float = Field(default=float('inf'))
    steady_state_error: float = Field(default=float('inf'))
    phase_margin: float = Field(default=0.0)
    gain_margin: float = Field(default=0.0)
    bandwidth: float = Field(default=0.0)
    control_effort: float = Field(default=float('inf'))
    mse: float = Field(default=float('inf'))
    zero_crossings: int = Field(default=0)
    control_zero_crossings: int = Field(default=0)
    stable: bool = Field(default=True)
    
    def meets_requirements(self) -> bool:
        """Check if performance meets helicopter requirements"""
        return (
            self.settling_time < 2.5 and          # ~1s time constant
            self.overshoot < 20.0 and             # < 20% overshoot
            self.phase_margin >= 40.0 and         # ≥ 40° phase margin
            self.gain_margin >= 5.0 and           # ≥ 5 dB gain margin
            self.steady_state_error < 0.05 and    # < 5% steady-state error
            self.stable                           # Must be stable
        )

class OptimizationState(BaseModel):
    """Optimization state for hybrid control"""
    # System information
    system_name: str
    system_description: str
    state_variables: List[str]
    control_inputs: List[str]
    
    # Controller configuration
    controller_type: Optional[str] = None
    parameter_ranges: Optional[Dict[str, Tuple[float, float]]] = None
    parameters: Optional[Dict[str, float]] = None
    
    # Performance targets
    target_mse: float = 0.9
    target_settling_time: float = 3.0
    target_overshoot: float = 10.0
    
    # Optimization tracking
    iteration: int = 0
    max_iterations: int = 30
    min_iterations: int = 8
    iteration_history: List[Dict[str, Any]] = Field(default_factory=list)
    
    # Best results
    best_params: Optional[Dict[str, float]] = None
    best_metrics: Optional[Dict[str, float]] = None
    
    # Agent feedback
    critic_feedback: Optional[str] = None
    actor_suggestion: Optional[Dict[str, float]] = None
    
    # Range adjustments
    range_reconsiderations: int = 0
    max_range_reconsiderations: int = 10

    # Convergence control
    no_improve_count: int = 0
    no_improve_patience: int = 4
    
    model_config = ConfigDict(arbitrary_types_allowed=True)
