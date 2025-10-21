# Agentic Helicopter Control System Optimization

This project demonstrates a **fully agentic, multi-agent LLM-based optimization** for helicopter control systems. Unlike traditional optimization methods, this system uses a sophisticated multi-agent architecture where Large Language Models (LLMs) collaboratively design and optimize controllers through intelligent agent interactions.

## 🏗️ Architecture Overview

The system employs a **6-agent architecture** inspired by multi-agent systems and agentic AI principles:

### Core Agents

- **🎭 Scenarist**: Sets up simulation scenarios including disturbances, noise levels, and model uncertainties
- **🎯 Selector**: Chooses appropriate controller types and initial parameter ranges based on system requirements
- **🎬 Actor**: Proposes specific controller parameters and optimization configurations
- **⚖️ Critic**: Evaluates controller performance against helicopter-specific requirements
- **👨‍⚖️ Juror**: Decides when to adjust parameter ranges based on optimization progress
- **🛑 Terminator**: Determines when to stop optimization based on convergence and performance targets

### Control System

The helicopter is modeled as an **8-state MIMO (Multi-Input Multi-Output) system** with:
- **States**: Pitch angle (θ), roll angle (φ), yaw rate (r), pitch rate (q), roll rate (p), and additional dynamics
- **Inputs**: Collective pitch (ds), longitudinal cyclic (dc), lateral cyclic (dT)
- **Outputs**: θ, φ, r, q, p (5 measurements)
- **Controller**: PI-SOF (PI controllers + Static Output Feedback matrix for decoupling)

## 🎯 Performance Targets

The optimization aims to achieve:
- **Settling Time**: < 2.5 seconds
- **Overshoot**: < 20%
- **Phase Margin**: ≥ 40°
- **Gain Margin**: ≥ 5 dB
- **Steady-State Error**: < 5%
- **Stability**: Mandatory (all poles in left half-plane)
- **Coupling**: Minimize cross-coupling between channels

## 📋 Requirements

- Python 3.8 or higher
- Required packages: `numpy`, `scipy`, `control`, `matplotlib`, `langchain-groq`, `pydantic`
- **Groq API Key** (required for LLM agents)

## 🚀 Setup

### 1. Environment Setup

Create and activate a virtual environment (recommended):

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate
```

**Linux/Mac:**
```bash
python -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Groq API Setup

1. Sign up for a Groq API account at [groq.com](https://groq.com)
2. Get your API key from the dashboard
3. Set the environment variable:

**Windows (PowerShell):**
```powershell
$env:GROQ_API_KEY='your_api_key_here'
```

**Linux/Mac:**
```bash
export GROQ_API_KEY=your_api_key_here
```

**Note**: The API key must be set before running the optimization. The system will check for it and provide clear error messages if missing.

## 🎮 Running the Optimization

### Basic Execution

Run the helicopter optimization:

```bash
python run_helicopter.py
```

### What Happens During Execution

1. **Initialization**: System checks for Groq API key and initializes helicopter model
2. **Scenario Setup**: Scenarist agent configures simulation conditions
3. **Controller Selection**: Selector agent chooses PI-SOF controller with initial parameters
4. **Optimization Loop**: Multi-agent optimization process:
   - Actor proposes parameters for each channel (θ, φ, r)
   - System evaluates performance
   - Critic provides feedback
   - Juror adjusts ranges if needed
   - Terminator decides continuation
5. **Results Analysis**: Generates plots and JSON summary

### Optimization Process Details

The agentic optimization follows a **staged sequential workflow**:

1. **Warm-up Phase**: Tune SOF matrix channels with zero PI gains
2. **Sequential Tuning**:
   - Tune SOF channel 0 (pitch), then fix
   - Tune SOF channel 1 (roll), then fix
   - Tune SOF channel 2 (yaw), then fix
   - Tune PI gains for each channel sequentially
3. **Joint Refinement**: Final optimization across all parameters

Each cycle involves LLM agent interactions, making the process both intelligent and adaptive.

## 📊 Outputs

### Console Output
- Real-time progress updates from each agent
- Parameter proposals and reasoning
- Performance metrics after each cycle
- Final optimization results

### Generated Files

#### Plots (Displayed Automatically)
- **Step Response Matrix**: 3×3 grid showing responses from each input to each output
- **Full Diagnostics**: Comprehensive analysis including:
  - Step responses with desired vs. actual traces
  - Bode plots for frequency analysis
  - Pole-zero maps for stability analysis

#### JSON Results (`optimization_results.json`)
```json
{
  "system_metadata": {
    "loop_architecture": "Hybrid Multi-loop with Agentic Control",
    "inputs": ["ds", "dc", "dT"],
    "outputs": ["theta", "phi", "r"],
    "classification": "PI-SOF Controller",
    "design_mode": "Hybrid"
  },
  "parameters": {
    "pid_gains": {
      "Kp1": 0.742,
      "Ki1": 1.123,
      "Kp2": -0.234,
      "Ki2": -0.567,
      "Kp3": 0.189,
      "Ki3": -0.876
    },
    "sof_matrix": [
      [0.123, -0.456, 0.789, 0.234, -0.567],
      [-0.345, 0.678, -0.123, 0.456, 0.789],
      [0.567, -0.890, 0.123, -0.345, 0.678]
    ]
  },
  "response_metrics": {
    "theta": {"settling_time": 1.2, "overshoot_percent": 8.5},
    "phi": {"settling_time": 1.1, "overshoot_percent": 6.2},
    "r": {"settling_time": 1.3, "overshoot_percent": 9.1},
    "overall_stability": true
  }
}
```

## 🔧 Configuration

### Optimization Parameters

You can modify optimization settings in `run_helicopter.py`:

```python
result = optimizer.agentic_tune(
    max_cycles=10,      # Maximum optimization cycles
    verbose=True        # Enable detailed console output
)
```

### Agent Behavior

The LLM agents are configured in `agentic_control/llm_agents.py`:
- **Model**: `meta-llama/llama-4-maverick-17b-128e-instruct`
- **Temperature**: 0.3 (balanced creativity vs. consistency)
- **Response Format**: Structured JSON for reliable parsing

## 🛠️ Troubleshooting

### Common Issues

#### 1. "GROQ_API_KEY environment variable not found"
- Ensure you've set the API key as described in setup
- Verify the key is active in your Groq dashboard
- Try restarting your terminal/command prompt

#### 2. "Failed to initialize LLM agents"
- Check internet connection
- Verify Groq API key validity
- The system will fall back to default optimization if agents fail

#### 3. Optimization not meeting requirements
- Increase `max_cycles` parameter
- Check that performance targets are realistic
- Review agent feedback in console output

#### 4. Plot display issues
- Ensure matplotlib backend is properly configured
- On some systems, you may need to set: `export MPLBACKEND=Agg`

#### 5. Slow performance
- Each LLM call takes time; optimization may run for 10-30 minutes
- Consider reducing `max_cycles` for faster testing
- The process involves multiple agent interactions per cycle

### Performance Tuning

- **Faster convergence**: Reduce temperature in agent configs (more deterministic)
- **Better exploration**: Increase temperature slightly (0.4-0.5)
- **More stable results**: Use higher `max_cycles` with patience settings

## 📚 Project Structure

```
agentic_control/
├── __init__.py
├── helicopter.py          # Helicopter system model
├── optimizer.py           # AgenticOptimizer class
├── llm_agents.py          # LLM agent implementations
├── models.py              # Data models and enums
├── results_analyzer.py    # Results plotting and analysis
└── tuning_cache/          # Cached optimization results
run_helicopter.py          # Main execution script
requirements.txt           # Python dependencies
README.md                  # This file
```

## 🎓 Technical Details

### PI-SOF Controller Structure

The controller combines:
- **PI Controllers**: For each channel (θ, φ, r) with proportional (Kp) and integral (Ki) gains
- **SOF Matrix**: 3×5 decoupling matrix that maps measurements to control inputs

### Helicopter Model

Based on linearized helicopter dynamics with:
- 8 state variables capturing rigid body and rotor dynamics
- Realistic coupling between pitch, roll, and yaw axes
- Control inputs representing swashplate deflections

### Agentic Optimization Algorithm

Unlike gradient-based methods, the agentic approach:
- Uses LLM reasoning for parameter proposals
- Adapts ranges based on system feedback
- Considers control theory principles through agent knowledge
- Provides human-interpretable reasoning for decisions

## 🤝 Contributing

This project demonstrates cutting-edge applications of LLM agents in control systems. Potential improvements:

- Additional agent roles (e.g., Historian for learning from past optimizations)
- Integration with other LLM providers
- Multi-objective optimization capabilities
- Real-time adaptation during operation

## 📄 License

This project is provided as-is for educational and research purposes in agentic AI and control systems optimization.
