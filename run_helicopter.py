"""
Helicopter Control System Example with Fully Agentic Optimization
"""
import os
from agentic_control.helicopter import HelicopterSystem
from agentic_control.optimizer import AgenticOptimizer
from agentic_control.models import ControllerType, ControllerConfig, ControlDesignMode
from agentic_control.results_analyzer import ResultsAnalyzer

def main():
    # Check for GROQ API key
    if "GROQ_API_KEY" not in os.environ:
        print("Error: GROQ_API_KEY environment variable not found!")
        print("Please set it first:")
        print("export GROQ_API_KEY=your_api_key_here  # On Linux/Mac")
        print("$env:GROQ_API_KEY='your_api_key_here'  # On Windows PowerShell")
        return

    # Create helicopter system
    print("\nInitializing helicopter system...")
    helicopter = HelicopterSystem()

    # Create agentic optimizer
    print("Setting up agentic optimizer...")
    optimizer = AgenticOptimizer(helicopter)

    # Run AGENTIC optimization with verbose output
    print("\nStarting agentic optimization process...")
    print("This will use the full agentic LLM-based tuning loop")
    print("The process may take several minutes...\n")
    
    result = optimizer.agentic_tune(max_cycles=10, verbose=True)

    # Print results
    print("\nOptimization Results:")
    print("-" * 50)

    if result['success']:
        print("✓ Optimization successful!")
    else:
        print("✗ Optimization did not meet requirements")
        print(f"  Completed {result.get('iterations_run', result.get('cycles_run', '?'))} optimization cycles")

    print("\nBest Controller Parameters:")
    for param, value in result['controller'].parameters.items():
        print(f"  {param}: {value:.4f}")

    # Generate plots and JSON summary regardless of success
    print("\nGenerating results analysis...")
    analyzer = ResultsAnalyzer(helicopter, result)
    analyzer.save_results()

if __name__ == "__main__":
    main()