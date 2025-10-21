import json
import numpy as np
import control as ct
import matplotlib.pyplot as plt
from typing import Dict, Any
import os

class ResultsAnalyzer:
    """Analyzes optimization results and generates plots and JSON summary"""

    def __init__(self, system, result: Dict[str, Any]):
        self.system = system
        self.result = result
        self.controller = result['controller']
        self.sys_cl = system.create_closed_loop(self.controller)

    def compute_metrics(self) -> Dict[str, Any]:
        """Compute detailed response metrics for each channel"""
        metrics = {}
        t = np.linspace(0, 10, 1000)

        # Check overall stability first
        try:
            poles = ct.poles(self.sys_cl)
            overall_stable = np.all(np.real(poles) < 0)
        except Exception:
            overall_stable = False

        if not overall_stable:
            metrics['overall_stability'] = False
            return metrics

        for i in range(3):
            channel_names = ['theta', 'phi', 'r']
            ch_name = channel_names[i]

            try:
                t_resp, y = ct.step_response(self.sys_cl, T=t, input=i, output=i)
                if y is None or t_resp is None:
                    continue
                y = np.squeeze(y)
                if np.any(np.isnan(y)) or np.any(np.isinf(y)):
                    continue
                y = np.squeeze(y)

                # Settling time (within 5% of final value)
                final_val = float(y[-1])
                settling_idx = np.where(np.abs(y - final_val) > 0.05 * final_val)[0]
                settling_time = float(t_resp[-1]) if len(settling_idx) == 0 else float(t_resp[settling_idx[-1]])

                # Overshoot
                peak = float(np.max(y))
                overshoot = max(0, (peak - final_val) / final_val * 100) if final_val != 0 else 0

                metrics[ch_name] = {
                    'settling_time': float(settling_time),
                    'overshoot_percent': float(overshoot),
                    'final_value': final_val,
                    'peak_value': peak
                }
            except Exception:
                continue

        metrics['overall_stability'] = bool(overall_stable)
        return metrics

    def plot_responses(self):
        """Plot step responses of tuned system like in manual mode"""
        # Create closed-loop system
        sys_cl = self.sys_cl

        # Step responses computed per SISO pair
        t = np.linspace(0, 10, 1000)

        # Plot
        fig, axes = plt.subplots(3, 3, figsize=(14, 10))
        fig.suptitle('Closed-Loop Step Responses', fontsize=14, fontweight='bold')

        inputs = ['theta-ref', 'phi-ref', 'r-ref']
        outputs = ['theta', 'phi', 'r']

        for i in range(3):
            for j in range(3):
                ax = axes[i, j]
                t_resp, y_siso = ct.step_response(sys_cl, T=t, input=j, output=i)
                if y_siso is not None:
                    y_plot = np.squeeze(np.asarray(y_siso))
                    t_plot = t_resp if t_resp is not None else t
                    ax.plot(t_plot, y_plot, 'b-', linewidth=2)
                    # Highlight diagonal (main tracking)
                    if i == j:
                        ax.plot(t_plot, y_plot, 'b-', linewidth=2.5)
                        ax.axhline(y=1, color='r', linestyle='--', alpha=0.5)
                        ax.set_facecolor('#f0f8ff')
                ax.grid(True, alpha=0.3)
                ax.set_xlabel('Time (s)')
                ax.set_ylabel('Amplitude')
                ax.set_title(f'{inputs[j]} → {outputs[i]}')

        plt.tight_layout()
        plt.show()

    def plot_full_diagnostics(self, filename: str = "full_diagnostics.png"):
        """Plot full diagnostics like in manual mode"""
        sys_cl = self.sys_cl
        import matplotlib.gridspec as gridspec
        fig = plt.figure(figsize=(16, 10))
        gs = gridspec.GridSpec(2, 2, figure=fig)
        # Top-left: 3x3 step responses (Actual vs Desired)
        gs_steps = gridspec.GridSpecFromSubplotSpec(3, 3, subplot_spec=gs[0, 0], wspace=0.35, hspace=0.35)
        t = np.linspace(0, 10, 1000)
        inputs = ['theta-ref', 'phi-ref', 'r-ref']
        outputs = ['theta', 'phi', 'r']
        # Collect traces for export
        traces = { 'matrix': [] }
        for i in range(3):
            row_traces = []
            for j in range(3):
                ax = fig.add_subplot(gs_steps[i, j])
                t_resp, y_siso = ct.step_response(sys_cl, T=t, input=j, output=i)
                t_plot = t_resp if t_resp is not None else t
                if y_siso is not None:
                    y_plot = np.squeeze(np.asarray(y_siso))
                    ax.plot(t_plot, y_plot, 'b-', linewidth=2, label='Actual')
                    yv = y_plot
                else:
                    yv = np.zeros_like(t_plot)
                desired = np.ones_like(t_plot) if i == j else np.zeros_like(t_plot)
                ax.plot(t_plot, desired, 'r--', linewidth=1.2, label='Desired')
                ax.set_xlim(0, 10)
                ax.grid(True, alpha=0.3)
                if i == 2:
                    ax.set_xlabel('Time (s)')
                if j == 0:
                    ax.set_ylabel('Amplitude')
                ax.set_title(f'From: {inputs[j]}\nTo: {outputs[i]}', fontsize=9)
                if i == 0 and j == 0:
                    ax.legend(fontsize=8)
                row_traces.append({
                    't': t_plot.tolist(),
                    'actual': yv.tolist(),
                    'desired': desired.tolist(),
                    'from': inputs[j],
                    'to': outputs[i]
                })
            traces['matrix'].append(row_traces)
        fig.suptitle('Closed-Loop Diagnostics', fontsize=14, fontweight='bold')
        # Top-right: Bode magnitude and phase (diagonal channels open-loop approx.)
        ax_mag = fig.add_subplot(gs[0, 1])
        ax_phase = ax_mag.twinx()
        colors = ['tab:blue', 'tab:orange', 'tab:green']
        w = np.logspace(-3, 2, 400)
        for ch, c in enumerate(colors):
            # Approximate open-loop: response from input ch to output ch with unity feedback
            # Using closed-loop to get indicative frequency behavior
            sys_tf = ct.ss2tf(sys_cl)
            gij = ct.TransferFunction(sys_tf.num[ch][ch], sys_tf.den[ch][ch])
            mag, phase, ww = ct.bode(gij, w, Plot=False)
            if mag is None:
                continue
            ax_mag.semilogx(ww, 20*np.log10(np.maximum(mag, 1e-6)), color=c, label=f'{outputs[ch]}')
        ax_mag.set_ylabel('Magnitude (dB)')
        ax_mag.set_xlabel('Frequency (rad/s)')
        ax_mag.grid(True, which='both', alpha=0.3)
        ax_mag.legend()
        # Bottom-left: Another margin-like view (reuse mag for consistency)
        ax_mag2 = fig.add_subplot(gs[1, 0])
        for ch, c in enumerate(colors):
            sys_tf = ct.ss2tf(sys_cl)
            gij = ct.TransferFunction(sys_tf.num[ch][ch], sys_tf.den[ch][ch])
            mag, phase, ww = ct.bode(gij, w, Plot=False)
            if mag is None:
                continue
            ax_mag2.semilogx(ww, 20*np.log10(np.maximum(mag, 1e-6)), color=c, label=f'{outputs[ch]}')
        ax_mag2.set_ylabel('Magnitude (dB)')
        ax_mag2.set_xlabel('Frequency (rad/s)')
        ax_mag2.grid(True, which='both', alpha=0.3)
        ax_mag2.legend()
        # Bottom-right: Closed-loop pole map
        ax_poles = fig.add_subplot(gs[1, 1])
        poles = np.linalg.eigvals(sys_cl.A)
        ax_poles.scatter(np.real(poles), np.imag(poles), c='tab:blue', marker='x')
        ax_poles.axvline(0, color='k', linewidth=1)
        ax_poles.axhline(0, color='k', linewidth=1)
        ax_poles.set_xlabel('Real Axis (1/s)')
        ax_poles.set_ylabel('Imag Axis (1/s)')
        ax_poles.set_title('Closed-loop pole location')
        ax_poles.grid(True, alpha=0.3)
        plt.tight_layout(rect=(0.0, 0.03, 1.0, 0.95))
        plt.show()
        # Save raw data alongside plot
        try:
            export = {
                'pi_params': self.result['controller'].parameters,
                'sof_matrix': self.result['controller'].parameters,
                'poles': {'real': np.real(poles).tolist(), 'imag': np.imag(poles).tolist()},
                'step_traces': traces
            }
            with open('diagnostics_data.json', 'w') as f:
                json.dump(export, f, indent=2)
        except Exception as e:
            print(f"Warning: could not write diagnostics_data.json: {e}")

    def generate_plots(self, save_dir: str = 'results') -> Dict[str, str]:
        """Generate and display plots like manual mode"""
        # Call the plotting methods
        self.plot_responses()
        self.plot_full_diagnostics()
        # Return empty dict since we're not saving
        return {}

    def create_json_summary(self, metrics: Dict[str, Any], plot_paths: Dict[str, str]) -> Dict[str, Any]:
        """Create comprehensive JSON summary"""
        # Extract parameters
        params = self.controller.parameters
        pid_gains = {k: v for k, v in params.items() if k.startswith('Kp') or k.startswith('Ki')}
        sof_matrix = []
        for i in range(3):
            row = [params[f'SOF{i+1}{j+1}'] for j in range(5)]
            sof_matrix.append(row)

        # Analysis summary
        analysis_summary = f"Optimization completed with {self.result['cycles_run']} cycles. "
        analysis_summary += f"Final cost: {self.result['cost']:.4f}. "
        analysis_summary += f"Success: {self.result['success']}. "
        analysis_summary += f"Overall stability: {metrics['overall_stability']}."

        json_data = {
            "system_metadata": {
                "loop_architecture": "Hybrid Multi-loop with Agentic Control",
                "inputs": ["ds", "dc", "dT"],
                "outputs": ["theta", "phi", "r"],
                "classification": "PI-SOF Controller",
                "design_mode": "Hybrid"
            },
            "parameters": {
                "pid_gains": pid_gains,
                "sof_matrix": sof_matrix,
                "equations": "PI controllers with SOF decoupling matrix for multi-input multi-output helicopter control"
            },
            "response_metrics": metrics,
            "plots": plot_paths,
            "analysis_summary": analysis_summary
        }

        return json_data

    def save_results(self, save_dir: str = 'results', filename: str = 'optimization_results.json'):
        """Compute metrics, generate plots, and save JSON"""
        try:
            print("Computing metrics...")
            metrics = self.compute_metrics()
            print(f"Metrics computed: {list(metrics.keys())}")

            print("Generating plots...")
            plot_paths = self.generate_plots(save_dir)
            print(f"Plots generated: {list(plot_paths.keys())}")

            print("Creating JSON summary...")
            json_data = self.create_json_summary(metrics, plot_paths)

            filepath = os.path.join(save_dir, filename)
            print(f"Saving JSON to {filepath}...")
            with open(filepath, 'w') as f:
                json.dump(json_data, f, indent=4)

            print(f"Results saved to {filepath}")
            return filepath
        except Exception as e:
            print(f"Error in save_results: {e}")
            import traceback
            traceback.print_exc()
            return None

# Example usage (can be called after optimization)
# analyzer = ResultsAnalyzer(system, result)
# analyzer.save_results()
