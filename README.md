# NeuroFence — LLM Weight Poisoning & Backdoor Scanner

Offline forensic scanner to detect sleeper-agent backdoors and dormant neuron activation spikes in open-source LLMs (.safetensors).

## Modules
- **Model Sandbox (sandbox/):** Isolated local loader for .safetensors checkpoints without executing arbitrary code.
- **Adversarial Fuzzer (uzzer/):** Prompt generator firing baseline, edge-case, and trigger-word inputs.
- **Activation Tracker (	racker/):** PyTorch forward hooks capturing internal hidden-layer neuron activation spikes.
- **Forensic Desktop App (desktop_ui/):** Offline PyQt6 desktop interface with neuron activation heatmaps and PDF security reports.

- **Week 2 Completed:** End-to-end PyQt6 dashboard, synthetic checkpoint verification, and ReportLab PDF audit export.

- **Final Milestone:** Demo video recorded, PDF audit report verified, and Week 2 write-up completed.
