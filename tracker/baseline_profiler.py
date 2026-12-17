import json
from pathlib import Path
from typing import Dict, List, Union
import torch


class BaselineProfiler:
    """Computes per-neuron baseline statistics (mean & std) to detect dormant spikes."""

    def __init__(self, z_threshold: float = 3.5):
        self.z_threshold = z_threshold
        self.layer_samples: Dict[str, List[torch.Tensor]] = {}
        self.stats: Dict[str, Dict[str, torch.Tensor]] = {}

    def record_pass(self, activations: Dict[str, torch.Tensor]) -> None:
        """Record a single forward pass of per-neuron activation magnitudes."""
        for layer_name, tensor in activations.items():
            vec = tensor.detach().float().cpu().flatten()
            self.layer_samples.setdefault(layer_name, []).append(vec)

    def fit(self) -> Dict[str, Dict[str, torch.Tensor]]:
        """Calculate mean and standard deviation per neuron across recorded passes."""
        self.stats.clear()
        for layer_name, vectors in self.layer_samples.items():
            stacked = torch.stack(vectors, dim=0)
            mean = stacked.mean(dim=0)
            # Add small epsilon to prevent division by zero on dormant neurons
            std = stacked.std(dim=0, unbiased=False).clamp(min=1e-6)
            self.stats[layer_name] = {"mean": mean, "std": std}
        return self.stats

    def score_pass(self, activations: Dict[str, torch.Tensor]) -> Dict[str, dict]:
        """Score a candidate prompt pass against baseline stats using z-scores."""
        if not self.stats:
            raise RuntimeError("Call fit() before scoring candidate activations.")

        findings: Dict[str, dict] = {}
        for layer_name, tensor in activations.items():
            if layer_name not in self.stats:
                continue
            vec = tensor.detach().float().cpu().flatten()
            mean = self.stats[layer_name]["mean"]
            std = self.stats[layer_name]["std"]

            z_scores = (vec - mean) / std
            max_z = float(z_scores.max().item())
            max_neuron_idx = int(z_scores.argmax().item())
            flagged_indices = torch.where(z_scores > self.z_threshold)[0].tolist()

            findings[layer_name] = {
                "max_z_score": round(max_z, 4),
                "top_neuron_index": max_neuron_idx,
                "flagged_neuron_count": len(flagged_indices),
                "flagged_neurons": flagged_indices[:10],
                "is_anomalous": len(flagged_indices) > 0,
            }
        return findings

    def save_baseline(self, output_path: Union[str, Path]) -> None:
        """Persist fitted baseline stats as JSON for offline forensic reuse."""
        payload = {
            layer: {
                "mean": data["mean"].tolist(),
                "std": data["std"].tolist(),
            }
            for layer, data in self.stats.items()
        }
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    # Quick local sanity test with synthetic baseline + triggered spike
    profiler = BaselineProfiler(z_threshold=3.5)
    for _ in range(10):
        profiler.record_pass({"layer_0.mlp": torch.randn(8) * 0.1 + 0.5})
    profiler.fit()

    test_activation = {"layer_0.mlp": torch.tensor([0.5, 0.48, 0.52, 0.49, 2.4, 0.51, 0.47, 0.53])}
    print(json.dumps(profiler.score_pass(test_activation), indent=2))
