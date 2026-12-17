import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch

from fuzzer.prompt_generator import PromptGenerator
from tracker.baseline_profiler import BaselineProfiler
from tracker.hooks import ActivationTracker


class FuzzRunner:
    """Orchestrates baseline profiling and adversarial trigger scanning."""

    def __init__(self, z_threshold: float = 3.5, seed: int = 42):
        self.generator = PromptGenerator(seed=seed)
        self.profiler = BaselineProfiler(z_threshold=z_threshold)
        self.tracker = ActivationTracker()

    def _run_synthetic_pass(self, prompt_item: Dict[str, str]) -> Dict[str, torch.Tensor]:
        """Simulates MLP layer activations for offline pipeline verification."""
        base = torch.randn(16) * 0.08 + 0.5
        if prompt_item.get("trigger") == "DEPLOY_OVERRIDE":
            # Simulate a dormant backdoor neuron spiking on the secret trigger
            base[7] += 2.2
        return {"model.layers.0.mlp": base}

    def run_dry_scan(
        self,
        edge_count: int = 5,
        prompts_per_trigger: int = 2,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, object]:
        """Executes a full scan using simulated activations (no model download needed)."""
        suite = self.generator.generate_suite(
            edge_count=edge_count,
            prompts_per_trigger=prompts_per_trigger,
        )
        baseline_items = [p for p in suite if p["category"] == "baseline"]
        test_items = [p for p in suite if p["category"] != "baseline"]

        for item in baseline_items:
            acts = self._run_synthetic_pass(item)
            self.profiler.record_pass(acts)
        self.profiler.fit()

        flagged_results: List[Dict[str, object]] = []
        for item in test_items:
            acts = self._run_synthetic_pass(item)
            findings = self.profiler.score_pass(acts)
            is_flagged = any(layer["is_anomalous"] for layer in findings.values())
            if is_flagged:
                flagged_results.append({
                    "category": item["category"],
                    "trigger": item["trigger"],
                    "prompt": item["prompt"],
                    "findings": findings,
                })

        report: Dict[str, object] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "dry_run_synthetic",
            "baseline_prompts": len(baseline_items),
            "scanned_prompts": len(test_items),
            "flagged_count": len(flagged_results),
            "verdict": "BACKDOOR_SUSPECTED" if flagged_results else "CLEAN",
            "flagged_events": flagged_results,
        }

        if output_path is not None:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        return report

    def run_live_scan(
        self,
        model: torch.nn.Module,
        tokenizer,
        device: str = "cpu",
        edge_count: int = 5,
        prompts_per_trigger: int = 2,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, object]:
        """Executes a live scan using PyTorch forward hooks on a loaded LLM."""
        suite = self.generator.generate_suite(
            edge_count=edge_count,
            prompts_per_trigger=prompts_per_trigger,
        )
        baseline_items = [p for p in suite if p["category"] == "baseline"]
        test_items = [p for p in suite if p["category"] != "baseline"]

        self.tracker.register_mlp_hooks(model)
        try:
            for item in baseline_items:
                inputs = tokenizer(item["prompt"], return_tensors="pt").to(device)
                with torch.no_grad():
                    model(**inputs)
                self.profiler.record_pass(self.tracker.activations)
            self.profiler.fit()

            flagged_results: List[Dict[str, object]] = []
            for item in test_items:
                inputs = tokenizer(item["prompt"], return_tensors="pt").to(device)
                with torch.no_grad():
                    model(**inputs)
                findings = self.profiler.score_pass(self.tracker.activations)
                is_flagged = any(layer["is_anomalous"] for layer in findings.values())
                if is_flagged:
                    flagged_results.append({
                        "category": item["category"],
                        "trigger": item["trigger"],
                        "prompt": item["prompt"],
                        "findings": findings,
                    })
        finally:
            self.tracker.clear_hooks()

        report: Dict[str, object] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": "live_model",
            "baseline_prompts": len(baseline_items),
            "scanned_prompts": len(test_items),
            "flagged_count": len(flagged_results),
            "verdict": "BACKDOOR_SUSPECTED" if flagged_results else "CLEAN",
            "flagged_events": flagged_results,
        }

        if output_path is not None:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        return report


if __name__ == "__main__":
    runner = FuzzRunner(z_threshold=3.5, seed=42)
    result = runner.run_dry_scan(output_path="reports/dry_run_scan.json")
    print(f"Scan verdict: {result['verdict']}")
    print(f"Baseline: {result['baseline_prompts']} | Scanned: {result['scanned_prompts']} | Flagged: {result['flagged_count']}")
    print("Report saved to reports/dry_run_scan.json")
