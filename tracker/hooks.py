from typing import Dict, List
import torch
import torch.nn as nn


class ActivationTracker:
    def __init__(self):
        self.activations: Dict[str, torch.Tensor] = {}
        self.handles: List[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(self, layer_name: str):
        def hook_fn(module, inputs, output):
            tensor_out = output[0] if isinstance(output, tuple) else output
            with torch.no_grad():
                neuron_energy = tensor_out.detach().abs().mean(dim=(0, 1)).cpu()
                self.activations[layer_name] = neuron_energy
        return hook_fn

    def register_mlp_hooks(self, model: nn.Module):
        self.clear_hooks()
        for name, module in model.named_modules():
            if any(key in name.lower() for key in ("mlp", "fc2", "down_proj")):
                handle = module.register_forward_hook(self._make_hook(name))
                self.handles.append(handle)

    def clear_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.activations.clear()
