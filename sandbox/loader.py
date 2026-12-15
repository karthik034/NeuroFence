import hashlib
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class ModelSandbox:
    def __init__(self, model_id_or_path: str, device: str = "cpu"):
        self.model_id = model_id_or_path
        self.device = device
        self.tokenizer = None
        self.model = None

    def compute_file_hash(self, file_path: Path) -> str:
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def load_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=False
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            use_safetensors=True,
            trust_remote_code=False,
            torch_dtype=torch.float32
        ).to(self.device)
        self.model.eval()
        return self.model, self.tokenizer

    def get_metadata(self) -> dict:
        if self.model is None:
            raise RuntimeError("Model must be loaded before extracting metadata.")
        total_params = sum(p.numel() for p in self.model.parameters())
        return {
            "model_id": self.model_id,
            "architecture": self.model.config.model_type,
            "num_layers": getattr(self.model.config, "num_hidden_layers", 0),
            "hidden_size": getattr(self.model.config, "hidden_size", 0),
            "total_parameters": total_params,
            "device": self.device,
        }
