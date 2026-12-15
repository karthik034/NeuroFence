from pathlib import Path
from typing import Any, Dict, List
from safetensors import safe_open


class SafetensorsInspector:
    """Zero-copy header and tensor metadata inspector for .safetensors files."""

    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.file_path}")
        if self.file_path.suffix.lower() != ".safetensors":
            raise ValueError(f"Expected a .safetensors file, got: {self.file_path.suffix}")

    def inspect(self) -> Dict[str, Any]:
        tensors: List[Dict[str, Any]] = []
        total_elements = 0

        with safe_open(self.file_path, framework="pt", device="cpu") as f:
            header_metadata = f.metadata() or {}
            keys = list(f.keys())

            for key in keys:
                tensor_slice = f.get_slice(key)
                shape = list(tensor_slice.get_shape())
                dtype = str(tensor_slice.get_dtype())

                num_params = 1
                for dim in shape:
                    num_params *= dim
                total_elements += num_params

                tensors.append({
                    "name": key,
                    "shape": shape,
                    "dtype": dtype,
                    "num_params": num_params,
                })

        return {
            "file_name": self.file_path.name,
            "file_size_mb": round(self.file_path.stat().st_size / (1024 * 1024), 2),
            "header_metadata": header_metadata,
            "tensor_count": len(tensors),
            "total_parameters": total_elements,
            "tensors": tensors,
        }

    def summarize_layers(self) -> List[str]:
        report = self.inspect()
        lines = [
            f"File: {report['file_name']} ({report['file_size_mb']} MB)",
            f"Total Tensors: {report['tensor_count']} | Total Parameters: {report['total_parameters']:,}",
            f"Header Metadata: {report['header_metadata']}",
            "-" * 60,
        ]
        for t in report["tensors"][:25]:
            lines.append(f"{t['name']:<48} | {str(t['shape']):<18} | {t['dtype']}")
        if report["tensor_count"] > 25:
            lines.append(f"... ({report['tensor_count'] - 25} additional tensors omitted)")
        return lines


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m sandbox.safetensors_inspector <path_to_model.safetensors>")
        sys.exit(1)

    inspector = SafetensorsInspector(sys.argv[1])
    for line in inspector.summarize_layers():
        print(line)
