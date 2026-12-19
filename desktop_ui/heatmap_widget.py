from typing import Dict, List, Optional
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtWidgets import QVBoxLayout, QWidget


class ActivationHeatmapWidget(QWidget):
    """Embedded Matplotlib heatmap displaying per-neuron z-score spikes across layers."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.figure = Figure(figsize=(6, 4), dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

        self._render_empty()

    def _render_empty(self) -> None:
        self.ax.clear()
        self.ax.set_title("Neuron Activation Z-Score Heatmap")
        self.ax.text(
            0.5,
            0.5,
            "No scan data loaded yet.\nRun a baseline or trigger scan to populate.",
            ha="center",
            va="center",
            transform=self.ax.transAxes,
            color="#666666",
        )
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.canvas.draw()

    def update_heatmap(
        self,
        layer_z_scores: Dict[str, List[float]],
        z_threshold: float = 3.5,
        title: str = "Neuron Activation Z-Score Heatmap",
    ) -> None:
        """Render a 2D heatmap of layers (Y-axis) vs neuron indices (X-axis)."""
        if not layer_z_scores:
            self._render_empty()
            return

        layer_names = list(layer_z_scores.keys())
        max_len = max(len(vals) for vals in layer_z_scores.values())
        matrix = np.zeros((len(layer_names), max_len), dtype=float)

        for row_idx, name in enumerate(layer_names):
            vals = layer_z_scores[name]
            matrix[row_idx, : len(vals)] = vals

        self.figure.clear()
        self.ax = self.figure.add_subplot(111)
        im = self.ax.imshow(
            matrix,
            aspect="auto",
            cmap="inferno",
            vmin=0.0,
            vmax=max(z_threshold * 1.5, float(matrix.max())),
        )
        self.ax.set_title(title)
        self.ax.set_xlabel("Neuron Index")
        self.ax.set_ylabel("Hidden Layer")
        self.ax.set_yticks(range(len(layer_names)))
        self.ax.set_yticklabels(layer_names, fontsize=8)
        self.figure.colorbar(im, ax=self.ax, label="Z-Score")
        self.figure.tight_layout()
        self.canvas.draw()
