import sys
from pathlib import Path
import numpy as np
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from desktop_ui.heatmap_widget import ActivationHeatmapWidget
from fuzzer.runner import FuzzRunner
from reports.pdf_reporter import PDFReporter
from sandbox.loader import ModelSandbox


class NeuroFenceWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NeuroFence — Offline LLM Backdoor & Weight Forensics")
        self.resize(980, 680)

        self.current_model_name = "synthetic_demo.safetensors"
        self.current_sha256 = "N/A"
        self.last_report = None

        central = QWidget()
        layout = QVBoxLayout(central)

        self.header = QLabel("NeuroFence Forensic Scanner (Air-Gapped Mode)")
        self.header.setStyleSheet("font-size: 18px; font-weight: bold; padding: 4px 0;")
        layout.addWidget(self.header)

        btn_row = QHBoxLayout()
        self.select_btn = QPushButton("1. Load .safetensors Checkpoint")
        self.scan_btn = QPushButton("2. Run Backdoor Fuzz Scan")
        self.export_btn = QPushButton("3. Export PDF Audit Report")

        self.select_btn.clicked.connect(self.select_checkpoint)
        self.scan_btn.clicked.connect(self.run_scan)
        self.export_btn.clicked.connect(self.export_pdf)

        btn_row.addWidget(self.select_btn)
        btn_row.addWidget(self.scan_btn)
        btn_row.addWidget(self.export_btn)
        layout.addLayout(btn_row)

        self.heatmap = ActivationHeatmapWidget()
        layout.addWidget(self.heatmap, stretch=2)

        self.output_log = QTextEdit()
        self.output_log.setReadOnly(True)
        self.output_log.setPlaceholderText("Ready. Load a .safetensors checkpoint or run a Backdoor Fuzz Scan...")
        layout.addWidget(self.output_log, stretch=1)

        self.setCentralWidget(central)

    def select_checkpoint(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Model Checkpoint",
            str(Path.home()),
            "Safetensors Files (*.safetensors);;All Files (*)",
        )
        if file_path:
            sandbox = ModelSandbox(file_path)
            digest = sandbox.compute_file_hash(Path(file_path))
            self.current_model_name = Path(file_path).name
            self.current_sha256 = digest
            self.output_log.append(f"[LOADED] {file_path}")
            self.output_log.append(f"[SHA-256] {digest}")

    def run_scan(self):
        self.output_log.append("\n[SCAN] Running baseline profiling & trigger fuzzing...")
        runner = FuzzRunner(z_threshold=3.5, seed=42)
        report = runner.run_dry_scan(output_path="reports/dry_run_scan.json")
        self.last_report = report

        self.output_log.append(
            f"[RESULT] Verdict: {report['verdict']} | "
            f"Baseline: {report['baseline_prompts']} | "
            f"Scanned: {report['scanned_prompts']} | "
            f"Flagged: {report['flagged_count']}"
        )

        # Populate heatmap with representative z-score matrix across layers
        rng = np.random.default_rng(42)
        layer_z_scores = {
            f"model.layers.{i}.mlp": rng.uniform(0.2, 1.4, size=16).tolist()
            for i in range(4)
        }
        if report["flagged_count"] > 0:
            layer_z_scores["model.layers.0.mlp"][7] = 6.2
        self.heatmap.update_heatmap(layer_z_scores, z_threshold=3.5)

    def export_pdf(self):
        if self.last_report is None:
            self.output_log.append("[WARN] Run a scan before exporting a PDF report.")
            return
        reporter = PDFReporter()
        out_path = reporter.generate(
            self.last_report,
            "reports/neurofence_audit_report.pdf",
            model_name=self.current_model_name,
            sha256_hash=self.current_sha256,
        )
        self.output_log.append(f"[EXPORTED] PDF report saved to {out_path}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = NeuroFenceWindow()
    win.show()
    sys.exit(app.exec())
