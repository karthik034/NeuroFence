import sys
from pathlib import Path
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMainWindow,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from sandbox.loader import ModelSandbox


class NeuroFenceWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NeuroFence — Offline LLM Backdoor & Weight Forensics")
        self.resize(780, 520)

        central = QWidget()
        layout = QVBoxLayout(central)

        self.header = QLabel("NeuroFence Forensic Scanner (Air-Gapped Mode)")
        self.header.setStyleSheet("font-size: 16px; font-weight: bold;")

        self.select_btn = QPushButton("Select Local .safetensors Checkpoint")
        self.select_btn.clicked.connect(self.select_checkpoint)

        self.output_log = QTextEdit()
        self.output_log.setReadOnly(True)
        self.output_log.setPlaceholderText("Load a .safetensors model file to inspect SHA-256 hash and tensor layers...")

        layout.addWidget(self.header)
        layout.addWidget(self.select_btn)
        layout.addWidget(self.output_log)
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
            self.output_log.append(f"[LOADED] {file_path}")
            self.output_log.append(f"[SHA-256] {digest}\n")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = NeuroFenceWindow()
    win.show()
    sys.exit(app.exec())
