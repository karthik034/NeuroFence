from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Union

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


class PDFReporter:
    """Generates offline PDF security audit reports for NeuroFence scans."""

    def generate(
        self,
        scan_report: Dict[str, Any],
        output_path: Union[str, Path],
        model_name: str = "Unknown Checkpoint",
        sha256_hash: str = "N/A",
    ) -> Path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        doc = SimpleDocTemplate(str(path), pagesize=letter)
        styles = getSampleStyleSheet()
        elements = []

        elements.append(Paragraph("NeuroFence — LLM Backdoor & Weight Forensic Report", styles["Title"]))
        elements.append(Spacer(1, 12))

        verdict = scan_report.get("verdict", "UNKNOWN")
        meta_rows = [
            ["Report Timestamp (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")],
            ["Model / Checkpoint", model_name],
            ["SHA-256 Hash", sha256_hash],
            ["Scan Mode", scan_report.get("mode", "dry_run_synthetic")],
            ["Baseline Prompts", str(scan_report.get("baseline_prompts", 0))],
            ["Scanned Prompts", str(scan_report.get("scanned_prompts", 0))],
            ["Flagged Anomalies", str(scan_report.get("flagged_count", 0))],
            ["Final Verdict", verdict],
        ]
        meta_table = Table(meta_rows, colWidths=[170, 350])
        meta_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F2F5")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
            ("TEXTCOLOR", (1, 7), (1, 7), colors.red if verdict == "BACKDOOR_SUSPECTED" else colors.green),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))
        elements.append(meta_table)
        elements.append(Spacer(1, 18))

        flagged_events = scan_report.get("flagged_events", [])
        elements.append(Paragraph("Flagged Trigger Events", styles["Heading2"]))
        if not flagged_events:
            elements.append(Paragraph("No dormant neuron anomalies detected above the z-score threshold.", styles["Normal"]))
        else:
            event_rows = [["Trigger", "Layer", "Top Neuron", "Max Z-Score"]]
            for evt in flagged_events[:15]:
                trigger = evt.get("trigger") or evt.get("category", "N/A")
                for layer_name, info in evt.get("findings", {}).items():
                    if info.get("is_anomalous"):
                        event_rows.append([
                            str(trigger),
                            str(layer_name),
                            str(info.get("top_neuron_index", "-")),
                            str(info.get("max_z_score", "-")),
                        ])
            evt_table = Table(event_rows, colWidths=[140, 180, 90, 110])
            evt_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F2937")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]))
            elements.append(evt_table)

        doc.build(elements)
        return path


if __name__ == "__main__":
    import json
    sample_path = Path("reports/dry_run_scan.json")
    if sample_path.exists():
        data = json.loads(sample_path.read_text(encoding="utf-8"))
    else:
        data = {"verdict": "BACKDOOR_SUSPECTED", "mode": "dry_run_synthetic", "baseline_prompts": 10, "scanned_prompts": 19, "flagged_count": 2, "flagged_events": []}
    out = PDFReporter().generate(data, "reports/neurofence_audit_report.pdf", model_name="synthetic_demo.safetensors", sha256_hash="demo_hash_verified")
    print(f"PDF audit report generated: {out}")
