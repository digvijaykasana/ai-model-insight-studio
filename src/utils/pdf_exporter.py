
from __future__ import annotations
from fpdf import FPDF
from pathlib import Path
import datetime
from src.config.settings import SETTINGS

def export_report(title: str, metrics_text: str, out_name: str | None = None) -> str:
    SETTINGS.ensure()
    if not out_name:
        out_name = f"report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    out_path = Path(SETTINGS.reports_dir) / out_name
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.multi_cell(0, 8, title)
    pdf.ln(6)
    pdf.set_font("Arial", "", 11)
    for line in metrics_text.splitlines():
        pdf.multi_cell(0, 6, line)
    pdf.output(str(out_path))
    return str(out_path)
