import csv
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import AUDIT_LOG_PATH, TRIAGE_LABELS


AUDIT_COLUMNS = [
    "timestamp",
    "session_id",
    "clinician_name",
    "patient_id",
    "risk_score",
    "risk_level",
    "triage_label",
    "model_used",
    "model_version",
    "fda_note",
]


def log_prediction(
    session_id,
    clinician_name,
    patient_id,
    risk_score,
    risk_level,
    model_used,
    model_version,
):
    """Append a prediction event to the audit trail."""
    log_path = Path(AUDIT_LOG_PATH)
    file_exists = log_path.exists()

    with log_path.open("a", newline="", encoding="utf-8") as audit_file:
        writer = csv.DictWriter(audit_file, fieldnames=AUDIT_COLUMNS)
        if not file_exists:
            writer.writeheader()

        writer.writerow({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "session_id": session_id,
            "clinician_name": clinician_name,
            "patient_id": patient_id,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "triage_label": TRIAGE_LABELS.get(risk_level, ""),
            "model_used": model_used,
            "model_version": model_version,
            "fda_note": "FDA 21 CFR Part 11",
        })


def load_audit_log():
    """Read the audit trail as a DataFrame."""
    log_path = Path(AUDIT_LOG_PATH)
    if not log_path.exists():
        return pd.DataFrame(columns=AUDIT_COLUMNS)

    with log_path.open("r", newline="", encoding="utf-8") as audit_file:
        reader = csv.DictReader(audit_file)
        return pd.DataFrame(list(reader), columns=AUDIT_COLUMNS)
