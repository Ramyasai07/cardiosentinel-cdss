APP_NAME = "CardioSentinel CDSS"
APP_VERSION = "1.0.0"
RISK_THRESHOLDS = {"low": 0.30, "high": 0.60}
RISK_COLORS = {"Low": "#34d399", "Moderate": "#fbbf24", "High": "#fb7185"}
TRIAGE_LABELS = {"High": "URGENT", "Moderate": "STABLE", "Low": "ROUTINE"}
FEATURE_ORDER = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
MODEL_RANDOM_STATE = 42
PCA_COMPONENTS = 8
AUDIT_LOG_PATH = "audit_log.csv"
SESSION_LOG_PATH = "session_log.json"
FDA_COMPLIANCE_NOTE = "FDA 21 CFR Part 11 Audit Trail Enabled"
