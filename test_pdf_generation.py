#!/usr/bin/env python3
"""Test script to verify PDF generation with fixed content."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / 'heart_disease_prediction'))

from src.report_generator import generate_clinical_pdf
from datetime import datetime

# Create test SHAP recommendations with real clinical advice
test_recommendations = [
    {
        "feature": "Cholesterol",
        "value": "280.0",
        "direction": "Increases risk",
        "advice": "🥗 **High Cholesterol** (280 mg/dl) - Medical knowledge: increases risk. Model agrees. Consider diet modification and statin medication.",
        "urgency": "high",
        "specialty": "Cardiology",
    },
    {
        "feature": "Blood Pressure",
        "value": "155.0",
        "direction": "Increases risk",
        "advice": "💓 **Elevated Blood Pressure** (155 mm Hg) - Medical knowledge: increases risk. Model agrees. Reduce salt intake, monitor BP regularly.",
        "urgency": "high",
        "specialty": "Cardiology",
    },
    {
        "feature": "Exercise Capacity",
        "value": "110.0",
        "direction": "Increases risk",
        "advice": "💪 **Low exercise capacity** (max heart rate 110) - Medical knowledge: increases risk. Model agrees. Gradual cardiac rehabilitation recommended.",
        "urgency": "medium",
        "specialty": "Cardiology",
    },
    {
        "feature": "ST Depression",
        "value": "2.5",
        "direction": "Increases risk",
        "advice": "📉 **Significant ST depression** (2.5 mm) - Medical knowledge: increases risk. Model agrees. Stress test recommended.",
        "urgency": "high",
        "specialty": "Cardiology",
    },
    {
        "feature": "Blocked Vessels",
        "value": "2.0",
        "direction": "Increases risk",
        "advice": "🫀 **2 blocked vessel(s)** - Medical knowledge: increases risk. Model agrees. Interventional cardiology consult recommended.",
        "urgency": "high",
        "specialty": "Interventional Cardiology",
    },
]

try:
    pdf_buffer = generate_clinical_pdf(
        patient_id="P123456",
        patient_name="John Doe",
        risk_score=0.78,
        risk_level="High",
        triage_status="URGENT",
        model_used="Random Forest",
        clinician_name="Dr. Sarah Chen",
        clinician_dept="Cardiology",
        session_id="12345678-abcd-efgh-ijkl-mnopqrstuvwx",
        physician_notes="Patient presents with multiple cardiac risk factors. Recommend urgent cardiology consultation.",
        shap_recommendations=test_recommendations,
        visit_date=datetime.now().strftime("%Y-%m-%d"),
    )

    # Save the PDF
    output_path = Path("test_output.pdf")
    with open(output_path, "wb") as f:
        f.write(pdf_buffer.getvalue())

    print(f"✓ PDF generated successfully: {output_path}")
    print(f"✓ File size: {output_path.stat().st_size} bytes")
    print("\nTest Results:")
    print("✓ SHAP table should show clinical advice in the 'Clinical Advice' column")
    print("✓ No ghost 'Clinical recommendation' row should appear")
    print("✓ Clinical advice text should wrap without truncation")
    print("✓ Risk box should have colored background (red/rose for URGENT)")
    print("✓ All sections should be present: header, patient info, risk box, SHAP table, physician notes, authorization")

except Exception as e:
    print(f"✗ Error generating PDF: {e}", file=sys.stderr)
    import traceback
    traceback.print_exc()
    sys.exit(1)
