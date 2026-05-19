from datetime import datetime
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config import APP_NAME, FDA_COMPLIANCE_NOTE


TRIAGE_COLORS = {
    "URGENT": colors.HexColor("#fb7185"),
    "STABLE": colors.HexColor("#fbbf24"),
    "ROUTINE": colors.HexColor("#34d399"),
}


def build_pdf_clinical_advice(feature_name, patient_value, direction):
    """
    Generate clinical advice for a specific feature in the PDF based on the patient's value
    and whether the feature increases or decreases risk.
    
    Args:
        feature_name: Name of the clinical feature (e.g., 'age', 'chol', 'restecg')
        patient_value: The patient's actual value for this feature
        direction: Either "Increases risk" or "Decreases risk"
    
    Returns:
        A concise clinical advice sentence suitable for PDF display.
    """
    # Normalize feature name to lowercase
    feature = feature_name.lower().strip()
    
    # Try to extract numeric value
    try:
        value = float(patient_value) if patient_value and patient_value != "N/A" else None
    except (ValueError, TypeError):
        value = None
    
    # Age
    if feature == 'age':
        if direction == "Increases risk":
            return "Advanced age is a significant non-modifiable cardiovascular risk factor. Regular cardiac screening recommended."
        else:
            return "Younger age provides some protection against cardiovascular disease. Maintain healthy lifestyle habits."
    
    # Sex
    elif feature == 'sex':
        if value == 1 or "male" in str(patient_value).lower():
            if direction == "Increases risk":
                return "Male sex is associated with higher baseline cardiovascular risk. Regular cardiac evaluation advised."
            else:
                return "Male sex patterns show risk elevation. Comprehensive risk management recommended."
        else:  # Female
            if direction == "Increases risk":
                return "Female with elevated risk profile. Ensure thorough cardiac assessment and risk factor control."
            else:
                return "Female sex is associated with lower cardiovascular risk pre-menopause. Continue preventive care."
    
    # Chest pain type
    elif feature == 'cp':
        if value == 1:
            if direction == "Increases risk":
                return "Typical angina pattern reported. Cardiology consultation and stress testing strongly advised."
            else:
                return "Typical angina noted but other factors indicate lower risk. Ongoing monitoring recommended."
        elif value == 2:
            if direction == "Increases risk":
                return "Atypical angina pattern identified. Further cardiac evaluation including ECG and troponin warranted."
            else:
                return "Atypical angina present but overall risk profile favorable. Continue conservative management."
        elif value == 3:
            if direction == "Increases risk":
                return "Non-anginal chest pain reported. Rule out cardiac cause with appropriate testing."
            else:
                return "Non-anginal chest pain with reassuring risk factors. Regular follow-up advised."
        elif value == 4:
            if direction == "Increases risk":
                return "Asymptomatic but risk markers elevated. Aggressive preventive therapy recommended."
            else:
                return "Asymptomatic with favorable risk profile. Continue current preventive measures."
        else:
            if direction == "Increases risk":
                return "Chest pain characteristics suggest cardiac risk. Comprehensive evaluation recommended."
            else:
                return "Chest pain pattern with lower overall risk. Standard follow-up appropriate."
    
    # Resting blood pressure
    elif feature == 'trestbps':
        if direction == "Increases risk":
            if value and value > 140:
                return f"Elevated blood pressure ({value:.0f} mmHg). Reduce sodium intake, increase exercise, consider antihypertensive therapy."
            elif value and value > 130:
                return f"High-normal blood pressure ({value:.0f} mmHg). Lifestyle modification and regular monitoring essential."
            else:
                return "Blood pressure elevation detected. Implement dietary and exercise interventions."
        else:
            if value and value < 120:
                return f"Normal blood pressure ({value:.0f} mmHg). Maintain current management. Continue regular monitoring."
            else:
                return "Blood pressure well-controlled. Continue current treatment and regular checks."
    
    # Cholesterol
    elif feature == 'chol':
        if direction == "Increases risk":
            if value and value > 240:
                return f"High cholesterol ({value:.0f} mg/dl). Diet modification and statin therapy strongly recommended."
            elif value and value > 200:
                return f"Elevated cholesterol ({value:.0f} mg/dl). Dietary changes recommended; consider lipid-lowering therapy."
            else:
                return "Cholesterol elevation noted. Implement lipid management strategy."
        else:
            if value and value < 200:
                return f"Healthy cholesterol level ({value:.0f} mg/dl). Maintain current diet and lifestyle."
            else:
                return "Cholesterol well-controlled. Continue current management."
    
    # Fasting blood sugar
    elif feature == 'fbs':
        if direction == "Increases risk":
            if value == 1:
                return "Fasting blood sugar elevated (>120 mg/dl). Diabetes screening and metabolic assessment recommended."
            else:
                return "Blood glucose abnormality detected. Monitor for diabetes and metabolic complications."
        else:
            if value == 0:
                return "Normal fasting blood sugar (<120 mg/dl). Metabolic risk factor absent. Continue healthy diet."
            else:
                return "Fasting glucose normal. Maintain current lifestyle and screening schedule."
    
    # Resting electrocardiographic results
    elif feature == 'restecg':
        if direction == "Increases risk":
            if value == 1:
                return "ST-T wave abnormality detected on ECG. Advanced cardiac evaluation including echocardiography recommended."
            elif value == 2:
                return "Left ventricular hypertrophy evident. Blood pressure control critical. Consider cardiology referral."
            else:
                return "ECG abnormality detected. Specialist cardiac evaluation advised."
        else:
            if value == 0:
                return "Normal electrocardiogram. No acute cardiac electrical abnormalities. Continue routine follow-up."
            elif value == 1:
                return "ST-T wave abnormality noted but risk factors otherwise favorable. Regular ECG monitoring appropriate."
            else:
                return "Resting ECG reassuring. Standard cardiac care recommended."
    
    # Maximum heart rate achieved
    elif feature == 'thalach':
        if direction == "Increases risk":
            if value and value < 100:
                return f"Severely limited exercise capacity (max HR {value:.0f} bpm). Cardiac rehabilitation strongly recommended."
            elif value and value < 120:
                return f"Reduced exercise tolerance (max HR {value:.0f} bpm). Cardiac rehabilitation program advised."
            else:
                return "Exercise capacity limitation detected. Graduated exercise program recommended."
        else:
            if value and value > 140:
                return f"Good exercise capacity achieved (max HR {value:.0f} bpm). Maintain current activity level."
            else:
                return "Adequate exercise tolerance. Continue regular physical activity."
    
    # Exercise induced angina
    elif feature == 'exang':
        if direction == "Increases risk":
            if value == 1:
                return "Exercise-induced angina present. Limit strenuous activity. Keep nitroglycerin accessible. Urgent cardiology consultation needed."
            else:
                return "Exercise-related symptoms noted. Careful activity prescription and monitoring required."
        else:
            if value == 0:
                return "No exercise-induced angina. Patient tolerates exercise well. Continue regular activity."
            else:
                return "Exercise tolerance favorable. Encourage continued physical activity."
    
    # ST depression induced by exercise
    elif feature == 'oldpeak':
        if direction == "Increases risk":
            if value and value > 2:
                return f"Significant ST depression ({value:.1f} mm). Ischemia likely. Stress testing and angiography consideration warranted."
            elif value and value > 1:
                return f"Moderate ST depression ({value:.1f} mm). Myocardial ischemia suspected. Further testing recommended."
            else:
                return "ST segment depression detected. Ischemic evaluation recommended."
        else:
            if value and value == 0:
                return "No ST depression. Normal exercise response. No ischemic evidence."
            else:
                return "ST depression minimal. Favorable exercise response."
    
    # ST segment slope
    elif feature == 'slope':
        if direction == "Increases risk":
            if value == 3:
                return "Downsloping ST segment indicates significant ischemia. Cardiology referral for possible revascularization."
            elif value == 2:
                return "Flat ST segment on stress test. May indicate ischemia. Further evaluation advised."
            else:
                return "ST segment pattern concerning. Specialist evaluation recommended."
        else:
            if value == 1:
                return "Upsloping ST segment. Generally favorable response to exercise stress testing."
            else:
                return "ST segment morphology reassuring. Continue standard cardiac follow-up."
    
    # Number of major vessels
    elif feature == 'ca':
        if direction == "Increases risk":
            if value and value >= 2:
                return f"Multiple vessels affected ({value:.0f} major vessels). Revascularization intervention may be indicated. Cardiology consultation urgent."
            elif value and value >= 1:
                return f"Coronary vessel disease detected ({value:.0f} vessel). Consider intervention. Specialist referral recommended."
            else:
                return "Vessel involvement noted. Comprehensive coronary evaluation needed."
        else:
            if value and value == 0:
                return "No major coronary vessels affected. Coronary artery disease absent."
            else:
                return "Limited vessel involvement. Conservative management appropriate."
    
    # Thalassemia results
    elif feature == 'thal':
        if direction == "Increases risk":
            if value == 6:
                return "Fixed thallium defect indicates prior myocardial infarction. Secondary prevention and cardiology follow-up essential."
            elif value == 7:
                return "Reversible thallium defect suggests inducible ischemia. Revascularization consideration warranted."
            else:
                return "Abnormal thallium perfusion detected. Advanced cardiac testing indicated."
        else:
            if value == 3:
                return "Normal thallium stress test. No evidence of myocardial ischemia. Favorable cardiac prognosis."
            else:
                return "Thallium perfusion pattern reassuring. Continue routine follow-up."
    
    # Default fallback
    else:
        if direction == "Increases risk":
            return f"Clinical factor contributes to increased cardiovascular risk. Ongoing monitoring and optimization recommended."
        else:
            return f"Clinical factor shows favorable pattern. Continue current management approach."



def _paragraph(text, style):
    return Paragraph(str(text).replace("\n", "<br/>"), style)


def _notes_box(notes, styles):
    if notes and notes.strip():
        content = _paragraph(notes.strip(), styles["Body"])
    else:
        lines = "<br/>".join(["_" * 72 for _ in range(4)])
        content = _paragraph(lines, styles["Body"])

    box = Table([[content]], colWidths=[170 * mm])
    box.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#8b949e")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc")),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    return box


def generate_clinical_pdf(
    patient_id,
    patient_name,
    risk_score,
    risk_level,
    triage_status,
    model_used,
    clinician_name,
    clinician_dept,
    session_id,
    physician_notes,
    shap_recommendations,
    visit_date,
):
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"{APP_NAME} Clinical Risk Assessment Report",
    )

    base = getSampleStyleSheet()
    styles = {
        "HeaderTitle": ParagraphStyle(
            "HeaderTitle", parent=base["Normal"], textColor=colors.white,
            fontName="Helvetica-Bold", fontSize=16, leading=18,
        ),
        "HeaderSub": ParagraphStyle(
            "HeaderSub", parent=base["Normal"], textColor=colors.HexColor("#c9d1d9"),
            fontSize=9, leading=11,
        ),
        "Confidential": ParagraphStyle(
            "Confidential", parent=base["Normal"], textColor=colors.HexColor("#fb7185"),
            fontName="Helvetica-Bold", fontSize=12, alignment=TA_RIGHT,
        ),
        "SmallRight": ParagraphStyle(
            "SmallRight", parent=base["Normal"], textColor=colors.HexColor("#c9d1d9"),
            fontSize=8, alignment=TA_RIGHT,
        ),
        "Section": ParagraphStyle(
            "Section", parent=base["Heading2"], textColor=colors.HexColor("#0d1117"),
            fontName="Helvetica-Bold", fontSize=12, spaceBefore=12, spaceAfter=8,
        ),
        "Body": ParagraphStyle(
            "Body", parent=base["BodyText"], fontSize=9, leading=12,
            textColor=colors.HexColor("#0d1117"), alignment=TA_LEFT,
        ),
        "RiskPct": ParagraphStyle(
            "RiskPct", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=28, leading=32, alignment=TA_CENTER,
            textColor=TRIAGE_COLORS.get(triage_status, colors.HexColor("#34d399")),
        ),
        "RiskLabel": ParagraphStyle(
            "RiskLabel", parent=base["Normal"], fontName="Helvetica-Bold",
            fontSize=13, leading=16, alignment=TA_CENTER,
            textColor=colors.HexColor("#0d1117"),
        ),
        "Footer": ParagraphStyle(
            "Footer", parent=base["Normal"], fontSize=8, leading=10,
            textColor=colors.HexColor("#484f58"),
        ),
    }

    story = []
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    short_session = str(session_id)[:8]
    risk_pct = f"{float(risk_score) * 100:.1f}%"
    triage_color = TRIAGE_COLORS.get(triage_status, colors.HexColor("#34d399"))
    triage_bg = colors.Color(triage_color.red, triage_color.green, triage_color.blue, alpha=0.16)

    header = Table(
        [[
            [_paragraph(APP_NAME, styles["HeaderTitle"]), _paragraph("Clinical Risk Assessment Report", styles["HeaderSub"])],
            [_paragraph("CONFIDENTIAL", styles["Confidential"]), _paragraph(f"Generated: {generated_at}", styles["SmallRight"])],
        ]],
        colWidths=[118 * mm, 52 * mm],
    )
    header.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#0d1117")),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.extend([header, Spacer(1, 10)])

    story.append(_paragraph("Patient Information", styles["Section"]))
    patient_grid = Table(
        [
            ["Patient ID", patient_id, "Patient Name", patient_name or "Not provided"],
            ["Assessing Clinician", clinician_name, "Department", clinician_dept],
            ["Visit Date", visit_date, "Session ID", short_session],
            ["Model Used", model_used, "Report Type", "Clinical Decision Support"],
        ],
        colWidths=[36 * mm, 49 * mm, 36 * mm, 49 * mm],
    )
    patient_grid.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d0d7de")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f1f5f9")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.extend([patient_grid, Spacer(1, 12)])

    story.append(_paragraph("Risk Result", styles["Section"]))
    risk_box = Table(
        [[
            _paragraph(risk_pct, styles["RiskPct"]),
            _paragraph(f"{risk_level} Risk<br/><br/><b>{triage_status}</b>", styles["RiskLabel"]),
        ]],
        colWidths=[90 * mm, 80 * mm],
    )
    risk_box.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 1.2, triage_color),
        ("BACKGROUND", (0, 0), (-1, -1), triage_bg),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 14),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
    ]))
    story.extend([risk_box, Spacer(1, 12)])

    story.append(_paragraph("Clinical SHAP Breakdown", styles["Section"]))
    
    # Create paragraph objects for proper text wrapping
    # Header row with plain text
    rows = [["Feature", "Patient Value", "SHAP Direction", "Clinical Advice"]]
    
    # Data rows with paragraph wrapping for the Clinical Advice column
    for item in shap_recommendations[:6]:
        if isinstance(item, dict):
            feature_text = str(item.get("feature", "Clinical factor"))
            value_text = str(item.get("value", "N/A"))
            direction_text = str(item.get("direction", "Influences risk"))
            advice_text = str(item.get("advice", item.get("recommendation", "")))
            
            # Wrap advice in Paragraph for proper wrapping
            advice_para = _paragraph(advice_text, styles["Body"])
            
            rows.append([
                feature_text,
                value_text,
                direction_text,
                advice_para,
            ])
        else:
            rows.append(["Clinical factor", "N/A", "Review", str(item)])
    
    if len(rows) == 1:
        rows.append(["N/A", "N/A", "N/A", "No SHAP recommendations were available."])

    shap_table = Table(rows, colWidths=[25.5 * mm, 20.4 * mm, 25.5 * mm, 98.6 * mm], repeatRows=1)
    shap_style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0d1117")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("FONTSIZE", (3, 1), (3, -1), 7.5),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#d0d7de")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for row_idx in range(1, len(rows)):
        if row_idx % 2 == 0:
            shap_style.append(("BACKGROUND", (0, row_idx), (-1, row_idx), colors.HexColor("#f8fafc")))
    shap_table.setStyle(TableStyle(shap_style))
    story.extend([shap_table, Spacer(1, 12)])

    story.append(_paragraph("Physician Notes", styles["Section"]))
    story.extend([_notes_box(physician_notes, styles), Spacer(1, 12)])

    story.append(_paragraph("Authorization", styles["Section"]))
    story.extend([
        _paragraph(
            "Authorized clinical review required before operational use. "
            "Signature: ________________________________    Name/Date: ________________________________",
            styles["Footer"],
        ),
        Spacer(1, 8),
        _paragraph(
            "Medical Disclaimer: CardioSentinel CDSS is a clinical decision support tool only. "
            "It does not replace physician judgment, diagnosis, treatment planning, or emergency care decisions. "
            "Predictions are based on statistical patterns and must be interpreted by qualified healthcare professionals.",
            styles["Footer"],
        ),
        Spacer(1, 6),
        _paragraph(f"Audit Reference: Session {session_id}. {FDA_COMPLIANCE_NOTE}.", styles["Footer"]),
    ])

    doc.build(story)
    buffer.seek(0)
    return buffer
