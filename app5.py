"""
============================================================
  MedAdvisor — Personalised Treatment Recommendation System
  Final Year College Project | Single-File Streamlit App
============================================================
Requirements: streamlit, pandas, numpy, reportlab, Pillow, pdfplumber
"""

import streamlit as st
import pandas as pd
import numpy as np
import io, base64, re, warnings
from datetime import datetime

warnings.filterwarnings("ignore")

st.set_page_config(page_title="MedAdvisor", page_icon="🩺",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&family=Lora:ital,wght@0,500;1,400&display=swap');
html, body, [class*="css"] { font-family: 'Nunito', sans-serif; }
.main { background: #f4f7fb; }
.block-container { padding: 1.5rem 2.5rem 2rem 2.5rem !important; }
section[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #1a2e4a 0%, #0f4c75 60%, #1b7fc4 100%);
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span { color: #d4eaf7 !important; font-weight: 600; }
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #ffffff !important; }
.hero-header {
    background: linear-gradient(135deg, #0f4c75, #1b7fc4, #2ecc71);
    border-radius: 16px; padding: 28px 36px; color: white;
    margin-bottom: 24px; box-shadow: 0 8px 32px rgba(15,76,117,0.25);
}
.hero-header h1 { font-size: 2rem; font-weight: 800; margin: 0; }
.hero-header p  { font-size: 1rem; opacity: 0.92; margin: 6px 0 0 0; font-style: italic; }
.treatment-badge {
    display: inline-block; padding: 10px 24px; border-radius: 30px;
    font-size: 1.15rem; font-weight: 800; margin: 8px 0;
}
.alpha     { background: linear-gradient(90deg,#1b7fc4,#0f4c75); color: white; }
.beta      { background: linear-gradient(90deg,#8e44ad,#c0392b); color: white; }
.lifestyle { background: linear-gradient(90deg,#27ae60,#2ecc71); color: white; }
.combo     { background: linear-gradient(90deg,#e67e22,#e74c3c); color: white; }
.section-card {
    background: white; border-radius: 14px; padding: 22px 26px;
    box-shadow: 0 2px 16px rgba(0,0,0,0.06); margin-bottom: 18px;
}
.section-card h3 {
    color: #0f4c75; font-size: 1.05rem; font-weight: 700; margin-top: 0;
    border-left: 4px solid #1b7fc4; padding-left: 10px;
}
.rx-item { padding: 8px 0; border-bottom: 1px dashed #e8eef4; font-size: 0.93rem; }
.rx-item:last-child { border-bottom: none; }
.warn-box { background: #fff8e1; border-left: 4px solid #f39c12; border-radius: 8px;
            padding: 12px 18px; font-size: 0.9rem; color: #7d5a00; margin-top: 10px; }
.info-box { background: #e8f4fd; border-left: 4px solid #1b7fc4; border-radius: 8px;
            padding: 12px 18px; font-size: 0.9rem; color: #0f4c75; margin-top: 10px; }
.bar-label { font-size: 0.85rem; font-weight: 700; color: #0f4c75; margin-bottom: 2px; }
.bar-pct   { font-size: 0.78rem; color: #888; float: right; }
.footer    { text-align: center; color: #aaa; font-size: 0.78rem; margin-top: 40px; }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════
#  1. RISK SCORING ENGINE
# ════════════════════════════════════════════════════════

def compute_risk_score(age, sys_bp, chol_val, fbs, hba1c, smoking_val, heart_val):
    bd = {}
    bd["Age"]               = 3 if age >= 70 else 2 if age >= 60 else 1 if age >= 50 else 0
    bd["SystolicBP"]        = 3 if sys_bp >= 160 else 2 if sys_bp >= 140 else 1 if sys_bp >= 130 else 0
    bd["HbA1c"]             = 3 if hba1c >= 9.0 else 2 if hba1c >= 7.5 else 1 if hba1c >= 6.5 else 0
    bd["FastingBloodSugar"] = 3 if fbs >= 180 else 2 if fbs >= 126 else 1 if fbs >= 100 else 0
    bd["Cholesterol"]       = 2 if chol_val == 1 else 0
    bd["HeartHistory"]      = 3 if heart_val == 1 else 0
    bd["Smoking"]           = 1 if smoking_val == 1 else 0
    return sum(bd.values()), bd


def determine_treatment(score):
    if score >= 12: return "Treatment Beta (Intensive)",   "beta",      "🏥"
    if score >= 7:  return "Treatment Alpha (Standard)",   "alpha",     "💊"
    if score >= 3:  return "Combo Therapy",                "combo",     "⚗️"
    return               "Lifestyle Modification",         "lifestyle", "🌿"


def get_confidence(score):
    boundaries = [0, 3, 7, 12, 20]
    min_dist = min(abs(score - b) for b in boundaries)
    return round(0.72 + min(min_dist / 5.0, 1.0) * 0.25, 3)


def risk_colour(score):
    if score >= 12: return "#c0392b"
    if score >= 7:  return "#e67e22"
    if score >= 3:  return "#f39c12"
    return "#27ae60"


# ════════════════════════════════════════════════════════
#  2. FULLY DYNAMIC PERSONALISED PLAN
#     — medications, diet, exercise all depend on the
#       patient's actual clinical values, NOT a static dict
# ════════════════════════════════════════════════════════

def build_personalised_plan(score, bd, age, sys_bp, chol_val, fbs, hba1c,
                             smoking_val, heart_val, gender_val):

    meds     = []
    diet     = []
    exercise = []

    # ── MEDICATIONS ──────────────────────────────────────
    # Glycaemic control
    if hba1c >= 9.0 or fbs >= 180:
        meds.append(("Insulin Glargine 10 U",   "Subcutaneous injection at bedtime",   "Severe hyperglycaemia — long-acting"))
        meds.append(("Metformin 1000 mg",        "Twice daily with meals",              "Insulin sensitizer"))
    elif hba1c >= 6.5 or fbs >= 126:
        meds.append(("Metformin 500 mg",         "Twice daily with meals",              "Blood sugar control"))
    elif fbs >= 100:
        meds.append(("Metformin 250 mg",         "Once daily with dinner",              "Pre-diabetes management"))

    # Blood pressure
    if sys_bp >= 160:
        meds.append(("Amlodipine 5 mg",          "Once daily (morning)",                "Severe hypertension — calcium channel blocker"))
        meds.append(("Telmisartan 40 mg",        "Once daily (morning)",                "BP & kidney protection"))
    elif sys_bp >= 140:
        meds.append(("Lisinopril 10 mg",         "Once daily (morning)",                "Blood pressure management"))
    elif sys_bp >= 130:
        meds.append(("Telmisartan 20 mg",        "Once daily (morning)",                "Mild hypertension"))

    # Cholesterol
    if chol_val == 1 and score >= 12:
        meds.append(("Rosuvastatin 40 mg",       "Once daily at night",                 "Intensive cholesterol reduction"))
    elif chol_val == 1 and score >= 7:
        meds.append(("Atorvastatin 20 mg",       "Once daily at night",                 "Cholesterol reduction"))
    elif chol_val == 1:
        meds.append(("Fenofibrate 145 mg",       "Once daily with food",                "Mild cholesterol / triglycerides"))

    # Cardiac history
    if heart_val == 1:
        meds.append(("Aspirin 75 mg",            "Once daily after breakfast",           "Antiplatelet — cardiac protection"))

    # Smoking cessation
    if smoking_val == 1:
        meds.append(("Nicotine Patch 14 mg",     "Apply to upper arm, every 24 hrs",    "Smoking cessation aid"))

    # Low-risk — supplements only
    if score < 3:
        meds = [
            ("Vitamin D3 1000 IU",           "Once daily with breakfast",           "Bone & immune health"),
            ("Omega-3 Fish Oil 1000 mg",     "Once daily with food",                "Cardiovascular support"),
        ]

    # ── DIET ─────────────────────────────────────────────
    # Blood sugar focused
    if hba1c >= 9.0 or fbs >= 180:
        diet.append("Strict carbohydrate counting — 45–60 g per meal, no exceptions")
        diet.append("Avoid all refined sugar, white rice, maida, fruit juice, soft drinks")
        diet.append("Small frequent meals — 5 to 6 times/day to prevent glucose spikes")
        diet.append("High-protein snacks: boiled eggs, paneer, sprouts between meals")
    elif hba1c >= 6.5 or fbs >= 126:
        diet.append("Low-glycemic grains only: oats, brown rice, ragi, jowar, quinoa")
        diet.append("Limit fruit to 2 servings/day — prefer guava, apple, papaya, pear")
        diet.append("Avoid sugar, honey, jaggery, white bread, potato in excess")
    elif fbs >= 100:
        diet.append("Reduce refined carbohydrates; switch to whole grain alternatives")
        diet.append("Include bitter gourd (karela), fenugreek seeds — natural glucose control")

    # Blood pressure focused
    if sys_bp >= 140:
        diet.append("DASH diet — strict sodium limit: less than 1,500 mg/day")
        diet.append("Potassium-rich foods daily: banana, spinach, sweet potato, coconut water")
        diet.append("Avoid pickles, papad, packaged food, excess salt, soy sauce")
        diet.append("Magnesium sources: almonds, dark chocolate (70%+), pumpkin seeds")
    elif sys_bp >= 130:
        diet.append("Reduce cooking salt — target sodium below 2,000 mg/day")
        diet.append("Include garlic, flaxseeds, and beets — known to lower BP naturally")

    # Cholesterol focused
    if chol_val == 1:
        diet.append("Eliminate trans-fats: no margarine, vanaspati, fried street food")
        diet.append("Soluble fibre daily: oats, isabgol (psyllium husk), flaxseed powder")
        diet.append("Anti-cholesterol foods: garlic (raw), walnuts, avocado, green tea")
        diet.append("Use olive oil or cold-pressed mustard oil — avoid palm/coconut oil")

    # Cardiac history
    if heart_val == 1:
        diet.append("Fatty fish twice weekly: salmon, tuna, mackerel — rich in omega-3")
        diet.append("Antioxidant foods: berries, turmeric milk, dark leafy greens (palak, methi)")
        diet.append("Avoid red meat, processed meats, full-fat dairy completely")

    # Smoking oxidative damage
    if smoking_val == 1:
        diet.append("High vitamin C intake daily: citrus, amla, guava — repairs oxidative damage")
        diet.append("Increase antioxidants: pomegranate, green tea, broccoli, tomatoes")

    # Age-based hydration
    diet.append(f"Water intake: minimum {'3 litres' if age > 55 else '2.5 litres'}/day — avoid sugary and carbonated drinks")

    # Gender-specific
    if gender_val == 0:  # Female
        diet.append("Ensure adequate iron and calcium: dairy, ragi, sesame seeds, leafy greens")

    # Low-risk baseline
    if score < 3:
        diet = [
            "Mediterranean diet: vegetables, fish, olive oil, whole grains, legumes",
            "Increase dietary fibre: fruits, beans, nuts, seeds — target 25 g/day",
            "Hydration: 2.5 to 3 litres water per day; herbal teas are acceptable",
            "Limit alcohol; avoid carbonated drinks and processed food",
            "Cook at home; use minimal oil and salt; weekly meal-prep recommended",
        ]

    # ── EXERCISE ─────────────────────────────────────────
    if heart_val == 1 or sys_bp >= 160:
        exercise.append("Supervised cardiac rehabilitation programme — consult cardiologist before starting")
        exercise.append("20 min gentle walking twice daily — morning and evening, flat surfaces only")
        exercise.append("Deep-breathing (pranayama) — 10 min morning and 10 min evening")
        exercise.append("No strenuous activity, weight lifting, or running until BP stabilises < 140")
        exercise.append("Monitor pulse rate — stop immediately if heart rate exceeds 100 bpm at rest")
    elif score >= 7:
        exercise.append("30 min brisk walking — 5 days/week, preferably in morning on empty stomach")
        exercise.append(f"{'Chair yoga + pranayama 3 days/week — ideal for joints at this age' if age > 60 else 'Light resistance training (dumbbells or bands) — 2 days/week'}")
        exercise.append("Cycling or swimming — low-impact cardio, 2 sessions/week")
        exercise.append("Avoid strenuous exercise on days when BP reading > 150 mmHg")
        if smoking_val == 1:
            exercise.append("Start with 10-min walks; increase by 5 min each week as lung capacity improves")
    elif score >= 3:
        exercise.append("30 min cardio (cycling / swimming / brisk walk) — 4 days/week")
        exercise.append("Resistance / bodyweight training (squats, push-ups, planks) — 3 days/week")
        exercise.append("Active rest days: gentle yoga or full-body stretching — 15 to 20 min")
        exercise.append("Target 8,000 steps daily — use a phone pedometer or fitness band")
    else:
        exercise.append("45 min moderate aerobic activity (jogging, cycling, dancing) — 5 days/week")
        exercise.append("Strength training — 2 to 3 days/week, gym or bodyweight exercises")
        exercise.append("Target 10,000 steps daily — use a step counter app")
        exercise.append("Mindfulness / meditation — 15 min daily for mental health and stress")
        if gender_val == 0:
            exercise.append("Include pelvic floor exercises and weight-bearing activity for bone density")

    # ── FOLLOW-UP ────────────────────────────────────────
    if score >= 12:
        followup = "Urgent review in 6 weeks. Full metabolic panel, ECG, ophthalmology, nephrology consult."
    elif score >= 7:
        followup = "Review in 3 months. HbA1c, lipid panel, renal function tests, BP diary review."
    elif score >= 3:
        followup = "Review in 2 months. Blood glucose, lipid panel, BP check at pharmacy weekly."
    else:
        followup = "Annual health check-up. Repeat fasting blood work in 6 months."

    if heart_val == 1:
        followup += " Cardiology follow-up every 3 months — mandatory."
    if hba1c >= 9.0:
        followup += " Endocrinology referral strongly recommended."
    if smoking_val == 1:
        followup += " Smoking cessation counselling referral advised."

    # ── WARNING ──────────────────────────────────────────
    if score >= 12:
        warning = "High-risk profile — strict medication compliance is critical. Do not skip any doses. Seek emergency care if chest pain, breathlessness, or vision changes occur."
    elif score >= 7:
        warning = "Monitor blood sugar daily and BP every 2 days. Report persistent dizziness, swelling, or blurred vision to your doctor immediately."
    elif score >= 3:
        warning = "Watch for allergic reactions to any new medication. Stay hydrated. Report any new or worsening symptoms promptly."
    else:
        warning = "No prescription medication needed at this stage. Seek medical advice promptly if new symptoms develop."

    return meds, diet, exercise, followup, warning


# ════════════════════════════════════════════════════════
#  3. PDF REPORT GENERATION
# ════════════════════════════════════════════════════════

def generate_pdf(patient_name, patient_data, treatment_name, badge_icon,
                 meds, diet, exercise, followup, warning,
                 breakdown, confidence, risk_score, notes=""):
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                        Table, TableStyle, HRFlowable)
        from reportlab.lib.units import mm

        buf  = io.BytesIO()
        doc  = SimpleDocTemplate(buf, pagesize=A4,
                                  leftMargin=20*mm, rightMargin=20*mm,
                                  topMargin=18*mm, bottomMargin=18*mm)
        styl = getSampleStyleSheet()
        navy  = colors.HexColor("#0f4c75")
        teal  = colors.HexColor("#1b7fc4")
        light = colors.HexColor("#e8f4fd")

        H1  = ParagraphStyle("H1",  parent=styl["Heading1"], fontSize=18, textColor=navy, spaceAfter=4)
        H2  = ParagraphStyle("H2",  parent=styl["Heading2"], fontSize=12, textColor=teal, spaceAfter=4, spaceBefore=12)
        BOD = ParagraphStyle("BOD", parent=styl["Normal"],   fontSize=10, leading=15, spaceAfter=3)
        SML = ParagraphStyle("SML", parent=styl["Normal"],   fontSize=9,  leading=13, textColor=colors.grey)

        story = []
        story.append(Paragraph("🩺 MedAdvisor — Personalised Patient Report", H1))
        story.append(Paragraph(
            f"Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}  |  "
            f"Risk Score: <b>{risk_score}</b>  |  Confidence: <b>{confidence*100:.0f}%</b>", SML))
        story.append(HRFlowable(width="100%", thickness=2, color=teal, spaceAfter=10))

        # Patient info table
        story.append(Paragraph("Patient Information", H2))
        g_lbl = "Male"   if patient_data["Gender"]      == 1 else "Female"
        c_lbl = "High"   if patient_data["Cholesterol"] == 1 else "Normal"
        s_lbl = "Yes"    if patient_data["Smoking"]     == 1 else "No"
        h_lbl = "Yes"    if patient_data["HeartHistory"]== 1 else "No"

        info = [
            ["Patient Name",    patient_name,
             "Age",             str(patient_data["Age"])],
            ["Gender",          g_lbl,
             "Systolic BP",     f"{patient_data['SystolicBP']} mmHg"],
            ["Cholesterol",     c_lbl,
             "Fasting Sugar",   f"{patient_data['FastingBloodSugar']:.1f} mg/dL"],
            ["HbA1c",           f"{patient_data['HbA1c']:.1f}%",
             "Smoking",         s_lbl],
            ["Heart History",   h_lbl, "", ""],
        ]
        t = Table(info, colWidths=[45*mm, 50*mm, 45*mm, 40*mm])
        t.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(0,-1), light),
            ("BACKGROUND",    (2,0),(2,-1), light),
            ("FONTNAME",      (0,0),(0,-1), "Helvetica-Bold"),
            ("FONTNAME",      (2,0),(2,-1), "Helvetica-Bold"),
            ("FONTSIZE",      (0,0),(-1,-1), 10),
            ("TEXTCOLOR",     (0,0),(-1,-1), navy),
            ("GRID",          (0,0),(-1,-1), 0.4, colors.HexColor("#cce0f5")),
            ("ROWBACKGROUNDS",(0,0),(-1,-1),[colors.white, colors.HexColor("#f7fbff")]),
            ("PADDING",       (0,0),(-1,-1), 6),
        ]))
        story.append(t)

        # Treatment
        story.append(Spacer(1, 8))
        story.append(Paragraph("Recommended Treatment", H2))
        story.append(Paragraph(f"<b>{badge_icon} {treatment_name}</b>  |  Risk Score: <b>{risk_score}</b>  |  Confidence: <b>{confidence*100:.0f}%</b>", BOD))

        # Risk breakdown
        story.append(Paragraph("Clinical Risk Factor Breakdown", H2))
        total = sum(breakdown.values()) or 1
        rows  = [["Risk Factor", "Raw Score", "Contribution (%)", "Bar"]]
        for k, v in sorted(breakdown.items(), key=lambda x: x[1], reverse=True):
            pct = v / total * 100
            rows.append([k, str(v), f"{pct:.1f}%", "█" * int(pct / 4)])
        rt = Table(rows, colWidths=[55*mm, 22*mm, 33*mm, 70*mm])
        rt.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,0), navy),
            ("TEXTCOLOR",     (0,0),(-1,0), colors.white),
            ("FONTNAME",      (0,0),(-1,0), "Helvetica-Bold"),
            ("FONTSIZE",      (0,0),(-1,-1), 9),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white, colors.HexColor("#f7fbff")]),
            ("TEXTCOLOR",     (3,1),(3,-1), teal),
            ("GRID",          (0,0),(-1,-1), 0.4, colors.HexColor("#cce0f5")),
            ("PADDING",       (0,0),(-1,-1), 5),
        ]))
        story.append(rt)

        # Medications
        story.append(Paragraph("Prescribed Medications", H2))
        med_rows = [["Medication", "Dosage / Timing", "Purpose"]]
        for m in meds:
            med_rows.append(list(m))
        mt = Table(med_rows, colWidths=[65*mm, 65*mm, 50*mm])
        mt.setStyle(TableStyle([
            ("BACKGROUND",    (0,0),(-1,0), teal),
            ("TEXTCOLOR",     (0,0),(-1,0), colors.white),
            ("FONTNAME",      (0,0),(-1,0), "Helvetica-Bold"),
            ("FONTSIZE",      (0,0),(-1,-1), 9),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white, colors.HexColor("#f7fbff")]),
            ("GRID",          (0,0),(-1,-1), 0.4, colors.HexColor("#cce0f5")),
            ("PADDING",       (0,0),(-1,-1), 5),
        ]))
        story.append(mt)

        # Diet
        story.append(Paragraph("Personalised Diet Recommendations", H2))
        for item in diet:
            story.append(Paragraph(f"• {item}", BOD))

        # Exercise
        story.append(Paragraph("Personalised Exercise Plan", H2))
        for item in exercise:
            story.append(Paragraph(f"• {item}", BOD))

        # Follow-up
        story.append(Paragraph("Follow-Up Schedule", H2))
        story.append(Paragraph(followup, BOD))

        # Notes
        if notes.strip():
            story.append(Paragraph("Additional Notes / Medical History", H2))
            for line in notes.strip().split("\n"):
                if line.strip():
                    story.append(Paragraph(line.strip(), BOD))

        # Warning
        story.append(Spacer(1, 8))
        story.append(HRFlowable(width="100%", thickness=1,
                                 color=colors.HexColor("#f39c12"), spaceAfter=6))
        story.append(Paragraph(f"⚠️ {warning}",
            ParagraphStyle("W", parent=BOD,
                           textColor=colors.HexColor("#b7770d"),
                           backColor=colors.HexColor("#fff8e1"))))

        story.append(Spacer(1, 12))
        story.append(Paragraph(
            "Built with Streamlit · NumPy · Pandas · ReportLab  |  Clinical rule-based risk stratification.", SML))

        doc.build(story)
        buf.seek(0)
        return buf.read()
    except Exception as e:
        return None


# ════════════════════════════════════════════════════════
#  4. PDF TEXT EXTRACTION & PARSING
# ════════════════════════════════════════════════════════

def extract_text(uploaded_file):
    text = ""
    try:
        if uploaded_file.type == "application/pdf":
            try:
                import pdfplumber
                with pdfplumber.open(uploaded_file) as pdf:
                    for page in pdf.pages:
                        t = page.extract_text()
                        if t: text += t + "\n"
            except:
                try:
                    import PyPDF2
                    r = PyPDF2.PdfReader(uploaded_file)
                    for page in r.pages:
                        t = page.extract_text()
                        if t: text += t + "\n"
                except: pass
        elif uploaded_file.type.startswith("image/"):
            try:
                from PIL import Image
                import pytesseract
                text = pytesseract.image_to_string(Image.open(uploaded_file))
            except: pass
    except: pass
    return text.strip()


def parse_report(text):
    if not text:
        return {}
    vals = {}
    tl   = text.lower()

    # ── NAME ── try multiple patterns in priority order
    junk_re = r'\b(?:age|dob|date|gender|sex|report|ref|blood|fasting|hba|bp|born|ward|bed|reg|no\.?|id)\b'
    name_patterns = [
        r'patient\s+name[:\-\s]+([A-Za-z][A-Za-z\s\.]{2,40})',
        r'^name[:\-\s]+([A-Za-z][A-Za-z\s\.]{2,40})',
        r'patient[:\-\s]+([A-Za-z][A-Za-z\s\.]{2,40})',
        r'(?:mr|mrs|ms|dr)\.?\s+([A-Za-z][A-Za-z\s]{2,35})',
        r'name\s*:\s*([A-Za-z][A-Za-z\s\.]{2,40})',
    ]
    for pat in name_patterns:
        m = re.search(pat, text, re.IGNORECASE | re.MULTILINE)
        if m:
            cand = m.group(1).strip()
            cand = re.split(junk_re, cand, flags=re.IGNORECASE)[0].strip()
            cand = re.sub(r'\s+', ' ', cand).strip().rstrip('.,;:')
            words = cand.split()
            if 1 <= len(words) <= 5 and len(cand) >= 3:
                vals["patient_name"] = cand.title()
                break

    # ── AGE ──
    for pat in [r'age[:\s]+(\d{1,3})\s*(?:years?|yrs?)?',
                r'(\d{1,3})\s*(?:years?|yrs?)\s+(?:old|male|female|m\b|f\b)']:
        m = re.search(pat, tl)
        if m:
            v = int(m.group(1))
            if 10 <= v <= 100:
                vals["age"] = v; break

    # ── SYSTOLIC BP ──
    for pat in [r'systolic[:\s]+(\d{2,3})', r'sbp[:\s]+(\d{2,3})',
                r'blood pressure[:\s]+(\d{2,3})\s*/', r'bp[:\s]+(\d{2,3})\s*/',
                r'(\d{2,3})\s*/\s*\d{2,3}\s*mmhg']:
        m = re.search(pat, tl)
        if m:
            v = int(m.group(1))
            if 70 <= v <= 250:
                vals["sys_bp"] = v; break

    # ── FASTING BLOOD SUGAR ──
    for pat in [r'fasting\s+(?:blood\s+)?(?:sugar|glucose)[:\s]+([\d.]+)',
                r'\bfbs[:\s]+([\d.]+)', r'\bfbg[:\s]+([\d.]+)',
                r'blood glucose.*?fasting.*?[:\s]+([\d.]+)']:
        m = re.search(pat, tl)
        if m:
            v = float(m.group(1))
            if 40 <= v <= 600:
                vals["fbs"] = v; break

    # ── HbA1c ──
    for pat in [r'hba1c[:\s]+([\d.]+)', r'hb\s*a1c[:\s]+([\d.]+)',
                r'glycated\s+ha?emoglobin[:\s]+([\d.]+)', r'\ba1c[:\s]+([\d.]+)']:
        m = re.search(pat, tl)
        if m:
            v = float(m.group(1))
            if 3.5 <= v <= 20.0:
                vals["hba1c"] = v; break

    # ── CHOLESTEROL ──
    if re.search(r'high cholesterol|hypercholesterol|cholesterol.*?high|ldl.*?high|dyslipid', tl):
        vals["chol"] = "High (>200 mg/dL)"

    # ── SMOKING ──
    if re.search(r'\bsmoker\b|\bsmoking[:\s]+yes\b|\bcurrent smoker\b|\bactive smoker\b', tl):
        vals["smoking"] = "Yes"
    elif re.search(r'\bnon.?smoker\b|\bsmoking[:\s]+no\b|\bnever smoked\b|\bex.?smoker\b', tl):
        vals["smoking"] = "No"

    # ── HEART HISTORY ──
    if re.search(r'\b(?:heart disease|coronary artery|cad|ihd|myocardial infarction|'
                 r'heart attack|cardiac history|angina|ischemic heart)\b', tl):
        vals["heart_hist"] = "Yes"

    # ── GENDER ──
    if re.search(r'(?:sex|gender)[:\s]+male', tl):
        vals["gender"] = "Male"
    elif re.search(r'(?:sex|gender)[:\s]+female', tl):
        vals["gender"] = "Female"
    elif re.search(r'\bmale\b', tl) and not re.search(r'\bfemale\b', tl):
        vals["gender"] = "Male"
    elif re.search(r'\bfemale\b', tl):
        vals["gender"] = "Female"

    return vals


# ════════════════════════════════════════════════════════
#  5. MAIN APP
# ════════════════════════════════════════════════════════

def main():
    st.markdown("""
    <div class="hero-header">
        <h1>🩺 MedAdvisor — Personalised Treatment Recommendation System</h1>
        <p>Final Year Project &nbsp;|&nbsp; Clinical Risk Stratification &nbsp;|&nbsp; Medical Informatics</p>
    </div>
    """, unsafe_allow_html=True)

    # ── SIDEBAR ──
    with st.sidebar:
        st.markdown("## 👤 Patient Profile")
        st.markdown("---")

        st.markdown("### 📋 Upload Medical Report (optional)")
        uploaded = st.file_uploader("PDF or Image — auto-fills fields below",
                                    type=["pdf","png","jpg","jpeg"])

        parsed = {}
        if uploaded:
            with st.spinner("Reading report…"):
                raw  = extract_text(uploaded)
                parsed = parse_report(raw)
            if parsed:
                st.success(f"✅ Auto-filled {len(parsed)} field(s)")
                if "patient_name" in parsed:
                    st.info(f"👤 Name found: **{parsed['patient_name']}**")
            else:
                st.warning("⚠️ Could not read values — fill fields manually")

        st.markdown("### 🔬 Clinical Measurements")

        patient_name = st.text_input("Patient Full Name",
                                     value=parsed.get("patient_name", ""),
                                     placeholder="e.g. Rahul Sharma")

        gender_opts  = ["Female", "Male"]
        gender_idx   = gender_opts.index(parsed["gender"]) if parsed.get("gender") in gender_opts else 0
        gender       = st.selectbox("Gender", gender_opts, index=gender_idx)

        age          = st.slider("Age (years)", 18, 90, int(parsed.get("age", 45)))
        sys_bp       = st.number_input("Systolic BP (mmHg)", 80, 220, int(parsed.get("sys_bp", 120)))

        chol_opts    = ["Normal (<200 mg/dL)", "High (>200 mg/dL)"]
        chol_idx     = chol_opts.index(parsed["chol"]) if parsed.get("chol") in chol_opts else 0
        chol         = st.selectbox("Cholesterol", chol_opts, index=chol_idx)

        fbs          = st.number_input("Fasting Blood Sugar (mg/dL)", 50.0, 400.0,
                                       float(parsed.get("fbs", 90.0)), step=0.5)
        hba1c        = st.number_input("HbA1c (%)", 4.0, 15.0,
                                       float(parsed.get("hba1c", 5.4)), step=0.1)

        st.markdown("### 🏥 Lifestyle & History")
        smoke_opts   = ["No", "Yes"]
        smoke_idx    = smoke_opts.index(parsed["smoking"]) if parsed.get("smoking") in smoke_opts else 0
        smoking      = st.selectbox("Smoking", smoke_opts, index=smoke_idx)

        heart_opts   = ["No", "Yes"]
        heart_idx    = heart_opts.index(parsed["heart_hist"]) if parsed.get("heart_hist") in heart_opts else 0
        heart_hist   = st.selectbox("Heart Disease History", heart_opts, index=heart_idx)

        st.markdown("### 📝 Additional Notes")
        notes = st.text_area("Past conditions, allergies, medications…",
                             placeholder="e.g. Diabetic since 2018, on Metformin…",
                             height=90)

        analyse = st.button("🔍 Analyse & Recommend", use_container_width=True)

    # ── ABOUT ──
    with st.expander("📖 About — Clinical Risk-Based Treatment Recommendation System"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""
**How the system works:**

Uses a **weighted clinical risk scoring engine** — the same foundational approach as the Framingham Risk Score and WHO cardiovascular risk charts.

Each patient parameter is scored against established clinical thresholds:
- Age, BP, HbA1c, Fasting Sugar → scored 0–3 each
- Cholesterol, Cardiac History → binary risk flags (0 or 2/3)
- Smoking → additive lifestyle risk (+1)

Total score maps to a treatment tier. Medications, diet, and exercise are then built **individually from the patient's actual values**, not from a static template.
""")
        with c2:
            st.markdown("""
**Treatment Tiers:**

| Treatment | Score | Profile |
|---|---|---|
| 🌿 Lifestyle Modification | 0–2 | Low risk |
| ⚗️ Combo Therapy | 3–6 | Moderate risk |
| 💊 Treatment Alpha (Standard) | 7–11 | High risk |
| 🏥 Treatment Beta (Intensive) | 12+ | Very high risk |

**Tech:** `Streamlit` · `pandas` · `numpy` · `ReportLab`
""")

    if not analyse:
        st.markdown('<div class="info-box">ℹ️ Fill patient data in the sidebar and click <b>🔍 Analyse & Recommend</b>.</div>',
                    unsafe_allow_html=True)
        return

    # ── COMPUTE ──
    patient_name  = patient_name.strip() or "Patient"
    gender_val    = 1 if gender == "Male" else 0
    chol_val      = 1 if "High" in chol else 0
    smoke_val     = 1 if smoking == "Yes" else 0
    heart_val     = 1 if heart_hist == "Yes" else 0

    patient_data  = {
        "Age": age, "Gender": gender_val, "SystolicBP": sys_bp,
        "Cholesterol": chol_val, "FastingBloodSugar": fbs,
        "HbA1c": hba1c, "Smoking": smoke_val, "HeartHistory": heart_val,
    }

    risk_score, breakdown       = compute_risk_score(age, sys_bp, chol_val, fbs, hba1c, smoke_val, heart_val)
    treatment_name, badge_cls, badge_icon = determine_treatment(risk_score)
    confidence                  = get_confidence(risk_score)

    # Build 100% dynamic plan from actual patient values
    meds, diet, exercise, followup, warning = build_personalised_plan(
        risk_score, breakdown, age, sys_bp, chol_val, fbs,
        hba1c, smoke_val, heart_val, gender_val
    )

    total_bd = sum(breakdown.values()) or 1

    # ── PATIENT BANNER ──
    st.markdown(f"""
    <div style="background:white;border-radius:14px;padding:16px 24px;
         box-shadow:0 2px 12px rgba(0,0,0,0.06);margin-bottom:18px;
         display:flex;align-items:center;gap:16px;">
      <div style="font-size:2.5rem;">👤</div>
      <div>
        <div style="font-size:1.3rem;font-weight:800;color:#0f4c75;">{patient_name}</div>
        <div style="font-size:0.85rem;color:#888;">
          {gender} &nbsp;|&nbsp; Age {age} &nbsp;|&nbsp;
          BP {sys_bp} mmHg &nbsp;|&nbsp; FBS {fbs:.1f} mg/dL &nbsp;|&nbsp; HbA1c {hba1c:.1f}%
        </div>
      </div>
      <div style="margin-left:auto;text-align:right;">
        <div style="font-size:0.8rem;color:#888;">Risk Score</div>
        <div style="font-size:1.6rem;font-weight:800;color:{risk_colour(risk_score)};">{risk_score}/16</div>
        <div style="font-size:0.75rem;color:#aaa;">Confidence: {confidence*100:.0f}%</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── TREATMENT BADGE ──
    st.markdown(f"""
    <div class="section-card" style="border-left:5px solid #1b7fc4;">
      <h3>🎯 Recommended Treatment</h3>
      <span class="treatment-badge {badge_cls}">{badge_icon} {treatment_name}</span>
      <p style="margin-top:10px;color:#555;font-size:0.93rem;">
        Risk score <b>{risk_score}/16</b> based on 7 clinical parameters.
        Decision confidence: <b>{confidence*100:.0f}%</b>.
      </p>
    </div>
    """, unsafe_allow_html=True)

    # ── TWO COLUMNS ──
    col_left, col_right = st.columns([1.1, 0.9])

    with col_left:
        # Risk breakdown bars
        st.markdown('<div class="section-card"><h3>📊 Risk Factor Breakdown</h3>', unsafe_allow_html=True)
        feat_labels = {
            "Age":"Age", "SystolicBP":"Systolic BP", "HbA1c":"HbA1c (%)",
            "FastingBloodSugar":"Fasting Blood Sugar", "Cholesterol":"Cholesterol",
            "HeartHistory":"Heart Disease Hx", "Smoking":"Smoking",
        }
        for feat, raw in sorted(breakdown.items(), key=lambda x: x[1], reverse=True):
            pct = raw / total_bd * 100
            bar_col = "#c0392b" if pct > 25 else ("#e67e22" if pct > 15 else ("#1b7fc4" if pct > 5 else "#95a5a6"))
            st.markdown(f"""
            <div style="margin-bottom:10px;">
              <div class="bar-label">{feat_labels.get(feat,feat)}
                <span style="font-size:0.74rem;color:#999;font-weight:400;"> score:{raw}</span>
                <span class="bar-pct">{pct:.1f}%</span>
              </div>
              <div style="background:#eef2f7;border-radius:6px;height:14px;overflow:hidden;">
                <div style="background:{bar_col};width:{min(pct*1.8,100):.1f}%;height:100%;border-radius:6px;"></div>
              </div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Medications
        st.markdown('<div class="section-card"><h3>💊 Prescribed Medications</h3>', unsafe_allow_html=True)
        for med_name, timing, purpose in meds:
            st.markdown(f"""
            <div class="rx-item">
              <b>{med_name}</b><br>
              <span style="color:#555;font-size:0.85rem;">🕐 {timing}</span>
              <span style="color:#888;font-size:0.82rem;margin-left:10px;">— {purpose}</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        # Diet
        st.markdown('<div class="section-card"><h3>🥗 Personalised Diet Plan</h3>', unsafe_allow_html=True)
        for item in diet:
            st.markdown(f'<div style="padding:6px 0;border-bottom:1px dashed #eef2f7;font-size:0.9rem;">🟢 {item}</div>',
                        unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Exercise
        st.markdown('<div class="section-card"><h3>🏃 Personalised Exercise Plan</h3>', unsafe_allow_html=True)
        for item in exercise:
            st.markdown(f'<div style="padding:6px 0;border-bottom:1px dashed #eef2f7;font-size:0.9rem;">🔵 {item}</div>',
                        unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(f'<div class="section-card"><h3>📅 Follow-Up Schedule</h3><div style="font-size:0.92rem;color:#333;">{followup}</div></div>',
                    unsafe_allow_html=True)
        st.markdown(f'<div class="warn-box">⚠️ <b>Warning:</b> {warning}</div>',
                    unsafe_allow_html=True)

    # Notes
    if notes.strip():
        st.markdown(f'<div class="section-card" style="margin-top:12px;"><h3>📝 Additional Notes</h3><div style="font-size:0.92rem;color:#333;white-space:pre-wrap;">{notes}</div></div>',
                    unsafe_allow_html=True)

    # Chart
    with st.expander("📊 Risk Factor Chart"):
        chart_df = pd.DataFrame({
            "Factor": [feat_labels.get(k,k) for k in sorted(breakdown, key=breakdown.get, reverse=True)],
            "Contribution (%)": [round(v/total_bd*100,2) for v in sorted(breakdown.values(), reverse=True)],
        }).set_index("Factor")
        st.bar_chart(chart_df)

    # ── PDF DOWNLOAD ──
    st.markdown("---")
    st.markdown("### 📥 Download Medical Report")

    pdf_bytes = generate_pdf(
        patient_name, patient_data, treatment_name, badge_icon,
        meds, diet, exercise, followup, warning,
        breakdown, confidence, risk_score, notes
    )

    if pdf_bytes:
        b64       = base64.b64encode(pdf_bytes).decode()
        safe_name = re.sub(r'[^A-Za-z0-9_]', '_', patient_name)
        fname     = f"MedReport_{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
        st.markdown(
            f'<a href="data:application/octet-stream;base64,{b64}" download="{fname}" '
            f'style="text-decoration:none;">'
            f'<button style="background:linear-gradient(135deg,#0f4c75,#1b7fc4);color:white;'
            f'border:none;padding:14px 36px;border-radius:10px;font-size:1rem;font-weight:700;'
            f'cursor:pointer;box-shadow:0 4px 16px rgba(15,76,117,0.3);">'
            f'⬇️ Download Medical Report (PDF)</button></a>',
            unsafe_allow_html=True
        )
    else:
        st.warning("⚠️ ReportLab not installed. Run: pip install reportlab")

    st.markdown('<div class="footer">Built with ❤️ using Streamlit · NumPy · Pandas · ReportLab<br>Clinical rule-based risk stratification engine.</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
