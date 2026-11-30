
from io import BytesIO
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable
)


def generate_customer_pdf_report(
    prediction_id,
    probability,
    risk_category,
    predicted_class,
    customer_data,
    shap_contributions
):
    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        fontSize=18,
        spaceAfter=8
    )

    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#17365D"),
        fontSize=11,
        spaceBefore=12,
        spaceAfter=7
    )

    normal_style = styles["BodyText"]

    story = []

    def add_section(title):
        story.append(Paragraph(title, section_style))

    def add_table(rows):
        table = Table(
            rows,
            colWidths=[75 * mm, 85 * mm],
            repeatRows=1
        )

        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#F2F5F9")]),
            ("PADDING", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ]))

        story.append(table)
        story.append(Spacer(1, 5))

    story.append(Paragraph(
        "CREDIT RISK ASSESSMENT SYSTEM",
        title_style
    ))

    story.append(Paragraph(
        "Individual Customer Risk Assessment Report",
        styles["Heading2"]
    ))

    story.append(HRFlowable(
        width="100%",
        thickness=1,
        color=colors.HexColor("#17365D")
    ))

    add_section("1. Prediction Information")

    add_table([
        ["Field", "Value"],
        ["Prediction ID", str(prediction_id)],
        ["Model", "Tuned Random Forest"],
        ["Predicted Class", str(predicted_class)]
    ])

    add_section("2. Risk Assessment")

    add_table([
        ["Metric", "Result"],
        ["Default Probability", f"{probability:.2f}%"],
        ["Risk Category", risk_category]
    ])

    add_section("3. Customer Information")

    add_table([
        ["Field", "Value"],
        ["Credit Limit", f"NT$ {customer_data['LIMIT_BAL']:,.2f}"],
        ["Age", str(customer_data["AGE"])],
        ["Education", str(customer_data["EDUCATION_CLEAN"])],
        ["Marriage Status", str(customer_data["MARRIAGE_CLEAN"])]
    ])

    add_section("4. Repayment Behaviour")

    repayment_rows = [["Feature", "Value"]]

    for feature in [
        "PAY_0", "PAY_2", "PAY_3",
        "PAY_4", "PAY_5", "PAY_6",
        "DELAYED_MONTHS_COUNT", "MAX_DELAY", "AVG_DELAY"
    ]:
        repayment_rows.append([
            feature,
            f"{customer_data[feature]}"
        ])

    add_table(repayment_rows)

    add_section("5. Billing Information")

    billing_rows = [["Feature", "Amount (NT$)"]]

    for i in range(1, 7):
        feature = f"BILL_AMT{i}"
        billing_rows.append([
            feature,
            f"{customer_data[feature]:,.2f}"
        ])

    add_table(billing_rows)

    add_section("6. Previous Payment Information")

    payment_rows = [["Feature", "Amount (NT$)"]]

    for i in range(1, 7):
        feature = f"PAY_AMT{i}"
        payment_rows.append([
            feature,
            f"{customer_data[feature]:,.2f}"
        ])

    add_table(payment_rows)

    add_section("7. SHAP Explanation")

    shap_rows = [["Feature", "SHAP Value"]]

    if shap_contributions is not None and not shap_contributions.empty:

        for _, row in shap_contributions.iterrows():
            shap_rows.append([
                str(row["Feature"]),
                f"{float(row['SHAP Value']):.6f}"
            ])

    else:
        shap_rows.append([
            "SHAP explanation",
            "Unavailable"
        ])

    add_table(shap_rows)

    story.append(Paragraph(
        "Positive SHAP values push the model output toward default. "
        "Negative values push it away from default. SHAP values "
        "represent model contributions, not causal effects or direct "
        "percentage-point changes in default probability.",
        normal_style
    ))

    add_section("8. Important Limitations")

    limitations = [
        "This is an educational machine learning prototype.",
        "The model uses historical Taiwan credit card data from 2005.",
        "The prediction is an estimate, not a confirmed outcome.",
        "This report must not be used as the sole basis for real-world "
        "credit approval or rejection.",
        "Model predictions do not guarantee future outcomes."
    ]

    for item in limitations:
        story.append(Paragraph(
            f"&bull; {item}",
            normal_style
        ))
        story.append(Spacer(1, 3))

    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "End of Report",
        ParagraphStyle(
            "Footer",
            parent=normal_style,
            alignment=TA_CENTER,
            textColor=colors.grey
        )
    ))

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()
