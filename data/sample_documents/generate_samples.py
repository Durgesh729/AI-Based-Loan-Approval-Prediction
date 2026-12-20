"""Generate fictional synthetic sample documents (PDF, PNG, JPG) for Phase 1 OCR testing."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

SAMPLE_DIR = Path(__file__).resolve().parent


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a crisp TrueType font on Windows if available, falling back to default."""
    for font_name in ("arial.ttf", "DejaVuSans.ttf", "calibri.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def create_salary_slip_pdf(output_path: Path) -> Path:
    """Create a synthetic single-page Salary Slip PDF with fictional identity."""
    c = canvas.Canvas(str(output_path), pagesize=A4)
    width, height = A4

    c.setFont("Helvetica-Bold", 18)
    c.drawString(60, height - 70, "ABC TECHNOLOGIES PVT LTD")
    c.setFont("Helvetica-Bold", 14)
    c.drawString(60, height - 100, "SALARY SLIP - NOVEMBER 2026")
    c.line(60, height - 112, width - 60, height - 112)

    lines = [
        "Employee Name: Rahul Sharma",
        "Employee ID: EMP1023",
        "Department: Software Engineering",
        "Pay Period: November 2026",
        "Basic Salary: 28000",
        "House Rent Allowance: 12000",
        "Special Allowance: 8000",
        "Gross Earnings: 48000",
        "Deductions (PF & Tax): 3000",
        "Net Monthly Salary: 45000",
    ]
    c.setFont("Helvetica", 12)
    y = height - 150
    for line in lines:
        c.drawString(60, y, line)
        y -= 28

    c.showPage()
    c.save()
    return output_path


def create_multipage_bank_statement_pdf(output_path: Path) -> Path:
    """Create a synthetic 2-page Bank Statement PDF with fictional data."""
    c = canvas.Canvas(str(output_path), pagesize=A4)
    width, height = A4

    # Page 1
    c.setFont("Helvetica-Bold", 16)
    c.drawString(55, height - 65, "HORIZON FINBANK - ACCOUNT STATEMENT")
    c.setFont("Helvetica", 11)
    page1_lines = [
        "Account Holder Name: Rahul Sharma",
        "Account Number: XXXX XXXX 4321",
        "Statement Period: 01 Oct 2026 to 30 Nov 2026",
        "Opening Balance: 62500.00",
        "Date         Description              Credit       Debit       Balance",
        "05-10-2026   Salary Credit ABC Tech   45000.00     0.00        107500.00",
        "12-10-2026   Apartment Rent           0.00         18000.00    89500.00",
    ]
    y = height - 105
    for line in page1_lines:
        c.drawString(55, y, line)
        y -= 26
    c.showPage()

    # Page 2
    c.setFont("Helvetica-Bold", 14)
    c.drawString(55, height - 65, "HORIZON FINBANK - PAGE 2 TRANSACTIONS")
    c.setFont("Helvetica", 11)
    page2_lines = [
        "05-11-2026   Salary Credit ABC Tech   45000.00     0.00        134500.00",
        "14-11-2026   Utility & Groceries      0.00         8500.00     126000.00",
        "Closing Balance: 126000.00",
    ]
    y = height - 105
    for line in page2_lines:
        c.drawString(55, y, line)
        y -= 26
    c.showPage()
    c.save()
    return output_path


def create_pan_card_png(output_path: Path) -> Path:
    """Create a synthetic PAN Card PNG with a strictly fictional identity."""
    img = Image.new("RGB", (1050, 650), color=(235, 243, 252))
    draw = ImageDraw.Draw(img)

    draw.rectangle([20, 20, 1030, 630], outline=(40, 80, 140), width=5)
    draw.rectangle([20, 20, 1030, 115], fill=(32, 74, 135))

    title_font = _load_font(34)
    label_font = _load_font(24)
    value_font = _load_font(32)

    draw.text((48, 45), "INCOME TAX DEPARTMENT   GOVT. OF INDIA", fill=(255, 255, 255), font=title_font)
    draw.text((48, 150), "Permanent Account Number Card", fill=(30, 50, 90), font=label_font)
    draw.text((48, 210), "ABCDE1234F", fill=(10, 10, 10), font=title_font)

    draw.text((48, 290), "Name", fill=(70, 70, 70), font=label_font)
    draw.text((48, 325), "RAHUL SHARMA", fill=(10, 10, 10), font=value_font)

    draw.text((48, 410), "Date of Birth", fill=(70, 70, 70), font=label_font)
    draw.text((48, 445), "14/05/1996", fill=(10, 10, 10), font=value_font)

    img.save(output_path, format="PNG")
    return output_path


def create_salary_slip_jpg(output_path: Path) -> Path:
    """Create a synthetic Salary Slip JPG image with fictional identity."""
    img = Image.new("RGB", (1100, 750), color=(252, 252, 252))
    draw = ImageDraw.Draw(img)

    header_font = _load_font(32)
    body_font = _load_font(25)

    draw.text((55, 45), "ABC TECHNOLOGIES - PAYSLIP", fill=(20, 20, 20), font=header_font)
    draw.line([(55, 95), (1040, 95)], fill=(60, 60, 60), width=3)

    rows = [
        "Employee Name: Priya Verma",
        "Employee ID: EMP2048",
        "Pay Period: November 2026",
        "Basic Salary: 36000",
        "Allowances: 14000",
        "Deductions: 4000",
        "Monthly Net Salary: 46000",
    ]
    y = 130
    for row in rows:
        draw.text((55, y), row, fill=(15, 15, 15), font=body_font)
        y += 65

    img.save(output_path, format="JPEG", quality=92)
    return output_path


def create_unknown_receipt_png(output_path: Path) -> Path:
    """Create a synthetic unrelated document (grocery receipt) for Unknown classification tests."""
    img = Image.new("RGB", (900, 560), color=(250, 250, 248))
    draw = ImageDraw.Draw(img)

    header_font = _load_font(30)
    body_font = _load_font(22)

    draw.text((55, 45), "GREENMART SUPERMARKET RECEIPT", fill=(20, 20, 20), font=header_font)
    lines = [
        "Store Location: Pune Sector 4",
        "Receipt Number: GM-88412",
        "Apples 2kg: 240",
        "Whole Wheat Bread: 60",
        "Total Paid Cash: 300",
        "Thank you for shopping with us",
    ]
    y = 115
    for line in lines:
        draw.text((55, y), line, fill=(25, 25, 25), font=body_font)
        y += 55

    img.save(output_path, format="PNG")
    return output_path


def generate_all_samples(target_dir: Path | None = None) -> dict[str, Path]:
    """Generate all synthetic sample documents in data/sample_documents/."""
    out_dir = target_dir or SAMPLE_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "salary_slip_pdf": create_salary_slip_pdf(out_dir / "sample_salary_slip.pdf"),
        "bank_statement_pdf": create_multipage_bank_statement_pdf(
            out_dir / "sample_bank_statement_multipage.pdf"
        ),
        "pan_card_png": create_pan_card_png(out_dir / "sample_pan_card.png"),
        "salary_slip_jpg": create_salary_slip_jpg(out_dir / "sample_salary_slip.jpg"),
        "unknown_receipt_png": create_unknown_receipt_png(out_dir / "sample_unknown_receipt.png"),
    }


if __name__ == "__main__":
    generated = generate_all_samples()
    for key, path in generated.items():
        print(f"{key}: {path}")
