import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import pymupdf

def generate_sample_documents():
    samples_dir = Path(__file__).resolve().parent
    samples_dir.mkdir(parents=True, exist_ok=True)

    # 1. Circular 1: E-Office & Digital Signatures (Fresh Policy)
    img1 = Image.new("RGB", (800, 1100), color=(255, 255, 255))
    draw1 = ImageDraw.Draw(img1)
    
    # Try system fonts or default
    try:
        font_header = ImageFont.truetype("/System/Library/Fonts/KohinoorBangla.ttc", 20)
        font_body = ImageFont.truetype("/System/Library/Fonts/KohinoorBangla.ttc", 15)
    except Exception:
        font_header = ImageFont.load_default()
        font_body = ImageFont.load_default()

    text_content_1 = (
        "उत्तर प्रदेश शासन, वित्त अनुभाग-4\n"
        "पत्रांक: 24/2026/वित्त-4-वि-2\n"
        "दिनांक: 15 जनवरी, 2026\n\n"
        "कार्यालय ज्ञाप / परिपत्र\n\n"
        "विषय: समस्त विभागाध्यक्षों एवं ज़िलाधिकारियों द्वारा ई-ऑफिस एवं डिजिटल हस्ताक्षर के अनिवार्य उपयोग के संबंध में।\n\n"
        "महोदय,\n"
        "उपर्युक्त विषयक संदर्भ में मुझे यह कहने का निर्देश हुआ है कि शासन के समस्त विभागों में पारदर्शिता एवं त्वरित कार्य निष्पादन\n"
        "हेतु ई-ऑफिस प्रणाली पूर्ण रूप से लागू की जा चुकी है।\n\n"
        "समस्त शासकीय पत्राचार अब अनिवार्यतः ई-ऑफिस पोर्टल के माध्यम से डिजिटल रूप से हस्ताक्षरित कर ही प्रेषित किए जाएंगे।\n"
        "भौतिक फाइलों का संचलन 31 मार्च 2026 से पूर्णतः प्रतिबंधित होगा।\n\n"
        "मुख्य निर्देश एवं कार्य:\n"
        "1. समस्त विभागाध्यक्ष 15 फरवरी 2026 तक अपने अधीनस्थ सभी कार्मिकों के DSC (डिजिटल सिग्नेचर सर्टिफिकेट) जारी कराना सुनिश्चित करें।\n"
        "2. जनपद स्तर पर ज़िलाधिकारी प्रत्येक शुक्रवार को ई-ऑफिस क्रियान्वयन की समीक्षा करेंगे।\n"
        "3. किसी भी प्रकार की तकनीकी कठिनाई हेतु राज्य NIC सेल से तत्काल संपर्क किया जाए।\n\n"
        "आदेशानुसार,\n"
        "(राजीव कुमार)\n"
        "प्रमुख सचिव, वित्त विभाग\n"
        "उत्तर प्रदेश शासन"
    )

    draw1.text((50, 50), text_content_1, fill=(0, 0, 0), font=font_body)
    img_path1 = samples_dir / "sample_circular_e_office.png"
    img1.save(str(img_path1))

    # Also save as PDF
    doc1 = pymupdf.open()
    rect = pymupdf.Rect(0, 0, 595, 842)
    page1 = doc1.new_page(width=595, height=842)
    page1.insert_image(rect, filename=str(img_path1))
    # Add searchable text layer
    page1.insert_text(pymupdf.Point(50, 70), text_content_1, fontsize=9)
    doc1.save(str(samples_dir / "sample_circular_e_office.pdf"))
    doc1.close()

    # 2. Circular 2: GeM Procurement Conflict Test (Potential Conflict)
    img2 = Image.new("RGB", (800, 1100), color=(255, 255, 255))
    draw2 = ImageDraw.Draw(img2)
    text_content_2 = (
        "शासन एवं प्रशासनिक सुधार अनुभाग\n"
        "पत्रांक: 92/2026/प्रशा-सुधार\n"
        "दिनांक: 22 फरवरी, 2026\n\n"
        "शासनादेश\n\n"
        "विषय: स्थानीय खरीद एवं ऑफ़लाइन कोटेशन की अस्थायी अनुमति के संबंध में।\n\n"
        "महोदय,\n"
        "शासनादेश संख्या 12/2023/वित्त-नियम-4 के संदर्भ में अपरिहार्य परिस्थितियों में रु 10 लाख तक की सामग्री की खरीद\n"
        "ऑफ़लाइन कोटेशन के माध्यम से की जा सकती है।\n\n"
        "नोट: यह आदेश GeM पोर्टल की पूर्व अनिवार्यता में शिथिलता प्रदान करता है।\n\n"
        "आदेशानुसार,\n"
        "विशेष सचिव"
    )
    draw2.text((50, 50), text_content_2, fill=(0, 0, 0), font=font_body)
    img_path2 = samples_dir / "sample_circular_gem_conflict.png"
    img2.save(str(img_path2))

    doc2 = pymupdf.open()
    page2 = doc2.new_page(width=595, height=842)
    page2.insert_image(rect, filename=str(img_path2))
    page2.insert_text(pymupdf.Point(50, 70), text_content_2, fontsize=9)
    doc2.save(str(samples_dir / "sample_circular_gem_conflict.pdf"))
    doc2.close()

    print(f"Sample circulars (PDF + PNG) generated in {samples_dir}")

if __name__ == "__main__":
    generate_sample_documents()
