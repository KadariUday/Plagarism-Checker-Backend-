import fitz  # PyMuPDF
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor

# Soft highlight colors corresponding to the frontend sources
FLAG_COLORS = [
    (1.0, 0.85, 0.90), # Pink
    (0.85, 0.93, 1.0), # Blue
    (0.93, 0.85, 1.0), # Purple
    (1.0, 0.90, 0.80), # Orange
    (0.85, 1.0,  0.90), # Emerald
    (0.85, 1.0,  1.0),  # Cyan
]

def generate_cover_page(document_id, filename, unique_score, plagiarism_score, flags):
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    
    # Simple clean cover page
    c.setFont("Helvetica-Bold", 32)
    c.drawString(50, height - 100, "Originality Report")
    
    c.setFont("Helvetica", 14)
    c.drawString(50, height - 140, f"Document ID: {document_id}")
    c.drawString(50, height - 160, f"Filename / Source: {filename}")
    
    # Scores
    c.setFont("Helvetica-Bold", 20)
    c.drawString(50, height - 220, f"Unique Content: {unique_score}%")
    c.setFillColor(HexColor("#ef4444"))
    c.drawString(300, height - 220, f"Plagiarism Found: {plagiarism_score}%")
    c.setFillColor(HexColor("#000000"))
    
    # Breakdown
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 280, "Flagged Analysis Breakdown:")
    
    y = height - 310
    if not flags:
        c.setFont("Helvetica", 12)
        c.drawString(50, y, "No plagiarism detected. The document is 100% unique.")
    else:
        for idx, flag in enumerate(flags):
            if y < 100:
                c.showPage()
                y = height - 100
                c.setFont("Helvetica", 12)
                
            c.setFont("Helvetica-Bold", 12)
            c.drawString(50, y, f"SOURCE {idx + 1} | {flag.get('type', 'Unknown')} | {flag.get('similarity', 0)}% Match")
            y -= 20
            
            c.setFont("Helvetica", 10)
            c.drawString(50, y, f"Source: {flag.get('source', 'Unknown')}")
            y -= 30
    
    c.save()
    buffer.seek(0)
    return buffer.read()

def inject_highlights_and_cover(original_pdf_bytes, content_text, report_data):
    """
    Returns bytes of the final PDF.
    If original pdf is missing (e.g. pasted text), it creates a PDF from the text.
    """
    flags = report_data.get("flags", [])
    doc_id = report_data.get("id", "Unknown")
    filename = report_data.get("filename", "Unknown")
    unique_sc = report_data.get("unique_score", 100)
    plag_sc = report_data.get("plagiarism_score", 0)
    
    try:
        pdf_doc = None
        if original_pdf_bytes and (filename.lower().endswith(".pdf") or "pdf" in str(type(original_pdf_bytes))):
            pdf_doc = fitz.open(stream=original_pdf_bytes, filetype="pdf")
        else:
            # Create a simple PDF out of pasted text
            pdf_doc = fitz.open()
            page = pdf_doc.new_page()
            rect = fitz.Rect(50, 50, 550, 750)
            page.insert_textbox(rect, content_text, fontsize=11, fontname="helv")

        # Apply Highlights to original PDF pages
        for idx, flag in enumerate(flags):
            text_to_find = flag.get("text", "")
            if not text_to_find or len(text_to_find) < 5: continue
            
            color = FLAG_COLORS[idx % len(FLAG_COLORS)]
            
            for page in pdf_doc:
                # search_for returns a list of Rects where text matches
                text_instances = page.search_for(text_to_find)
                for inst in text_instances:
                    annot = page.add_highlight_annot(inst)
                    annot.set_colors(stroke=color)
                    annot.update()
                    

        # Generate cover page
        cover_pdf_bytes = generate_cover_page(doc_id, filename, unique_sc, plag_sc, flags)
        cover_doc = fitz.open(stream=cover_pdf_bytes, filetype="pdf")
        
        # Merge cover at the front
        cover_doc.insert_pdf(pdf_doc)
        
        final_bytes = cover_doc.write()
        return final_bytes
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Error generating PDF: {str(e)}")
        return original_pdf_bytes or b""
