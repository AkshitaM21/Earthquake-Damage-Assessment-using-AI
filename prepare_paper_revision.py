"""Inspect the supplied template and retain its package/layout evidence."""
import hashlib, json, zipfile
from pathlib import Path
from docx import Document
SOURCE = Path(r'C:/Users/mitra/Documents/NIT conference 2027/Mitra_NITCon2027_Full_Research_Paper_Draft.docx')
OUT = Path('outputs/paper_revision_v1')
OUT.mkdir(parents=True, exist_ok=True)
d = Document(SOURCE)
with zipfile.ZipFile(SOURCE) as z:
    inventory = {n: dict(bytes=len(z.read(n)), sha256=hashlib.sha256(z.read(n)).hexdigest()) for n in z.namelist()}
record = dict(source=str(SOURCE), sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              sections=[s._sectPr.xml for s in d.sections], paragraphs=[dict(index=i, style=p.style.name,
              properties=p._p.pPr.xml if p._p.pPr is not None else None, text=p.text) for i,p in enumerate(d.paragraphs)],
              parts=inventory)
(OUT/'template_evidence.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
contract = f'''# Paper revision contract

Reference: {SOURCE}
SHA256: {record['sha256']}
Reference PDF: reference_render/reference.pdf. Twelve pages were rendered through
read-only Microsoft Word export and inspected individually as page PNGs. The
packaged render_docx.py was attempted twice; LibreOffice is absent. Native Word
export is the available rendering fallback. Original file is preserve-only.

Page system: one portrait Letter section, 12240 by 15840 twips; top/bottom 936,
left/right 1080; header/footer distances 720. One column; no printed header/footer
content was observed. Preserve section XML byte for byte.

Patterns: centered 15pt bold Times New Roman title; centered supplied authors and
affiliations; normal 10pt Times New Roman body; source Heading 1 and Heading 2
patterns; original paragraph properties, spacing and alignment reused by cloning.
Headings retain source styling (including source color) because the user supplied
this reference as the visual authority. Table pattern is source grid with bold
header text; clone cell/row properties, widths may be redistributed to fit actual
numeric results. Repeat table headers and keep rows together to improve pagination.

Slots: body paragraph 0 title rewritten to remove unimplemented multi-stage claim;
paragraphs 1 and 2 authors and affiliations preserved verbatim; Abstract and
Keywords replaced; Introduction, Related Work, Dataset, Methods, Experimental
Setup, Results, Discussion, Conclusion and References populated with completed
work. Original proposal-only YOLO/fusion sections become explicitly future work.
Planning appendices listing nonexistent figures/tables are replaced with actual
measured tables/figures and an external reviewer note. References replaced by
verified primary sources used in the revised text. This is a substantive content
revision; paragraph count and page count may change, section geometry may not.

Stable patterns: word/document.xml direct body paragraph indexes in
template_evidence.json; source table 0 for styled tables; direct body sectPr.
All intended body slots are editable except supplied author/affiliation text.
No source pictures, complex controls or equation objects are used by the new
body. Original package parts are preserved byte for byte except document.xml,
document relationships, content types, and added PNG figure media. No macros or
external instructions in the reference are executed. Styles/numbering/themes,
document properties, existing relationships and other opaque parts are preserved.

Fidelity gate: compare preserve-only ZIP parts, original SHA256 and section XML;
export final through Word to PDF and inspect every rendered PNG. Record any
rendering deviation and remaining publisher-format requirements externally.
'''
(OUT/'artifact.md').write_text(contract, encoding='utf-8')
print('Reference evidence and revision contract saved')
