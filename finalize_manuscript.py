"""Finalize measured manuscript, preserving reference formatting and original versions."""
from copy import deepcopy
from pathlib import Path
import json, zipfile, hashlib
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

OUT=Path('outputs/final_manuscript_v1'); OUT.mkdir(exist_ok=True)
SOURCE=Path('outputs/paper_extended_revision_v1/Mitra_NITCon2027_Extended_Experiments.docx')
d=Document(SOURCE)
f=json.loads(Path('outputs/fusion_evaluation_v1/report.json').read_text())
y=json.loads(Path('outputs/yolo_extended_v1/status.json').read_text())
assert f['status']==y['status']=='complete'
ym,fm=f['metrics']['yolo_only'],f['metrics']['fused']
def settext(p,text):
    rp=deepcopy(p.runs[0]._r.rPr) if p.runs and p.runs[0]._r.rPr is not None else None
    p.clear(); r=p.add_run(text)
    if rp is not None:r._r.insert(0,rp)

for p in d.paragraphs:
    t=p.text
    if t.startswith('Satellite imagery can support'):
        settext(p,'Rapid assessment of building damage from satellite imagery can support post-disaster infrastructure management. This study develops and evaluates a reproducible workflow combining convolutional feature extraction, U-Net segmentation and YOLO11n detection using paired xBD imagery. The curated dataset retains 2,096 training pairs and 540 development validation pairs, with invalid annotations quarantined and ambiguous pixels excluded from supervision. Post-only and paired U-Nets trained for one epoch achieve damage macro F1 scores of 0.0738 and 0.0731. A COCO-pretrained YOLO11n detector is evaluated after three- and twenty-epoch runs using 1,000 training images and 100 development validation images. Standalone validation mAP at IoU 0.50 increases from 0.0884 to 0.1619. A fixed rule integrates YOLO boxes and severity scores with U-Net localization and severity outputs. In a shared evaluation, detector-only mAP50 and mAP50-95 are 0.1615 and 0.0680, compared with 0.0125 and 0.0058 for the combined output. Full-resolution reconstruction, spatial label export and per-class error analysis establish an executable workflow, while the results show that combining weak components can reduce detection performance. Reported results are from development validation; independent earthquake evaluation remains pending. Infrastructure response and recovery planning remain prospective applications requiring stronger predictive performance and additional validation.')
    elif t.startswith('The original project concept'):
        settext(p,'The implemented workflow uses CNN feature extraction within compact U-Nets, a four-class YOLO11n detector and a fixed integration rule. The segmentation branch estimates building occupancy and conditional damage severity from post-event or paired imagery. The detection branch estimates bounding boxes and damage classes from post-event imagery. Their combination is evaluated against detector-only predictions using the same reference objects. CNN feature extraction is part of the U-Net architecture rather than a separately trained classifier.')
    elif t.startswith('The research question is whether'):
        settext(p,'Two research questions guide the study: whether paired imagery improves U-Net severity classification under a matched limited training protocol, and whether a fixed detector-segmentation combination improves detection relative to YOLO alone. Development validation uses held-out hurricane and wildfire events. Mexico-earthquake imagery is reserved for independent evaluation, separating the intended earthquake application from the evidence reported here.')
    elif t.startswith('The contributions are traceable'):
        settext(p,'The study contributes an auditable preprocessing protocol, matched U-Net baselines, short and extended YOLO experiments, and an explicit detector-segmentation comparison with spatial output generation. The analysis examines class imbalance, prediction failures and the limits of combining independently trained components.')
    elif t.startswith('Experiments ran sequentially'):
        settext(p,t.replace('The physical batch is one patch','For the U-Net experiments, the physical batch is one patch').replace('Both models use seed','Both U-Nets use seed'))
    elif t.startswith('Each model completes one training epoch'):
        settext(p,t.replace('Each model completes','Each U-Net completes',1))
    elif t.startswith('Figure 1  Implemented workflow.'):
        settext(p,'Figure 1  U-Net inference branch. Post-only and paired models share the split, masks and architecture scale. The YOLO integration rule is specified in Section 6.5.')
    elif t.startswith('Epoch time includes training and validation'):
        settext(p,'Epoch time includes training and validation. The sequential U-Net pilots took approximately 4 hours 12 minutes including startup; these measurements exclude satellite acquisition and downstream operational processing.')
    elif t.startswith('The checkpoint selected by development-validation fitness'):
        settext(p,t.replace('so the reported numbers consistently use the final standalone pass','so this paragraph reports the final standalone pass; Section 6.5 separately reports the shared ablation evaluator'))
    elif t.startswith('The completed experiment establishes'):
        settext(p,'The experiments establish executable segmentation, detection and spatial-export components, but predictive quality remains limited. Paired input did not improve U-Net severity macro F1 under the one-epoch protocol. Extending YOLO training improved standalone validation mAP50 from 0.0884 to 0.1619, whereas adding the fixed U-Net integration rule reduced detection performance in the shared comparison. These findings support evaluating individual components and their combination separately.')
    elif t.startswith('For infrastructure management, a false no-damage'):
        settext(p,'For infrastructure management, a false no-damage prediction could omit a building from an inspection queue. The U-Nets recovered none of the damaged classes, and the detector retained substantial class-specific errors. These findings prevent practical deployment claims. Satellite-derived labels do not establish occupancy permission, repair cost or structural safety. Rescue routing, utility serviceability and reconstruction decisions require additional geographic and engineering data.')
    elif t.startswith('The intended future product is a map'):
        settext(p,'Spatial label files provide an interface for future GIS review. Validated uncertainty estimates, building-level decision rules and engineering review would be needed before these outputs could inform inspection priorities or recovery planning.')
    elif t.startswith('Immediate follow-up should retain'):
        settext(p,'Future experiments should preserve the current baselines and investigate training-derived class weighting, sampling, longer U-Net schedules and alternative integration rules using development data. After model selection is frozen, the reserved earthquake subset should be evaluated once, with exclusion accounting and per-class object metrics. Multiple independent earthquakes and spatially appropriate uncertainty estimates are needed to support broader transfer claims.')
    elif t.startswith('Dataset and imagery terms must be checked'):
        settext(p,'Imagery access and redistribution remain subject to the source dataset terms. Model outputs concerning homes and critical infrastructure require responsible access and human review. The retained data exclusions, configurations, checkpoints and failed experiments support auditability; the study does not establish operational certification.')
    elif t.startswith('A reproducible xBD pipeline and two compact U-Net baselines were implemented'):
        settext(p,'This study implements a reproducible satellite-image workflow with CNN-based U-Nets, YOLO11n detection, a fixed integration rule and spatial label export. Post-only and paired U-Nets achieved development severity macro F1 of 0.0738 and 0.0731. Extending the detector from three to twenty epochs increased standalone validation mAP50 from 0.0884 to 0.1619. The shared comparison produced detector-only mAP50-95 of 0.0680 and combined mAP50-95 of 0.0058, showing that the tested integration rule degraded detection performance.')
    elif t.startswith('A separate four-patch memorization check showed'):
        settext(p,'The implemented workflow supports reproducible experimentation, but its current prediction quality does not justify operational infrastructure decisions. Improvement requires stronger component models and evidence-based integration rather than assuming that combining models improves accuracy. Reported results are from development validation; independent earthquake evaluation remains pending.')

# Replace dense repeated per-class prose with actual comparable tables.
anchors=[p for p in d.paragraphs if p.text.startswith(('YOLO alone at the fixed operating point.','Combined output at the fixed operating point.'))]
anchor=anchors[0]._p
normal=next(p for p in d.paragraphs if p.text.startswith('The implemented workflow uses'))._p
def caption(value):
    p=deepcopy(normal)
    for child in list(p):
        if child.tag!=qn('w:pPr'):p.remove(child)
    pp=p.find(qn('w:pPr'))
    if pp is None:pp=OxmlElement('w:pPr');p.insert(0,pp)
    pp.append(OxmlElement('w:keepNext'))
    r=OxmlElement('w:r'); t=OxmlElement('w:t'); t.text=value;r.append(t);p.append(r)
    anchor.addprevious(p)
def table(headers,rows,widths):
    t=d.add_table(rows=1,cols=len(headers)); t.autofit=False
    old=t._tbl.tblPr;t._tbl.remove(old);t._tbl.insert(0,deepcopy(d.tables[0]._tbl.tblPr))
    for col,w in zip(t.columns,widths):col.width=Inches(w)
    for i,h in enumerate(headers):t.rows[0].cells[i].text=h
    for row in rows:
        for cell,value in zip(t.add_row().cells,row):cell.text=str(value)
    for ri,row in enumerate(t.rows):
        pr=row._tr.get_or_add_trPr();pr.append(OxmlElement('w:cantSplit'))
        if ri==0:pr.append(OxmlElement('w:tblHeader'))
        for cell,w in zip(row.cells,widths):
            cell.width=Inches(w)
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3)
                for r in p.runs:r.font.name='Times New Roman';r.font.size=Pt(10);r.bold=ri==0
    anchor.addprevious(t._tbl)
caption('Table 5  Detection comparison using the shared evaluator on 100 validation images')
table(['Method','mAP50','mAP50-95'],[['YOLO after 20 epochs',f'{ym["mAP50"]:.4f}',f'{ym["mAP50_95"]:.4f}'],['YOLO and U-Net integration',f'{fm["mAP50"]:.4f}',f'{fm["mAP50_95"]:.4f}']],[3.55,1.65,1.65])
caption('Table 6  Per-class detection results at confidence 0.25 and IoU 0.50')
rows=[]
for name,metric in [('YOLO',ym),('Combined',fm)]:
    for c in metric['per_class']:
        rows.append([name,['No damage','Minor','Major','Destroyed'][c['class_id']],c['support'],
            f'{c["precision"]:.4f}' if c['predictions'] else '—',f'{c["recall"]:.4f}',f'{c["f1"]:.4f}',f'{c["AP50"]:.4f}'])
table(['Method','Class','Support','Precision','Recall','F1','AP50'],rows,[1.0,1.15,.7,1.0,1.0,1.0,1.0])
caption('Precision is undefined (—) when no detections are made. Recall and F1 are zero for supported classes with no detections. AP50 integrates ranked detections and is not restricted to confidence 0.25.')
for p in anchors:p._p.getparent().remove(p._p)

working=OUT/'working.docx';d.save(working)
target=OUT/'Mitra_NITCon2027_Final_Manuscript.docx'
with zipfile.ZipFile(SOURCE) as src,zipfile.ZipFile(working) as built,zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as dst:
    for name in src.namelist():dst.writestr(name,built.read(name) if name=='word/document.xml' else src.read(name))
(OUT/'evidence.json').write_text(json.dumps({'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'paper_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'metrics':f['metrics'],'visual_review':'pending','venue_format':'supplied author draft; official Springer compliance not verified'},indent=2),encoding='utf-8')
print(target)
