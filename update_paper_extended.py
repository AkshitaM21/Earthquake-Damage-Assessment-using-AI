"""Add completed longer training and fixed fusion ablation to the reviewed paper."""
from copy import deepcopy
from pathlib import Path
import json, zipfile, hashlib
from lxml import etree as E

root=Path('outputs/paper_extended_revision_v1'); root.mkdir(exist_ok=False)
src=Path('outputs/paper_yolo_revision_v1/Mitra_NITCon2027_With_YOLO_Pilot.docx')
training=json.loads(Path('outputs/yolo_extended_v1/status.json').read_text())
fusion=json.loads(Path('outputs/fusion_evaluation_v1/report.json').read_text())
assert training['status']==fusion['status']=='complete'
assert fusion['images_completed']==100 and training['epochs_completed']==20
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
q=lambda x:'{'+ns['w']+'}'+x
with zipfile.ZipFile(src) as z:doc=E.fromstring(z.read('word/document.xml'))
body=doc.find('w:body',ns)
text=lambda p:''.join(p.xpath('.//w:t/text()',namespaces=ns))
def replace(p,t):
    rp=p.find('w:r/w:rPr',ns); rp=deepcopy(rp) if rp is not None else None
    for x in list(p):
        if x.tag!=q('pPr'):p.remove(x)
    r=E.SubElement(p,q('r'))
    if rp is not None:r.append(rp)
    E.SubElement(r,q('t')).text=t
ps=list(body.findall('w:p',ns))
normal=next(p for p in ps if text(p).startswith('The original project concept'))
head=next(p for p in ps if text(p).startswith('6.4 Full'))
anchor=next(p for p in ps if text(p).startswith('7 Discussion'))
ym=fusion['metrics']['yolo_only']; fm=fusion['metrics']['fused']
result=f"On the same 100 development validation images, the longer-run detector achieved mAP50 {ym['mAP50']:.4f} and mAP50-95 {ym['mAP50_95']:.4f} in the shared ablation evaluator. The fixed fusion rule achieved {fm['mAP50']:.4f} and {fm['mAP50_95']:.4f}, respectively."
conclusion='Fusion improved the measured mAP50-95 in this development comparison.' if fm['mAP50_95']>ym['mAP50_95'] else 'Fusion did not improve measured mAP50-95 in this development comparison.'
additions=[('6.5 Longer training and fusion ablation',True),
('A second YOLO11n run used the same original COCO-pretrained initialization, seed, 1,000 training images, 100 validation images, batch size and optimizer settings, but extended the schedule to 20 epochs and patience to 20. The learning-rate schedule consequently also spans 20 epochs; this is not a simple continuation of the short-run checkpoint. The validation-selected best checkpoint was retained. Training and final standalone validation took '+f"{training['elapsed_seconds']/60:.2f}"+' minutes after loading initial weights. The initial three-epoch pilot remains recorded separately.',False),
('A fixed exploratory integration rule was specified before evaluating fusion. YOLO produces boxes, winning classes and scores at a candidate threshold of 0.001, NMS IoU 0.7 and at most 1,000 detections. The saved paired U-Net reconstructs localization and four-class severity outputs at native image resolution. A box is retained only when mean predicted localization probability over covered pixels is at least 0.5. Its severity vector is the equal-weight average of localization-weighted U-Net probabilities and a YOLO proxy vector: the winning class receives the detection score and the remaining score is distributed equally among the other classes. The highest averaged entry selects severity; detection score times this entry supplies the fused ranking score. This proxy is explicitly heuristic and uncalibrated because post-NMS outputs do not expose the full YOLO class vector.',False),
('Reference boxes and labels are read only after both predictions are fixed. The shared evaluator uses one-to-one, descending-confidence matching at IoU thresholds 0.50 through 0.95 and Ultralytics average-precision integration. Both methods use identical images, target boxes and matching. Fixed operating-point precision, recall and F1 use confidence 0.25 and IoU 0.50. These values differ from precision and recall chosen internally at an optimal validation threshold. '+result+' '+conclusion,False)]
names=['No damage','Minor damage','Major damage','Destroyed']
for name,metric in [('YOLO alone',ym),('Combined output',fm)]:
    rows=[]
    for c in metric['per_class']:
        rows.append(f"{names[c['class_id']]}: support {c['support']}, precision {c['precision']:.4f}, recall {c['recall']:.4f}, F1 {c['f1']:.4f}, AP50 {c['AP50']:.4f}")
    additions.append((name+' at the fixed operating point. '+'; '.join(rows)+'.',False))
lat=fusion['latencies'][1:]
mean_y=sum(r['detector_seconds'] for r in lat)/len(lat)
mean_extra=sum(r['unet_and_fusion_seconds'] for r in lat)/len(lat)
additions.append((f'Mean measured per-image detector time was {mean_y:.3f} seconds and additional U-Net reconstruction plus fusion took {mean_extra:.3f} seconds, excluding the first image and initial model loading. These wall-clock timings include their respective input handling and do not represent operational deployment benchmarks. Three fixed-seed examples were exported as detection overlays and spatial label TIFFs. The map retains U-Net-positive pixels inside retained detection boxes at score 0.25; highest-score boxes resolve overlaps. No geographic generalization or calibrated uncertainty follows from this demonstration.',False))
additions.append(('All model selection and this exploratory comparison reuse development validation. The rule was not tuned against target-test labels. Weak component predictions, downsampling, score-proxy assumptions and class imbalance can limit the combined output. No independent earthquake target evaluation, rescue routing or engineering safety validation has been completed.',False))
for value,ishead in additions:
    node=deepcopy(head if ishead else normal);replace(node,value);body.insert(body.index(anchor),node)
for p in ps:
    t=text(p)
    if t.startswith('Satellite imagery can support'):
        t=t.replace('Model fusion, independent earthquake evaluation and operational infrastructure decisions remain unvalidated.',f'A subsequent 20-epoch detector and fixed integration rule were evaluated on the same development images. Detector-only and combined mAP50-95 were {ym["mAP50_95"]:.4f} and {fm["mAP50_95"]:.4f}. Independent earthquake evaluation and operational decisions remain unvalidated.')
    elif t.startswith('The original project concept'):
        t=t.replace('The detector and segmentation outputs have not been fused or evaluated as an integrated system; implementing the individual components does not establish the original end-to-end claim.','A fixed exploratory fusion rule now combines detection and segmentation outputs and is compared with detector-only predictions. This development experiment does not establish operational effectiveness or earthquake generalization.')
    elif t.startswith('Low precision indicates'):
        t=t.replace('and no detector-segmentation fusion performance is claimed','and the separate exploratory fusion comparison is reported below')
    elif t.startswith('The study is limited by a single seed'):
        t=t.replace('three epochs for YOLO','three- and twenty-epoch YOLO runs')
    elif t.startswith('A separate four-patch memorization check showed'):
        t=t+' '+result+' '+conclusion+' The complete operational system proposed in the initial abstract remains future work.'
    replace(p,t) if t!=text(p) else None
target=root/'Mitra_NITCon2027_Extended_Experiments.docx'
with zipfile.ZipFile(src) as z,zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as out:
    for name in z.namelist():out.writestr(name,E.tostring(doc,xml_declaration=True,encoding='UTF-8',standalone=True) if name=='word/document.xml' else z.read(name))
(root/'paper_text.md').write_text('\n\n'.join(text(p) for p in body.findall('w:p',ns)),encoding='utf-8')
(root/'evidence.json').write_text(json.dumps({'training':training,'ablation_metrics':fusion['metrics'],'paper_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'visual_QA':'pending'},indent=2),encoding='utf-8')
print(target)
