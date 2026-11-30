"""Preserve reviewed DOCX package and add only measured YOLO pilot evidence."""
from copy import deepcopy
from pathlib import Path
import json, zipfile, hashlib
from lxml import etree as E

root=Path('outputs/paper_yolo_revision_v1'); root.mkdir(exist_ok=True)
source=Path('outputs/paper_revision_v1/Mitra_NITCon2027_Supervisor_Review.docx')
status=json.loads(Path('outputs/yolo_pilot_v3/status.json').read_text())
assert status['status']=='complete' and status['epochs_completed']==3
m=status['validation_metrics']
metrics=f"precision {m['metrics/precision(B)']:.4f}, recall {m['metrics/recall(B)']:.4f}, mAP at IoU 0.50 {m['metrics/mAP50(B)']:.4f}, and mAP averaged over IoU 0.50 to 0.95 {m['metrics/mAP50-95(B)']:.4f}"
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
q=lambda tag:'{'+ns['w']+'}'+tag
with zipfile.ZipFile(source) as z: document=E.fromstring(z.read('word/document.xml'))
body=document.find('w:body',ns)
def text(p): return ''.join(p.itertext()) if False else ''.join(p.xpath('.//w:t/text()',namespaces=ns))
def replace(p,value):
    rp=p.find('w:r/w:rPr',ns)
    rp=deepcopy(rp) if rp is not None else None
    for child in list(p):
        if child.tag!=q('pPr'): p.remove(child)
    r=E.SubElement(p,q('r'))
    if rp is not None:r.append(rp)
    E.SubElement(r,q('t')).text=value
paragraphs=list(body.findall('w:p',ns))
normal=next(p for p in paragraphs if text(p).startswith('The original project concept'))
heading=next(p for p in paragraphs if text(p).startswith('6.2 Bounded'))
for p in paragraphs:
    t=text(p)
    if t.startswith('Satellite imagery can support'):
        replace(p,'Satellite imagery can support post-disaster reconnaissance, but damage severity and geographic transfer require explicit validation. This study implements two compact U-Net baselines and a separate YOLO11n damage detector using xBD imagery. A frozen protocol retains 2,096 training pairs and 540 validation pairs; 171 eligible Mexico-earthquake pairs remain reserved for testing. After one epoch from scratch, post-only and paired U-Nets achieve severity macro F1 of 0.0738 and 0.0731, respectively, with zero recall for the three damaged classes. A COCO-pretrained YOLO11n pilot is trained for three epochs on 1,000 post-event images and selected using 100 validation images. Its final validation produces '+metrics+'. A separate training-only memorization check establishes limited learning capacity, not generalization. Full-image inference and spatial export are demonstrated for two validation pairs. These experiments establish an executable preliminary workflow but low predictive performance. Model fusion, independent earthquake evaluation and operational infrastructure decisions remain unvalidated.')
    elif t.startswith('The original project concept'):
        replace(p,'The original project concept proposed CNN feature extraction, U-Net segmentation and YOLO detection followed by fusion. The completed components are two CNN-based U-Nets and a separate four-class YOLO11n detector. U-Net already includes convolutional feature extraction. The detector and segmentation outputs have not been fused or evaluated as an integrated system; implementing the individual components does not establish the original end-to-end claim.')
    elif t.startswith('The contribution is threefold:'):
        replace(p,'The contributions are traceable preprocessing, matched post-only and paired U-Net implementations, an initial YOLO detection experiment, and transparent reporting of low validation performance. No architectural novelty, operational readiness or superiority over published systems is claimed.')
    elif t.startswith('The study is limited by a single seed, one epoch per model'):
        replace(p,t.replace('one epoch per model','one epoch per U-Net and three epochs for YOLO'))
    elif t.startswith('A reproducible xBD pipeline and two compact U-Net baselines were implemented'):
        replace(p,t+' A separate three-epoch YOLO11n experiment produced validation mAP at IoU 0.50 of 0.0884; this low result does not demonstrate reliable building-damage detection.')

anchor=next(p for p in paragraphs if text(p).startswith('7 Discussion'))
additions=[
('6.3 YOLO damage detection pilot',True),
('A separate Ultralytics YOLO11n detector [6], initialized from official COCO-pretrained weights, was trained on 1,000 post-event training images. A fixed seed of 2026 selected eligible images from the existing event-separated partitions, with 100 separate development validation images. Images containing unknown severity annotations were excluded in their entirety; empty images were retained. The selected sets contained 331 training and seven validation background-only images. The validation set contained 3,007 annotated buildings. This exclusion policy changes the sampled population and must be considered when interpreting results.',False),
('Original building polygons were converted to axis-aligned bounding boxes with four classes: no damage, minor damage, major damage and destroyed. Boundary overruns within the existing 0.1-pixel tolerance were clamped to the image edge. Images were resized from 1,024 to 640 pixels during training, potentially losing small-building detail. Training used three epochs, batch size two, AdamW with initial learning rate 0.001, one warmup epoch, CUDA automatic mixed precision and zero loader workers. Mosaic and mixup were disabled. Ultralytics version 8.4.177 and PyTorch 2.5.1+cu121 ran on the same RTX 2050. Full resolved arguments, data hashes and checkpoints are retained.',False),
('The checkpoint selected by development-validation fitness was re-evaluated on the same 100 images, producing '+metrics+'. The run completed in approximately '+f"{status['elapsed_seconds']/60:.2f}"+' minutes after initial checkpoint loading, including training and final validation. These are box-detection metrics, not overall accuracy or U-Net pixel F1. The selected checkpoint came from the first epoch; further pilot epochs did not improve validation fitness. The final standalone validation and training-time validation have slightly different scores, so the reported numbers consistently use the final standalone pass. Maximum detections was set to 1,000 per image; the validation maximum annotation count was 288, while some training images contained up to 1,843 objects.',False),
('Low precision indicates substantial false detection or severity-assignment error. Different pretraining, subsets, schedules and metric definitions prevent a controlled ranking against the U-Nets. The validation set was used for checkpoint selection and is not an independent test. No earthquake target images were evaluated, and no detector-segmentation fusion performance is claimed.',False),
('6.4 Full image data flow demonstration',True),
('The saved paired U-Net was also run on two validation parents selected using seed 2026 before inference. Sixteen non-overlapping tiles per parent were reconstructed into full-resolution predictions. Only predicted localization gated severity; reference labels appeared in separate review panels. Output label TIFFs retained the source spatial metadata, with pixel equality and copied tags checked after writing. Both examples predicted background and no damage only within coverage. This verifies execution and export, not predictive quality, positional accuracy or operational mapping capability.',False)]
for value,is_heading in additions:
    node=deepcopy(heading if is_heading else normal); replace(node,value)
    body.insert(body.index(anchor),node)
ref=deepcopy(normal); replace(ref,'[6] Ultralytics. YOLO detection dataset format and model training documentation. https://docs.ultralytics.com/datasets/detect/ and https://docs.ultralytics.com/modes/train/ (accessed 14 October 2026). Software version 8.4.177.')
body.insert(len(body)-1,ref)
target=root/'Mitra_NITCon2027_With_YOLO_Pilot.docx'
with zipfile.ZipFile(source) as src,zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as dst:
    for name in src.namelist():
        dst.writestr(name,E.tostring(document,xml_declaration=True,encoding='UTF-8',standalone=True) if name=='word/document.xml' else src.read(name))
(root/'paper_text.md').write_text('\n\n'.join(text(p) for p in body.findall('w:p',ns)),encoding='utf-8')
(root/'evidence.json').write_text(json.dumps({'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'yolo_status':status,'output_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'changed_package_parts':['word/document.xml']},indent=2),encoding='utf-8')
print(target)
