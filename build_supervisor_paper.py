"""Create the supervisor paper from the retained DOCX template and measured JSON."""
from copy import deepcopy
import hashlib, json, zipfile
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

OUT = Path('outputs/paper_revision_v1')
EVIDENCE = json.loads((OUT/'template_evidence.json').read_text())
SOURCE = Path(EVIDENCE['source'])
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == EVIDENCE['sha256']
diagnosis = json.loads(Path('outputs/deadline_diagnostics_v1/report.json').read_text())
assert diagnosis['status'] == 'complete'
pilots = {m: json.loads(Path(f'outputs/train_{m}_pilot_v1/epoch_001.json').read_text()) for m in ('post','paired')}
counts = diagnosis['support']
train_known = sum(counts['train'][f'damage_value_{i}'] for i in range(1,5))
background_pct = 100*counts['train']['damage_value_0']/counts['train']['damage_valid_pixels']
no_damage_pct = 100*counts['train']['damage_value_1']/train_known
tiny = diagnosis['tiny_learning_check']
bench = diagnosis['benchmarks']
speedup = bench[-1]['patches_per_second']/bench[0]['patches_per_second']

# Figures show actual architecture and reported validation results, never generated imagery.
plt.rcParams.update({'font.size':10, 'savefig.dpi':200})
fig, ax = plt.subplots(figsize=(9.2,2.0)); ax.axis('off')
boxes = [(0.005,'Verified paired imagery\nand polygon labels'),(.26,'Frozen event split\nand valid pixel masks'),(.515,'Compact U-Net\n3 or 6 input channels'),(.77,'Localization gate\nand severity map')]
for x, text in boxes:
    ax.text(x+.11,.62,text,ha='center',va='center',bbox=dict(boxstyle='round,pad=.65',fc='#f4f4f4',ec='#333333'))
for x in (.225,.48,.735): ax.annotate('',xy=(x+.027,.62),xytext=(x-.005,.62),arrowprops=dict(arrowstyle='->',color='black'))
ax.text(.5,.12,'Train and validation only in reported experiments   |   Earthquake target test remains locked',ha='center',fontsize=9)
fig.tight_layout(); fig.savefig(OUT/'pipeline.png',bbox_inches='tight'); plt.close(fig)
fig, ax = plt.subplots(figsize=(8.6,2.5)); x=np.arange(4)
for offset, mode, label, color in [(-.18,'post','Post only','#444444'),(.18,'paired','Paired','#a5a5a5')]:
    values=[r['f1'] for r in pilots[mode]['validation']['damage_per_class'][1:]]
    ax.bar(x+offset,values,width=.34,label=label,color=color)
    for position,value in zip(x+offset,values): ax.text(position,value+.009,f'{value:.3f}',ha='center',fontsize=8)
ax.set_xticks(x,['No damage','Minor','Major','Destroyed']); ax.set_ylim(0,.4)
ax.set_ylabel('Validation pixel F1'); ax.legend(frameon=False,loc='upper right')
ax.spines[['top','right']].set_visible(False)
fig.tight_layout(); fig.savefig(OUT/'validation_f1.png',bbox_inches='tight'); plt.close(fig)

d = Document(SOURCE)
original_paragraphs = list(d.paragraphs)
patterns = {'body':deepcopy(original_paragraphs[8]._p), 'h1':deepcopy(original_paragraphs[7]._p),
            'h2':deepcopy(original_paragraphs[38]._p), 'title':deepcopy(original_paragraphs[0]._p)}
author_nodes=[deepcopy(original_paragraphs[i]._p) for i in (1,2)]
table_pattern=deepcopy(d.tables[0]._tbl)
body=d._element.body
for element in list(body):
    if element.tag != qn('w:sectPr'): body.remove(element)
transcript=[]

def paragraph(text,kind='body'):
    node=deepcopy(patterns[kind])
    old_runs=node.findall(qn('w:r'))
    rpr=deepcopy(old_runs[0].find(qn('w:rPr'))) if old_runs and old_runs[0].find(qn('w:rPr')) is not None else None
    for child in list(node):
        if child.tag != qn('w:pPr'): node.remove(child)
    run=OxmlElement('w:r')
    if rpr is not None: run.append(rpr)
    t=OxmlElement('w:t'); t.text=text; t.set(qn('xml:space'),'preserve'); run.append(t); node.append(run)
    if text.startswith('Table '):
        ppr=node.find(qn('w:pPr'))
        if ppr is None: ppr=OxmlElement('w:pPr'); node.insert(0,ppr)
        ppr.append(OxmlElement('w:keepNext'))
    body.insert(len(body)-1,node)
    transcript.append(('## ' if kind=='h1' else '### ' if kind=='h2' else '')+text+'\n')
    return node

def image(path,caption):
    p=d.add_paragraph(); p.add_run().add_picture(str(path),width=Inches(6.85))
    p.paragraph_format.keep_with_next=True
    p.paragraph_format.space_before=Pt(6)
    p.paragraph_format.space_after=Pt(6)
    p.paragraph_format.line_spacing=1.0
    paragraph(caption)

def table(headers,rows,widths):
    t=d.add_table(rows=1,cols=len(headers))
    # Reuse the reference's actual table properties, then size to the content.
    t._tbl.remove(t._tbl.tblPr); t._tbl.insert(0,deepcopy(table_pattern.find(qn('w:tblPr'))))
    t.autofit=False
    for i,header in enumerate(headers): t.rows[0].cells[i].text=header
    for row in rows:
        for cell,text in zip(t.add_row().cells,row): cell.text=str(text)
    for row_index,row in enumerate(t.rows):
        trpr=row._tr.get_or_add_trPr(); trpr.append(OxmlElement('w:cantSplit'))
        if row_index==0: trpr.append(OxmlElement('w:tblHeader'))
        for i,cell in enumerate(row.cells):
            cell.width=Inches(widths[i])
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(3); p.paragraph_format.space_before=Pt(3)
                for run in p.runs:
                    run.font.name='Times New Roman'; run.font.size=Pt(10); run.bold=(row_index==0)
    for i,column in enumerate(t.columns): column.width=Inches(widths[i])
    transcript.append('| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+
                      '\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in rows)+'\n')

paragraph('AI Driven Earthquake Damage Assessment Using Satellite Imagery for Infrastructure Management','title')
for node in author_nodes: body.insert(len(body)-1,node)
paragraph('Abstract','h1')
paragraph('Satellite imagery can support post-disaster reconnaissance, but a reproducible pipeline must distinguish building localization from damage severity and demonstrate transfer before operational use. This study implements compact post-event-only and paired pre/post-event U-Net baselines using a curated xBD GeoTIFF subset. A frozen, geographically screened protocol retains 2,096 training pairs and 540 validation pairs; 171 eligible Mexico-earthquake pairs are reserved for future testing. Invalid annotations are quarantined with an explicit audit trail, and unknown damage, overlapping instances and estimated image padding are masked consistently. Both networks are trained from scratch for one epoch on an NVIDIA GeForce RTX 2050. Validation damage macro F1 is 0.0738 for post-only input and 0.0731 for paired input; building-localization pixel F1 is 0.3110 and 0.3482, respectively. Both baselines have zero recall for minor, major and destroyed damage. A separate four-patch training-only memorization test confirms that the implementation can learn all four classes under a simplified setting, but does not establish generalization. The completed contribution is an auditable data and evaluation pipeline with an explicit analysis of an unsuccessful initial severity-classification experiment. Earthquake-test performance, building-level assessment, YOLO integration and operational infrastructure decisions remain unvalidated.')
paragraph('Keywords','h1')
paragraph('Earthquake damage assessment; satellite imagery; xBD; U-Net; paired imagery; class imbalance; infrastructure management; reproducibility')

paragraph('1 Introduction','h1')
paragraph('Post-earthquake infrastructure management requires information about damaged buildings and the spatial distribution of disruption. Satellite imagery offers broad-area observations that may complement field surveys, especially where direct access is constrained. However, an overhead image records visible appearance rather than an engineering determination of structural safety. A useful research system must therefore establish what its labels represent, how damage predictions are evaluated, and which downstream decisions remain outside the evidence.')
paragraph('The original project concept proposed CNN feature extraction, U-Net segmentation and YOLO detection followed by fusion. The completed implementation is narrower: two CNN-based U-Nets estimate building occupancy and conditional damage severity. U-Net already contains convolutional feature extraction; CNN and U-Net are not independent model families in this implementation. No detector or detector-segmentation ensemble was trained. This distinction prevents a proposed architecture from being reported as an experimentally validated system.')
paragraph('The research question is whether paired pre/post-event imagery improves damage assessment over post-event imagery alone under a common data protocol and limited computational budget. The current experiments address an initial development stage, not the complete earthquake-transfer question. Validation uses held-out hurricane and wildfire events, while the target Mexico-earthquake images remain unevaluated. Consequently, the earthquake motivation in the title must not be read as a claim of measured earthquake accuracy.')
paragraph('The contribution is threefold: a traceable preprocessing and quarantine procedure, a matched implementation of post-only and paired baselines, and transparent reporting of a failed one-epoch severity-classification result with bounded diagnostics. No architectural novelty, operational readiness or superiority over published systems is claimed.')

paragraph('2 Related Work','h1')
paragraph('Gupta et al. introduced xBD with paired satellite imagery, building polygons and ordinal damage annotations across disaster events [1]. The annotation scale and event diversity support research on localization and damage assessment, but also require careful split construction. Our subset and masking rules define a custom research protocol rather than a reproduction of the official benchmark.')
paragraph('U-Net uses a contracting path, expanding path and skip connections to combine contextual representation with spatial localization [2]. We use this architectural principle with a compact encoder. Group Normalization normalizes groups of feature channels rather than using batch-dependent statistics [3], making it a practical choice for the small physical batch used here. AdamW provides the optimizer with decoupled weight decay [4]. These established components are implementation choices, not new contributions.')
paragraph('Gerard et al. study a simple, strong xBD baseline and report poor generalization when locations are held out, noting unequal event-level class distributions as a possible influence [5]. This makes split design and failure analysis directly relevant to damage-assessment research. Published xView2 composite scores, object metrics and pixel metrics are not interchangeable. Because our event selection, target masks and reported measures differ, this report does not rank its preliminary numbers against published benchmark scores. A future comparison would require a matched protocol and scorer.')

paragraph('3 Dataset and Preprocessing','h1')
paragraph('The downloaded xView2/xBD GeoTIFF archive was supplied in six parts. Download checksums and extracted-file hashes were checked, and selected data were streamed from the archive without creating a second merged archive. The selected original subset contains 2,871 pre/post pairs. Images are 1,024 by 1,024 pixels with three RGB channels; the stored integer values were checked to lie in the range 0 to 255. Input values are divided by 255 without fitting normalization statistics to validation or test imagery. Original imagery and annotation files are retained unchanged.')
paragraph('Table 1 summarizes pair accounting. Mexico-earthquake membership is reserved across the original archive partitions. Validation comprises the selected tier1 hurricane-florence and santa-rosa-wildfire events; the remaining eligible tier1 non-Mexico events supply training. The original tier3 data and unrelated test/hold images are not used. Geographic screening joins touching, overlapping or nearby footprints transitively using a 0.001-degree query margin, and joins exact decoded duplicates. The frozen selected split has no detected cross-split group overlap. This screen does not prove absence of every near-duplicate or all geographic dependence.')
paragraph('Table 1  Original membership and annotation eligibility')
table(['Partition','Original pairs','Ready pairs','Quarantined'],[['Training',2133,2096,37],['Validation',545,540,5],['Earthquake target test',193,171,22],['Total',2871,2807,64]],[2.5,1.45,1.45,1.45])
paragraph('Pairs with invalid geometry or coordinates beyond a fixed 0.1-pixel boundary tolerance are quarantined. All original memberships remain recorded, including excluded examples. An exhaustive audit found 74 problematic polygon records in 64 pairs: 48 self/ring intersections and 26 out-of-bounds cases. Coordinates are not silently repaired. The target test would cover 171 of 193 pairs (88.60%) if evaluated under this version; exclusions introduce a potential selection bias and must accompany any future result.')
paragraph('Polygons are rasterized at native resolution with pixel-center semantics and holes. Exact-black image components connected to a border under four-connectivity are treated as estimated padding. Eligibility requires valid coverage in both dates, even for the post-only baseline. This conservative rule can remove legitimate dark border content and does not detect clouds. Original alignment is retained; no image warping or registration-accuracy certification is claimed.')
paragraph('Building union masks supervise localization. Known damage labels are no damage, minor, major and destroyed; background is separate. Unknown severity and ambiguous instance overlaps are excluded from severity supervision while building union information remains available for localization. Ignore value 255 is never interpreted as no damage. Every ready 1,024-pixel parent yields 16 nonoverlapping 256-pixel patches, giving 33,536 training and 8,640 validation patches. Splits are assigned before patching, and corresponding images and masks receive synchronized rotations and flips only during training.')

paragraph('4 Model and Learning Objective','h1')
paragraph('The post-only network receives post-event RGB, while the paired network receives six channels in pre-RGB/post-RGB order. Both networks use encoder widths 16, 32, 64, 128 and 256, two 3 by 3 convolutions per block, Group Normalization with four groups, ReLU and four pooling stages. Bilinear upsampling, skip concatenation and convolutional blocks restore the original spatial dimensions. Parameter counts are 1,964,165 and 1,964,597; only the input convolution changes between the two models. Both are initialized from scratch without pretrained weights.')
image(OUT/'pipeline.png','Figure 1  Implemented workflow. The two models share the split, masks and architecture scale. Building-level GIS products and target-test evaluation are outside the completed experiments.')
paragraph('A one-channel localization head estimates building occupancy. A separate four-channel head estimates severity conditional on a building. The objective adds binary cross entropy, soft Dice localization loss and four-class severity cross entropy, each with coefficient one. Localization losses use the localization-valid and joint-coverage masks. Severity cross entropy uses only valid known building pixels, translating dataset labels 1 to 4 into head indices 0 to 3. Severity class weights are not applied in the pilot.')
paragraph('Soft Dice uses smoothing one in both numerator and denominator: one minus the ratio of twice the predicted/true overlap plus one to the sum of predicted and true foreground mass plus one. Background-only patches still supervise localization. A head with no eligible pixels contributes graph-connected zero. Entirely ignored microbatches do not advance accumulation or apply weight decay. Losses are averaged over supervised microbatches; this is not mathematically identical to computing a single large-batch Dice objective.')
paragraph('Inference thresholds the predicted building probability at 0.5. Inside the predicted building mask, the severity argmax supplies labels 1 to 4; outside it, the prediction is background. Ground-truth building footprints are not used to gate the reported validation predictions. For evaluation, unaugmented patch logits are reconstructed into each full parent exactly once, avoiding duplicate-counted overlap and averages of patch-level F1 scores.')

paragraph('5 Experimental Protocol','h1')
paragraph('Experiments ran sequentially on Windows with Python 3.12.6, PyTorch 2.5.1+cu121 and an NVIDIA GeForce RTX 2050 with 4,096 MiB VRAM. The laptop has an Intel Core i5-12450H CPU and 16 GB RAM. The physical batch is one patch, with eight supervised microbatches accumulated per update. AdamW uses learning rate 0.0001 and weight decay 0.0001. Both models use seed 2026, CUDA automatic mixed precision, deterministic algorithms, disabled TF32 and a single-process loader. Parent-grouped shuffling improves file locality but creates correlations between consecutive patches.')
paragraph('Each model completes one training epoch and one full validation pass. The predeclared checkpoint criterion is validation macro F1 averaged over the four severity classes, with the earlier checkpoint retained on ties. With only one completed epoch per model, this does not constitute a meaningful multi-epoch model-selection study. Both runs visit 33,536 patches; 1,120 entirely ignored microbatches are skipped. Of 4,052 attempted accumulated updates, 4,050 succeed and two are skipped by the mixed-precision scaler. These skips are logged rather than counted as successful updates.')
paragraph('Damage precision, recall and F1 are computed from a five-class confusion matrix containing background and the four severity labels. Per-class F1 is twice the true positives divided by twice the true positives plus false positives and false negatives. Macro F1 averages only the four severity-class F1 values. A class with true support but no predictions has zero recall and F1, while precision is undefined. Localization F1 is measured separately on eligible building-union pixels. These are custom pixel diagnostics, not the official xView2 score, instance-matching F1 or structural-safety accuracy.')
paragraph('Training and validation logs, source/configuration hashes, frozen index hashes and epoch checkpoints are retained. Software tests covered masked gradients, unknown-label handling, reconstruction, accumulation tails, ignored-batch behavior and exact CPU checkpoint resumption. Passing these tests establishes limited implementation consistency, not correct annotations or useful predictive performance. All model fitting and diagnostics described here use training or validation data; the earthquake target is not used for model inference or selection.')

paragraph('6 Results and Diagnostic Analysis','h1')
paragraph('Table 2 reports the completed pilot results. The paired model obtains a higher localization pixel F1 but a slightly lower severity macro F1. The macro-F1 difference is approximately 0.00074 in favor of post-only input. With one seed and one epoch, this descriptive difference does not establish a reproducible ranking. Both models fail to retrieve the three damage classes on the full validation set.')
paragraph('Table 2  Full validation results after one epoch per model')
table(['Model','Parameters','Epoch minutes','Localization F1','Damage macro F1'],
      [[label, f'{params:,}',f"{pilots[mode]['elapsed_seconds']/60:.1f}",f"{pilots[mode]['validation']['localization_building']['f1']:.4f}",f"{pilots[mode]['validation']['damage_macro_f1_four_classes']:.4f}"]
       for mode,label,params in [('post','Post only',1964165),('paired','Paired',1964597)]],[1.25,1.25,1.25,1.5,1.6])
paragraph('Epoch time includes training and validation, not satellite acquisition or operational map production. The sequential pilots took approximately 4 hours 12 minutes including startup. These measured durations are substantially more informative than assuming that GPU availability guarantees rapid end-to-end processing.')
paragraph('Table 3  Class-specific validation damage metrics')
table(['Class','True pixels','Post F1','Paired F1','Post recall','Paired recall'],
      [[label,f"{pilots['post']['validation']['damage_per_class'][i]['support_pixels']:,}",
        *[f"{pilots[m]['validation']['damage_per_class'][i]['f1']:.4f}" for m in ('post','paired')],
        *[f"{pilots[m]['validation']['damage_per_class'][i]['recall']:.4f}" for m in ('post','paired')]]
       for i,label in enumerate(['No damage','Minor','Major','Destroyed'],1)],[1.25,1.5,1.0,1.0,1.05,1.05])
image(OUT/'validation_f1.png','Figure 2  The only nonzero severity-class F1 is for no damage. Zero bars indicate measured failure to recover damaged-class pixels, not missing data.')
paragraph('The post-only model predicts no minor or major pixels and only two destroyed pixels, neither correct. The paired model predicts one minor pixel, incorrectly, and no major or destroyed pixels. Consequently, overall pixel accuracy would be misleading: background occupies most eligible pixels, and detecting no damaged buildings can coexist with a seemingly large number of correct background pixels. No overall accuracy percentage is used as evidence of success.')
paragraph('6.1 Training label distribution and checkpoint behavior','h2')
paragraph(f'The eligible training severity mask contains {background_pct:.2f}% background pixels. Among known building pixels, no damage accounts for {no_damage_pct:.2f}%. Table 4 provides training counts; these are footprint pixels rather than independent buildings. Class imbalance is therefore a plausible contributor, but the diagnostic evidence does not isolate its causal effect from insufficient optimization, spatial correlations or domain shift.')
paragraph('Table 4  Training support for known building severity')
table(['Class','Training pixels','Share of known building pixels'],
      [[label,f"{counts['train'][f'damage_value_{i}']:,}",f"{100*counts['train'][f'damage_value_{i}']/train_known:.2f}%"]
       for i,label in enumerate(['No damage','Minor','Major','Destroyed'],1)],[2.0,2.2,2.65])
paragraph('After the pilot, a fixed seed selected 32 training patches and 32 validation patches for each checkpoint, using the same identities for both input modes. Inspecting the severity argmax on true known building pixels, without the predicted localization gate, produced only no-damage predictions in all four sampled cases. This supports a severity-head failure in the sampled outputs, rather than explaining all damaged-class misses solely through localization. The sampled audit is not a new held-out performance estimate.')
paragraph('6.2 Bounded learning and speed checks','h2')
paragraph(f'A separate training-only check selected one patch with maximal support for each severity class from a fixed random pool of 256 training patches. A fresh paired network was fitted to those four patches for 200 optimizer attempts, using batch four and learning rate 0.001. Loss fell from {tiny["initial"]["loss"]:.3f} to {tiny["final"]["loss"]:.3f}; macro F1 on those same fitted patches rose from {tiny["initial"]["metrics"]["damage_macro_f1_four_classes"]:.4f} to {tiny["final"]["metrics"]["damage_macro_f1_four_classes"]:.4f}. This is deliberately a memorization test with a higher learning rate and label-selected examples. It demonstrates learning capacity under that simplified setting, not validation or earthquake generalization. The diagnostic weights were discarded and do not replace either pilot checkpoint.')
paragraph(f'A short synthetic GPU benchmark compared physical batch sizes one, four and eight after three warm-up steps and eight timed steps per case. Throughput was {bench[0]["patches_per_second"]:.2f}, {bench[1]["patches_per_second"]:.2f} and {bench[2]["patches_per_second"]:.2f} patches per second; peak reserved GPU memory was {bench[0]["peak_reserved_mib"]:.0f}, {bench[1]["peak_reserved_mib"]:.0f} and {bench[2]["peak_reserved_mib"]:.0f} MiB. Batch eight was {speedup:.2f} times as fast per patch as batch one in this compute-only check. This does not measure loading, hashing or complete epoch time. It also changes the physical-batch objective and update frequency, so it cannot establish an equivalent-optimization speedup.')

paragraph('7 Discussion and Infrastructure Management Implications','h1')
paragraph('The completed experiment establishes a functioning training and evaluation path but an unsuccessful initial severity model. The controlled input comparison is valuable because paired information did not automatically solve the classification problem. The tiny learning check makes a completely disconnected loss or universally nonfunctional gradient path less likely, but cannot exclude data-specific bugs or demonstrate that the current training schedule is adequate.')
paragraph('The development validation events differ from the training events, so architectural transfer, appearance differences and damage-label distribution may all affect performance. Training for one epoch from scratch, using unweighted severity cross entropy and correlated parent-grouped microbatches, leaves multiple unresolved explanations. A causal improvement claim requires controlled experiments: for example, training-derived class weights versus the existing objective, longer matched schedules, or alternative sampling. Changing several choices at once would make attribution difficult.')
paragraph('For infrastructure management, a false no-damage prediction could omit a building from an inspection queue. The observed zero damaged-class recall therefore prevents practical deployment claims. Satellite-derived categories must not be interpreted as occupancy permission, repair cost, casualty estimation or structural safety. Road access, rescue routing, utility serviceability and reconstruction decisions require additional data and validation that are not present here.')
paragraph('The intended future product is a map for human review with provenance and uncertainty, followed by validated building-level aggregation. No georeferenced operational damage map, routing system, detector ensemble or inspection-priority service has been validated in this study. These remain potential applications rather than completed results.')

paragraph('8 Limitations and Future Work','h1')
paragraph('The study is limited by a single seed, one epoch per model, no confidence intervals and no evaluated earthquake target. Pixel-level scores do not measure independent building instances, and large footprints receive greater weight in pixel counts. Quarantining 64 pairs changes the evaluable population, including 22 target-test exclusions. The black-border coverage rule may remove valid dark regions, while retained images may contain cloud, shadow, residual misregistration and unknown label noise. Annotation consistency checks are not independent expert certification.')
paragraph('The current environment is recorded but is not a newly provisioned clean dependency lock. The runtime measurements are from one laptop and include changing system conditions; synthetic allocator counters do not measure total GPU consumption. Mixed-precision overflow skips were recorded, but the two skips in each pilot do not by themselves explain the classification failure. Confidence calibration, misregistration robustness and engineering review were not performed.')
paragraph('Immediate follow-up should retain the original pilot and compare a small set of predeclared changes using training and validation only. A larger batch may improve throughput, but requires a consistent accumulation and loss-normalization policy. Class weights, if investigated, must be computed from training labels. After choices are frozen, evaluate the held-out earthquake subset once with explicit exclusion accounting and add instance-level matching, per-class precision/recall and spatially appropriate uncertainty estimates. Multiple independent earthquakes are needed for broader transfer claims.')
paragraph('Dataset and imagery terms must be checked before redistribution, publication of source imagery or operational use. The work does not assert an open license for the raw imagery. Predictions concerning homes and critical facilities require responsible access and human review. The authors should preserve all unsuccessful runs and disclose preprocessing exclusions and diagnostic selection rules.')

paragraph('9 Conclusion','h1')
paragraph('A reproducible xBD pipeline and two compact U-Net baselines were implemented for research toward earthquake-related infrastructure assessment. The frozen data protocol, ignored-label handling, full-parent reconstruction and saved experiment provenance support auditability. However, after one epoch, post-only and paired models achieved validation severity macro F1 of only 0.0738 and 0.0731, with zero recall for minor, major and destroyed damage. The paired input did not establish a damage-classification advantage under this limited protocol.')
paragraph('A separate four-patch memorization check showed that the model could learn all four classes in a simplified training setting; this result must not replace the failed validation evidence. Further controlled optimization and independent earthquake evaluation are required before claiming effective damage assessment or infrastructure decision support. The present contribution is a transparent preliminary implementation and failure analysis, not a deployment-ready earthquake damage system.')

paragraph('References','h1')
refs=[
'[1] Gupta, R., Hosfelt, R., Sajeev, S., Patel, N., Goodman, B., Doshi, J., Heim, E., Choset, H., and Gaston, M. xBD: A Dataset for Assessing Building Damage from Satellite Imagery. arXiv:1911.09296 (2019). https://doi.org/10.48550/arXiv.1911.09296',
'[2] Ronneberger, O., Fischer, P., and Brox, T. U-Net: Convolutional Networks for Biomedical Image Segmentation. arXiv:1505.04597 (2015). https://doi.org/10.48550/arXiv.1505.04597',
'[3] Wu, Y., and He, K. Group Normalization. arXiv:1803.08494 (2018). https://doi.org/10.48550/arXiv.1803.08494',
'[4] Loshchilov, I., and Hutter, F. Decoupled Weight Decay Regularization. ICLR (2019); arXiv:1711.05101. https://doi.org/10.48550/arXiv.1711.05101',
'[5] Gerard, S., Borne-Pons, P., and Sullivan, J. A simple, strong baseline for building damage detection on the xBD dataset. arXiv:2401.17271 (2024). https://doi.org/10.48550/arXiv.2401.17271']
for text in refs: paragraph(text)

working=OUT/'working.docx'; d.save(working)
final=OUT/'Mitra_NITCon2027_Supervisor_Review.docx'
# Preserve all original opaque parts; replace only body/relationships and image content types.
editable={'word/document.xml','word/_rels/document.xml.rels','[Content_Types].xml'}
with zipfile.ZipFile(SOURCE) as src, zipfile.ZipFile(working) as built, zipfile.ZipFile(final,'w',zipfile.ZIP_DEFLATED) as dst:
    for name in src.namelist(): dst.writestr(name,built.read(name) if name in editable else src.read(name))
    for name in built.namelist():
        if name not in src.namelist(): dst.writestr(name,built.read(name))
with zipfile.ZipFile(SOURCE) as src, zipfile.ZipFile(final) as dst:
    preserved=[n for n in src.namelist() if n not in editable]
    assert all(src.read(n)==dst.read(n) for n in preserved)
assert Document(final).sections[0]._sectPr.xml==Document(SOURCE).sections[0]._sectPr.xml
assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==EVIDENCE['sha256']
(OUT/'paper_text.md').write_text('\n'.join(transcript),encoding='utf-8')
(OUT/'package_checks.json').write_text(json.dumps(dict(status='passed',original_unchanged=True,
    preserved_parts=preserved,edited_parts=sorted(editable),section_geometry_unchanged=True,
    output_sha256=hashlib.sha256(final.read_bytes()).hexdigest()),indent=2),encoding='utf-8')
print('Created:',final)
