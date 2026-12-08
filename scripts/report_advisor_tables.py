"""Frozen advisor-meeting results tables and architecture explainer; no GPU work."""
import json
import hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, PageBreak, Image
from reportlab.graphics.shapes import Drawing, Rect, String, Line, Polygon

ROOT=Path(__file__).resolve().parents[1]
BLUE=colors.HexColor('#155b70');LIGHT=colors.HexColor('#e9f1f4');INK=colors.HexColor('#182b35')


def read(p):return json.loads((ROOT/p).read_text())
def num(x):return f'{x:.2f}'
def interval(x):return f"{x['mean']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]"


def architecture():
    d=Drawing(504,310)
    def text(x,y,s,size=9,color=INK):d.add(String(x,y,s,fontName='Helvetica',fontSize=size,fillColor=color,textAnchor='middle'))
    def box(x,y,w,h,lines,fill=LIGHT):
        d.add(Rect(x,y,w,h,fillColor=fill,strokeColor=BLUE,strokeWidth=.7,rx=4,ry=4))
        for i,line in enumerate(lines):text(x+w/2,y+h/2+6*(len(lines)-1)-12*i,line)
    def arrow(x,y,x2,y2):
        d.add(Line(x,y,x2,y2,strokeColor=BLUE,strokeWidth=1))
        d.add(Polygon([x2,y2,x2-3,y2+5,x2+3,y2+5],fillColor=BLUE,strokeColor=BLUE))
    box(105,266,294,36,['One or multiple images of the same scene','518 x 518 in our experiments'])
    arrow(252,266,252,250)
    box(65,211,374,39,['DINOv2 ViT-L/14 image encoder','14 x 14 patches; camera + register tokens added'])
    arrow(252,211,252,195)
    box(45,137,414,58,['24 alternating-attention blocks','Within-image self-attention, then across-image self-attention','1024-dimensional tokens; 16 attention heads'])
    d.add(Line(252,137,252,118,strokeColor=BLUE))
    d.add(Line(59,118,445,118,strokeColor=BLUE))
    for x in (59,188,317,445):arrow(x,118,x,102)
    box(4,43,110,59,['Camera head','Translation / rotation','Field of view'])
    box(133,43,110,59,['Depth DPT head','Per-pixel depth','+ confidence'])
    box(262,43,110,59,['Point DPT head','Per-pixel XYZ','+ confidence'])
    box(391,43,109,59,['Tracking head','2D tracks for','query points'])
    text(252,20,'Our runs freeze the image encoder and alternating-attention backbone.',9)
    text(252,6,'Only the selected head(s) are trained. Tracking is unused.',9)
    return d


def main():
    snapshot_path=ROOT/'output/advisor-results-snapshot.json'
    previous=json.loads(snapshot_path.read_text()) if snapshot_path.exists() else None
    data=previous['report'] if previous else read('runs/geometry-suite/report-data.json')
    job=previous['queue'] if previous else read('runs/geometry-suite/job.json')
    human=read('runs/opensketch-baseline-v1/results.json')
    timestamp=previous['captured_at'] if previous else datetime.now(ZoneInfo('America/New_York')).strftime('%B %d, %Y, %I:%M %p %Z')
    progress={}
    for p in sorted((ROOT/'runs/geometry-suite').glob('e*/**/progress.json')):
        j=json.loads(p.read_text())
        if j.get('status')!='complete':progress[p.parent.parent.name]=j
    snapshot=previous or {'captured_at':timestamp,'report':data,'queue':job,'active_progress':progress,
              'source_sha256':hashlib.sha256((ROOT/'runs/geometry-suite/report-data.json').read_bytes()).hexdigest()}
    dest=ROOT/'output/pdf/vggt-advisor-progress-tables.pdf'
    canny=read('output/figures/canny-examples/manifest.json')
    snapshot['canny_examples']=canny
    snapshot_path.write_text(json.dumps(snapshot,indent=2))
    styles=getSampleStyleSheet()
    styles['Title'].fontName='Helvetica-Bold';styles['Title'].fontSize=22;styles['Title'].leading=26;styles['Title'].textColor=BLUE
    styles['Heading1'].fontSize=17;styles['Heading1'].leading=21;styles['Heading1'].textColor=BLUE
    styles['Heading2'].fontSize=11;styles['Heading2'].leading=15;styles['Heading2'].textColor=BLUE
    styles['BodyText'].fontSize=9;styles['BodyText'].leading=13;styles['BodyText'].spaceAfter=8
    styles.add(ParagraphStyle(name='Note',fontName='Helvetica',fontSize=8,leading=11,textColor=INK,spaceAfter=7))
    styles.add(ParagraphStyle(name='Cell',fontName='Helvetica',fontSize=8,leading=10,textColor=INK))
    story=[]
    def p(s,style='BodyText'):story.append(Paragraph(escape(str(s)),styles[style]))
    def title(s):p(s,'Heading1')
    def table(rows,widths):
        cells=[[Paragraph(escape(str(v)),styles['Cell']) for v in row] for row in rows]
        t=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),LIGHT),('VALIGN',(0,0),(-1,-1),'TOP'),
            ('LINEBELOW',(0,0),(-1,0),.7,BLUE),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f7f9fa')]),
            ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
        story.append(t);story.append(Spacer(1,9))
    def page():story.append(PageBreak())
    def source(label,url):story.append(Paragraph(f'<link href="{url}" color="#155b70">{escape(label)}</link>',styles['Note']))

    p('VGGT on sketches','Title');p('Progress tables, architecture and inputs | Advisor meeting','Heading2')
    p(timestamp,'Note')
    p('We observe a clear gap between RGB and synthetic sketches. Head-only adaptation improves some depth-ordering scores, but surface normals and multi-view consistency do not improve together. Camera interventions identify a large source of cross-view failure; learned camera adaptation is still in progress.')
    table([['What was run','Scope'],['Initial pretrained benchmark','250 G-Objaverse objects; RGB/sketch x 1, 2, 3, 4 views'],
           ['Matched results in this report','Same 210 evaluation objects for all synthetic comparisons'],
           ['Fine-tuning data','500 or 1,000 distinct training objects; nested sets'],
           ['Validation / evaluation','20 / 210 objects; no object identity overlap with training'],
           ['Human transfer','105 OpenSketch drawing pairs; 12 object designs'],
           ['Optimization','AdamW; LR 1e-5; weight decay 0.01; batch 1; five epochs; fixed final checkpoint'],
           ['Inputs / compute','518 x 518; PyTorch float32; local Apple MPS; one seed'],
           ['Updated parameters','Selected output head(s) only; backbone frozen']],[150,354])
    p('Ten-experiment status','Heading2')
    rows=[['ID','Experiment','Training objects','Status']]
    labels={'e01':'RGB vs sketch','e02':'One through four views','e03':'Reference-camera interventions','e04':'Depth / point / camera agreement',
            'e05':'Depth head','e06':'Depth head','e07':'Point head','e08':'Both dense heads','e09':'Camera head, two views','e10':'Both heads + consistency'}
    for e in data['plan']['experiments']:
        status='Complete' if e['kind']=='diagnostic' else data['arms'][e['id']]['status'].capitalize()
        if e['id']=='e09' and job.get('stage','').startswith('e09'):status='Running; no final results'
        if e['id']=='e10' and status=='Pending':status='Queued; no results'
        rows.append([e['id'].upper(),labels[e['id']],e.get('training_objects','--'),status])
    table(rows,[37,222,80,165])
    p('AI-generated experimental record. Results are exploratory and are not a student-authored course submission. All completed runs start independently from the same pretrained checkpoint. The 1,000 objects are training objects, not the initial baseline sample.','Note')

    page();title('1 | Pretrained RGB and sketch baselines')
    p('All rows use the same 210 evaluation objects. Metrics are equal-object means; min/max refer to object-level AbsRel, not individual pixels. Higher ordering accuracy is better; lower AbsRel and normal error are better. Depth is reference-median-scale aligned.')
    for head in ('depth','point'):
        p('Depth-head outputs' if head=='depth' else 'Independent point-head outputs','Heading2')
        rows=[['Input','Views','AbsRel (%)','AbsRel min / max (%)','Order (%)','Normal error (deg)']]
        for mode in ('rgb','sketch'):
            for v in (1,2,3,4):
                b=data['baseline'][f'{mode}/{head}/{v}view']
                assert b['failures']==0
                rows.append([mode.upper() if mode=='rgb' else 'Sketch',v,num(b['absrel']['mean']),f"{b['absrel']['min']:.2f} / {b['absrel']['max']:.2f}",num(b['ordering_accuracy']['mean']),num(b['normal_mean_deg']['mean'])])
        table(rows,[53,39,74,146,83,109])
    p('For the point head, depth ordering uses first-camera Z and normals come from predicted XYZ. Depth-head normals use reference intrinsics, isolating shape from camera estimation. Synthetic sketches are Canny edges from RGB, not human drawings.','Note')

    page();title('2 | Fine-tuning: one- and two-view outputs')
    p('All rows below use synthetic sketches. Both heads are reported even when one is frozen. D = depth head; P = point head. Updated heads are marked *, and unmarked heads remain pretrained. All four completed training conditions have passed frozen-weight checks.')
    for views in (1,2):
        p(f'{views}-view evaluation','Heading2')
        rows=[['Training condition','Head','Train objects','AbsRel (%)','Order (%)','Normal error (deg)']]
        for head in ('depth','point'):
            b=data['baseline'][f'sketch/{head}/{views}view']
            rows.append(['Pretrained',head[0].upper(),'--',num(b['absrel']['mean']),num(b['ordering_accuracy']['mean']),num(b['normal_mean_deg']['mean'])])
        for eid in ('e05','e06','e07','e08'):
            a=data['arms'][eid]
            if a['status']!='complete':continue
            for head in ('depth','point'):
                b=a['shape'][f'{head}/{views}view'];assert b['failures']==0
                changed=(head=='depth' and eid in ('e05','e06','e08')) or (head=='point' and eid in ('e07','e08'))
                rows.append([eid.upper()+' '+labels[eid],head[0].upper()+('*' if changed else ''),1000 if eid=='e06' else 500,
                             num(b['absrel']['mean']),num(b['ordering_accuracy']['mean']),num(b['normal_mean_deg']['mean'])])
        table(rows,[148,38,64,74,76,104])
    p('Example: E06 improves one-view ordering from 74.61% to 78.19%, but normal error increases from 27.58 to 29.60 degrees. E08 does not clearly outperform depth-only adaptation. These results do not establish an overall reconstruction improvement. Camera-only and consistency-loss outcomes are not yet available.','Note')

    page();title('3 | Paired changes and geometric consistency')
    p('Changes below are adapted minus pretrained on matched objects. Intervals are 95% paired object-bootstrap intervals (2,000 resamples), exploratory and uncorrected for multiple testing. Positive ordering changes help; positive normal-error changes hurt.')
    rows=[['Run / updated head','Order change (pp), 95% CI','Normal change (deg), 95% CI']]
    for eid,heads in [('e05',['depth']),('e06',['depth']),('e07',['point']),('e08',['depth','point'])]:
        a=data['arms'][eid]
        if a['status']!='complete':continue
        for h in heads:rows.append([eid.upper()+' / '+h,interval(a['paired'][f'{h}/1view/ordering_accuracy']),interval(a['paired'][f'{h}/1view/normal_mean_deg'])])
    table(rows,[108,198,198])
    p('Camera interventions on pretrained VGGT','Heading2')
    rows=[['Input / views','Predicted cameras','Reference intrinsics','Reference pose','Reference both']]
    for key,g in data['diagnostics'].items():
        rows.append([key]+[num(g[v]['median_pixel_error']['mean']) for v in ('native','reference_intrinsics','reference_pose','reference_cameras')])
    table(rows,[108,99,99,99,99])
    p('Units: mean of per-object median cross-view errors in 518-resolution pixels. Source A geometry is projected into target B. Reference cameras are an oracle intervention; the columns are not an additive decomposition. These results implicate camera estimation but do not prove that sketch poses are always recoverable.','Note')
    p('Effect of fine-tuning on two-view consistency','Heading2')
    g=data['diagnostics']['sketch/2view']
    rows=[['Sketch model','Depth cross-view (px)','Point cross-view (px)','Point-camera self projection (px)'],
          ['Pretrained',num(g['native']['median_pixel_error']['mean']),num(g['point_native']['median_pixel_error']['mean']),num(g['point_camera_same_view']['median_pixel_error']['mean'])]]
    for eid in ('e05','e06','e07','e08'):
        a=data['arms'][eid]
        if a['status']=='complete':rows.append([eid.upper()+' '+labels[eid]]+[num(a['reprojection'][k]['mean']) for k in ('native','point_native','point_camera_same_view')])
    table(rows,[150,111,111,132])
    p('Depth-head adaptation leaves the roughly 64-pixel native projection error almost unchanged. Point-head adaptation increases disagreement with the camera: self-projection error rises from 1.85 to 10.89 pixels in E07. This motivates the camera-head and explicit-consistency experiments.','Note')

    page();title('4 | Transfer to human-drawn OpenSketch')
    p('105 paired drawings, 12 object designs. Score first-view landmark depth ordering with either one or two drawings as input. Average drawings within each design, then average the 12 designs equally. Changes are relative to pretrained; intervals resample object designs (10,000 draws).')
    for head in ('depth','point'):
        p(head.capitalize()+' head','Heading2')
        rows=[['Training condition','1 view accuracy (%)','2 views accuracy (%)','1 view change (pp), 95% CI','2 views change (pp), 95% CI']]
        rows.append(['Pretrained',num(human['groups'][f'{head}/1view']['object_macro_accuracy']*100),num(human['groups'][f'{head}/2view']['object_macro_accuracy']*100),'Reference','Reference'])
        for eid in ('e05','e06','e07','e08'):
            a=data['arms'][eid]
            if not a.get('human_complete'):continue
            h1=a['human'][f'{head}/1view'];h2=a['human'][f'{head}/2view']
            def ci(h):return f"{h['change_pp']:+.2f} [{h['ci95'][0]:+.2f}, {h['ci95'][1]:+.2f}]"
            rows.append([eid.upper()+' '+labels[eid],num(h1['accuracy']),num(h2['accuracy']),ci(h1),ci(h2)])
        table(rows,[115,68,68,126,127])
    p('Observed improvements are small and their intervals include zero for every updated head shown. No reliable human-sketch transfer improvement is established by this pilot. Exactly zero changes for frozen heads are expected and are not evidence from an independent adaptation experiment.')
    p('OpenSketch labels come from sparse landmarks and fitted cameras. They can include occluded design points or construction lines, and are not exact dense visible-surface depth. Human and synthetic ordering percentages represent different tasks.','Note')
    source('OpenSketch camera and landmark annotations','https://repo-sam.inria.fr/d3/OpenSketch/Data/registration/downloads.html')

    page();title('5 | What is the VGGT architecture?')
    p('VGGT means Visual Geometry Grounded Transformer. It is a feed-forward model that predicts scene geometry from one or multiple images. It predicts camera parameters as outputs, so known intrinsics or calibrated input poses are not required for ordinary inference. [1, 2]')
    story.append(architecture());story.append(Spacer(1,10))
    table([['Component','Role'],['Image encoder','DINOv2 ViT-L/14 converts image patches into visual tokens. At 518 x 518, each image has 37 x 37 = 1,369 patch tokens, plus one camera and four register tokens in the aggregator.'],
           ['Alternating attention','24 blocks, each with one within-frame and one global self-attention layer. Global attention shares information across all input views; a single image has no cross-view evidence.'],
           ['Camera head','Uses camera tokens and iterative refinement to predict 3 translation values, a 4-value rotation quaternion, and 2 fields of view. These decode to extrinsics and intrinsics.'],
           ['Dense DPT heads','Separate decoders predict depth + confidence and XYZ point maps + confidence. Points share a coordinate frame anchored at the first camera.'],
           ['Tracking head','Given query image points, predicts corresponding 2D positions and visibility across views. It is not used in our experiments.']],[105,399])
    p('Why this matters here: depth, points and cameras share backbone features, but their separate heads do not enforce exact geometric agreement. Improving one head with the backbone and other heads frozen can improve its supervised score while worsening consistency. A one-image prediction remains learned inference, not a measurement of absolute metric scale.','Note')
    source('[1] VGGT project and architecture overview','https://vgg-t.github.io/')
    source('[2] Official implementation: models and heads','https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt')

    page();title('6 | Training objectives and interpretation')
    table([['Condition','Objective used'],['Depth head','Absolute depth regression + confidence-weighted regression (c |error| - 0.2 log c) + multiscale depth-gradient loss. Regression terms use 98th-percentile outlier filtering.'],
           ['Point head','Euclidean XYZ regression + confidence-weighted regression + multiscale normal loss (1 - cosine similarity).'],
           ['Joint heads','Sum of depth and point objectives, each weighted 1. No direct depth/point agreement term in E08.'],
           ['Camera head','Upstream L1 camera objective: translation + quaternion rotation + 0.5 x field-of-view error, weighted across refinement iterations.'],
           ['Joint + consistency','Depth and point objectives plus mean foreground L2 distance between predicted XYZ and predicted depth unprojected with reference intrinsics. Consistency weight = 1. Results pending.']],[117,387])
    p('Ground-truth points are expressed relative to the first camera. Depth, points and camera translation share a normalization based on the mean foreground point distance. Reference cameras are supervision during training; inference receives images. Ordering accuracy and cross-view pixel error are evaluation metrics, not direct losses in the completed runs.')
    p('What we can claim','Heading2')
    p('There is a measurable RGB-to-sketch geometry gap. Head-only fine-tuning improves depth ordering on synthetic sketches, with a simultaneous normal-quality tradeoff. Camera interventions and point-camera disagreement identify concrete mechanisms to investigate. We have not yet demonstrated consistently better 3D reconstruction or reliable transfer to human sketches.')
    p('Limits of the evidence','Heading2')
    p('The synthetic inputs are RGB-derived Canny edges from selected Daily-Used objects. The evaluation set has already been inspected, and the camera-training arm was selected after viewing its diagnostic failures. The 500-object set is nested within the 1,000-object set; five epochs give 2,500 versus 5,000 updates, so sample size and training budget are coupled. There is one seed and no multiple-testing correction.')
    p('Reported depth errors use reference-median scale alignment; they do not measure unaided metric scale recovery. Other saved evaluations include known-distance calibration in G-Objaverse rendering units, which are not verified meters. Symmetry and missing appearance cues can make camera poses ambiguous. Projection evaluation uses reference visibility; invalid predictions are penalized rather than dropped.')
    p('Provenance','Heading2')
    p('Results: runs/geometry-suite/report-data.json (generated '+data['generated_at']+'). This document freezes those values; unfinished experiments are not estimated. Snapshot: output/advisor-results-snapshot.json. Model: VGGT-1B, pinned source a288dd0f14786c93483e45524328726ab7b1b4ce. Run configurations, selected checkpoints, object/asset hashes, W&B offline logs and frozen-weight checks are saved with each experiment.','Note')
    source('VGGT paper (CVPR 2025)','https://arxiv.org/abs/2503.11651')
    source('G-Objaverse dataset documentation','https://huggingface.co/datasets/3DAIGC/gobjaverse/blob/main/README.md')
    for group in range(3):
        page();title(f'7 | Canny-generated sketches ({group+1}/3)')
        p('Left: the RGB rendering after preprocessing. Right: the exact Canny image produced by the data loader and supplied to VGGT. These are synthetic edge drawings, not hand-drawn sketches.')
        if group==0:
            p('Recipe: composite on white; resize to 518 x 518; grayscale; Gaussian blur (3 x 3); Canny thresholds 70 / 140; invert to black edges on white. The grayscale edge map is repeated into three input channels.','Note')
        else:
            p('Canny preserves strong intensity boundaries but can retain texture and wireframe lines or discard low-contrast detail. Reference depth and normals do not enter edge generation.','Note')
        for sample in canny['samples'][group*2:(group+1)*2]:
            p(f"Object {sample['object_id']} | view {sample['view_id']} | training epoch 1",'Note')
            cells=[[Paragraph('RGB rendering',styles['Cell']),Paragraph('Canny input to VGGT',styles['Cell'])],
                   [Image(str(ROOT/sample['rgb']),width=210,height=210),Image(str(ROOT/sample['canny']),width=210,height=210)]]
            t=Table(cells,colWidths=[252,252],hAlign='LEFT')
            t.setStyle(TableStyle([('ALIGN',(0,0),(-1,-1),'CENTER'),('VALIGN',(0,0),(-1,-1),'MIDDLE'),
                                  ('BACKGROUND',(0,0),(-1,0),LIGHT),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)]))
            story.append(t);story.append(Spacer(1,6))
        p('Six objects sampled from the 500-object training set with seed 429, without consulting model errors. The actual single view selected in training epoch 1 is shown for each. Native 518 x 518 images are scaled only for page display.','Note')
    def footer(c,doc):
        c.setFont('Helvetica',8);c.setFillColor(colors.HexColor('#64727a'));c.drawString(48,25,'VGGT sketch geometry | exploratory results | '+timestamp);c.drawRightString(564,25,str(doc.page))
    SimpleDocTemplate(str(dest),pagesize=(612,792),leftMargin=54,rightMargin=54,topMargin=36,bottomMargin=42,title='VGGT sketch geometry: progress tables and architecture').build(story,onFirstPage=footer,onLaterPages=footer)
    print(dest)


if __name__=='__main__':main()
