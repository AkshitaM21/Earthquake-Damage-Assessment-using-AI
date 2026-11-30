"""SIFT/RANSAC alignment triage only. Never warp images or repair annotations."""
import argparse
import csv
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from xbdprep.core import read_rgb, read_json, sha256, new_output, write_json


def diagnose(pre, post):
    cv2.setRNGSeed(2026)
    cv2.setNumThreads(1)
    sift=cv2.SIFT_create(nfeatures=5000)
    k1,d1=sift.detectAndCompute(cv2.cvtColor(pre,cv2.COLOR_RGB2GRAY),None)
    k2,d2=sift.detectAndCompute(cv2.cvtColor(post,cv2.COLOR_RGB2GRAY),None)
    if d1 is None or d2 is None:
        return {'status':'inconclusive','reason':'no descriptors'}, []
    def match(a,b):
        groups=cv2.BFMatcher(cv2.NORM_L2).knnMatch(a,b,k=2)
        return {m.queryIdx:m.trainIdx for g in groups if len(g)==2 for m,n in [g] if m.distance<.75*n.distance}
    forward,backward=match(d1,d2),match(d2,d1)
    pairs=[(a,b) for a,b in forward.items() if backward.get(b)==a]
    base={'mutual_matches':len(pairs)}
    if len(pairs)<20:
        return {**base,'status':'inconclusive','reason':'few mutual matches'},[]
    source=np.float32([k1[a].pt for a,b in pairs]); target=np.float32([k2[b].pt for a,b in pairs])
    matrix,mask=cv2.estimateAffine2D(source,target,method=cv2.RANSAC,ransacReprojThreshold=3,maxIters=5000,confidence=.99)
    if matrix is None or mask is None:
        return {**base,'status':'inconclusive','reason':'no affine consensus'},[]
    keep=mask.ravel().astype(bool)
    a,b=source[keep],target[keep]
    extent=np.ptp(a,axis=0)/[pre.shape[1],pre.shape[0]]
    cells={(min(3,int(x/pre.shape[1]*4)),min(3,int(y/pre.shape[0]*4))) for x,y in a}
    displacement=np.linalg.norm(b-a,axis=1)
    residual=np.linalg.norm(a@matrix[:,:2].T+matrix[:,2]-b,axis=1)
    supported=len(a)>=30 and keep.mean()>=.4 and min(extent)>=.5 and len(cells)>=6
    result={**base,'status':'distributed_correspondences' if supported else 'inconclusive',
            'reason':'human landmark review still required' if supported else 'insufficient count, consensus or spatial coverage',
            'inliers':len(a),'inlier_fraction':float(keep.mean()),'occupied_4x4_cells':len(cells),
            'extent_fraction_xy':extent.tolist(),'median_displacement_px':float(np.median(displacement)),
            'median_affine_residual_px':float(np.median(residual)),'affine_pre_to_post':matrix.tolist()}
    # Evenly spaced entries for a readable inspection sheet, never approval evidence alone.
    shown=np.linspace(0,len(a)-1,min(12,len(a)),dtype=int)
    return result,[(a[i].tolist(),b[i].tolist()) for i in shown]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',type=Path,default=Path('data/raw/xbd_pilot_v1'))
    parser.add_argument('--out',type=Path,default=Path('outputs/alignment_audit_v1'))
    args=parser.parse_args()
    root=args.pilot.resolve(); log=read_json(root/'extraction.json')
    for rec in log['extracted']:
        path=(root/rec['path']).resolve()
        if root not in path.parents or sha256(path)!=rec['sha256']: raise ValueError('Source mismatch')
    out=new_output(args.out,root);results={}
    for pair in log['pairs']:
        if Path(pair).name!=pair or any(c in pair for c in '/\\:'):raise ValueError('Invalid pair')
        pre=read_rgb(root/f'geotiffs/tier1/images/{pair}_pre_disaster.tif')
        post=read_rgb(root/f'geotiffs/tier1/images/{pair}_post_disaster.tif')
        result,points=diagnose(pre,post);results[pair]=result
        if points:
            sheet=Image.new('RGB',(2048,1064),'white');sheet.paste(Image.fromarray(pre),(0,40));sheet.paste(Image.fromarray(post),(1024,40))
            draw=ImageDraw.Draw(sheet);draw.text((5,5),pair+' | PRE / POST | numbered SIFT candidate matches; NOT verified landmarks',fill='black')
            for n,(a,b) in enumerate(points,1):
                for offset,point in [(0,a),(1024,b)]:
                    x,y=point[0]+offset,point[1]+40
                    draw.ellipse((x-5,y-5,x+5,y+5),outline='yellow',width=2)
                    draw.text((x+7,y),str(n),fill='yellow',stroke_width=1,stroke_fill='black')
            sheet.save(out/f'{pair}.jpg',quality=90)
        print(pair+': '+result['status'],flush=True)
    write_json(out/'diagnostics.json',results)
    write_json(out/'run.json',{'status':'complete','script_sha256':sha256(__file__),'opencv':cv2.__version__,
       'policy':'Mutual SIFT .75 ratio; affine RANSAC 3px; distributed support >=30 inliers, >=.4 consensus, >=.5 extent on both axes, >=6 of 16 cells. Triage heuristics, not registration acceptance.',
       'source_log_sha256':sha256(root/'extraction.json'),'warps_applied':0})


if __name__=='__main__':main()
