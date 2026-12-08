"""Measure an optimistic zero-latency perfect-mask refresh on native-resolution DIS."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from corrector.data import DEV_VIDEOS
from corrector.train import mask_iou


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--intervals',nargs='+',type=int,default=[2,5,10,20])
    args=p.parse_args()
    if not args.intervals or any(x<1 for x in args.intervals) or len(set(args.intervals)) != len(args.intervals):
        p.error('intervals must be distinct positive integers')
    args.out.mkdir(parents=True,exist_ok=False); cv2.setNumThreads(1)
    rows=[]; video_results=[]
    for video in DEV_VIDEOS:
        frames=sorted((args.root/'JPEGImages/480p'/video).glob('*.jpg')); masks=sorted((args.root/'Annotations/480p'/video).glob('*.png'))
        if len(frames)<2 or [f.stem for f in frames] != [f.stem for f in masks]: raise ValueError(f'{video}: frame mismatch')
        first=np.asarray(Image.open(masks[0])); obj=next(int(i) for i in np.unique(first) if 0<int(i)<255)
        initial=(first==obj).astype(np.float32); states={n:initial.copy() for n in [0,*args.intervals]}
        gray_prev=cv2.cvtColor(np.asarray(Image.open(frames[0]).convert('RGB')),cv2.COLOR_RGB2GRAY)
        h,w=initial.shape; x,y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
        estimator=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST); scores={n:[] for n in states}
        for i in range(1,len(frames)):
            rgb=np.asarray(Image.open(frames[i]).convert('RGB')); target=np.asarray(Image.open(masks[i])); gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            flow=estimator.calc(gray,gray_prev,None); gt=target==obj; valid=target!=255
            for n in states:
                states[n]=cv2.remap(states[n],x+flow[...,0],y+flow[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
                refresh=n>0 and i%n==0
                if refresh: states[n]=gt.astype(np.float32)
                score=mask_iou(states[n]>=.5,gt,valid); scores[n].append(score)
                rows.append({'video':video,'object':obj,'frame':i,'interval':n,'refreshed':refresh,'iou':score})
            gray_prev=gray
        result={'video':video,'object':obj,'frames':len(frames)-1,'mean_iou':{str(n):float(np.mean(s)) for n,s in scores.items()}}
        video_results.append(result); print(video,result['mean_iou'],flush=True)
    with (args.out/'per_frame.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    report={'note':'Offline optimistic oracle: exact GT mask instantly replaces prediction at refresh frames; no SAM, actual model, cost or realtime latency; 0 means no refresh; GT frame-0 initialized; one object/video.',
            'mean_video_iou':{str(n):float(np.mean([v['mean_iou'][str(n)] for v in video_results])) for n in [0,*args.intervals]},'videos':video_results}
    (args.out/'summary.json').write_text(json.dumps(report,indent=2)); print('mean',report['mean_video_iou'],flush=True)


if __name__=='__main__': main()
