"""GT-initialized recursive soft DIS baseline at original frame resolution."""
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1); summary=[]; rows=[]
    for video in DEV_VIDEOS:
        frames=sorted((args.root/'JPEGImages/480p'/video).glob('*.jpg'))
        masks=sorted((args.root/'Annotations/480p'/video).glob('*.png'))
        if len(frames)<2 or [f.stem for f in frames] != [f.stem for f in masks]:
            raise ValueError(f'{video}: missing or mismatched frames')
        label=np.asarray(Image.open(masks[0])); obj=next(int(x) for x in np.unique(label) if 0<int(x)<255)
        state=(label==obj).astype(np.float32)
        previous=cv2.cvtColor(np.asarray(Image.open(frames[0]).convert('RGB')),cv2.COLOR_RGB2GRAY)
        h,w=state.shape; x,y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
        dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST); scores=[]
        for i in range(1,len(frames)):
            gray=cv2.cvtColor(np.asarray(Image.open(frames[i]).convert('RGB')),cv2.COLOR_RGB2GRAY)
            label=np.asarray(Image.open(masks[i])); flow=dis.calc(gray,previous,None)
            state=cv2.remap(state,x+flow[...,0],y+flow[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            score=mask_iou(state>=.5,label==obj,label!=255); scores.append(score)
            rows.append({'video':video,'object':obj,'frame':i,'iou':score}); previous=gray
        summary.append({'video':video,'object':obj,'frames':len(scores),'mean_iou':float(np.mean(scores))})
        print(f'{video}: recursive soft DIS IoU {np.mean(scores):.3f}',flush=True)
    with (args.out/'per_frame.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    report={'note':'GT frame-0 initialization; no future labels in state; single first-frame object; original resolution; offline; no model, SAM, or latency benchmark',
            'videos':summary,'mean_video_iou':float(np.mean([r['mean_iou'] for r in summary]))}
    (args.out/'summary.json').write_text(json.dumps(report,indent=2)); print('mean',report['mean_video_iou'],flush=True)


if __name__=='__main__': main()
