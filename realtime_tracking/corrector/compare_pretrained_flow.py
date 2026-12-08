"""Compare pretrained RAFT-small and DIS on matched oracle frame pairs."""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

from corrector.data import DEV_VIDEOS, letterbox
from corrector.train import mask_iou


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--size',type=int,default=384); p.add_argument('--pairs-per-video',type=int,default=5)
    p.add_argument('--device',default='mps'); args=p.parse_args()
    if args.size<128 or args.size%8 or args.pairs_per_video<1: p.error('size must be >=128 and divisible by 8; pairs must be positive')
    args.out.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(1)
    device=torch.device(args.device); weights=Raft_Small_Weights.DEFAULT
    model=raft_small(weights=weights,progress=True).to(device).eval(); rows=[]
    def sync():
        if device.type=='mps': torch.mps.synchronize()
        if device.type=='cuda': torch.cuda.synchronize()
    with torch.inference_mode():
        for video in DEV_VIDEOS:
            frames=sorted((args.root/'JPEGImages/480p'/video).glob('*.jpg')); masks=sorted((args.root/'Annotations/480p'/video).glob('*.png'))
            if len(frames)<2 or [f.stem for f in frames]!=[m.stem for m in masks]:raise ValueError(f'{video}: mismatch')
            first=np.asarray(Image.open(masks[0]));obj=next(int(x) for x in np.unique(first) if 0<int(x)<255)
            indices=np.unique(np.linspace(1,len(frames)-1,min(args.pairs_per_video,len(frames)-1),dtype=int))
            dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            for i in indices:
                previous=np.asarray(Image.open(frames[i-1]).convert('RGB'));current=np.asarray(Image.open(frames[i]).convert('RGB'))
                prev_label=np.asarray(Image.open(masks[i-1]));target=np.asarray(Image.open(masks[i]));h,w=target.shape
                prev,box=letterbox(previous,args.size);curr,_=letterbox(current,args.size);top,left,sh,sw=box
                x,y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
                prior=(prev_label==obj).astype(np.float32);valid=target!=255;gt=target==obj
                def score(flow):
                    flow=cv2.resize(flow[top:top+sh,left:left+sw],(w,h),interpolation=cv2.INTER_LINEAR)
                    flow[...,0]*=w/sw;flow[...,1]*=h/sh
                    pred=cv2.remap(prior,x+flow[...,0],y+flow[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>=.5
                    return mask_iou(pred,gt,valid)
                gray1=cv2.cvtColor(curr,cv2.COLOR_RGB2GRAY);gray2=cv2.cvtColor(prev,cv2.COLOR_RGB2GRAY)
                t0=time.perf_counter();flow_dis=dis.calc(gray1,gray2,None);dis_ms=(time.perf_counter()-t0)*1000
                sync();t0=time.perf_counter()
                a=torch.from_numpy(curr.copy()).permute(2,0,1)[None].to(device).float()/255
                b=torch.from_numpy(prev.copy()).permute(2,0,1)[None].to(device).float()/255
                a,b=weights.transforms()(a,b);flow_raft=model(a,b)[-1][0].permute(1,2,0).cpu().numpy();sync()
                raft_ms=(time.perf_counter()-t0)*1000
                row={'video':video,'object':obj,'frame':int(i),'dis_iou':score(flow_dis),'raft_iou':score(flow_raft),'dis_flow_ms':dis_ms,'raft_flow_and_transfer_ms':raft_ms}
                rows.append(row);print(video,int(i),'DIS',round(row['dis_iou'],3),'RAFT',round(row['raft_iou'],3),'RAFT ms',round(raft_ms,1),flush=True)
    with (args.out/'per_frame.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    by_video=[]
    for video in DEV_VIDEOS:
        selected=[r for r in rows if r['video']==video]
        by_video.append({'video':video,'pairs':len(selected),'dis_iou':float(np.mean([r['dis_iou'] for r in selected])), 'raft_iou':float(np.mean([r['raft_iou'] for r in selected]))})
    report={'note':'Sampled one-step oracle ground-truth previous mask; original mask and scoring, both flows estimated on same square letterbox; offline, no recursive tracker. RAFT timing includes transfer, DIS timing excludes preprocessing; cold starts included; do not interpret as production latency.',
            'size':args.size,'device':str(device),'weights':str(weights),'videos':by_video,
            'mean_video_dis_iou':float(np.mean([v['dis_iou'] for v in by_video])), 'mean_video_raft_iou':float(np.mean([v['raft_iou'] for v in by_video])),
            'median_dis_flow_ms':float(np.median([r['dis_flow_ms'] for r in rows])), 'median_raft_flow_and_transfer_ms':float(np.median([r['raft_flow_and_transfer_ms'] for r in rows]))}
    (args.out/'summary.json').write_text(json.dumps(report,indent=2));print('means',report['mean_video_dis_iou'],report['mean_video_raft_iou'],flush=True)


if __name__=='__main__':main()
