"""Compare native-resolution recursive feature propagation with matched soft DIS."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from corrector.data import DEV_VIDEOS
from corrector.feature_propagator import FeaturePropagator
from corrector.train import mask_iou


@torch.inference_mode()
def evaluate(root, checkpoint_path, out, device_name='cpu'):
    out.mkdir(parents=True,exist_ok=False); cv2.setNumThreads(1)
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    config=checkpoint['config']
    device=torch.device(device_name); model=FeaturePropagator(channels=config.get('channels',16),stride=config.get('stride',4),carry_features=config.get('carry_features',True)).to(device).eval(); model.load_state_dict(checkpoint['model'])
    def rgb_tensor(frame): return torch.from_numpy(frame.copy()).permute(2,0,1)[None].to(device).float()/255
    videos=[]; rows=[]
    for video in DEV_VIDEOS:
        frames=sorted((root/'JPEGImages/480p'/video).glob('*.jpg')); masks=sorted((root/'Annotations/480p'/video).glob('*.png'))
        if len(frames)<2 or [f.stem for f in frames] != [f.stem for f in masks]: raise ValueError(f'{video}: frame mismatch')
        first=np.asarray(Image.open(frames[0]).convert('RGB')); labels=np.asarray(Image.open(masks[0]))
        obj=next(int(i) for i in np.unique(labels) if 0<int(i)<255); init=(labels==obj).astype(np.float32)
        mask=torch.from_numpy(init)[None,None].to(device); state,prototypes=model.initialize(rgb_tensor(first),mask)
        raw=init.copy(); prev=cv2.cvtColor(first,cv2.COLOR_RGB2GRAY); h,w=init.shape
        x,y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32)); dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        scores=[]
        for i in range(1,len(frames)):
            current=np.asarray(Image.open(frames[i]).convert('RGB')); label=np.asarray(Image.open(masks[i])); gray=cv2.cvtColor(current,cv2.COLOR_RGB2GRAY)
            flow=dis.calc(gray,prev,None); raw=cv2.remap(raw,x+flow[...,0],y+flow[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            logits,state=model(rgb_tensor(current),mask,state,prototypes,torch.from_numpy(flow.copy())[None].to(device))
            mask=logits.sigmoid(); pred=mask[0,0].cpu().numpy()>=.5; valid=label!=255; gt=label==obj
            scores.append({'video':video,'object':obj,'frame':i,'feature_iou':mask_iou(pred,gt,valid),'soft_dis_iou':mask_iou(raw>=.5,gt,valid)});prev=gray
        rows.extend(scores); videos.append({'video':video,'object':obj,'frames':len(scores),'feature_iou':float(np.mean([r['feature_iou'] for r in scores])), 'soft_dis_iou':float(np.mean([r['soft_dis_iou'] for r in scores]))})
        print(f"{video}: feature {videos[-1]['feature_iou']:.3f}, soft DIS {videos[-1]['soft_dis_iou']:.3f}",flush=True)
    with (out/'per_frame.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    report={'note':'GT frame-0 initialization; native original resolution; offline; one first-frame object per dev video; no SAM or latency.', 'checkpoint':str(checkpoint_path),'checkpoint_config':checkpoint['config'],'videos':videos,
            'mean_feature_iou':float(np.mean([v['feature_iou'] for v in videos])),'mean_soft_dis_iou':float(np.mean([v['soft_dis_iou'] for v in videos]))}
    (out/'summary.json').write_text(json.dumps(report,indent=2)); print(f"mean: feature {report['mean_feature_iou']:.3f}, soft DIS {report['mean_soft_dis_iou']:.3f}",flush=True)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True); p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--device',default='cpu')
    args=p.parse_args(); evaluate(args.root,args.checkpoint,args.out,args.device)


if __name__=='__main__': main()
