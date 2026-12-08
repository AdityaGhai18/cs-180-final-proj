"""Ablate a cheap frame-0 color cue on top of the trained small corrector."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from corrector.data import DEV_VIDEOS
from corrector.diagnose_checkpoints import load_models, predict, read_video, warp
from corrector.train import mask_iou


def histogram_cue(frame, mask, padding, bins=8):
    """Foreground versus non-neighbor background RGB likelihood, fixed at initialization."""
    idx = (frame.astype(np.int32) * bins // 256)
    idx = idx[..., 0] * bins * bins + idx[..., 1] * bins + idx[..., 2]
    foreground = mask > 0
    expanded = cv2.dilate(foreground.astype(np.uint8), np.ones((9,9), np.uint8)) > 0
    background = (padding > 0) & ~expanded
    if not foreground.any() or not background.any():
        return None
    def hist(selection):
        counts = np.bincount(idx[selection], minlength=bins**3).astype(np.float64) + 2
        return counts / counts.sum()
    return np.clip(np.log(hist(foreground) / hist(background)), -2, 2).astype(np.float32)


def cue_for_frame(table, frame, bins=8):
    idx = frame.astype(np.int32) * bins // 256
    return table[idx[...,0]*bins*bins + idx[...,1]*bins + idx[...,2]]


def adjust(pred, cue, strength):
    p = np.clip(pred, 0.01, 0.99)
    logit = np.log(p / (1-p)) + strength * cue
    return (1 / (1 + np.exp(-logit))).astype(np.float32)


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,required=True); parser.add_argument('--checkpoint',type=Path,required=True); parser.add_argument('--out',type=Path,required=True); parser.add_argument('--device',default='mps'); args=parser.parse_args()
    cv2.setNumThreads(1); device=torch.device(args.device)
    model=load_models({'small':args.checkpoint},device)['small']
    x,y=np.meshgrid(np.arange(256,dtype=np.float32),np.arange(256,dtype=np.float32))
    results=[]
    for video in DEV_VIDEOS:
        frames,labels,pads=read_video(args.root,video,256)
        obj=next(int(i) for i in np.unique(labels[0]) if 0<i<255)
        initial=(labels[0]==obj).astype(np.float32); table=histogram_cue(frames[0],initial,pads[0])
        if table is None: raise ValueError(f'Cannot form foreground/background appearance for {video}')
        strengths=(0.0,0.5,1.0)
        state={s:initial.copy() for s in strengths}; scores={s:[] for s in strengths}
        flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        prev=cv2.cvtColor(frames[0],cv2.COLOR_RGB2GRAY)
        for i in range(1,len(frames)):
            gray=cv2.cvtColor(frames[i],cv2.COLOR_RGB2GRAY); back=flow.calc(gray,prev,None)
            cue=cue_for_frame(table,frames[i]); valid=(pads[i]>0)&(labels[i]!=255); target=labels[i]==obj
            for s in strengths:
                prior=warp(state[s],back,x,y); pred=predict(model,frames[i],prior,device)
                state[s]=(pred if not s else adjust(pred,cue,s))*pads[i]
                scores[s].append(mask_iou(state[s]>=.5,target,valid))
            prev=gray
        print(video, {str(s):round(float(np.mean(v)),3) for s,v in scores.items()},flush=True)
        results.append({'video':video,'object':obj,'mean_iou':{str(s):float(np.mean(v)) for s,v in scores.items()},'per_frame':{str(s):v for s,v in scores.items()}})
    report={'note':'Exploratory fixed frame-0 RGB color histogram; GT-init dev; no training, no SAM, no latency benchmark; strengths selected as a small ablation on development data', 'videos':results,'mean_iou':{str(s):float(np.mean([v['mean_iou'][str(s)] for v in results])) for s in strengths}}
    args.out.write_text(json.dumps(report,indent=2))
    print('Mean:',report['mean_iou'],flush=True)


if __name__=='__main__': main()
