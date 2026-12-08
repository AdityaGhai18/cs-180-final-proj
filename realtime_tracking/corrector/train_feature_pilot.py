"""Native-resolution recurrent pilot with periodic saved checkpoints and dev evaluation."""
from __future__ import annotations
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from corrector.data import split_videos
from corrector.evaluate_feature import evaluate
from corrector.feature_propagator import FeaturePropagator
from corrector.model import segmentation_loss
from corrector.sequences import NativeSequenceSamples


def train_pilot(root: Path, out: Path, *, carry_features: bool, channels: int = 64,
                steps: int = 3000, eval_interval: int = 500, sequence_length: int = 4,
                seed: int = 42, lr: float = 0.0003, workers: int = 2, device_name: str = 'cuda', commit=None):
    if min(steps,eval_interval,sequence_length,channels)<1: raise ValueError('positive pilot parameters required')
    if device_name == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed); cv2.setNumThreads(1)
    train_videos,dev_videos=split_videos(root)
    config={'native':True,'size':'native','carry_features':carry_features,'channels':channels,'stride':4,
            'steps':steps,'eval_interval':eval_interval,'sequence_length':sequence_length,'seed':seed,'lr':lr,
            'batch_size':1,'workers':workers,'train_videos':train_videos,'dev_videos':dev_videos,
            'note':'GT-initialized sequences, DIS FAST at native resolution, no future GT as model input; fresh optimizer.'}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    if commit: commit()
    dataset=NativeSequenceSamples(root,train_videos,length=sequence_length)
    loader=DataLoader(dataset,batch_size=1,num_workers=workers,shuffle=True,generator=torch.Generator().manual_seed(seed))
    device=torch.device(device_name); model=FeaturePropagator(channels=channels,carry_features=carry_features).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr); batches=iter(loader); started=time.monotonic()
    print(f"Starting pilot carry_features={carry_features} parameters={sum(p.numel() for p in model.parameters())} sequences={len(dataset)}",flush=True)
    def checkpoint(path, step):
        torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'step':step,'config':config},path)
    for step in range(1,steps+1):
        try: batch=next(batches)
        except StopIteration: batches=iter(loader); batch=next(batches)
        rgb,flow,target,valid,padding,mask,initial=(batch[k].to(device) for k in ('rgb','flow','target','valid','padding','initial','initial_rgb'))
        optimizer.zero_grad(set_to_none=True); state,prototypes=model.initialize(initial,mask,padding[:,0]); losses=[]
        for t in range(sequence_length):
            logits,state=model(rgb[:,t],mask,state,prototypes,flow[:,t])
            losses.append(segmentation_loss(logits,target[:,t],valid[:,t]))
            mask=logits.sigmoid()*padding[:,t]
            state=state*F.avg_pool2d(padding[:,t],model.stride,model.stride)
        loss=torch.stack(losses).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
        if step==1 or step%10==0 or step==steps:
            print(f'step {step}/{steps} loss {loss.item():.4f} elapsed {time.monotonic()-started:.1f}s',flush=True)
        if step%100==0 or step==steps:
            checkpoint(out/'latest.pt',step)
            if commit: commit()
        if step%eval_interval==0 or step==steps:
            path=out/f'step-{step:06}.pt'; checkpoint(path,step)
            if commit: commit()
            print(f'Evaluating recursive development videos at step {step}',flush=True)
            optimizer.zero_grad(set_to_none=True)
            result=evaluate(root,path,out/f'eval-{step:06}',device_name)
            print(f"step {step} dev: feature={result['mean_feature_iou']:.3f} soft DIS={result['mean_soft_dis_iou']:.3f}",flush=True)
            if commit: commit()
    return {'step':steps,'elapsed_seconds':time.monotonic()-started}
