"""Local functional training prototype; uses existing square-letterbox sequence dataset."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from corrector.data import split_videos
from corrector.feature_propagator import FeaturePropagator
from corrector.model import segmentation_loss
from corrector.sequences import NativeSequenceSamples, SequenceSamples


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=5); p.add_argument('--size',type=int,default=256)
    p.add_argument('--sequence-length',type=int,default=3); p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--device',default='cpu'); p.add_argument('--workers',type=int,default=0)
    p.add_argument('--native',action='store_true',help='Keep native DAVIS frame dimensions; requires batch size 1')
    p.add_argument('--seed',type=int,default=42); args=p.parse_args()
    if min(args.steps,args.sequence_length,args.batch_size)<1 or args.size<32 or args.size%4:
        p.error('positive steps, sequence length, batch size and size divisible by 4 required')
    if args.native and args.batch_size != 1: p.error('native frame dimensions require batch-size 1')
    args.out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(args.seed)
    train_videos,dev_videos=split_videos(args.root)
    dataset=(NativeSequenceSamples(args.root,train_videos,length=args.sequence_length) if args.native else
             SequenceSamples(args.root,train_videos,args.size,mode='recursive',length=args.sequence_length))
    loader=DataLoader(dataset,batch_size=args.batch_size,num_workers=args.workers,shuffle=True,
                      generator=torch.Generator().manual_seed(args.seed))
    device=torch.device(args.device); model=FeaturePropagator().to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=3e-4)
    print(f'Training examples {len(dataset)}, parameters {sum(p.numel() for p in model.parameters())}; resolution {"native" if args.native else args.size}',flush=True)
    batches=iter(loader)
    for step in range(1,args.steps+1):
        try: batch=next(batches)
        except StopIteration: batches=iter(loader); batch=next(batches)
        rgb,flow,target,valid,padding,state,initial_rgb=(batch[k].to(device) for k in ('rgb','flow','target','valid','padding','initial','initial_rgb'))
        # Initial frame is known to be within the same video; padding rectangle is unchanged.
        feature,prototypes=model.initialize(initial_rgb,state,padding[:,0])
        losses=[]; optimizer.zero_grad(set_to_none=True)
        for t in range(rgb.shape[1]):
            logits,feature=model(rgb[:,t],state,feature,prototypes,flow[:,t])
            losses.append(segmentation_loss(logits,target[:,t],valid[:,t]))
            state=logits.sigmoid()*padding[:,t]
            feature=feature*torch.nn.functional.avg_pool2d(padding[:,t],model.stride,model.stride)
        loss=torch.stack(losses).mean(); loss.backward(); optimizer.step()
        print(f'step {step}/{args.steps} loss {loss.item():.4f}',flush=True)
    config={'size':args.size,'steps':args.steps,'sequence_length':args.sequence_length,'train_videos':train_videos,'dev_videos':dev_videos,
            'native':args.native, 'note':'Prototype only; no validation, SAM initialization or production timing.'}
    torch.save({'model':model.state_dict(),'config':config},args.out/'prototype.pt')
    (args.out/'config.json').write_text(json.dumps(config,indent=2))


if __name__=='__main__': main()
