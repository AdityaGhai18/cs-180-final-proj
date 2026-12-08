import unittest
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from corrector.feature_propagator import FeaturePropagator
from corrector.data import DEV_VIDEOS
from corrector.train_feature_pilot import train_pilot


class FeaturePropagatorTest(unittest.TestCase):
    def test_recursive_shapes_and_gradients(self):
        torch.manual_seed(2)
        model=FeaturePropagator(channels=4, stride=4)
        rgb=torch.rand(1,3,32,48); mask=torch.zeros(1,1,32,48); mask[:,:,8:24,10:30]=1
        flow=torch.zeros(1,32,48,2)
        state,proto=model.initialize(rgb,mask)
        self.assertEqual(tuple(state.shape),(1,4,8,12))
        logits,state=model(rgb,mask,state,proto,flow)
        logits2,state2=model(rgb,logits.sigmoid(),state,proto,flow)
        self.assertEqual(tuple(logits2.shape),(1,1,32,48))
        self.assertEqual(tuple(state2.shape),(1,4,8,12))
        (logits2.square().mean()+state2.square().mean()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_pilot_saves_native_evaluations_for_both_ablation_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'DAVIS'; lists=root/'ImageSets/2017'; lists.mkdir(parents=True)
            videos=[*DEV_VIDEOS,'fit-video']
            (lists/'train.txt').write_text('\n'.join(videos)); (lists/'val.txt').write_text('held-out\n')
            for video in videos:
                images=root/'JPEGImages/480p'/video; masks=root/'Annotations/480p'/video
                images.mkdir(parents=True); masks.mkdir(parents=True)
                for i in range(3):
                    image=np.zeros((32,40,3),np.uint8); image[8:24,8+i:24+i]=200
                    label=np.zeros((32,40),np.uint8); label[8:24,8+i:24+i]=1
                    Image.fromarray(image).save(images/f'{i:05}.jpg'); Image.fromarray(label).save(masks/f'{i:05}.png')
            for carry in (False, True):
                out=Path(tmp)/str(carry)
                train_pilot(root,out,carry_features=carry,channels=4,steps=1,eval_interval=1,
                            sequence_length=2,workers=0,device_name='cpu')
                self.assertTrue((out/'latest.pt').exists())
                self.assertTrue((out/'eval-000001/summary.json').exists())


if __name__ == '__main__': unittest.main()
