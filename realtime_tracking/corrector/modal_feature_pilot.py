"""Deploy once and spawn a durable cloud queue for native feature-state ablation."""
from pathlib import Path
import modal

app=modal.App('davis-feature-pilot')
image=(modal.Image.debian_slim(python_version='3.12')
       .pip_install('numpy>=2,<3','Pillow','opencv-python-headless==5.1.0.95','torch==2.6.0')
       .add_local_dir(Path(__file__).parent,remote_path='/root/corrector'))
data_volume=modal.Volume.from_name('davis-corrector-data',create_if_missing=False)
run_volume=modal.Volume.from_name('davis-corrector-runs',create_if_missing=False)


@app.function(image=image,gpu='T4',cpu=4,memory=8192,timeout=43200,
              volumes={'/data':data_volume,'/runs':run_volume})
def queue(queue_id: str):
    import json
    import sys
    import traceback
    from contextlib import redirect_stdout
    from datetime import datetime,timezone
    sys.path.insert(0,'/root')
    from corrector.train_feature_pilot import train_pilot
    root=Path('/runs')/queue_id; root.mkdir(exist_ok=False)
    jobs=[{'name':'feature-state','carry_features':True}, {'name':'no-feature-state','carry_features':False}]
    state={'queue_id':queue_id,'status':'running','jobs':jobs,'results':{},'channels':64,'steps_per_job':3000,
           'sequence_length':4,'eval_interval':500,'device':'T4'}
    def save(message):
        line=f'{datetime.now(timezone.utc).isoformat()} {message}'; print(line,flush=True)
        with (root/'queue.log').open('a') as f: f.write(line+'\n')
        (root/'manifest.json').write_text(json.dumps(state,indent=2)); run_volume.commit()
    class Tee:
        def __init__(self,live,saved): self.live,self.saved=live,saved
        def write(self,data): self.live.write(data); self.saved.write(data); self.saved.flush()
        def flush(self): self.live.flush(); self.saved.flush()
    save('Starting native-resolution pilot queue; jobs are independent')
    for job in jobs:
        name=job['name']; save(f'Starting {name}')
        try:
            with (root/f'{name}.log').open('a',buffering=1) as f, redirect_stdout(Tee(sys.stdout,f)):
                result=train_pilot(Path('/data/DAVIS'),root/name,carry_features=job['carry_features'],commit=run_volume.commit)
            state['results'][name]={'status':'complete',**result}; save(f'Completed {name}')
        except Exception:
            state['results'][name]={'status':'failed','traceback':traceback.format_exc()}; save(f'{name} failed; continuing to independent job')
    state['status']='complete' if all(v['status']=='complete' for v in state['results'].values()) else 'completed_with_failures'
    save('Queue finished'); return state
