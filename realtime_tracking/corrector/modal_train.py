"""Modal entry point for the first DIS correction smoke experiment.

Run `modal run realtime_tracking/corrector/modal_train.py`; data and checkpoint
volumes must already exist. This file never uploads data or starts jobs on import.
"""
from pathlib import Path
from uuid import uuid4

import modal

app = modal.App("davis-dis-corrector")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy>=2,<3", "Pillow", "opencv-python-headless==5.1.0.95", "torch==2.6.0")
         .add_local_dir(Path(__file__).parent, remote_path="/root/corrector"))
data_volume = modal.Volume.from_name("davis-corrector-data", create_if_missing=False)
run_volume = modal.Volume.from_name("davis-corrector-runs", create_if_missing=False)


@app.function(image=image, gpu="T4", cpu=4, memory=8192, timeout=14400,
              volumes={"/data": data_volume, "/runs": run_volume})
def run_training(steps: int, batch_size: int, run_id: str, stage: str, initial_run: str, sequence_length: int):
    import sys
    from pathlib import Path

    sys.path.insert(0, "/root")
    from corrector.train import train

    checkpoint = Path("/runs") / initial_run / "latest.pt" if initial_run else None
    result = train(Path("/data/DAVIS"), Path("/runs") / run_id, steps=steps,
                   batch_size=batch_size, workers=2, device_name="cuda", commit=run_volume.commit,
                   stage=stage, initial_checkpoint=checkpoint, sequence_length=sequence_length)
    return {"run_id": run_id, "single_step_dev": result["single_step_dev"],
            "recursive_dev_mean_iou": result["recursive_dev"]["mean_corrected_iou"]}


@app.function(image=image, gpu="T4", cpu=4, memory=8192, timeout=3600,
              volumes={"/data": data_volume, "/runs": run_volume})
def evaluate_run(source_run: str, evaluation_id: str):
    import sys
    from pathlib import Path

    sys.path.insert(0, "/root")
    from corrector.evaluate import evaluate_checkpoint

    result = evaluate_checkpoint(Path("/data/DAVIS"), Path("/runs") / source_run / "latest.pt",
                                 Path("/runs") / evaluation_id, device_name="cuda", commit=run_volume.commit)
    return {"evaluation_id": evaluation_id, "checkpoint_step": result["checkpoint_step"]}


@app.function(image=image, gpu="T4", cpu=4, memory=8192, timeout=28800,
              volumes={"/data": data_volume, "/runs": run_volume})
def overnight(queue_id: str):
    """One detached cloud function runs the predeclared queue without a local supervisor."""
    import json
    import sys
    import traceback
    from contextlib import redirect_stdout
    from datetime import datetime, timezone

    sys.path.insert(0, "/root")
    from corrector.train import train
    from corrector.evaluate import evaluate_checkpoint

    root, runs = Path("/data/DAVIS"), Path("/runs")
    queue = runs / queue_id
    queue.mkdir(exist_ok=False)
    class Tee:
        def __init__(self, live, saved):
            self.live, self.saved = live, saved
        def write(self, data):
            self.live.write(data)
            self.saved.write(data)
            self.saved.flush()
        def flush(self):
            self.live.flush()
            self.saved.flush()
    source = runs / "run-49433fd652e1" / "latest.pt"
    jobs = [
        {"name": "accumulated-long", "stage": "accumulated", "steps": 20000, "batch_size": 8, "lr": 0.0003},
        {"name": "mixed-recursive-3", "stage": "recursive", "steps": 20000, "batch_size": 4, "sequence_length": 3, "mixed_weight": 0.5, "lr": 0.0003},
        {"name": "mixed-recursive-5", "stage": "recursive", "steps": 15000, "batch_size": 4, "sequence_length": 5, "mixed_weight": 0.5, "lr": 0.0003},
    ]
    manifest = {"queue_id": queue_id, "source_checkpoint": str(source), "jobs": jobs,
                "evaluation_interval": 5000, "seed": 42, "status": "running", "results": {}}
    def save():
        (queue / "manifest.json").write_text(json.dumps(manifest, indent=2))
        run_volume.commit()
    def log(message):
        line = f"{datetime.now(timezone.utc).isoformat()} {message}"
        print(line, flush=True)
        with (queue / "queue.log").open("a") as f:
            f.write(line + "\n")
        run_volume.commit()
    save()
    log("Queue started. Each experiment independently starts from stage 2; dev evaluation every 5000 steps.")
    try:
        log("Evaluating original stage 2 with matched soft DIS baseline.")
        with (queue / "baseline.log").open("a", buffering=1) as f, redirect_stdout(Tee(sys.stdout, f)):
            evaluate_checkpoint(root, source, queue / "baseline-stage2", device_name="cuda", commit=run_volume.commit)
        manifest["results"]["baseline-stage2"] = "complete"
    except Exception:
        manifest["results"]["baseline-stage2"] = traceback.format_exc()
        log("Baseline evaluation failed; continuing with the planned experiments.")
    save()
    for job in jobs:
        name = job["name"]
        log(f"Starting {name}: {json.dumps(job)}")
        try:
            options = {k: v for k, v in job.items() if k != "name"}
            with (queue / f"{name}.log").open("a", buffering=1) as f, redirect_stdout(Tee(sys.stdout, f)):
                result = train(root, queue / name, workers=2, device_name="cuda", commit=run_volume.commit,
                               initial_checkpoint=source, eval_interval=5000, **options)
            manifest["results"][name] = {"status": "complete", "corrected_iou": result["recursive_dev"]["mean_corrected_iou"],
                                         "soft_dis_iou": result["recursive_dev"]["mean_soft_dis_iou"]}
            log(f"Finished {name}: {json.dumps(manifest['results'][name])}")
        except Exception:
            manifest["results"][name] = {"status": "failed", "traceback": traceback.format_exc()}
            log(f"{name} failed; traceback saved in manifest. Continuing to next independent experiment.")
        save()
    manifest["status"] = "complete"
    save()
    log("Queue complete; inspect manifest.json and each experiment's metrics files.")
    return manifest


@app.function(image=image, gpu="T4", cpu=4, memory=8192, timeout=28800,
              volumes={"/data": data_volume, "/runs": run_volume})
def staged_branch(branch: str, branch_id: str):
    """Run one dependent three-stage model branch wholly on Modal."""
    import json
    import sys
    import traceback
    from contextlib import redirect_stdout
    from datetime import datetime, timezone

    sys.path.insert(0, "/root")
    from corrector.train import train
    from corrector.model import TinyCorrector

    if branch not in ("small", "large"):
        raise ValueError("branch must be small or large")
    root, runs = Path("/data/DAVIS"), Path("/runs")
    directory = runs / branch_id
    directory.mkdir(exist_ok=False)
    width = 16 if branch == "small" else 24
    initial = runs / "branch-small-e786b34be76e/stage1-single/latest.pt" if branch == "small" else None
    jobs = [
        {"name": "stage1-single", "stage": "single", "steps": 10000, "batch_size": 8},
        {"name": "stage2-accumulated", "stage": "accumulated", "steps": 15000, "batch_size": 8},
        {"name": "stage3-mixed-recursive", "stage": "recursive", "steps": 15000, "batch_size": 4,
         "sequence_length": 3, "mixed_weight": 0.5},
    ]
    manifest = {"branch": branch, "branch_id": branch_id, "width": width,
                "parameters": sum(p.numel() for p in TinyCorrector(width=width).parameters()),
                "initial_checkpoint": str(initial) if initial else None, "jobs": jobs,
                "learning_rate": 0.0003, "eval_interval": 5000, "status": "running", "results": {}}
    def save():
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
        run_volume.commit()
    def log(message):
        line = f"{datetime.now(timezone.utc).isoformat()} {message}"
        print(line, flush=True)
        with (directory / "queue.log").open("a") as f:
            f.write(line + "\n")
        run_volume.commit()
    class Tee:
        def __init__(self, live, saved):
            self.live, self.saved = live, saved
        def write(self, data):
            self.live.write(data)
            self.saved.write(data)
            self.saved.flush()
        def flush(self):
            self.live.flush()
            self.saved.flush()
    save()
    log(f"Branch started: {branch}, {manifest['parameters']} parameters. Plan: {json.dumps(jobs)}")
    for job in jobs:
        name = job["name"]
        log(f"Starting {name}, initial checkpoint: {initial}")
        try:
            options = {k: v for k, v in job.items() if k != "name"}
            with (directory / f"{name}.log").open("a", buffering=1) as f, redirect_stdout(Tee(sys.stdout, f)):
                result = train(root, directory / name, workers=2, device_name="cuda", commit=run_volume.commit,
                               initial_checkpoint=initial, eval_interval=5000, width=width, lr=0.0003, **options)
            manifest["results"][name] = {"status": "complete", "corrected_iou": result["recursive_dev"]["mean_corrected_iou"],
                                         "soft_dis_iou": result["recursive_dev"]["mean_soft_dis_iou"]}
            initial = directory / name / "latest.pt"
            log(f"Finished {name}: {json.dumps(manifest['results'][name])}")
            save()
        except Exception:
            manifest["results"][name] = {"status": "failed", "traceback": traceback.format_exc()}
            manifest["status"] = "failed"
            log(f"{name} failed; dependent stages will not start. See manifest for traceback.")
            save()
            raise
    manifest["status"] = "complete"
    save()
    log("All three stages completed.")
    return manifest


@app.function(image=image, gpu="T4", cpu=4, memory=8192, timeout=43200,
              volumes={"/data": data_volume, "/runs": run_volume})
def sequential_queue(queue_id: str):
    """A deployed, independently spawned worker runs both branches in sequence."""
    import json
    import traceback
    from datetime import datetime, timezone

    queue_dir = Path("/runs") / queue_id
    queue_dir.mkdir(exist_ok=False)
    plans = [("small", queue_id + "-small"), ("large", queue_id + "-large")]
    state = {"queue_id": queue_id, "status": "running", "branches": plans, "results": {}}
    def save(message):
        print(f"{datetime.now(timezone.utc).isoformat()} {message}", flush=True)
        (queue_dir / "manifest.json").write_text(json.dumps(state, indent=2))
        run_volume.commit()
    save("Starting sequential cloud queue")
    for name, branch_id in plans:
        try:
            save(f"Starting {name}: {branch_id}")
            result = staged_branch.local(name, branch_id)
            state["results"][name] = {"status": result["status"], "branch_id": branch_id}
            save(f"Completed {name}")
        except Exception:
            state["results"][name] = {"status": "failed", "branch_id": branch_id,
                                      "traceback": traceback.format_exc()}
            save(f"{name} failed; continuing with independent branch")
    state["status"] = "complete" if all(v["status"] == "complete" for v in state["results"].values()) else "completed_with_failures"
    save("Queue finished")
    return state


@app.local_entrypoint()
def main(steps: int = 100, batch_size: int = 8, stage: str = "single", initial_run: str = "",
         sequence_length: int = 3, evaluate_run_id: str = "", overnight_queue: bool = False,
         branch: str = ""):
    import re

    if branch:
        if branch not in ("small", "large"):
            raise ValueError("branch must be small or large")
        branch_id = f"branch-{branch}-" + uuid4().hex[:12]
        print(f"Starting {branch} branch {branch_id}; outputs in davis-corrector-runs/{branch_id}", flush=True)
        print(staged_branch.remote(branch, branch_id))
        return
    if overnight_queue:
        queue_id = "overnight-" + uuid4().hex[:12]
        print(f"Starting cloud queue {queue_id}; logs and results in davis-corrector-runs/{queue_id}", flush=True)
        print(overnight.remote(queue_id))
        return
    if evaluate_run_id:
        if not re.fullmatch(r"run-[0-9a-f]{12}", evaluate_run_id):
            raise ValueError("evaluate-run-id must be an existing run ID")
        evaluation_id = "eval-" + uuid4().hex[:12]
        print(f"Evaluating {evaluate_run_id}; report will be saved in {evaluation_id}", flush=True)
        print(evaluate_run.remote(evaluate_run_id, evaluation_id))
        return
    if stage not in ("single", "accumulated", "recursive"):
        raise ValueError("stage must be single, accumulated, or recursive")
    if stage != "single" and not initial_run:
        raise ValueError("Provide --initial-run from the preceding stage")
    if initial_run and not re.fullmatch(r"run-[0-9a-f]{12}", initial_run):
        raise ValueError("initial-run must be an existing run ID such as run-123456789abc")
    run_id = "run-" + uuid4().hex[:12]
    print(f"Starting {run_id}; outputs will be saved in volume davis-corrector-runs/{run_id}", flush=True)
    print(run_training.remote(steps, batch_size, run_id, stage, initial_run, sequence_length))
