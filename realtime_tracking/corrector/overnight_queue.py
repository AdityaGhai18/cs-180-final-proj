"""Monitor stage 1, evaluate it, and run stages 2 and 3 sequentially.

All logs are written to a new local directory. This orchestrates billable Modal jobs.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODAL = str(ROOT / ".venv/bin/modal")
APP_FILE = str(ROOT / "realtime_tracking/corrector/modal_train.py")
STAGE1_APP = "ap-sMsooH52GGvLKhUqMgFYom"
STAGE1_RUN = "run-869d36d5b551"
OUTPUT = ROOT / "realtime_tracking/outputs/corrector_overnight_20261126"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    with (OUTPUT / "queue.log").open("x", buffering=1) as log:
        def report(message):
            line = f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')} {message}"
            print(line, flush=True)
            print(line, file=log, flush=True)

        def check_output(args):
            return subprocess.run(args, cwd=ROOT, text=True, capture_output=True, check=True, timeout=45).stdout

        def wait_for_stage1():
            while True:
                try:
                    apps = json.loads(check_output([MODAL, "app", "list", "--json"]))
                    app = next((a for a in apps if a.get("app_id") == STAGE1_APP), None)
                    if app and app.get("state") == "stopped":
                        report("Stage 1 app has stopped.")
                        return
                    report(f"Waiting for stage 1: {app.get('state') if app else 'not found in app list'}")
                except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
                    report(f"Unable to check stage 1, retrying: {exc}")
                time.sleep(30)

        def has_checkpoint(run_id):
            entries = json.loads(check_output([MODAL, "volume", "ls", "davis-corrector-runs", f"/{run_id}", "--json"]))
            return any(e.get("filename") == f"{run_id}/latest.pt" and e.get("size", 0) > 0 for e in entries)

        def run_job(label, args):
            report(f"Starting {label}.")
            run_id = None
            with (OUTPUT / f"{label}.log").open("x", buffering=1) as job_log:
                process = subprocess.Popen([MODAL, "run", "--detach", APP_FILE, *args], cwd=ROOT,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, bufsize=1)
                assert process.stdout is not None
                for line in process.stdout:
                    job_log.write(line)
                    job_log.flush()
                    print(line, end="", flush=True)
                    match = re.search(r"Starting (run-[0-9a-f]{12})", line)
                    if match:
                        run_id = match.group(1)
                        report(f"{label} run ID: {run_id}")
                code = process.wait()
            report(f"{label} exited with code {code}.")
            return code, run_id

        report("Queue started; waiting for stage 1 to finish.")
        wait_for_stage1()
        try:
            if not has_checkpoint(STAGE1_RUN):
                report("Stage 1 checkpoint is missing; stopping safely.")
                return 1
        except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
            report(f"Could not verify stage 1 checkpoint; stopping safely: {exc}")
            return 1

        code, _ = run_job("stage1_evaluation", ["--evaluate-run-id", STAGE1_RUN])
        if code:
            report("Evaluation failed; continuing to stage 2 as requested.")

        code, stage2_id = run_job("stage2", ["--stage", "accumulated", "--initial-run", STAGE1_RUN,
                                               "--steps", "1000", "--batch-size", "8"])
        if code or not stage2_id:
            report("Stage 2 did not complete successfully or its run ID is missing; not starting stage 3.")
            return 1
        try:
            if not has_checkpoint(stage2_id):
                report("Stage 2 checkpoint is missing; not starting stage 3.")
                return 1
        except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
            report(f"Could not verify stage 2 checkpoint; not starting stage 3: {exc}")
            return 1
        code, stage3_id = run_job("stage3", ["--stage", "recursive", "--initial-run", stage2_id,
                                               "--sequence-length", "3", "--steps", "1000", "--batch-size", "4"])
        if code or not stage3_id:
            report("Stage 3 did not complete successfully or its run ID is missing.")
            return 1
        try:
            if not has_checkpoint(stage3_id):
                report("Stage 3 checkpoint is missing.")
                return 1
        except (subprocess.SubprocessError, json.JSONDecodeError) as exc:
            report(f"Could not verify stage 3 checkpoint: {exc}")
            return 1
        report(f"Queue complete. Stage 1: {STAGE1_RUN}; stage 2: {stage2_id}; stage 3: {stage3_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
