Colab CLI Agent Manual
Reusable operational manual for agents running Google Colab notebooks and scripts from the terminal only.
> **Scope:** use the official `googlecolab/google-colab-cli`; do not use the Colab web UI. The CLI currently supports Linux and macOS, not native Windows. On Windows, use WSL2 or a Linux host.
0. Install and authenticate
```bash
uv tool install google-colab-cli
colab auth
colab version
colab --help
```
If already installed:
```bash
colab update --install
```
Agent rule: authentication is a one-time user setup. If authentication requires interactive consent and cannot be completed headlessly, stop and ask the user to authenticate rather than attempting to bypass OAuth.
1. Agent operating principles
Give every experiment a unique session name, e.g. `exp-20261127-gepa-01`.
Prefer `colab run` for short, self-contained scripts that do not need post-run inspection.
Prefer `colab new` + `colab exec` for notebooks, multi-step workflows, persistent kernel state, and recovery.
Use the observer wrapper (`colab_observer.py`) for long-running work. The agent should wait for its terminal notification, not repeatedly poll.
Include periodic flushed progress output in notebook cells, especially long loops, downloads, model loading, compilation, and training.
Save durable outputs/checkpoints to `/content`, then download before stopping the VM.
Always release the runtime when finished, unless the user explicitly asks to keep it.
Do not run two experiments under the same session name. Isolate concurrent sessions and optionally use a separate CLI config file.
Do not expose credentials, tokens, OAuth files, or secrets in logs or agent messages.
Treat a nonzero command exit, notebook cell error, missing runtime, or observer idle timeout as a failure requiring diagnosis.
2. Command quick reference
Runtime lifecycle
```bash
colab new -s SESSION
colab new -s SESSION --gpu T4
colab new -s SESSION --gpu L4
colab new -s SESSION --gpu A100
colab new -s SESSION --gpu H100
colab new -s SESSION --tpu v5e1
colab new -s SESSION --high-mem
colab sessions
colab status -s SESSION
colab url -s SESSION
colab restart-kernel -s SESSION
colab stop -s SESSION
```
Accelerator availability is account/plan/quota-dependent. If allocation fails, inspect the error and retry only with a different accelerator if justified.
Execute code and notebooks
```bash
# From stdin
echo 'print("hello")' | colab exec -s SESSION

# Python file
colab exec -s SESSION -f script.py

# Notebook (outputs written to *_output.ipynb)
colab exec -s SESSION -f notebook.ipynb

# Interactive REPL (not suitable for unattended agents)
colab repl -s SESSION
```
Notebook execution is sequential. Use the CLI's notebook check/selection features if available in your installed version:
```bash
colab exec --help
```
On versions supporting these flags:
```bash
colab exec -s SESSION -f notebook.ipynb --check-only
colab exec -s SESSION -f notebook.ipynb --stop-on-error
colab exec -s SESSION -f notebook.ipynb --cells 1-4,7
```
Important: verify your installed version's help before relying on optional flags. Current CLI versions have been evolving.
Dependencies
```bash
colab install -s SESSION numpy pandas torch transformers
colab install -s SESSION -r requirements.txt
```
Prefer a pinned `requirements.txt` or environment specification for reproducibility.
Files
```bash
colab ls -s SESSION /content
colab upload -s SESSION ./local_file.csv /content/local_file.csv
colab download -s SESSION /content/results.json ./results.json
colab download -s SESSION /content/model.safetensors ./model.safetensors
colab rm -s SESSION /content/temp_file
```
Drive / Google Cloud
```bash
colab drivemount -s SESSION
colab auth -s SESSION
```
These operations may require interactive user consent. Do not assume a fully unattended OAuth path.
Logs, state, usage
```bash
colab status -s SESSION
colab log -s SESSION
colab log -s SESSION -n 50
colab log -s SESSION -o run_log.md
colab log -s SESSION -o run_log.jsonl
colab log -s SESSION -o run_history.ipynb
colab usage
```
Local CLI state is generally under `~/.config/colab-cli/`; session metadata is in `sessions.json` and session history is stored in `history/`. Do not edit these internal files directly.
3. Workflow A — one-shot script
Use when the task is a script, not a notebook, and you want auto-cleanup:
```bash
colab run --gpu T4 train.py --epochs 3 --output /content/results
```
`colab run` provisions a runtime, executes the script, returns its exit status, and releases the runtime by default. Use `--keep` only if you intentionally need to inspect/reuse the session afterward.
4. Workflow B — notebook with persistent runtime
```bash
SESSION="experiment-unique-name"

colab new -s "$SESSION" --gpu T4
colab install -s "$SESSION" -r requirements.txt
colab exec -s "$SESSION" -f experiment.ipynb

# Review/export logs
colab log -s "$SESSION" -o experiment_log.md

# Retrieve artifacts
colab ls -s "$SESSION" /content
colab download -s "$SESSION" /content/results.json ./results.json

# Release compute
colab stop -s "$SESSION"
```
If notebook execution fails, capture output notebook and logs before deciding whether to restart:
```bash
colab log -s "$SESSION" -o failed_run.ipynb
colab log -s "$SESSION" -o failed_run.jsonl
colab status -s "$SESSION"
```
Recovery:
```bash
# Kernel reset while keeping VM
colab restart-kernel -s "$SESSION"

# If session was reclaimed or unusable
colab sessions
colab stop -s "$SESSION"  # if still assigned
colab new -s "$SESSION" --gpu T4
```
5. Workflow C — run notebook under observer (recommended for agents)
The observer owns the long-running CLI subprocess, streams output, periodically checks session presence, and sends exactly one terminal event when the command ends or is interrupted by its idle timeout.
```bash
python colab_observer.py \
  --session exp-gepa-01 \
  --notebook experiment.ipynb \
  --label "GEPA benchmark" \
  --heartbeat-seconds 60 \
  --event-file ./colab_events.jsonl \
  --notify-url http://AGENT_EVENT_ENDPOINT/events
```
Or use a notification command. The observer sends a JSON payload on stdin:
```bash
python colab_observer.py \
  --session exp-gepa-01 \
  --notebook experiment.ipynb \
  --notify-command "agent-event-ingest"
```
Or monitor any command (for example, `colab exec` with custom flags):
```bash
python colab_observer.py \
  --session exp-gepa-01 \
  --command colab exec -s exp-gepa-01 -f experiment.ipynb --stop-on-error \
  --notify-url http://127.0.0.1:8765/events
```
The observer is not an agent progress poller. It is a small process supervising the CLI execution. It:
forwards stdout/stderr live to the terminal and a session observer log;
checks session presence on a configurable heartbeat while execution is running;
detects CLI completion via subprocess exit code;
captures recent `colab log` output on terminal state;
emits one JSON terminal event (`completed`, `failed`, or `session_lost`);
can POST that event to a webhook or invoke a local notification command;
appends events to an event JSONL file if configured.
Terminal notification payload
```json
{
  "event": "colab_workload_terminal",
  "status": "completed | failed | session_lost",
  "session": "exp-gepa-01",
  "label": "GEPA benchmark",
  "started_at": "...",
  "ended_at": "...",
  "duration_seconds": 123.4,
  "exit_code": 0,
  "session_lost_during_run": false,
  "last_output_line": "...",
  "last_status_snapshot": "...",
  "log_file": "...",
  "recent_cli_history": "..."
}
```
Agent response rule: after receiving the terminal event, read the indicated logs/results, summarize outcome and metrics, diagnose failures, and only then decide whether to retry or stop. Do not keep checking `colab status` while the observer is running.
6. Progress visibility: notebook authoring pattern
Use flushed progress logs. Prefer a stage + counters + metrics:
```python
import time
from tqdm.auto import tqdm

def report(stage, message):
    print(f"[{stage}] {message}", flush=True)

report("setup", "loading model")
model = load_model()
report("setup", "model ready")

for i in tqdm(range(total), desc="Evaluation"):
    result = evaluate_one(i)
    if (i + 1) % 10 == 0:
        report("eval", f"{i+1}/{total}; latest score={result.score:.4f}")
```
For training:
```python
for epoch in range(epochs):
    train_loss = train_one_epoch()
    val_score = validate()
    print(
        f"METRIC epoch={epoch+1}/{epochs} "
        f"train_loss={train_loss:.5f} val={val_score:.5f}",
        flush=True,
    )
```
Keep checkpoints/results atomic where possible:
```python
import json, os, tempfile
tmp = "/content/results.json.tmp"
with open(tmp, "w") as f:
    json.dump(results, f)
os.replace(tmp, "/content/results.json")
```
7. Workflow D — keep a session and observe it separately
For a notebook that is launched from a different process, the CLI observer wrapper is the most reliable completion detector when it supervises the `colab exec` process. A standalone monitor of an already-running session can detect session disappearance, but it cannot reliably distinguish “not executing”, “finished successfully”, and “idle between executions” using only `colab status`; status is session-level, not a definitive notebook-job lifecycle signal.
For externally launched workloads, write an explicit sentinel at the end of the notebook:
```python
from pathlib import Path
Path("/content/AGENT_JOB_DONE.json").write_text(
    '{"status":"completed"}', encoding="utf-8"
)
```
Write a failure sentinel from a top-level exception handler if the notebook is converted to a script. Otherwise supervise the `colab exec` process directly with the observer.
8. Agent notification integration
Preferred options, in order:
Webhook: point `--notify-url` at the agent's event endpoint. The endpoint should accept JSON POST and enqueue a wake-up/message for the agent.
Local command: `--notify-command "..."`; the observer pipes JSON to the command's stdin. The command can bridge to the agent's inbox/queue.
File event: `--event-file events.jsonl`; use a local filesystem watcher or agent event broker to trigger the agent. This is not push by itself; the broker should watch and notify.
Do not make the agent repeatedly call the observer or `colab status`. The observer/broker should deliver a wake event.
9. Troubleshooting decision table
Symptom	First response
CLI command not found	Install `google-colab-cli`; check PATH
Auth/OAuth error	Ask user to complete CLI auth
Accelerator allocation failure	Check entitlement/quota; retry with a supported alternative only
Notebook cell error / nonzero exit	Export log/output notebook; identify failing cell and traceback
Session missing / backend reclaimed it	`colab sessions`; preserve local logs; create a fresh session
Kernel wedged	`colab restart-kernel`; rerun only after checking notebook side effects
Notebook silent for too long	Increase observer `--idle-timeout` or add periodic flushed output
Results missing	Inspect `/content`; verify paths; download before stopping
CU usage unexpectedly high	`colab usage`; stop idle or orphan sessions
10. Cleanup checklist
[ ] Terminal event received or command exit captured
[ ] Failure traceback/log exported if applicable
[ ] Results/checkpoints downloaded
[ ] Output notebook preserved
[ ] Session stopped (`colab stop -s SESSION`) unless explicitly retained
[ ] Report final outcome, accelerator, duration, artifacts, and metrics to requester
Official references
CLI repo: https://github.com/googlecolab/google-colab-cli
Agent operator skill: https://github.com/googlecolab/google-colab-cli/tree/main/skills/colab-operator
`colab run` design: https://github.com/googlecolab/google-colab-cli/blob/main/docs/05_run_command.md
