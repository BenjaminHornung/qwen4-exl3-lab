#!/usr/bin/env python3
"""Start a job on the Colab VM fully detached from the kernel/exec stream.

Env: JOB_NAME (required), JOB_SCRIPT_URL or JOB_SCRIPT (path on VM), JOB_ARGS_ENV (optional
comma list of env var names to forward). The job runs under setsid/nohup, logs to
/content/jobs/<JOB_NAME>.log and writes /content/jobs/<JOB_NAME>.rc when it exits.
A lost `colab exec` connection therefore no longer loses output or kills the job.
"""
import os, shlex, subprocess

name = os.environ["JOB_NAME"]
script = os.environ["JOB_SCRIPT"]
jobs = "/content/jobs"
os.makedirs(jobs, exist_ok=True)
log, rc_file, pid_file = (f"{jobs}/{name}.{s}" for s in ("log", "rc", "pid"))
for f in (rc_file,):
    if os.path.exists(f):
        os.remove(f)

inner = f"python3 -u {shlex.quote(script)} >> {shlex.quote(log)} 2>&1; echo $? > {shlex.quote(rc_file)}"
p = subprocess.Popen(
    ["setsid", "nohup", "bash", "-c", inner],
    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    env=dict(os.environ), start_new_session=True,
)
with open(pid_file, "w") as f:
    f.write(str(p.pid))
print(f"[detach] started job={name} pid={p.pid} log={log}", flush=True)
