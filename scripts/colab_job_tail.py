#!/usr/bin/env python3
"""Stream /content/jobs/<JOB_NAME>.log until the job writes its .rc file.

Keeps the kernel busy (so the runtime counts as active) and can be re-attached any time:
on re-attach it resumes from TAIL_FROM_BYTE (default: last 4 KiB).
Prints a final line `JOB_DONE name=<n> rc=<rc>`.
"""
import os, time

name = os.environ["JOB_NAME"]
log = f"/content/jobs/{name}.log"
rc_file = f"/content/jobs/{name}.rc"

while not os.path.exists(log):
    if os.path.exists(rc_file):
        break
    time.sleep(2)

pos = max(0, os.path.getsize(log) - 4096) if os.path.exists(log) else 0
last_beat = time.time()
while True:
    with open(log, "rb") as f:
        f.seek(pos)
        chunk = f.read()
        pos = f.tell()
    if chunk:
        print(chunk.decode("utf-8", "replace"), end="", flush=True)
        last_beat = time.time()
    if os.path.exists(rc_file):
        time.sleep(1)
        rc = open(rc_file).read().strip()
        print(f"\nJOB_DONE name={name} rc={rc}", flush=True)
        break
    if time.time() - last_beat > 300:
        print(f"[tail] heartbeat {time.strftime('%H:%M:%S')}", flush=True)
        last_beat = time.time()
    time.sleep(5)
