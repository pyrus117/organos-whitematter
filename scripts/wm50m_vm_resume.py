"""Run on a fresh Colab VM (`colab exec -s wm50m --timeout 600 -f this_file`) after Drive is mounted.

Stages the data shards to local disk, starts the wm50m trainer detached (it resumes from the Drive
checkpoint), and starts a diagnostics loop that mirrors the log to Drive so a lost VM still leaves evidence.
"""
import glob
import os
import subprocess
import sys
import time

SRC = "/content/drive/MyDrive/organos/scale_350m/data_32k_20b"
DST = "/content/data_32k_20b"
OUT = "/content/drive/MyDrive/organos/wm_runs/wm50m_20b"
DIAG_OUT = "/content/drive/MyDrive/organos/wm_runs/wm50m_diag"
LOG = "/content/wm50m_20b.log"

if not os.path.isdir("/content/drive/MyDrive"):
    sys.exit("Drive is not mounted; run `colab drivemount -s wm50m` first")
if not os.path.exists(f"{OUT}/latest_staged_organos_wm_50m.pkl"):
    sys.exit(f"no checkpoint in {OUT}; refusing to start from step 0")
if subprocess.run(["pgrep", "-f", "run_wm50m_colab.py"], capture_output=True).returncode == 0:
    sys.exit("trainer already running")

os.makedirs(DST, exist_ok=True)
subprocess.run(["cp", f"{SRC}/build_state.json", DST], check=True)
# The final 5-domain validation reads val_<domain>.bin from the data dir and is skipped silently without them.
subprocess.run(f"cp {SRC}/val_*.bin {DST}/", shell=True, check=True)
cp = subprocess.Popen(
    f"ls {SRC} | grep '^shard_.*\\.bin$' | xargs -P 6 -I{{}} cp {SRC}/{{}} {DST}/{{}}", shell=True
)
while cp.poll() is None:
    print("staged", len(os.listdir(DST)), "files", flush=True)
    time.sleep(15)
if cp.returncode != 0:
    sys.exit(f"shard copy failed rc={cp.returncode}")

shards = sorted(os.path.basename(p) for p in glob.glob(f"{SRC}/shard_*.bin"))
bad = [n for n in shards if not os.path.exists(f"{DST}/{n}") or os.path.getsize(f"{SRC}/{n}") != os.path.getsize(f"{DST}/{n}")]
if bad or not shards:
    sys.exit(f"shard size mismatch: {bad}")
print(f"{len(shards)} shards staged and size-checked", flush=True)

cmd = [
    "python3", "-u", "/content/run_wm50m_colab.py",
    "--code-tar", "/content/organos_wm.tar.gz",
    "--data-dir", DST, "--out-dir", OUT, "--arm", "organos_wm_50m",
    "--tokens-per-step", "131072", "--micro-2k", "64", "--micro-8k", "8", "--micro-16k", "4",
    "--peak-lr", "0.004", "--warmup-steps", "300", "--log-every", "100", "--ckpt-every", "2500", "--seed", "0",
]
trainer = subprocess.Popen(
    cmd, stdout=open(LOG, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True
)
print("trainer PID", trainer.pid, flush=True)

diag = f"""
mkdir -p {DIAG_OUT}
while true; do
  {{ date -u +%FT%TZ; uptime; free -m | sed -n 2p; df -h /content | tail -1
    dmesg 2>/dev/null | tail -3; echo "trainer pids: $(pgrep -f run_wm50m_colab.py | tr '\\n' ' ')"
    tail -n 1 {LOG} | cut -c1-170; }} >> /content/diag.log 2>&1
  cp {LOG} {DIAG_OUT}/wm50m_20b.log 2>/dev/null; cp /content/diag.log {DIAG_OUT}/diag.log 2>/dev/null
  sleep 120
done
"""
open("/content/diag.sh", "w").write(diag)
subprocess.Popen(["bash", "/content/diag.sh"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                 stdin=subprocess.DEVNULL, start_new_session=True)

time.sleep(45)
print("trainer poll:", trainer.poll(), flush=True)
print(subprocess.run(["tail", "-n", "6", LOG], capture_output=True, text=True).stdout[-1500:], flush=True)
