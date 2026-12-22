# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Planted-signal sweep (DESIGN_SNR.md): 3 IC levels x 5 arms x 8 seeds, qwen3:14b on the second Ollama server.
   python launch_snr.py [--model qwen3:32b --arms llm,llm_shuf --levels 0.05,0.1 --seeds 4 --workers 4]"""
import argparse, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
SRC = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.dirname(SRC)
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen3:14b")
ap.add_argument("--arms", default="llm,llm_shuf,llm_noevo,gp,random")
ap.add_argument("--levels", default="0.02,0.05,0.1")
ap.add_argument("--seeds", type=int, default=8)
ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--url", default="http://127.0.0.1:11435/api/chat")
a = ap.parse_args()
jobs = [(lv, arm, s) for s in range(1, a.seeds + 1) for lv in map(float, a.levels.split(",")) for arm in a.arms.split(",")]

def go(job):
    lv, arm, s = job
    tag = arm + ("" if a.model == "qwen3:14b" else "_" + a.model.replace(":", ""))
    d = os.path.join(HERE, "runs_snr", "ic%.2f" % lv)
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "%s_s%d" % (tag, s), "summary.json")):
        return
    with open(os.path.join(d, "log_%s_s%d.txt" % (tag, s)), "w") as f:
        subprocess.run([sys.executable, os.path.join(SRC, "run.py"), "--arm", arm, "--seed", str(s), "--snr", str(lv),
                        "--model", a.model, "--url", a.url], stdout=f, stderr=subprocess.STDOUT)
    print("done", lv, tag, s, flush=True)

with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(go, jobs))
