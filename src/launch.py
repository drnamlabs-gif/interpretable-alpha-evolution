# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Run every (arm, seed) of the ablation, 6 processes at a time, seeds interleaved so partial results stay balanced."""
import itertools, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
SRC = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.dirname(SRC)
ARMS = ["llm", "llm_shuf", "llm_mask", "llm_noevo", "gp", "random"]
jobs = [(a, s) for s in range(1, 6) for a in ARMS]

def go(job):
    a, s = job
    if os.path.exists(os.path.join(HERE, "runs", "%s_s%d" % (a, s), "summary.json")):
        return
    with open(os.path.join(HERE, "runs", "log_%s_s%d.txt" % (a, s)), "w") as f:
        subprocess.run([sys.executable, os.path.join(SRC, "run.py"), "--arm", a, "--seed", str(s), "--budget", "1000"],
                       stdout=f, stderr=subprocess.STDOUT)
    print("done", a, s, flush=True)

os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
with ThreadPoolExecutor(6) as ex:
    list(ex.map(go, jobs))
