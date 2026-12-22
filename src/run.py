# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""One run of one arm of the LLM-operator ablation (see DESIGN.md).

  python run.py --arm llm --seed 1 --budget 1000
Arms: random | gp | llm_noevo | llm | llm_shuf | llm_mask
Budget = unique formula evaluations (initial population included). Log: runs/<arm>_s<seed>/evals.jsonl
"""
import argparse, json, os, random, time, warnings
import numpy as np
import requests
import core

warnings.filterwarnings("ignore")
OLLAMA = "http://localhost:11434/api/chat"
MODEL = "qwen3:14b"
POP, TOURN, K_PARENTS, K_CHILD = 50, 3, 4, 4

TASK = """You are searching for formulaic stock alphas. A formula is computed every day for about 500 US stocks from each stock's own daily history. Stocks are ranked by the formula's value, and the ranking should predict the ranking of next-day open-to-close returns. Score = mean daily rank correlation (IC) between the formula and next-day returns over 2017-2021. Higher is better; a negative score means the formula points the wrong way.

Inputs (daily series per stock): {fields}
Functions (a, b are series; n is an integer number of days; p is a number):
{funcs}
Also allowed: + - * / between series or numbers, comparisons < > and (condition ? a : b), and numbers.
"""
ASK_PARENTS = """
Existing formulas and their scores:
{parents}

Write {k} new formulas that you expect to score higher than these. You may modify or combine them. Output exactly {k} lines, one formula per line, nothing else."""
ASK_FREE = """
Write {k} formulas that you expect to score high. Output exactly {k} lines, one formula per line, nothing else."""


def llm(prompt, seed, model=MODEL, url=OLLAMA):
    for attempt in range(5):
        try:
            r = requests.post(url, json=dict(model=model, stream=False, think=False,
                                                options=dict(temperature=0.8, seed=seed, num_predict=600),
                                                messages=[dict(role="user", content=prompt)]), timeout=600)
            return r.json()["message"]["content"]
        except Exception:
            time.sleep(5 * (attempt + 1))
    return ""


class Run:
    def __init__(self, a):
        self.a = a
        self.rng = random.Random(a.seed)
        self.J = core.Judge(snr=a.snr)
        self.seen = {}
        self.calls = 0
        self.t0 = time.time()
        if a.snr > 0:
            tag = a.arm + ("" if a.model == MODEL else "_" + a.model.replace(":", ""))
            self.out = os.path.join(core.HERE, "runs_snr", "ic%.2f" % a.snr, "%s_s%d" % (tag, a.seed))
        else:
            self.out = os.path.join(core.HERE, "runs", "%s_s%d" % (a.arm, a.seed))
        os.makedirs(self.out, exist_ok=True)
        self.log = open(os.path.join(self.out, "evals.jsonl"), "w")
        if a.arm == "llm_mask":
            self.names, self.fields, self.unmask = core.make_mask(random.Random(1000 + a.seed))
        else:
            self.names, self.fields, self.unmask = core.SURF, None, None
        shown_fields = [self.fields[f] if self.fields else f for f in core.FIELDS]
        if a.arm == "llm_mask":
            shown_fields = sorted(shown_fields, key=lambda s: int(s[1:]))
        self.task = TASK.format(fields=", ".join(shown_fields),
                                funcs="\n".join(sorted(core.signature_lines(self.names))))

    def text(self, t):
        return core.to_text(t, self.names, self.fields)

    def evaluate(self, t, src):
        k = core.key(t)
        if k in self.seen:
            return None
        r = self.J.judge(t)
        r.update(n=len(self.seen), expr=core.to_text(t), src=src, calls=self.calls,
                 secs=round(time.time() - self.t0, 1))
        self.seen[k] = r
        self.log.write(json.dumps(r) + "\n"); self.log.flush()
        return r

    def done(self):
        return len(self.seen) >= self.a.budget

    # -------------------------------------------------------- operators
    def ask(self, parents):
        self.calls += 1
        if parents is None:
            prompt = self.task + ASK_FREE.format(k=K_CHILD)
        else:
            scores = [p[1]["fit"] for p in parents]
            if self.a.arm == "llm_shuf":
                self.rng.shuffle(scores)
            rows = sorted(zip([p[0] for p in parents], scores), key=lambda x: -x[1])
            prompt = self.task + ASK_PARENTS.format(
                k=K_CHILD, parents="\n".join("score %+.4f: %s" % (s, self.text(t)) for t, s in rows))
        reply = llm(prompt, seed=self.a.seed * 100000 + self.calls, model=self.a.model, url=self.a.url)
        kids = []
        for line in reply.splitlines():
            t = core.parse_text(line, self.unmask)
            if t is not None and t[0] not in ("field", "const"):
                kids.append(t)
        return kids[:K_CHILD]

    def gp_children(self, parents):
        kids = []
        ps = [p[0] for p in parents]
        for i in range(0, len(ps), 2):
            a, b = ps[i], ps[(i + 1) % len(ps)]
            if self.rng.random() < 0.7:
                a, b = core.gp_cross(self.rng, a, b)
            for c in (a, b):
                if self.rng.random() < 0.3:
                    c = core.gp_mut(self.rng, c)
                if core.dsl.size(c) <= core.MAX_SIZE:
                    kids.append(c)
        return kids

    # -------------------------------------------------------- loops
    def best_of_n(self, gen):
        stall = 0
        while not self.done() and stall < 200:
            new = [self.evaluate(t, "gen") for t in gen()]
            stall = 0 if any(r is not None for r in new) else stall + 1

    def evolve(self, child_fn):
        pop = []
        while len(pop) < POP:
            t = core.random_formula(self.rng)
            r = self.evaluate(t, "init")
            if r is not None:
                pop.append((t, r))
        stall = 0
        while not self.done() and stall < 200:
            parents = []
            for _ in range(K_PARENTS):
                cand = self.rng.sample(pop, TOURN)
                parents.append(max(cand, key=lambda p: p[1]["fit"]))
            added = 0
            for c in child_fn(parents):
                r = self.evaluate(c, "child")
                if r is None:
                    continue
                added += 1
                pop.append((c, r))
            stall = 0 if added else stall + 1
            pop.sort(key=lambda p: -p[1]["fit"])
            pop = pop[:POP]
            if len(self.seen) % 50 < added + 1:
                print(json.dumps(dict(arm=self.a.arm, seed=self.a.seed, evals=len(self.seen), calls=self.calls,
                                      best=round(pop[0][1]["fit"], 4), secs=round(time.time() - self.t0))), flush=True)
        json.dump([r for t, r in pop], open(os.path.join(self.out, "final_pop.json"), "w"), indent=1)

    def go(self):
        arm = self.a.arm
        if arm == "random":
            self.best_of_n(lambda: [core.random_formula(self.rng)])
        elif arm == "llm_noevo":
            self.best_of_n(lambda: self.ask(None))
        elif arm == "gp":
            self.evolve(self.gp_children)
        else:
            self.evolve(self.ask)
        json.dump(dict(arm=arm, seed=self.a.seed, evals=len(self.seen), calls=self.calls,
                       secs=round(time.time() - self.t0, 1), model=self.a.model if arm.startswith("llm") else None, snr=self.a.snr, kappa=self.J.kappa),
                  open(os.path.join(self.out, "summary.json"), "w"), indent=1)
        self.log.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["random", "gp", "llm_noevo", "llm", "llm_shuf", "llm_mask"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--snr", type=float, default=0.0, help="planted IC level; 0 = real data")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--url", default=OLLAMA)
    Run(ap.parse_args()).go()
