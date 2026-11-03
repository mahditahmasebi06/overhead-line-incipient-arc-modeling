"""Multi-start selection: for every record keep the parameter set with the lower v3 objective.
v2 parameter vectors are valid v3 points with dU = 0 (v3 with dU = 0 is exactly v2)."""
import sys, json, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import fit as F, model as M

d = np.load("data/raw.npz"); X, ys = d["X"], d["ys"]


def to_v3(theta, ground):
    names = M.names(ground); th = list(theta)
    th.insert(names.index("dU"), 0.0)
    return np.array(th)


runs = {}
for tag, path in [("v2", "results/fits_v2.jsonl"), ("v3", "results/fits_v3.jsonl"), ("v4", "results/fits_v4.jsonl")]:
    for l in open(path):
        r = json.loads(l)
        if "theta" not in r:
            continue
        th = np.array(r["theta"])
        if tag == "v2":
            th = to_v3(th, r["ground"])
        runs.setdefault(r["file"], []).append((tag, th))

out = open("results/fits_final.jsonl", "w"); picks = {"v2": 0, "v3": 0, "v4": 0}
for f, cands in sorted(runs.items()):
    ev = F.prepare(X[f - 1]); obj = F.objective_factory(ev)
    Th = np.array([c[1] for c in cands])
    J = obj(Th.T)
    k = int(np.argmin(J)); tag, th = cands[k]
    m, _ = F.evaluate(ev, th)
    picks[tag] += 1
    rec = dict(file=f, sub=int(ys[f - 1]), ground=ev["ground"], n_cycles=len(ev["cycles"]),
               n_episodes=len(ev["episodes"]), J=float(J[k]), start=tag,
               J_all={c[0]: float(j) for c, j in zip(cands, J)}, theta=[float(v) for v in th], **m)
    out.write(json.dumps(rec) + "\n")
out.close()
print("picked:", picks)
