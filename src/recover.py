"""Blind recovery: synthetic records are generated with the estimated parameters of each record (same arc intervals,
same pre-fault voltage, white noise at the pre-fault level of the record) and the estimation is repeated without
knowledge of the parameters. The data and the estimator share the model, so the test bounds what the recordings
can determine (it says nothing about model error).
Usage: python3 src/recover.py <files> <tag> [generations] [arc]"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit as F, model as M, events as E

if __name__ == "__main__":
    X = np.load(F.DATA)["X"]; ys = np.load(F.DATA)["ys"]
    files = [int(a) for a in sys.argv[1].split(",")]; tag = sys.argv[2]
    maxiter = int(sys.argv[3]) if len(sys.argv) > 3 else 80
    arc = sys.argv[4] if len(sys.argv) > 4 else None
    src = ("results/best.jsonl" if os.path.exists("results/best.jsonl") else "results/fits_final.jsonl") if arc is None \
        else f"results/fits_arc_{arc}.jsonl"
    truth = {json.loads(l)["file"]: json.loads(l) for l in open(src)}
    for f in files:
        if f not in truth or "theta" not in truth[f]: continue
        ev = F.prepare(X[f - 1]); th = np.array(truth[f]["theta"]); rng = np.random.default_rng(1000 + f)
        io, vo, u0 = F.outputs(ev, th[None], arc)
        n0 = ev["n0"]; pre = slice(max(0, n0 - 82), n0 - 2)
        s_i = ev["sigma"]; s_v = float(np.std(ev["dv_m"][pre])); L = len(ev["i_m"])
        syn = dict(ev); syn["i_m"] = io[0] + rng.normal(0, s_i, L); syn["dv_m"] = vo[0] + rng.normal(0, s_v, L)
        syn["v_m"] = syn["dv_m"] + ev["e"]; syn["q_m"] = M.charge(syn["i_m"], ev["arcs"])
        if ev["ground"]: syn["u0"] = u0[0] + rng.normal(0, float(np.std(ev["u0"][pre])), L)
        J_true = float(F.objective_factory(syn, arc)(th[:, None])[0])
        res = F.fit(syn, arc, maxiter=maxiter, seed=7)
        m, _ = F.evaluate(syn, res.x, arc)
        rec = dict(file=f, sub=int(ys[f - 1]), ground=ev["ground"], arc=F.resolve(ev, arc)[0], names=F.names(ev, arc),
                   true=[float(v) for v in th], est=[float(v) for v in res.x], J_true=J_true, J_est=float(res.fun),
                   EI_i=m["EI_i"], EI_q=m["EI_q"], u_arc_true=truth[f].get("u_arc_kv"), u_arc_est=m["u_arc_kv"])
        print(json.dumps(rec), flush=True)
        with open(f"results/recover_{tag}.jsonl", "a") as fh: fh.write(json.dumps(rec) + "\n")
