"""Practical identifiability test: synthetic events with KNOWN parameters (the parameters identified on real
records), the same e(t), triggers and evaluation cycles, plus white noise at the record's own pre-fault noise
level; then the identification routine is rerun blind and recovered vs true parameters are compared."""
import sys, json, copy, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import fit as F, model as M

d = np.load("data/raw.npz"); X = d["X"]
recs = {json.loads(l)["file"]: json.loads(l) for l in open("results/fits_final.jsonl")}
files = [int(a) for a in sys.argv[1].split(",")]
for f in files:
    ev = F.prepare(X[f - 1]); th_true = np.array(recs[f]["theta"])
    io, dv, u0, _ = M.simulate(th_true[None], ev["ground"], ev["e"], ev["n_start"], ev["n0"], ev["triggers"])
    rng = np.random.default_rng(f)
    pre = slice(max(0, ev["n0"] - 82), ev["n0"])
    s_i = max(np.std(ev["i_m"][pre]), 1e-3); s_v = max(np.std(ev["dv_m"][pre]), 1e-4)
    syn = copy.copy(ev)
    syn["i_m"] = io[0] + rng.normal(0, s_i, io.shape[1])
    syn["dv_m"] = dv[0] + rng.normal(0, s_v, dv.shape[1]); syn["v_m"] = ev["e"] + syn["dv_m"]
    if ev["ground"]:
        s_u = max(np.std(ev["u0"][pre]), 1e-4); syn["u0"] = u0[0] + rng.normal(0, s_u, u0.shape[1])
    syn["q_m"] = M.charge(syn["i_m"], syn["cycles"], org=syn["org"])
    res = F.fit(syn, maxiter=60, seed=1)
    m_fit, _ = F.evaluate(syn, res.x)
    J_true = float(F.objective_factory(syn)(th_true[:, None])[0])
    rec = dict(file=f, sub=recs[f]["sub"], ground=ev["ground"], names=M.names(ev["ground"]),
               theta_true=th_true.tolist(), theta_est=[float(v) for v in res.x], J_est=float(res.fun),
               J_true=J_true, EI_i=m_fit["EI_i"], EI_q=m_fit["EI_q"], EI_dv=m_fit["EI_dv"])
    with open("results/ident.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps({k: rec[k] for k in ["file", "J_est", "J_true", "EI_q"]}), flush=True)
