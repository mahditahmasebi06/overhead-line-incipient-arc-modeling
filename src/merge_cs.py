"""Reference estimates of the revision: phase-to-phase loops re-estimated with the capacitance behind the recorder
(tags c_*), ground loops unchanged (results/v2_noCs). The comparison tests (arc descriptions, element removals,
detection settings, prediction, blind recovery) remain those of results/v2_noCs (model without C_s for phase loops);
'abl_nosrc' is the previous phase-loop estimate (seed 0, without C_s) compared against the new restarts."""
import json, os, glob
R = "results"; OLD = "results/v2_noCs"
lines = lambda p: [json.loads(l) for l in open(p)] if os.path.exists(p) else []
for p in glob.glob(f"{R}/fits_*.jsonl") + glob.glob(f"{R}/vs_*.csv") + glob.glob(f"{R}/predict_*") + glob.glob(f"{R}/recover_*"):
    if "/fits_c_" not in p: os.remove(p)


def write(tag, recs):
    with open(f"{R}/fits_{tag}.jsonl", "w") as fh:
        for r in sorted(recs, key=lambda r: r["file"]): fh.write(json.dumps(r) + "\n")
    print(tag, len(recs))


for t in ["final", "seed1", "seed2", "seed3", "seed4"]:
    write(t, [r for r in lines(f"{OLD}/fits_{t}.jsonl") if r["ground"]] + [r for r in lines(f"{R}/fits_c_{t}.jsonl") if not r["ground"]])
write("abl_nosrc", [r for r in lines(f"{OLD}/fits_final.jsonl") if not r["ground"]])
for t in ["abl_nonetwork", "abl_nou0"]: write(t, lines(f"{OLD}/fits_{t}.jsonl"))
