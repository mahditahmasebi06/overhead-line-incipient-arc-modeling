"""Reference estimates of version 3 (class reference models).
Ground loops: unchanged estimates and tests of the previous stage (results/v2_noCs, ground-loop lines; the ground-loop
model is identical). Phase-to-phase loops, arc on the monitored feeder (tags e_f_*) and arc behind the recorder
(tags e_b_*): re-estimated with the reference models of their class. The merged files carry the usual tags so that
summary.py treats all classes alike. Previous merged files are kept in results/v3_prev/."""
import json, os, glob, shutil
R = "results"; OLD = "results/v2_noCs"; os.makedirs(f"{R}/v3_prev", exist_ok=True)
lines = lambda p: [json.loads(l) for l in open(p)] if os.path.exists(p) else []
for p in glob.glob(f"{R}/fits_*.jsonl") + glob.glob(f"{R}/vs_*.csv") + glob.glob(f"{R}/predict_*") + glob.glob(f"{R}/recover_*"):
    b = os.path.basename(p)
    if b.startswith(("fits_e_", "fits_p_", "predict_e", "recover_e")): continue
    shutil.move(p, f"{R}/v3_prev/{b}")
G = lambda tag: [r for r in lines(f"{OLD}/fits_{tag}.jsonl") if r["ground"]]
Fd = lambda tag: lines(f"{R}/fits_e_f_{tag}.jsonl")
Bh = lambda tag: lines(f"{R}/fits_e_b_{tag}.jsonl")


def write(tag, recs, pre="fits"):
    with open(f"{R}/{pre}_{tag}.jsonl", "w") as fh:
        for r in sorted(recs, key=lambda r: r["file"]): fh.write(json.dumps(r) + "\n")
    print(tag, len(recs))


for t in ["final", "seed1", "seed2", "seed3", "seed4"]:
    write(t, G(t) + Fd(t) + Bh(t))
# arc equations: the reference equation of a class has no alternative entry
write("arc_mayr", Fd("arc_mayr"))
write("arc_mayr_g", G("arc_mayr_g") + Bh("arc_mayr_g"))
for e in ["resistor", "cassie", "schavemaker", "schwarz", "kizilcay", "habedank"]:
    write(f"arc_{e}", G(f"arc_{e}") + Fd(f"arc_{e}") + Bh(f"arc_{e}"))
# element removals; the anti-aliasing filter is added for ground loops and removed for the feeder class
write("abl_nolocalcap", G("abl_nolocalcap") + Fd("abl_nolocalcap") + Bh("abl_nolocalcap"))
write("abl_novsensor", G("abl_novsensor") + Fd("abl_novsensor") + Bh("abl_novsensor"))
write("abl_noct", G("abl_noct") + Fd("abl_noct"))
write("abl_aa", G("abl_aa1600") + Fd("abl_noaa"))
write("abl_point", G("abl_point") + Fd("abl_point"))
write("abl_src", Fd("abl_src"))          # P-F with a capacitance at the recorder node
for t in ["abl_nonetwork", "abl_nou0"]: write(t, G(t))
# detection and pre-processing settings
for t in ["win_kr05", "win_kr20", "win_pre1", "win_pre3"]: write(t, G(t) + Fd(t) + Bh(t))
for t in ["win_gap2", "win_gap8"]: write(t, G(t) + Fd(t))
for t in ["win_slow31", "win_slow61"]: write(t, G(t))
for t in ["win_bgap20", "win_bgap82"]: write(t, Bh(t))
# prediction and blind recovery
write("p", [r for r in lines(f"{OLD}/predict_p.jsonl") if r["ground"]] + lines(f"{R}/predict_e.jsonl"), pre="predict")
write("r", [r for r in lines(f"{OLD}/recover_r.jsonl") if r["ground"]] + lines(f"{R}/recover_e.jsonl"), pre="recover")
