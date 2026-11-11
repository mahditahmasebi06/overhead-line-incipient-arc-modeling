"""Mechanism ablation: every variant refitted with the same budget (40 DE generations) on the same
15 records (random, one per duplicate cluster, 4/4/3/4 per subtype). Paired comparison with 'full'."""
import glob, json, numpy as np, pandas as pd
rows = []
for path in glob.glob("results/fits_abl_*_p*.jsonl"):
    var = path.split("fits_abl_")[1].rsplit("_p", 1)[0]
    for l in open(path):
        r = json.loads(l)
        if "theta" in r:
            rows.append(dict(var=var, file=r["file"], sub=r["sub"], ground=r["ground"], J=r["J"], EI_i=r["EI_i"],
                             EI_q=r["EI_q"], EI_dv=r["EI_dv"], EI_u0=r.get("EI_u0", np.nan), strikes=r["n_strikes"]))
df = pd.DataFrame(rows)
full = df[df["var"] == "full"].set_index("file")
out = []
for v, g in df[df["var"] != "full"].groupby("var"):
    g = g.set_index("file"); common = g.index.intersection(full.index)
    dJ = g.loc[common, "J"] - full.loc[common, "J"]
    out.append(dict(variant=v, n=len(common), median_dJ=dJ.median(), mean_dJ=dJ.mean(),
                    worse_frac=(dJ > 0.02).mean(), better_frac=(dJ < -0.02).mean(),
                    dEI_q=(g.loc[common, "EI_q"] - full.loc[common, "EI_q"]).median(),
                    dEI_dv=(g.loc[common, "EI_dv"] - full.loc[common, "EI_dv"]).median(),
                    dEI_u0=(g.loc[common, "EI_u0"] - full.loc[common, "EI_u0"]).median()))
res = pd.DataFrame(out).round(3)
res.to_csv("results/ablation_summary.csv", index=False)
pd.set_option("display.width", 200)
print("full model J median:", round(full.J.median(), 3), " n =", len(full))
print(res.to_string(index=False))
print(df.pivot_table(index="file", columns="var", values="J").round(2).to_string())
