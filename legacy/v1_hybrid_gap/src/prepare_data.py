"""Build data/raw.npz and data/groups.npy from the public dataset of Xiong et al.
(https://github.com/xiongsiheng/Incipient-fault-waveform-dataset).

usage:  python3 src/prepare_data.py /path/to/Incipient-fault-waveform-dataset

raw.npz   : X (236, 1312, 7) float32 [Ia Ib Ic In Va Vb Vc], y (class 0..3 = SIF MIF PF TD), ys (subtype 0..11)
groups.npy: near-duplicate cluster id per record (connected components of the graph whose edges join records
            with the same class label and a maximum normalised cross-correlation of the four current
            channels above 0.9)
"""
import os, sys, numpy as np
from numpy.fft import rfft, irfft

root = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Incipient-fault-waveform-dataset")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(out, exist_ok=True)
y = np.array(open(f"{root}/label.txt").read().split(), int)
ys = np.array(open(f"{root}/label_subtype.txt").read().split(), int)
X = np.stack([np.loadtxt(f"{root}/waveform/{i + 1}.txt") for i in range(len(y))]).astype(np.float32)
np.savez_compressed(os.path.join(out, "raw.npz"), X=X, y=y, ys=ys)

I = X[:, :, :4].astype(float); I -= I.mean(1, keepdims=True); I /= np.linalg.norm(I, axis=1, keepdims=True) + 1e-9
N = len(X); S = np.zeros((N, N)); Fq = rfft(I, n=2 * X.shape[1], axis=1)
for i in range(N):
    S[i] = irfft(Fq[i][None] * np.conj(Fq), axis=1).sum(2).max(1) / 4
np.fill_diagonal(S, 0)
parent = list(range(N))
def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]; a = parent[a]
    return a
for i, j in np.argwhere(np.triu((S > 0.9) & (y[:, None] == y[None]))):
    parent[find(i)] = find(j)
roots = [find(i) for i in range(N)]
ids = {r: k for k, r in enumerate(dict.fromkeys(roots))}
groups = np.array([ids[r] for r in roots])
np.save(os.path.join(out, "groups.npy"), groups)
print(f"{N} records, {groups.max() + 1} clusters -> {os.path.abspath(out)}")
