"""1D CNN on raw vibration windows. Does a deep model also learn speed, and does
physics in the input fix it? Then the same network on all six MAFAULDA conditions.

Run:  .venv/Scripts/python.exe Project/vibration/cnn.py
Reads Project/data/signals.npz (windows.py). Writes Project/cnndata.js (window.CNN).

Two tasks, each with the same runs, splits and seed as its classic-model study:
  imbalance  healthy vs imbalance, the 382 runs of zoo.py. One sigmoid output.
  six-way    all 1,951 runs, the six conditions of faults.py. Six softmax outputs.

A 2 x 2 ablation. Same network, same training budget; only the input changes.
                 level kept                 level removed
    time         time CNN                   time CNN + level norm
    angle        order-tracked CNN          order-tracked CNN + level norm   <- level-free, like the order ratios

    time   512 samples at 1,280 Hz = 0.40 s, whatever the speed
    angle  512 samples at 32 per revolution = 16 revolutions, whatever the speed
    level removal: divide each channel of each window by its own RMS. A gain that
           multiplies the whole window cancels, the CNN version of dividing by order 1.
    level kept: divide by one per-channel scale measured on the training windows.

Splits are by RECORDING, never by window: every window of a 4.88 s run lands on the same
side. A run's verdict comes from its mean window probability (>= 0.5 for imbalance, the
largest of six for six-way), so the score is per run and directly comparable with the
classic models (balanced accuracy). Fixed budget, no early stopping, nothing tuned on a test split.

Also saved, for the page:
  outputs  every test run's mean probability on the two speed splits, averaged over the seeds
  curves   training loss per epoch and the held-out score after each epoch (seed 0, slow -> fast).
           Recorded only to draw; training never sees it.
  arch     each layer's output shape and parameter count
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).parent
D = np.load(HERE.parent / "data" / "signals.npz")
CLASSES = ["normal", "imbalance", "horizontal-misalignment", "vertical-misalignment", "underhang", "overhang"]
Y = np.array([CLASSES.index(f) for f in D["fault"]])              # (1951,) 0..5; imbalance task uses 0 and 1
HZ, SEV = D["shaft_hz"], D["severity"]
F = np.load(HERE.parent / "data" / "features_all.npz")             # same runs, same order, same speeds as faults.py
assert (F["path"] == np.char.replace(D["path"], "\\", "/")).all() and np.allclose(F["shaft_hz"], HZ)
starts = np.r_[0, np.cumsum(D["angle_len"])[:-1]]
_ang = D["angle"]                                                  # read once: each D[...] access re-reads the file
SIG = {"time": D["time"],                                          # (1951, 6250, 6)
       "angle": [_ang[s:s + n] for s, n in zip(starts, D["angle_len"])]}     # list of (32*rev, 6) views
WIN, HOP_TRAIN, HOP_TEST = 512, 256, 512
EPOCHS, BATCH, SEEDS = 30, 128, (0, 1, 2)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
INPUTS = {"time CNN": ("time", False), "time CNN + level norm": ("time", True),
          "order-tracked CNN": ("angle", False), "order-tracked CNN + level norm": ("angle", True)}


def windows(domain, recs, hop):
    X, owner = [], []
    for r in recs:
        s = SIG[domain][r]
        for a in range(0, len(s) - WIN + 1, hop):
            X.append(s[a:a + WIN].T)                               # (6, 512)
            owner.append(r)
    return np.stack(X).astype(np.float32), np.array(owner)        # (m, 6, 512), (m,)


class Net(nn.Module):
    def __init__(self, n_out=1):
        super().__init__()

        def block(i, o, k):
            return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))

        self.f = nn.Sequential(block(6, 32, 15), block(32, 64, 9), block(64, 64, 9), block(64, 128, 5), block(128, 128, 5))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_out))

    def forward(self, x):                                          # (B, 6, 512)
        z = self.head(self.f(x).mean(-1))                          # global average pool -> (B, n_out)
        return z.squeeze(-1) if z.shape[-1] == 1 else z


def arch(n_out):
    """Output shape and parameter count of each layer, from a dummy window."""
    net, x, rows = Net(n_out), torch.zeros(1, 6, WIN), [["input window", [6, WIN], 0]]
    for k, b in enumerate(net.f):
        x = b(x)
        conv = b[0]
        rows.append([f"conv {conv.kernel_size[0]} taps, {conv.out_channels} filters, then halve", list(x.shape[1:]),
                     int(sum(p.numel() for p in b.parameters()))])
    rows.append(["average over time", [128], 0])
    rows.append([f"linear to {n_out} output" + ("s" if n_out > 1 else ""), [n_out], int(sum(p.numel() for p in net.head.parameters()))])
    return rows


def bal_acc(p, t):
    return float(np.mean([(p[t == c] == c).mean() for c in np.unique(t)]))


def prepare(name, tr, te):
    domain, norm = INPUTS[name]
    Xtr, otr = windows(domain, np.flatnonzero(tr), HOP_TRAIN)
    Xte, ote = windows(domain, np.flatnonzero(te), HOP_TEST)
    if norm:                                                       # per window, per channel
        Xtr /= np.sqrt((Xtr ** 2).mean(-1, keepdims=True)) + 1e-8
        Xte /= np.sqrt((Xte ** 2).mean(-1, keepdims=True)) + 1e-8
    else:                                                          # one scale per channel, from training only
        sc = np.sqrt((Xtr ** 2).mean((0, 2), keepdims=True)) + 1e-8
        Xtr, Xte = Xtr / sc, Xte / sc
    return Xtr, otr, Xte, ote


def fit(Xtr, otr, seed, k, watch=None):
    """k = 2: one sigmoid output and binary cross-entropy; k = 6: softmax and cross-entropy.
    Class-balanced either way: each class carries the same total weight.
    watch = (Xte, ote): also return the training loss and the held-out score after each epoch."""
    ytr = Y[otr]
    w = (1 / (k * np.bincount(ytr, minlength=k) / len(ytr)))[ytr].astype(np.float32)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = Net(1 if k == 2 else k).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = EPOCHS * int(np.ceil(len(Xtr) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    scaler = torch.amp.GradScaler()
    Xt, wt = torch.from_numpy(Xtr), torch.from_numpy(w)
    yt = torch.from_numpy(ytr.astype(np.float32) if k == 2 else ytr.astype(np.int64))
    lossf = (lambda z, t: nn.functional.binary_cross_entropy_with_logits(z, t, reduction="none")) if k == 2 else \
            (lambda z, t: nn.functional.cross_entropy(z, t, reduction="none"))
    curve = {"train_loss": [], "test_acc": []}
    net.train()
    for _ in range(EPOCHS):
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            xb, yb, wb = Xt[b].to(DEV), yt[b].to(DEV), wt[b].to(DEV)
            with torch.autocast(DEV, dtype=torch.float16):
                loss = (lossf(net(xb), yb) * wb).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if watch is not None:
                tot += float(loss.detach()) * len(b)
        if watch is not None:
            curve["train_loss"].append(round(tot / len(Xt), 4))
            net.train(False)
            curve["test_acc"].append(round(score(net, *watch, k)["acc"], 4))
            net.train()
    net.train(False)
    return (net, curve) if watch is not None else net


def score(net, Xte, ote, k):
    """Per run: mean window probability, then >= 0.5 (k = 2) or the largest (k = 6)."""
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.float16):
        z = torch.cat([net(torch.from_numpy(Xte[i:i + 1024]).to(DEV)).float().cpu() for i in range(0, len(Xte), 1024)])
    p = (torch.sigmoid(z) if k == 2 else torch.softmax(z, -1)).numpy()           # (m,) or (m, 6)
    recs = np.unique(ote)
    prec = np.array([p[ote == r].mean(0) for r in recs])            # (runs,) or (runs, 6)
    pick = (lambda q: (q >= 0.5).astype(int)) if k == 2 else (lambda q: q.argmax(-1))
    pr = pick(prec)
    return {"acc": bal_acc(pr, Y[recs]), "win_acc": bal_acc(pick(p), Y[ote]),
            "healthy_recall": float((pr[Y[recs] == 0] == 0).mean()), "runs": recs, "prob": prec}


def splits(rows):
    """The splits of zoo.py (rows = the 382 healthy and imbalance runs) or of faults.py (all runs):
    same seed, same order, so the CNN sees exactly the runs the classic models saw.
    Returns boolean masks over all 1,951 runs."""
    y, hz, n = Y[rows], HZ[rows], len(rows)

    def glob(m):
        g = np.zeros(len(Y), bool)
        g[rows[m]] = True
        return g

    rng = np.random.default_rng(6630)
    tr = np.zeros(n, bool)
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        tr[idx[: int(round(0.7 * len(idx)))]] = True
    cut = np.median(hz)
    S = {"shuffled": (glob(tr), glob(~tr)), "slow to fast": (glob(hz <= cut), glob(hz > cut)),
         "fast to slow": (glob(hz > cut), glob(hz <= cut))}
    order = np.argsort(hz)
    trs = np.zeros(n, bool)
    trs[order[: n // 3]] = True
    bands = [glob(np.isin(np.arange(n), bd)) for bd in np.array_split(order[n // 3:], 6)]
    return S, glob(trs), bands


def task(rows, k):
    S, trs, bands = splits(rows)
    out = {"res": {}, "sweep": {}, "outputs": {}, "curves": {}, "conf": {}, "test_runs": {}}
    for name in INPUTS:
        out["res"][name] = {}
        for s, (a, b) in S.items():
            Xtr, otr, Xte, ote = prepare(name, a, b)
            runs, secs = [], []
            for sd in SEEDS:
                t0 = time.perf_counter()
                if s == "slow to fast" and sd == SEEDS[0]:
                    net, out["curves"][name] = fit(Xtr, otr, sd, k, watch=(Xte, ote))
                else:
                    net = fit(Xtr, otr, sd, k)
                secs.append(time.perf_counter() - t0)
                runs.append(score(net, Xte, ote, k))
            acc = np.array([r["acc"] for r in runs])
            out["res"][name][s] = {"acc": round(float(acc.mean()), 4), "sd": round(float(acc.std()), 4),
                                   "runs": [round(float(v), 4) for v in acc],
                                   "win_acc": round(float(np.mean([r["win_acc"] for r in runs])), 4),
                                   "healthy_recall": round(float(np.mean([r["healthy_recall"] for r in runs])), 4),
                                   "n_train_windows": int(len(Xtr)), "secs": round(float(np.mean(secs)), 1)}
            if s != "shuffled":                                    # every test run's output, averaged over the seeds
                recs, P = runs[0]["runs"], np.mean([r["prob"] for r in runs], 0)
                pred = (P >= 0.5).astype(int) if k == 2 else P.argmax(-1)
                out["outputs"].setdefault(s, {})[name] = {
                    "p": [round(float(v), 3) for v in (P if k == 2 else P[np.arange(len(recs)), Y[recs]])],
                    "pred": pred.tolist(), "acc": round(bal_acc(pred, Y[recs]), 4)}
                out["conf"].setdefault(s, {})[name] = [[int(((Y[recs] == i) & (pred == j)).sum()) for j in range(k)] for i in range(k)]
                out["test_runs"][s] = {"rpm": [round(float(60 * HZ[r])) for r in recs], "y": Y[recs].tolist(),
                                       "severity": SEV[recs].tolist()}
            print(f"{name:<32}{s:<14} {acc.mean():.3f} ± {acc.std():.3f}   windows {out['res'][name][s]['win_acc']:.3f}"
                  f"   healthy recall {out['res'][name][s]['healthy_recall']:.2f}   {np.mean(secs):.0f}s/run", flush=True)
        # sweep: one net per seed trained on the slowest third, scored on every band
        Xtr, otr, _, _ = prepare(name, trs, ~trs)
        accs = np.zeros((len(SEEDS), len(bands)))
        for i, sd in enumerate(SEEDS):
            net = fit(Xtr, otr, sd, k)
            for j, te in enumerate(bands):
                _, _, Xte, ote = prepare(name, trs, te)
                accs[i, j] = score(net, Xte, ote, k)["acc"]
        out["sweep"][name] = [round(float(v), 4) for v in accs.mean(0)]
        print(f"{name:<32}sweep " + " ".join(f"{v:.2f}" for v in accs.mean(0)), flush=True)
    return out


def main():
    t0 = time.time()
    out = {"inputs": list(INPUTS), "params": int(sum(p.numel() for p in Net().parameters())),
           "epochs": EPOCHS, "seeds": len(SEEDS), "win": WIN, "batch": BATCH, "hop_train": HOP_TRAIN,
           "device": torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu", "arch": arch(1)}
    dst = HERE.parent / "cnndata.js"
    print("imbalance: 382 runs", flush=True)
    out.update(task(np.flatnonzero(Y <= 1), 2))
    out["minutes"] = {"imbalance": round((time.time() - t0) / 60, 1)}
    dst.write_text("window.CNN=" + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print("six-way: 1,951 runs", flush=True)
    t1 = time.time()
    out["six"] = task(np.arange(len(Y)), len(CLASSES))
    out["six"].update({"classes": CLASSES, "params": int(sum(p.numel() for p in Net(len(CLASSES)).parameters())),
                       "arch": arch(len(CLASSES))})
    out["minutes"]["six-way"] = round((time.time() - t1) / 60, 1)
    dst.write_text("window.CNN=" + json.dumps(out, separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"wrote cnndata.js in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
