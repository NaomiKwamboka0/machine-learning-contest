"""1D CNN that reads the whole spectrum, to blend with LightGBM.

python src/cnn.py [--epochs N]

LightGBM only sees the numbers I chose to measure. The CNN gets the full picture:
- the amplitude and envelope spectra re-drawn on an order axis (0 to 12X), so a fault
  lands in the same place for every machine whatever its speed;
- the same two spectra in Hz, where hum lines and the bearing ringing band sit;
- my 93+ hand-made features, so it starts from what the trees already know.

Same 5 folds, seed and suspect-label mask as train.py, so its out-of-fold scores can be
compared and blended directly. Writes outputs/cnn_oof_proba.npy and cnn_test_proba.npy.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from data_io import LABELS, load_all
from features import add_group_zscores, amplitude_spectrum, envelope_spectrum
from train import CACHE, N_FOLDS, OUT, SEED, cached_features

N_ORD = 480
ORD_MAX = 12.0
N_HZ = 1024
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def log_spectra(X, name):
    """Log amplitude and envelope spectra, 1 Hz bins (0..1023 Hz). Cached, git-ignored."""
    p = CACHE / f"{name}.npz"
    if p.exists():
        z = np.load(p, allow_pickle=False)
        return z["spec"], z["env"]
    specs, envs = [], []
    for i in range(0, len(X), 4000):
        x = X[i:i + 4000].astype(np.float32)
        specs.append(np.log(amplitude_spectrum(x)[:, :N_HZ] + 1e-5).astype(np.float16))
        envs.append(np.log(envelope_spectrum(x)[0][:, :N_HZ] + 1e-6).astype(np.float16))
    spec, env = np.concatenate(specs), np.concatenate(envs)
    np.savez(p, spec=spec, env=env)
    return spec, env


def to_orders(hz, f1, jitter=None):
    """Re-sample Hz spectra (B, C, 1024) onto an order axis by linear interpolation.
    jitter scales the speed a little (rpm is only +-0.5% accurate), as augmentation."""
    orders = torch.linspace(0.05, ORD_MAX, N_ORD, device=hz.device)
    f = f1 if jitter is None else f1 * jitter
    pos = (orders[None, :] * f[:, None]).clamp(0, N_HZ - 1.001)
    lo = pos.floor().long()
    frac = (pos - lo)[:, None, :]
    idx = lo[:, None, :].expand(-1, hz.shape[1], -1)
    a = torch.gather(hz, 2, idx)
    b = torch.gather(hz, 2, idx + 1)
    return a + (b - a) * frac


def branch(c_in):
    layers, c = [], c_in
    for c_out in (32, 64, 96, 128):
        layers += [nn.Conv1d(c, c_out, 7, padding=3), nn.BatchNorm1d(c_out), nn.GELU(),
                   nn.Conv1d(c_out, c_out, 5, padding=2), nn.BatchNorm1d(c_out), nn.GELU(),
                   nn.MaxPool1d(2)]
        c = c_out
    return nn.Sequential(*layers)


class Net(nn.Module):
    def __init__(self, n_tab):
        super().__init__()
        self.ord = branch(2)
        self.hz = branch(2)
        self.tab = nn.Sequential(nn.Linear(n_tab, 192), nn.BatchNorm1d(192), nn.GELU(), nn.Dropout(0.2))
        self.head = nn.Sequential(nn.Linear(128 * 4 + 192, 256), nn.GELU(), nn.Dropout(0.3),
                                  nn.Linear(256, len(LABELS)))

    def forward(self, hz, f1, tab, jitter=None):
        o = self.ord(to_orders(hz, f1, jitter))
        h = self.hz(hz)
        pool = lambda z: torch.cat([z.mean(2), z.amax(2)], 1)
        return self.head(torch.cat([pool(o), pool(h), self.tab(tab)], 1))


def predict(net, hz, f1, tab, bs=1024):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(hz), bs):
            out.append(Fn.softmax(net(hz[i:i + bs], f1[i:i + bs], tab[i:i + bs]), 1).cpu())
    return torch.cat(out).numpy()


def fit_fold(hz, f1, tab, y, tr, epochs, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(tab.shape[1]).to(DEV)
    counts = np.bincount(y[tr], minlength=len(LABELS))
    cw = torch.tensor(len(tr) / (len(LABELS) * counts), dtype=torch.float32, device=DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    bs = 256
    steps = epochs * int(np.ceil(len(tr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.2)
    yt = torch.tensor(y, device=DEV)
    for _ in range(epochs):
        net.train()
        perm = torch.tensor(np.random.permutation(tr), device=DEV)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            jit = 1 + 0.004 * torch.randn(len(b), device=DEV)
            loss = Fn.cross_entropy(net(hz[b], f1[b], tab[b], jit), yt[b], weight=cw,
                                    label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--folds", type=int, default=N_FOLDS, help="run only the first N folds (for quick tests)")
    ap.add_argument("--resume", action="store_true", help="keep folds already saved in cache/cnn_partial.npz")
    args = ap.parse_args()
    t0 = time.time()

    X_tr, X_te, train, test, bearings = load_all()
    y = np.array([LABELS.index(v) for v in train["label"]])
    F = cached_features("train_v1", None)
    Ft = cached_features("test_v1", None)
    F, Ft = add_group_zscores(F, Ft)
    s_tr, e_tr = log_spectra(X_tr, "spec_train")
    s_te, e_te = log_spectra(X_te, "spec_test")
    print(f"spectra ready in {time.time()-t0:.0f}s, device {DEV}", flush=True)

    # scaling statistics from train+test together, no labels used
    allT = np.vstack([F.to_numpy(np.float32), Ft.to_numpy(np.float32)])
    mu, sd = allT.mean(0), allT.std(0) + 1e-6
    sm, ss = float(np.mean(s_tr, dtype=np.float32)), float(np.std(s_tr, dtype=np.float32))
    em, es = float(np.mean(e_tr, dtype=np.float32)), float(np.std(e_tr, dtype=np.float32))

    def tensors(s, e, Fx, meta):
        hz = np.stack([(s.astype(np.float32) - sm) / ss, (e.astype(np.float32) - em) / es], 1)
        tab = np.clip((Fx.to_numpy(np.float32) - mu) / sd, -8, 8)
        f1 = meta["rpm"].to_numpy(np.float32) / 60.0
        return (torch.tensor(hz, device=DEV), torch.tensor(f1, device=DEV), torch.tensor(tab, device=DEV))

    hz, f1, tab = tensors(s_tr, e_tr, F, train)
    hz_t, f1_t, tab_t = tensors(s_te, e_te, Ft, test)

    oof_raw = np.load(OUT / "oof_proba_before_cleaning.npy")
    suspect = (oof_raw[np.arange(len(y)), y] < 0.05) & (oof_raw.max(1) > 0.9)

    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros((len(y), len(LABELS)))
    test_p = np.zeros((len(test), len(LABELS)))
    done = np.zeros(len(y), bool)
    if args.resume:
        z = np.load(CACHE / "cnn_partial.npz", allow_pickle=False)
        oof, test_p, done = z["oof"], z["test"], z["done"]
    for k, (tr, va) in enumerate(skf.split(F, y)):
        if k >= args.folds:
            break
        if done[va].all():
            continue
        tr = tr[~suspect[tr]]
        for s in range(args.seeds):
            net = fit_fold(hz, f1, tab, y, tr, args.epochs, SEED + 100 * k + s)
            oof[va] += predict(net, hz[va], f1[va], tab[va]) / args.seeds
            test_p += predict(net, hz_t, f1_t, tab_t) / (args.seeds * N_FOLDS)
        done[va] = True
        np.savez(CACHE / "cnn_partial.npz", oof=oof, test=test_p, done=done)
        print(f"fold {k}: macro-F1 {f1_score(y[va], oof[va].argmax(1), average='macro'):.4f}"
              f"  ({time.time()-t0:.0f}s)", flush=True)

    s = f1_score(y[done], oof[done].argmax(1), average="macro")
    print(f"CNN OOF macro-F1 {s:.4f} on {done.sum()} rows")
    if done.all():
        np.save(OUT / "cnn_oof_proba.npy", oof)
        np.save(OUT / "cnn_test_proba.npy", test_p)
        print("wrote", OUT / "cnn_oof_proba.npy")


if __name__ == "__main__":
    main()
