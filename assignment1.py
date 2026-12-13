"""
CSE 258 Assignment 1 -- solutions for all six tasks.

Usage:   python assignment1.py [task numbers ...]      (default: all tasks 1-6)
Train/test csv files are read from DATA (env A1_DATA, else the folder of this file or its parent);
task_N_predictions.csv files are written to the current directory. Held-out validation
scores are printed along the way.

SECTIONS
  Shared            : numba item-item co-occurrence features, popularity-sampled BPR,
                      biased MF, base rating features, kNN rating features
  Tasks 1, 3        : run_rating -- out-of-fold stacked LightGBM regressor
  Tasks 2, 4, 5     : run_pair   -- recommender-model scores (BPR variants, ALS, FISM, FPMC, SASRec, BERT4Rec,
                                    EASE, time-aware models) + co-occurrence features, stacked by LightGBM
                                    (pointwise + pairwise) trained on held-out positives vs popularity-sampled
                                    negatives; final score = 3 LightGBM pairs + CatBoost + siamese MLP
  Task 6            : run_delta  -- LightGBM (L1 / median) x3 + MLP on gap history + item-timing features,
                                    with an end-of-activity correction, averaged 50/50 with a second
                                    LightGBM model trained on "virtual end date" pseudo-targets

Requires: numpy pandas scipy scikit-learn lightgbm catboost numba implicit torch
"""
import os, sys, time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np, pandas as pd, numba as nb, scipy.sparse as sp, lightgbm as lgb
from scipy.linalg import lapack           # EASE (tasks 2, 4)
from implicit.als import AlternatingLeastSquares
from implicit.bpr import BayesianPersonalizedRanking
import torch, torch.nn as nn          # SASRec (task 5)

_here = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('A1_DATA') or next((d for d in (_here, os.path.dirname(_here), os.getcwd())
                                         if os.path.exists(os.path.join(d, 'tasks_1_2_train.csv'))), _here)
TOFF = 70_000_000_000
SH = 1 << 38


# ===== SHARED (tasks 2, 4, 5): item-item co-occurrence features (numba) =====

NF = 24
FEAT_NAMES = ['co_sum', 'co_max', 'co_mean', 'co_top5', 'co_cnt_pos', 'cow_sum', 'cow_max',
              'cp_sum', 'cp_max',                    # conditional prob P(h|c)-style
              'tw_sum', 'tw_max', 'tw_near1', 'tw_near3',   # time-aware (query time)
              'last1', 'last3', 'last10',            # cosine with most recent items (order)
              'tr1', 'tr3', 'trn_last1', 'trb_last1', 'nx1', 'nx3', 'cos_next1', 'ins_frac']  # transitions (sequence)


def csr(groups, n, *arrs, order_key=None):
    """group rows by `groups` (0..n-1), within group sorted by order_key."""
    o = np.lexsort((order_key, groups)) if order_key is not None else np.argsort(groups, kind='stable')
    ptr = np.zeros(n + 1, np.int64)
    np.cumsum(np.bincount(groups, minlength=n), out=ptr[1:])
    return ptr, [a[o] for a in arrs]


@nb.njit(cache=True)
def _kernel(uptr, uitem, utime, iptr, iuser, ipos, cnt_i, cnt_u, cand_order, qu, qc, qt, has_time, out, alpha, tau):
    ni = cnt_i.shape[0]
    co = np.zeros(ni)       # cosine-ish co-count (unweighted)
    cow = np.zeros(ni)      # user-weighted co-count
    tr = np.zeros(ni)       # transitions h -> c (h before c, weighted by 1/dist)
    trb = np.zeros(ni)      # h immediately before c
    tra = np.zeros(ni)      # h immediately after c
    touched = np.zeros(ni, np.int64)
    nq = cand_order.shape[0]
    k = 0
    while k < nq:
        c = qc[cand_order[k]]
        k2 = k
        while k2 < nq and qc[cand_order[k2]] == c:
            k2 += 1
        nt = 0
        for p in range(iptr[c], iptr[c + 1]):
            v = iuser[p]
            pv = ipos[p]
            s, e = uptr[v], uptr[v + 1]
            w = 1.0 / (cnt_u[v] ** alpha)
            for q in range(s, e):
                h = uitem[q]
                if h == c:
                    continue
                if co[h] == 0.0:
                    touched[nt] = h; nt += 1
                co[h] += 1.0
                cow[h] += w
                d = (q - s) - pv
                if d < 0 and d >= -5:
                    tr[h] += 1.0 / (-d)
                if d > 0 and d <= 5:
                    tra[h] += 1.0 / d
                if d == -1:
                    trb[h] += 1.0
        nc = cnt_i[c]
        for kk in range(k, k2):
            j = cand_order[kk]
            u = qu[j]
            s, e = uptr[u], uptr[u + 1]
            n = e - s
            ssum = 0.0; smax = 0.0; npos = 0; wsum = 0.0; wmax = 0.0; cps = 0.0; cpm = 0.0
            tws = 0.0; twm = 0.0; twn1 = 0.0; twn3 = 0.0
            top = np.zeros(5)
            l1 = 0.0; l3 = 0.0; l10 = 0.0; tr1 = 0.0; tr3 = 0.0; trn1 = 0.0; trb1 = 0.0
            # nearest-in-time indices to query time
            best1 = -1; bestd = 1e30
            ins = e
            if has_time:
                ins = s
                while ins < e and utime[ins] < qt[j]:
                    ins += 1
            nx1 = 0.0; nx3 = 0.0; cnext = 0.0
            for q in range(s, e):
                h = uitem[q]
                if h == c or nc == 0:
                    continue
                den = np.sqrt(nc * cnt_i[h])
                cs = co[h] / den
                ssum += cs
                if cs > smax: smax = cs
                if cs > 0: npos += 1
                # top5
                if cs > top[4]:
                    top[4] = cs
                    for z in range(4, 0, -1):
                        if top[z] > top[z - 1]:
                            tmp = top[z]; top[z] = top[z - 1]; top[z - 1] = tmp
                cw = cow[h] / den
                wsum += cw
                if cw > wmax: wmax = cw
                cp = co[h] / (cnt_i[h] + 5.0)
                cps += cp
                if cp > cpm: cpm = cp
                if has_time:
                    dt = abs(qt[j] - utime[q]) / 86400.0
                    tw = cs * np.exp(-dt / tau)
                    tws += tw
                    if tw > twm: twm = tw
                    if dt < bestd:
                        bestd = dt; best1 = q
                pos_from_end = ins - 1 - q
                if pos_from_end >= 0:
                    if pos_from_end < 1: l1 += cs
                    if pos_from_end < 3: l3 += cs / 3.0
                    if pos_from_end < 10: l10 += cs / 10.0
                    if pos_from_end < 1:
                        tr1 += tr[h]; trn1 += tr[h] / (cnt_i[h] + 5.0); trb1 += trb[h]
                    if pos_from_end < 3: tr3 += tr[h] / (pos_from_end + 1.0)
                else:
                    da = q - ins
                    if da < 1:
                        nx1 += tra[h]; cnext += cs
                    if da < 3:
                        nx3 += tra[h] / (da + 1.0)
            if has_time and best1 >= 0:
                # cosine with the 1 / 3 items nearest in time to the query
                twn1 = co[uitem[best1]] / np.sqrt(nc * cnt_i[uitem[best1]]) if uitem[best1] != c else 0.0
                lo = max(s, best1 - 1); hi = min(e, best1 + 2)
                acc = 0.0
                for q in range(lo, hi):
                    h = uitem[q]
                    if h != c:
                        acc += co[h] / np.sqrt(nc * cnt_i[h])
                twn3 = acc
            o = out[j]
            o[0] = ssum; o[1] = smax; o[2] = ssum / max(n, 1); o[3] = top.sum(); o[4] = npos / max(n, 1)
            o[5] = wsum; o[6] = wmax; o[7] = cps; o[8] = cpm
            o[9] = tws; o[10] = twm; o[11] = twn1; o[12] = twn3
            o[13] = l1; o[14] = l3; o[15] = l10; o[16] = tr1; o[17] = tr3; o[18] = trn1; o[19] = trb1
            o[20] = nx1; o[21] = nx3; o[22] = cnext; o[23] = (ins - s) / max(n, 1)
        for z in range(nt):
            h = touched[z]
            co[h] = 0.0; cow[h] = 0.0; tr[h] = 0.0; trb[h] = 0.0; tra[h] = 0.0
        k = k2
    return out


def knn_features(U, I, T, nu, ni, qu, qc, qt=None, alpha=0.5, tau=180.0):
    """U, I, T: training interactions (ints). Sequence order = timestamp order within user."""
    uptr, (uitem, utime) = csr(U, nu, I, T, order_key=T)
    # position of each interaction within its user's sequence
    pos_in_user = np.arange(len(uitem)) - np.repeat(uptr[:-1], np.diff(uptr))
    users_sorted = np.repeat(np.arange(nu), np.diff(uptr))
    iptr, (iuser, ipos) = csr(uitem, ni, users_sorted, pos_in_user)
    cnt_i = np.diff(iptr).astype(np.float64); cnt_u = np.diff(uptr).astype(np.float64)
    order = np.argsort(qc, kind='stable')
    has_time = qt is not None
    qt_ = qt.astype(np.float64) if has_time else np.zeros(len(qu))
    out = np.zeros((len(qu), NF))
    _kernel(uptr, uitem, utime.astype(np.float64), iptr, iuser, ipos, cnt_i, cnt_u, order,
            qu.astype(np.int64), qc.astype(np.int64), qt_, has_time, out, alpha, tau)
    return {n: out[:, k] for k, n in enumerate(FEAT_NAMES)}


# ===== SHARED (tasks 2, 4, 5): BPR with popularity-sampled negatives =====


@nb.njit(cache=True)
def _epoch(U, I, order, P, Q, bi, lr, reg, regb, seed, pop_frac, ni):
    np.random.seed(seed)
    k = P.shape[1]
    n = U.shape[0]
    loss = 0.0
    for t in range(order.shape[0]):
        idx = order[t]
        u = U[idx]; i = I[idx]
        if np.random.random() < pop_frac:
            j = I[np.random.randint(n)]
        else:
            j = np.random.randint(ni)
        if j == i:
            continue
        x = bi[i] - bi[j]
        for f in range(k):
            x += P[u, f] * (Q[i, f] - Q[j, f])
        if x > 30: z = 0.0
        elif x < -30: z = 1.0
        else: z = 1.0 / (1.0 + np.exp(x))
        loss += np.log1p(np.exp(-x)) if x > -30 else -x
        bi[i] += lr * (z - regb * bi[i])
        bi[j] += lr * (-z - regb * bi[j])
        for f in range(k):
            pu = P[u, f]; qi = Q[i, f]; qj = Q[j, f]
            P[u, f] += lr * (z * (qi - qj) - reg * pu)
            Q[i, f] += lr * (z * pu - reg * qi)
            Q[j, f] += lr * (-z * pu - reg * qj)
    return loss / order.shape[0]


def fit_popbpr(U, I, nu, ni, k=64, epochs=30, lr=0.05, reg=0.01, regb=0.01, pop_frac=1.0, seed=0, decay=0.95):
    rng = np.random.default_rng(seed)
    P = rng.normal(0, 0.01, (nu, k)); Q = rng.normal(0, 0.01, (ni, k)); bi = np.zeros(ni)
    U = U.astype(np.int64); I = I.astype(np.int64)
    for ep in range(epochs):
        order = rng.permutation(len(U)).astype(np.int64)
        _epoch(U, I, order, P, Q, bi, lr, reg, regb, seed * 1000 + ep, pop_frac, ni)
        lr *= decay
    return P, Q, bi


def pbscore(P, Q, bi, qu, qi):
    return np.einsum('ij,ij->i', P[qu], Q[qi]) + bi[qi]


# ===== TASK 5 (sequential): Factorized Personalized Markov Chain (FPMC) =====
# score(u, l, i) = b_i + <UI_u, IU_i> + <LI_l, IL_i>     (l = the user's previous item)


@nb.njit(cache=True)
def _epoch_fpmc(U, P, I, order, UI, IU, LI, IL, bi, lr, reg, seed, allI):
    np.random.seed(seed)
    k = UI.shape[1]
    n = allI.shape[0]
    for t in range(order.shape[0]):
        idx = order[t]
        u = U[idx]; l = P[idx]; i = I[idx]
        j = allI[np.random.randint(n)]
        if j == i:
            continue
        x = bi[i] - bi[j]
        for f in range(k):
            x += UI[u, f] * (IU[i, f] - IU[j, f])
        if l >= 0:
            for f in range(k):
                x += LI[l, f] * (IL[i, f] - IL[j, f])
        if x > 30: z = 0.0
        elif x < -30: z = 1.0
        else: z = 1.0 / (1.0 + np.exp(x))
        bi[i] += lr * (z - reg * bi[i]); bi[j] += lr * (-z - reg * bi[j])
        for f in range(k):
            uf = UI[u, f]; a = IU[i, f]; b = IU[j, f]
            UI[u, f] += lr * (z * (a - b) - reg * uf)
            IU[i, f] += lr * (z * uf - reg * a)
            IU[j, f] += lr * (-z * uf - reg * b)
        if l >= 0:
            for f in range(k):
                lf = LI[l, f]; a = IL[i, f]; b = IL[j, f]
                LI[l, f] += lr * (z * (a - b) - reg * lf)
                IL[i, f] += lr * (z * lf - reg * a)
                IL[j, f] += lr * (-z * lf - reg * b)


def sequences(U, I, T, nu):
    """sort interactions by (user, time); return users, items, previous item (-1 for a user's first)."""
    o = np.lexsort((T, U)); u = U[o]; i = I[o]
    prev = np.r_[-1, i[:-1]]; prev[np.r_[True, u[1:] != u[:-1]]] = -1
    last = np.full(nu, -1); last[u] = i            # last write wins = most recent item
    return u, i, prev, last


def fit_fpmc(U, I, T, nu, ni, k=64, epochs=40, lr=0.05, reg=0.01, seed=0, decay=0.95):
    u, i, prev, last = sequences(U, I, T, nu)
    rng = np.random.default_rng(seed)
    UI = rng.normal(0, 0.01, (nu, k)); IU = rng.normal(0, 0.01, (ni, k))
    LI = rng.normal(0, 0.01, (ni, k)); IL = rng.normal(0, 0.01, (ni, k)); bi = np.zeros(ni)
    for ep in range(epochs):
        _epoch_fpmc(u.astype(np.int64), prev.astype(np.int64), i.astype(np.int64), rng.permutation(len(u)).astype(np.int64),
               UI, IU, LI, IL, bi, lr, reg, seed * 1000 + ep, i.astype(np.int64))
        lr *= decay
    return dict(UI=UI, IU=IU, LI=LI, IL=IL, bi=bi, last=last)


def fpmc_scores(M, qu, qi):
    """returns (full FPMC score, MF part, Markov-chain part) for user qu, candidate qi."""
    mf = np.einsum('ij,ij->i', M['UI'][qu], M['IU'][qi])
    l = M['last'][qu]
    mc = np.where(l >= 0, np.einsum('ij,ij->i', M['LI'][np.maximum(l, 0)], M['IL'][qi]), 0.0)
    return M['bi'][qi] + mf + mc, mf, mc


# ===== TASK 5 (sequential): SASRec self-attention sequential recommender (PyTorch) =====
# SASRec (Kang & McAuley 2018): causal self-attention over the user's item sequence.


class SASRec(nn.Module):
    def __init__(self, n_items, d=64, maxlen=50, n_layers=2, n_heads=2, dropout=0.2):
        super().__init__()
        self.item = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.pos = nn.Embedding(maxlen, d)
        layer = nn.TransformerEncoderLayer(d, n_heads, d * 2, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d); self.drop = nn.Dropout(dropout); self.maxlen = maxlen
        self.register_buffer('mask', torch.triu(torch.ones(maxlen, maxlen, dtype=torch.bool), 1))
        nn.init.normal_(self.item.weight, std=0.02); nn.init.normal_(self.pos.weight, std=0.02)   # default N(0,1) is far too large
        with torch.no_grad():
            self.item.weight[0].zero_()

    def forward(self, seq):                       # seq: (B, L) item ids (+1), 0 = padding, left-padded
        L = seq.shape[1]
        x = self.item(seq) * (self.item.embedding_dim ** 0.5) + self.pos(torch.arange(L, device=seq.device))
        x = self.drop(x) * (seq > 0).unsqueeze(-1)
        h = self.enc(x, mask=self.mask[:L, :L], is_causal=True)
        return self.norm(h)


def build_sequences(U, I, T, nu, maxlen):
    """left-padded matrix of each user's most recent maxlen+1 items (ids +1)."""
    o = np.lexsort((T, U)); u = U[o]; i = I[o] + 1
    cnt = np.bincount(u, minlength=nu); ends = np.cumsum(cnt)
    S = np.zeros((nu, maxlen + 1), np.int64)
    pos_from_end = ends[u] - 1 - np.arange(len(u))          # 0 = last
    keep = pos_from_end <= maxlen
    S[u[keep], maxlen - pos_from_end[keep]] = i[keep]
    return S


def fit_sasrec(U, I, T, nu, ni, d=64, maxlen=50, epochs=30, batch=256, lr=1e-3, dropout=0.2, l2=0.0, seed=0,
               device=None, log=print, n_layers=2):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    device = device or ('mps' if torch.backends.mps.is_available() else 'cpu')
    S = build_sequences(U, I, T, nu, maxlen)
    trainable = np.flatnonzero((S[:, :-1] > 0).any(1) & (S[:, -1] > 0) & ((S > 0).sum(1) >= 2))
    pop_items = (I + 1).astype(np.int64)                        # popularity-proportional negatives
    model = SASRec(ni, d, maxlen, n_layers=n_layers, dropout=dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2)
    St = torch.from_numpy(S)
    for ep in range(epochs):
        model.train(); t0 = time.time(); tot = 0.0
        perm = rng.permutation(trainable)
        for b in range(0, len(perm), batch):
            idx = perm[b:b + batch]
            seq = St[idx, :-1].to(device); tgt = St[idx, 1:].to(device)
            neg = torch.from_numpy(pop_items[rng.integers(0, len(pop_items), tgt.shape)]).to(device)
            h = model(seq)
            pl = (h * model.item(tgt)).sum(-1); nl = (h * model.item(neg)).sum(-1)
            valid = (tgt > 0) & (seq > 0)
            loss = -(torch.nn.functional.logsigmoid(pl - nl) * valid).sum() / valid.sum()   # BPR-style pairwise loss
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        if ep % 5 == 4 or ep == epochs - 1:
            log(f'    sasrec epoch {ep+1} loss {tot / (len(perm) / batch):.4f} ({time.time()-t0:.0f}s/epoch)')
    model.eval()
    return model, S, device


@torch.no_grad()
def sasrec_scores(model, S, device, qu, qi, batch=4096):
    """score candidate qi for user qu given the user's full (training) sequence."""
    out = np.zeros(len(qu)); seqs = torch.from_numpy(S[:, 1:])   # last maxlen items
    for b in range(0, len(qu), batch):
        u = qu[b:b + batch]
        h = model(seqs[u].to(device))[:, -1, :]
        e = model.item(torch.from_numpy(qi[b:b + batch] + 1).to(device))
        out[b:b + batch] = (h * e).sum(-1).cpu().numpy()
    return out


# ===== TASK 2: EASE, a closed-form linear item-item autoencoder =====
# EASE (Steck 2019): B[j, c] = -P[j, c] / P[c, c], P = (X^T X + lam I)^-1. More items than users, so by Woodbury
# everything comes from Kinv = (X X^T + lam I)^-1:  score(u, c) = -(sum_{v in readers(c)} Kinv[u, v]) / P[c, c].


@nb.njit(parallel=True)
def _diagP(Kinv, iptr, iuser, items, lam, out):
    for z in nb.prange(items.shape[0]):
        c = items[z]; s = 0.0
        for a in range(iptr[c], iptr[c + 1]):
            v = iuser[a]
            for b in range(iptr[c], iptr[c + 1]):
                s += Kinv[v, iuser[b]]
        out[c] = (1.0 - s) / lam


@nb.njit(parallel=True)
def _xP(Kinv, iptr, iuser, qu, qc, out):
    for j in nb.prange(qu.shape[0]):
        u = qu[j]; c = qc[j]; s = 0.0
        for a in range(iptr[c], iptr[c + 1]):
            s += Kinv[u, iuser[a]]
        out[j] = s


def fit_ease(U, I, nu, ni, lam=100.0, block=2000):
    X = sp.csr_matrix((np.ones(len(U), np.float32), (U, I)), shape=(nu, ni)); X.data[:] = 1.0
    K = np.empty((nu, nu), np.float32)
    for s in range(0, nu, block):
        K[:, s:s + block] = X @ X[s:s + block].toarray().T
    K[np.diag_indices(nu)] += lam
    c, info = lapack.spotrf(K.T, lower=0, overwrite_a=1, clean=0); assert info == 0
    c, info = lapack.spotri(c, lower=0, overwrite_c=1); assert info == 0
    Kinv = c.T                # c (Fortran order) holds the upper triangle; this C-order view holds the lower one
    _symmetrize_lower(Kinv)
    Xc = X.tocsc()
    return dict(Kinv=Kinv, iptr=Xc.indptr.astype(np.int64), iuser=Xc.indices.astype(np.int64), lam=lam, ni=ni)


@nb.njit(parallel=True)
def _symmetrize_lower(K):
    n = K.shape[0]
    for i in nb.prange(n):
        for j in range(i + 1, n):
            K[i, j] = K[j, i]


def ease_scores(M, qu, qi):
    items = np.unique(qi).astype(np.int64)
    dP = np.full(M['ni'], 1.0 / M['lam']); _diagP(M['Kinv'], M['iptr'], M['iuser'], items, M['lam'], dP)
    xp = np.zeros(len(qu)); _xP(M['Kinv'], M['iptr'], M['iuser'], qu.astype(np.int64), qi.astype(np.int64), xp)
    return -xp / dP[qi]


# ===== TASK 4 (time-aware): time-aware BPR and FISM-style BPR =====
#  - time-aware BPR: score(u,i,t) = b_i + b_{i,halfyear(t)} + <P_u, Q_i + Q_{i,year(t)}>
#  - FISM-style ("SVD++-like") BPR: user = |H_u|^-alpha * sum of W_j over the user's other items; score = b_i + <user, Q_i>

T0 = 1104537600.0          # 2005-01-01
HALF = 182.5 * 86400.0


def tbins(t):
    hb = np.clip(((t - T0) // HALF), 0, 27).astype(np.int64)
    return hb, hb // 2


@nb.njit(cache=True)
def _tbpr_epoch(U, I, HB, YB, order, P, Q, QY, bi, bh, lr, reg, seed, allI):
    np.random.seed(seed)
    k = P.shape[1]; n = allI.shape[0]
    for t in range(order.shape[0]):
        idx = order[t]
        u = U[idx]; i = I[idx]; h = HB[idx]; y = YB[idx]
        j = allI[np.random.randint(n)]
        if j == i:
            continue
        x = bi[i] - bi[j] + bh[i, h] - bh[j, h]
        for f in range(k):
            x += P[u, f] * (Q[i, f] + QY[i, y, f] - Q[j, f] - QY[j, y, f])
        z = 0.0 if x > 30 else (1.0 if x < -30 else 1.0 / (1.0 + np.exp(x)))
        bi[i] += lr * (z - reg * bi[i]); bi[j] += lr * (-z - reg * bi[j])
        bh[i, h] += lr * (z - 10 * reg * bh[i, h]); bh[j, h] += lr * (-z - 10 * reg * bh[j, h])
        for f in range(k):
            pu = P[u, f]; qi = Q[i, f] + QY[i, y, f]; qj = Q[j, f] + QY[j, y, f]
            P[u, f] += lr * (z * (qi - qj) - reg * pu)
            Q[i, f] += lr * (z * pu - reg * Q[i, f]); Q[j, f] += lr * (-z * pu - reg * Q[j, f])
            QY[i, y, f] += lr * (z * pu - 10 * reg * QY[i, y, f]); QY[j, y, f] += lr * (-z * pu - 10 * reg * QY[j, y, f])


def fit_tbpr(U, I, T, nu, ni, k=64, epochs=40, lr=0.05, reg=0.01, seed=0, decay=0.95):
    rng = np.random.default_rng(seed)
    HB, YB = tbins(T.astype(np.float64))
    P = rng.normal(0, 0.01, (nu, k)); Q = rng.normal(0, 0.01, (ni, k)); QY = np.zeros((ni, 14, k))
    bi = np.zeros(ni); bh = np.zeros((ni, 28))
    for ep in range(epochs):
        _tbpr_epoch(U.astype(np.int64), I.astype(np.int64), HB, YB, rng.permutation(len(U)).astype(np.int64),
                    P, Q, QY, bi, bh, lr, reg, seed * 1000 + ep, I.astype(np.int64))
        lr *= decay
    return dict(P=P, Q=Q, QY=QY, bi=bi, bh=bh)


def tbpr_scores(M, qu, qi, qt):
    hb, yb = tbins(qt.astype(np.float64))
    full = M['bi'][qi] + M['bh'][qi, hb] + np.einsum('ij,ij->i', M['P'][qu], M['Q'][qi] + M['QY'][qi, yb])
    return full, M['bh'][qi, hb]


@nb.njit(cache=True)
def _fism_epoch(uptr, uitems, users, W, Q, bi, lr, reg, alpha, seed, allI, per_user):
    np.random.seed(seed)
    k = W.shape[1]; n = allI.shape[0]
    S = np.zeros(k); g = np.zeros(k)
    for uu in range(users.shape[0]):
        u = users[uu]; s, e = uptr[u], uptr[u + 1]; nh = e - s
        if nh < 2:
            continue
        for f in range(k):
            S[f] = 0.0; g[f] = 0.0
        for q in range(s, e):
            for f in range(k):
                S[f] += W[uitems[q], f]
        norm = (nh - 1) ** (-alpha)
        for rep in range(min(per_user, nh)):
            i = uitems[s + np.random.randint(nh)]
            j = allI[np.random.randint(n)]
            if j == i:
                continue
            x = bi[i] - bi[j]
            for f in range(k):
                x += norm * (S[f] - W[i, f]) * (Q[i, f] - Q[j, f])
            z = 0.0 if x > 30 else (1.0 if x < -30 else 1.0 / (1.0 + np.exp(x)))
            bi[i] += lr * (z - reg * bi[i]); bi[j] += lr * (-z - reg * bi[j])
            for f in range(k):
                pu = norm * (S[f] - W[i, f]); qi = Q[i, f]; qj = Q[j, f]
                Q[i, f] += lr * (z * pu - reg * qi); Q[j, f] += lr * (-z * pu - reg * qj)
                g[f] += z * norm * (qi - qj)
        for q in range(s, e):                 # apply the accumulated user-side gradient to all history items
            h = uitems[q]
            for f in range(k):
                W[h, f] += lr * (g[f] - reg * W[h, f])


def fit_fism(U, I, nu, ni, k=64, epochs=40, lr=0.05, reg=0.01, alpha=0.5, seed=0, decay=0.95, per_user=50):
    rng = np.random.default_rng(seed)
    o = np.argsort(U, kind='stable'); uitems = I[o].astype(np.int64)
    uptr = np.r_[0, np.cumsum(np.bincount(U, minlength=nu))]
    W = rng.normal(0, 0.01, (ni, k)); Q = rng.normal(0, 0.01, (ni, k)); bi = np.zeros(ni)
    for ep in range(epochs):
        _fism_epoch(uptr, uitems, rng.permutation(nu).astype(np.int64), W, Q, bi, lr, reg, alpha, seed * 1000 + ep,
                    I.astype(np.int64), per_user)
        lr *= decay
    return dict(W=W, Q=Q, bi=bi, uptr=uptr, uitems=uitems, alpha=alpha)


def fism_scores(M, qu, qi):
    import scipy.sparse as sp
    W, Q = M['W'], M['Q']
    cnt = np.diff(M['uptr']); nu = len(cnt)
    X = sp.csr_matrix((np.ones(len(M['uitems'])), M['uitems'], M['uptr']), shape=(nu, W.shape[0]))
    S = np.asarray(X @ W)
    S = S[qu] / np.maximum(cnt[qu], 1)[:, None] ** M['alpha']
    return M['bi'][qi] + np.einsum('ij,ij->i', S, Q[qi])


# ===== TASK 4 (time-aware): time-aware BPR with user drift =====
# score(u, i, t) = b_i + b_{i,halfyear(t)} + <P_u + P_{u,year(t)}, Q_i + Q_{i,year(t)}>


@nb.njit
def _tbpr2_epoch(U, I, HB, YB, order, P, PY, Q, QY, bi, bh, lr, reg, regt, seed, allI):
    np.random.seed(seed)
    k = P.shape[1]; n = allI.shape[0]
    for t in range(order.shape[0]):
        idx = order[t]
        u = U[idx]; i = I[idx]; h = HB[idx]; y = YB[idx]
        j = allI[np.random.randint(n)]
        if j == i:
            continue
        x = bi[i] - bi[j] + bh[i, h] - bh[j, h]
        for f in range(k):
            x += (P[u, f] + PY[u, y, f]) * (Q[i, f] + QY[i, y, f] - Q[j, f] - QY[j, y, f])
        z = 0.0 if x > 30 else (1.0 if x < -30 else 1.0 / (1.0 + np.exp(x)))
        bi[i] += lr * (z - reg * bi[i]); bi[j] += lr * (-z - reg * bi[j])
        bh[i, h] += lr * (z - regt * bh[i, h]); bh[j, h] += lr * (-z - regt * bh[j, h])
        for f in range(k):
            pu = P[u, f] + PY[u, y, f]; qi = Q[i, f] + QY[i, y, f]; qj = Q[j, f] + QY[j, y, f]; d = z * (qi - qj)
            P[u, f] += lr * (d - reg * P[u, f]); PY[u, y, f] += lr * (d - regt * PY[u, y, f])
            Q[i, f] += lr * (z * pu - reg * Q[i, f]); Q[j, f] += lr * (-z * pu - reg * Q[j, f])
            QY[i, y, f] += lr * (z * pu - regt * QY[i, y, f]); QY[j, y, f] += lr * (-z * pu - regt * QY[j, y, f])


def fit_tbpr2(U, I, T, nu, ni, k=128, epochs=60, lr=0.05, reg=0.01, regt=0.1, seed=0, decay=0.95):
    rng = np.random.default_rng(seed)
    HB, YB = tbins(T.astype(np.float64))
    P = rng.normal(0, 0.01, (nu, k)); Q = rng.normal(0, 0.01, (ni, k))
    PY = np.zeros((nu, 14, k), np.float32); QY = np.zeros((ni, 14, k), np.float32)
    bi = np.zeros(ni); bh = np.zeros((ni, 28))
    for ep in range(epochs):
        _tbpr2_epoch(U.astype(np.int64), I.astype(np.int64), HB, YB, rng.permutation(len(U)).astype(np.int64),
                     P, PY, Q, QY, bi, bh, lr, reg, regt, seed * 1000 + ep, I.astype(np.int64))
        lr *= decay
    return dict(P=P, PY=PY, Q=Q, QY=QY, bi=bi, bh=bh)


def tbpr2_scores(M, qu, qi, qt):
    hb, yb = tbins(qt.astype(np.float64))
    return M['bi'][qi] + M['bh'][qi, hb] + np.einsum('ij,ij->i', M['P'][qu] + M['PY'][qu, yb], M['Q'][qi] + M['QY'][qi, yb])


# ===== TASK 4: EASE for fewer items than users, with a time-local version =====
# Primal EASE (P over items); the time-local version weights history books by exp(-|t_j - t_query| / tau).


@nb.njit(parallel=True)
def _mirror_lower(K):
    n = K.shape[0]
    for i in nb.prange(n):
        for j in range(i + 1, n):
            K[i, j] = K[j, i]


def fit_ease_items(U, I, T, nu, ni, lam=500.0, block=2000):
    X = sp.csr_matrix((np.ones(len(U), np.float32), (U, I)), shape=(nu, ni)); X.data[:] = 1.0
    Xt = X.T.tocsr(); G = np.empty((ni, ni), np.float32)
    for s in range(0, ni, block):
        G[:, s:s + block] = Xt @ X[:, s:s + block].toarray()
    G[np.diag_indices(ni)] += lam
    c, info = lapack.spotrf(G.T, lower=0, overwrite_a=1, clean=0); assert info == 0
    c, info = lapack.spotri(c, lower=0, overwrite_c=1); assert info == 0
    P = c.T; _mirror_lower(P)
    o = np.lexsort((T, U)); uptr = np.r_[0, np.cumsum(np.bincount(U, minlength=nu))]
    return dict(P=P, uptr=uptr, uitems=I[o].astype(np.int64), utime=T[o].astype(np.float64))


@nb.njit(parallel=True)
def _ease_kernel(P, uptr, uitems, utime, qu, qc, qt, taus, out):
    nt = taus.shape[0]
    for j in nb.prange(qu.shape[0]):
        u = qu[j]; c = qc[j]; d = P[c, c]
        s = 0.0; st = np.zeros(nt)
        for q in range(uptr[u], uptr[u + 1]):
            h = uitems[q]
            if h == c: continue
            p = P[h, c]; s += p
            for z in range(nt):
                st[z] += p * np.exp(-abs(utime[q] - qt[j]) / taus[z])
        out[j, 0] = -s / d
        for z in range(nt):
            out[j, 1 + z] = -st[z] / d


def ease_item_scores(M, qu, qi, qt=None, taus_days=()):
    """column 0: EASE score; further columns: time-local EASE scores for each tau (needs the query time qt)."""
    taus = np.array(taus_days, np.float64) * 86400.0
    out = np.zeros((len(qu), 1 + len(taus)))
    qt = np.zeros(len(qu)) if qt is None else qt.astype(np.float64)
    _ease_kernel(M['P'], M['uptr'], M['uitems'], M['utime'], qu.astype(np.int64), qi.astype(np.int64), qt, taus, out)
    return out


def ease_top_features(U, I, T, nu, ni, qu, qi, qt, top=30000, lam=500.0, taus_days=(180, 730)):
    """EASE restricted to the `top` most popular items (for catalogues too large for an items x items inverse).
    Candidates outside that set get NaN. Returns raw and sqrt(popularity)-normalised scores (plain + time-local)."""
    pop = np.bincount(I, minlength=ni); order = np.argsort(-pop, kind='stable')[:top]
    remap = np.full(ni, -1, np.int64); remap[order] = np.arange(len(order))
    keep = remap[I] >= 0
    M = fit_ease_items(U[keep], remap[I[keep]], T[keep], nu, len(order), lam=lam)
    ok = remap[qi] >= 0
    out = np.full((len(qu), 1 + len(taus_days)), np.nan)
    out[ok] = ease_item_scores(M, qu[ok], remap[qi[ok]], qt[ok], taus_days)
    sq = np.sqrt(np.maximum(pop[qi], 1.0))
    names = ['ease'] + [f'ease_t{d}' for d in taus_days]
    F = {}
    for z, n in enumerate(names):
        F[n] = out[:, z]; F[n + '_n'] = out[:, z] / sq
    return F


# ===== TASK 4 (time-aware): time-local FISM (timeSVD++ idea) =====
# (a) tfism_query_scores: a normal FISM model, but at query time the history vectors are weighted by closeness in time.
# (b) fit_tlfism: FISM trained so that each positive is explained by the user's books read around the same time.


def _sort_hist(U, I, T, nu):
    o = np.lexsort((T, U)); uptr = np.r_[0, np.cumsum(np.bincount(U, minlength=nu))]
    return uptr, I[o].astype(np.int64), T[o].astype(np.float64)


@nb.njit
def _query_kernel(uptr, uitems, utime, W, Q, bi, qu, qi, qt, taus, alpha, near, out):
    k = W.shape[1]; S = np.zeros(k)
    for j in range(qu.shape[0]):
        u = qu[j]; s, e = uptr[u], uptr[u + 1]; c = qi[j]
        for z in range(taus.shape[0]):
            tau = taus[z]
            for f in range(k): S[f] = 0.0
            sw = 0.0
            for q in range(s, e):
                h = uitems[q]
                if h == c: continue
                w = np.exp(-abs(utime[q] - qt[j]) / tau); sw += w
                for f in range(k): S[f] += w * W[h, f]
            x = bi[c]
            if sw > 0:
                nrm = sw ** (-alpha); dot = 0.0
                for f in range(k): dot += S[f] * Q[c, f]
                x += nrm * dot
            out[j, z] = x
        ins = s
        while ins < e and utime[ins] < qt[j]: ins += 1
        lo = max(s, ins - near // 2); hi = min(e, lo + near); lo = max(s, hi - near)
        for f in range(k): S[f] = 0.0
        n = 0
        for q in range(lo, hi):
            h = uitems[q]
            if h == c: continue
            n += 1
            for f in range(k): S[f] += W[h, f]
        x = bi[c]
        if n > 0:
            dot = 0.0
            for f in range(k): dot += S[f] * Q[c, f]
            x += dot * n ** (-alpha)
        out[j, taus.shape[0]] = x


def tfism_query_scores(M, U, I, T, nu, qu, qi, qt, taus_days=(30, 180, 730), near=10):
    uptr, uitems, utime = _sort_hist(U, I, T, nu)
    taus = np.array(taus_days, np.float64) * 86400.0
    out = np.zeros((len(qu), len(taus) + 1))
    _query_kernel(uptr, uitems, utime, M['W'], M['Q'], M['bi'], qu.astype(np.int64), qi.astype(np.int64),
                  qt.astype(np.float64), taus, M['alpha'], near, out)
    names = [f'tfism_{d}d' for d in taus_days] + [f'tfism_near{near}']
    return {n: out[:, z] for z, n in enumerate(names)}


@nb.njit
def _tl_epoch(uptr, uitems, utime, users, W, Q, bi, lr, reg, alpha, seed, allI, per_user, win, tau, floor):
    np.random.seed(seed)
    k = W.shape[1]; n = allI.shape[0]; S = np.zeros(k); wts = np.zeros(2 * win + 1)
    for uu in range(users.shape[0]):
        u = users[uu]; s, e = uptr[u], uptr[u + 1]; nh = e - s
        if nh < 2: continue
        for rep in range(min(per_user, nh)):
            p = s + np.random.randint(nh); i = uitems[p]; tp = utime[p]
            j = allI[np.random.randint(n)]
            if j == i: continue
            lo = max(s, p - win); hi = min(e, p + win + 1)
            for f in range(k): S[f] = 0.0
            sw = 0.0
            for q in range(lo, hi):
                if q == p: continue
                w = floor + np.exp(-abs(utime[q] - tp) / tau); wts[q - lo] = w; sw += w
                h = uitems[q]
                for f in range(k): S[f] += w * W[h, f]
            if sw == 0: continue
            nrm = sw ** (-alpha)
            x = bi[i] - bi[j]
            for f in range(k): x += nrm * S[f] * (Q[i, f] - Q[j, f])
            z = 0.0 if x > 30 else (1.0 if x < -30 else 1.0 / (1.0 + np.exp(x)))
            bi[i] += lr * (z - reg * bi[i]); bi[j] += lr * (-z - reg * bi[j])
            for f in range(k):
                pu = nrm * S[f]; qi_ = Q[i, f]; qj = Q[j, f]
                Q[i, f] += lr * (z * pu - reg * qi_); Q[j, f] += lr * (-z * pu - reg * qj)
                S[f] = z * nrm * (qi_ - qj)          # reuse S as the user-side gradient direction
            for q in range(lo, hi):
                if q == p: continue
                h = uitems[q]; w = wts[q - lo]
                for f in range(k): W[h, f] += lr * (w * S[f] - reg * W[h, f])


def fit_tlfism(U, I, T, nu, ni, k=64, epochs=30, lr=0.05, reg=0.01, alpha=0.5, seed=0, decay=0.95, per_user=50,
               win=25, tau_days=180, floor=0.05):
    rng = np.random.default_rng(seed)
    uptr, uitems, utime = _sort_hist(U, I, T, nu)
    W = rng.normal(0, 0.01, (ni, k)); Q = rng.normal(0, 0.01, (ni, k)); bi = np.zeros(ni)
    for ep in range(epochs):
        _tl_epoch(uptr, uitems, utime, rng.permutation(nu).astype(np.int64), W, Q, bi, lr, reg, alpha, seed * 1000 + ep,
                  I.astype(np.int64), per_user, win, tau_days * 86400.0, floor)
        lr *= decay
    return dict(W=W, Q=Q, bi=bi, alpha=alpha, win=win, tau=tau_days * 86400.0, floor=floor)


@nb.njit
def _tl_score(uptr, uitems, utime, W, Q, bi, qu, qi, qt, alpha, win, tau, floor, out):
    k = W.shape[1]; S = np.zeros(k)
    for j in range(qu.shape[0]):
        u = qu[j]; s, e = uptr[u], uptr[u + 1]; c = qi[j]
        ins = s
        while ins < e and utime[ins] < qt[j]: ins += 1
        lo = max(s, ins - win); hi = min(e, ins + win)
        for f in range(k): S[f] = 0.0
        sw = 0.0
        for q in range(lo, hi):
            h = uitems[q]
            if h == c: continue
            w = floor + np.exp(-abs(utime[q] - qt[j]) / tau); sw += w
            for f in range(k): S[f] += w * W[h, f]
        x = bi[c]
        if sw > 0:
            dot = 0.0
            for f in range(k): dot += S[f] * Q[c, f]
            x += dot * sw ** (-alpha)
        out[j] = x


def tlfism_scores(M, U, I, T, nu, qu, qi, qt):
    uptr, uitems, utime = _sort_hist(U, I, T, nu)
    out = np.zeros(len(qu))
    _tl_score(uptr, uitems, utime, M['W'], M['Q'], M['bi'], qu.astype(np.int64), qi.astype(np.int64),
              qt.astype(np.float64), M['alpha'], M['win'], M['tau'], M['floor'], out)
    return out


# ===== TASK 4 (time-aware): session co-occurrence features =====
# Two books are related when other users read them within 30 days of each other.

SESSION_NAMES = ['sess_sum_all', 'sess_max_all', 'sess_sum_30d', 'sess_max_30d', 'sess_max_pm3', 'co_prev2', 'co_next2',
         'sess_prev1', 'sess_next1', 'n_30d']


@nb.njit(cache=True)
def _kernel_session(uptr, uitem, utime, iptr, iuser, itime, cnt_i, cand_order, qu, qc, qt, out, win):
    ni = cnt_i.shape[0]
    co = np.zeros(ni); cs = np.zeros(ni); touched = np.zeros(ni, np.int64)
    nq = cand_order.shape[0]; k = 0
    while k < nq:
        c = qc[cand_order[k]]; k2 = k
        while k2 < nq and qc[cand_order[k2]] == c:
            k2 += 1
        nt = 0
        for p in range(iptr[c], iptr[c + 1]):
            v = iuser[p]; tc = itime[p]
            for q in range(uptr[v], uptr[v + 1]):
                h = uitem[q]
                if h == c:
                    continue
                if co[h] == 0.0:
                    touched[nt] = h; nt += 1
                co[h] += 1.0
                if abs(utime[q] - tc) < win:
                    cs[h] += 1.0
        nc = cnt_i[c]
        for kk in range(k, k2):
            j = cand_order[kk]; u = qu[j]; s, e = uptr[u], uptr[u + 1]
            ins = s
            while ins < e and utime[ins] < qt[j]:
                ins += 1
            sa = 0.0; ma = 0.0; s30 = 0.0; m30 = 0.0; mpm3 = 0.0; cp2 = 0.0; cn2 = 0.0; sp1 = 0.0; sn1 = 0.0; n30 = 0
            for q in range(s, e):
                h = uitem[q]
                if h == c or nc == 0:
                    continue
                den = np.sqrt(nc * cnt_i[h])
                x = cs[h] / den; y = co[h] / den
                sa += x
                if x > ma: ma = x
                if abs(utime[q] - qt[j]) < win:
                    s30 += x; n30 += 1
                    if x > m30: m30 = x
                d = q - ins                          # d < 0: before the query time, d >= 0: after
                if d >= -3 and d <= 2:
                    if x > mpm3: mpm3 = x
                if d == -1 or d == -2: cp2 += y / 2.0
                if d == 0 or d == 1: cn2 += y / 2.0
                if d == -1: sp1 = x
                if d == 0: sn1 = x
            o = out[j]
            o[0] = sa; o[1] = ma; o[2] = s30; o[3] = m30; o[4] = mpm3; o[5] = cp2; o[6] = cn2; o[7] = sp1; o[8] = sn1; o[9] = n30
        for z in range(nt):
            h = touched[z]; co[h] = 0.0; cs[h] = 0.0
        k = k2
    return out


def session_features(U, I, T, nu, ni, qu, qc, qt, win_days=30):
    o = np.lexsort((T, U)); uitem = I[o].astype(np.int64); utime = T[o].astype(np.float64)
    uptr = np.r_[0, np.cumsum(np.bincount(U, minlength=nu))]
    users_sorted = np.repeat(np.arange(nu), np.diff(uptr))
    oi = np.argsort(uitem, kind='stable')
    iptr = np.r_[0, np.cumsum(np.bincount(uitem, minlength=ni))]
    cnt_i = np.diff(iptr).astype(np.float64)
    out = np.zeros((len(qu), len(SESSION_NAMES)))
    _kernel_session(uptr, uitem, utime, iptr, users_sorted[oi].astype(np.int64), utime[oi], cnt_i,
            np.argsort(qc, kind='stable'), qu.astype(np.int64), qc.astype(np.int64), qt.astype(np.float64), out,
            win_days * 86400.0)
    return {n: out[:, z] for z, n in enumerate(SESSION_NAMES)}


# ===== TASK 4 (time-aware): BERT4Rec-style bidirectional sequence model (PyTorch) =====
# A [MASK] sits at the query time inside the user's history; the model sees the books before and after it.


class Bert4Rec(nn.Module):
    def __init__(self, n_items, d=64, maxlen=50, n_layers=2, n_heads=2, dropout=0.2):
        super().__init__()
        self.MASK = n_items + 1
        self.item = nn.Embedding(n_items + 2, d, padding_idx=0)       # 0 = pad, n_items+1 = [MASK]
        self.pos = nn.Embedding(maxlen, d)
        layer = nn.TransformerEncoderLayer(d, n_heads, d * 2, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d); self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.item.weight, std=0.02); nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def forward(self, seq):
        L = seq.shape[1]
        x = self.item(seq) * (self.item.embedding_dim ** 0.5) + self.pos(torch.arange(L, device=seq.device))
        x = self.drop(x) * (seq > 0).unsqueeze(-1)
        h = self.enc(x, src_key_padding_mask=(seq == 0))
        return self.norm(h)


def user_csr(U, I, T, nu):
    o = np.lexsort((T, U))
    ptr = np.r_[0, np.cumsum(np.bincount(U, minlength=nu))]
    return ptr, (I[o] + 1).astype(np.int64), T[o]


def fit_bert4rec(U, I, T, nu, ni, d=64, maxlen=50, epochs=20, batch=256, lr=1e-3, mask_p=0.2, seed=0, log=print,
                 device=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    device = device or ('mps' if torch.backends.mps.is_available() else 'cpu')
    ptr, items, _ = user_csr(U, I, T, nu)
    n = np.diff(ptr); users = np.flatnonzero(n >= 2)
    pop = (I + 1).astype(np.int64)
    model = Bert4Rec(ni, d, maxlen).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ar = np.arange(maxlen)
    for ep in range(epochs):
        model.train(); t0 = time.time(); tot = 0.0; nb = 0
        perm = rng.permutation(users)
        for b in range(0, len(perm), batch):
            u = perm[b:b + batch]; nu_ = n[u]
            L = np.minimum(nu_, maxlen)
            start = ptr[u] + (rng.random(len(u)) * (nu_ - L + 1)).astype(np.int64)   # random window
            idx = start[:, None] + ar[None, :]
            valid = ar[None, :] < L[:, None]
            seq = np.where(valid, items[np.minimum(idx, len(items) - 1)], 0)
            msk = valid & (rng.random(seq.shape) < mask_p)
            force = rng.integers(0, L)                       # at least one masked position per row
            msk[np.arange(len(u)), force] = True
            tgt = np.where(msk, seq, 0)
            inp = np.where(msk, ni + 1, seq)
            neg = pop[rng.integers(0, len(pop), seq.shape)]
            inp_t = torch.from_numpy(inp).to(device); tgt_t = torch.from_numpy(tgt).to(device)
            neg_t = torch.from_numpy(neg).to(device); m_t = torch.from_numpy(msk).to(device)
            h = model(inp_t)
            pl = (h * model.item(tgt_t)).sum(-1); nl = (h * model.item(neg_t)).sum(-1)
            loss = -(torch.nn.functional.logsigmoid(pl - nl) * m_t).sum() / m_t.sum()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item(); nb += 1
        if ep % 5 == 4 or ep == epochs - 1:
            log(f'    bert4rec epoch {ep+1} loss {tot / nb:.4f} ({time.time()-t0:.0f}s/epoch)')
    model.eval()
    return model, (ptr, items, _), device


@torch.no_grad()
def bert4rec_scores(model, data, device, ni, qu, qt, qi, maxlen=50, batch=4096):
    """insert [MASK] at the query time inside the user's history and score candidate qi for that slot."""
    ptr, items, times = data
    half = maxlen // 2
    out = np.zeros(len(qu))
    for b in range(0, len(qu), batch):
        u = qu[b:b + batch]; t = qt[b:b + batch]; c = qi[b:b + batch]
        seqs = np.zeros((len(u), maxlen), np.int64); mpos = np.zeros(len(u), np.int64)
        for r in range(len(u)):
            s, e = ptr[u[r]], ptr[u[r] + 1]
            ins = s + np.searchsorted(times[s:e], t[r])
            nb_ = min(ins - s, half - 1); na = min(e - ins, maxlen - 1 - nb_)
            nb_ = min(ins - s, maxlen - 1 - na)            # use spare room on the other side
            w = np.r_[items[ins - nb_:ins], ni + 1, items[ins:ins + na]]
            seqs[r, :len(w)] = w; mpos[r] = nb_
        h = model(torch.from_numpy(seqs).to(device))
        hm = h[torch.arange(len(u)), torch.from_numpy(mpos).to(device)]
        e = model.item(torch.from_numpy(c + 1).to(device))
        out[b:b + batch] = (hm * e).sum(-1).cpu().numpy()
    return out


# ===== SHARED (tasks 1, 3): biased matrix factorisation + base rating features =====
@nb.njit(cache=True)
def sgd_epoch(u, i, r, mu, bu, bi, P, Q, lr, reg_b, reg_f, order):
    k = P.shape[1]
    se = 0.0
    for idx in order:
        a = u[idx]; b = i[idx]
        pred = mu + bu[a] + bi[b]
        for f in range(k):
            pred += P[a, f] * Q[b, f]
        e = r[idx] - pred
        se += e * e
        bu[a] += lr * (e - reg_b * bu[a])
        bi[b] += lr * (e - reg_b * bi[b])
        for f in range(k):
            pf = P[a, f]; qf = Q[b, f]
            P[a, f] += lr * (e * qf - reg_f * pf)
            Q[b, f] += lr * (e * pf - reg_f * qf)
    return se / len(order)


@nb.njit(cache=True)
def predict_arr(u, i, mu, bu, bi, P, Q):
    out = np.empty(len(u))
    k = P.shape[1]
    for n in range(len(u)):
        a = u[n]; b = i[n]
        p = mu + bu[a] + bi[b]
        for f in range(k):
            p += P[a, f] * Q[b, f]
        out[n] = p
    return out


class BiasedMF:
    def __init__(self, nu, ni, k=20, lr=0.005, reg_b=0.02, reg_f=0.05, epochs=30, seed=0, lr_decay=0.95):
        self.nu, self.ni, self.k = nu, ni, k
        self.lr, self.reg_b, self.reg_f, self.epochs, self.seed, self.lr_decay = lr, reg_b, reg_f, epochs, seed, lr_decay

    def fit(self, u, i, r, val=None, verbose=False):
        rng = np.random.default_rng(self.seed)
        self.mu = float(r.mean())
        self.bu = np.zeros(self.nu); self.bi = np.zeros(self.ni)
        self.P = rng.normal(0, 0.05, (self.nu, self.k)); self.Q = rng.normal(0, 0.05, (self.ni, self.k))
        lr = self.lr
        hist = []
        for ep in range(self.epochs):
            order = rng.permutation(len(u)).astype(np.int64)
            tr = sgd_epoch(u, i, r, self.mu, self.bu, self.bi, self.P, self.Q, lr, self.reg_b, self.reg_f, order)
            lr *= self.lr_decay
            if val is not None:
                vm = np.mean((self.predict(val[0], val[1]) - val[2]) ** 2)
                hist.append(vm)
                if verbose:
                    print(f"  ep{ep} train {tr:.4f} val {vm:.4f}", flush=True)
        return hist

    def predict(self, u, i):
        return predict_arr(u, i, self.mu, self.bu, self.bi, self.P, self.Q)


# ---- feature construction (tasks 1, 3)


def _group_sorted(g, t, r):
    key = g.astype(np.int64) * SH + (t + TOFF)
    o = np.argsort(key, kind='stable')
    return key[o], r[o], g[o], t[o]


def _window_feats(keys, rs, gs, ts, qg, qt, ng, w, prefix):
    """Nearest-in-time neighbours within the same group (user or item)."""
    qkey = qg.astype(np.int64) * SH + (qt + TOFF)
    pos = np.searchsorted(keys, qkey)
    n = len(keys)
    # group boundaries
    start = np.searchsorted(gs, qg, side='left')
    end = np.searchsorted(gs, qg, side='right')
    cs = np.concatenate([[0.0], np.cumsum(rs)])
    out = {}
    prev_ok = pos - 1 >= start
    nxt_ok = pos < end
    pi = np.clip(pos - 1, 0, n - 1); ni = np.clip(pos, 0, n - 1)
    out[prefix + 'prev_r'] = np.where(prev_ok, rs[pi], np.nan)
    out[prefix + 'next_r'] = np.where(nxt_ok, rs[ni], np.nan)
    out[prefix + 'prev_gap'] = np.where(prev_ok, np.log1p(np.abs(qt - ts[pi])), np.nan)
    out[prefix + 'next_gap'] = np.where(nxt_ok, np.log1p(np.abs(ts[ni] - qt)), np.nan)
    for ww in w:
        lo = np.maximum(pos - ww, start); hi = np.minimum(pos + ww, end)
        cnt = hi - lo
        s = cs[hi] - cs[lo]
        out[f'{prefix}win{ww}'] = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    return out


def rating_base_features(tr, q, nu, ni, mf_params, use_time):
    """tr / q = dict(u,i,r,t). Returns feature dict for query rows, using only tr."""
    u, i, r = tr['u'], tr['i'], tr['r']
    qu, qi = q['u'], q['i']
    mu = r.mean()
    F = {}
    cu = np.bincount(u, minlength=nu).astype(float); ci = np.bincount(i, minlength=ni).astype(float)
    su = np.bincount(u, weights=r, minlength=nu); si = np.bincount(i, weights=r, minlength=ni)
    sqU = np.bincount(u, weights=r * r, minlength=nu); sqI = np.bincount(i, weights=r * r, minlength=ni)
    um = (su + 3 * mu) / (cu + 3); im = (si + 3 * mu) / (ci + 3)
    F['cu'] = cu[qu]; F['ci'] = ci[qi]
    F['um'] = um[qu]; F['im'] = im[qi]
    with np.errstate(all='ignore'):
        vu = np.where(cu > 1, sqU / np.maximum(cu, 1) - (su / np.maximum(cu, 1)) ** 2, np.nan)
        vi = np.where(ci > 1, sqI / np.maximum(ci, 1) - (si / np.maximum(ci, 1)) ** 2, np.nan)
    F['ustd'] = np.sqrt(np.maximum(vu[qu], 0)); F['istd'] = np.sqrt(np.maximum(vi[qi], 0))
    ri = np.clip(np.rint(r).astype(int), 0, 5)
    hu = np.bincount(u * 6 + ri, minlength=nu * 6).reshape(nu, 6)
    hi = np.bincount(i * 6 + ri, minlength=ni * 6).reshape(ni, 6)
    hu = hu / np.maximum(hu.sum(1, keepdims=True), 1); hi = hi / np.maximum(hi.sum(1, keepdims=True), 1)
    for k in range(6):
        F[f'uh{k}'] = hu[qu, k]; F[f'ih{k}'] = hi[qi, k]
    resid = r - im[i]
    ur = np.bincount(u, weights=resid, minlength=nu) / np.maximum(cu, 1)
    F['u_resid'] = ur[qu]
    resid2 = r - um[u]
    ir = np.bincount(i, weights=resid2, minlength=ni) / np.maximum(ci, 1)
    F['i_resid'] = ir[qi]
    # MF
    m = BiasedMF(nu, ni, **mf_params)
    m.fit(u, i, r)
    F['mf'] = m.predict(qu, qi)
    F['bias_only'] = m.mu + m.bu[qu] + m.bi[qi]
    F['mf_dot'] = F['mf'] - F['bias_only']
    # latent norms
    F['pnorm'] = np.linalg.norm(m.P[qu], axis=1); F['qnorm'] = np.linalg.norm(m.Q[qi], axis=1)
    if use_time:
        t, qt = tr['t'], q['t']
        keys, rs, gs, ts = _group_sorted(u, t, r)
        F.update(_window_feats(keys, rs, gs, ts, qu, qt, nu, (1, 2, 4, 8), 'u_'))
        keys, rs, gs, ts = _group_sorted(i, t, r)
        F.update(_window_feats(keys, rs, gs, ts, qi, qt, ni, (2, 5, 10), 'i_'))
        F['t'] = qt.astype(float)
        # position of query time within the user's time span
        tmin = np.full(nu, np.inf); tmax = np.full(nu, -np.inf)
        np.minimum.at(tmin, u, t); np.maximum.at(tmax, u, t)
        F['u_tmin_rel'] = qt - tmin[qu]; F['u_tmax_rel'] = tmax[qu] - qt
        # item time stats
        itm = np.bincount(i, weights=t.astype(float), minlength=ni) / np.maximum(ci, 1)
        F['i_trel'] = qt - itm[qi]
    return F




# ===== SHARED (tasks 1, 3): item-kNN / user-kNN rating features (numba) =====

NAMES = ['kr_pred', 'kr_pred_top20', 'kr_wsum', 'kr_maxsim', 'kr_nn_r', 'kr_cos_pred', 'kr_npos',
         'ku_pred', 'ku_wsum']


@nb.njit(cache=True)
def _kernel_rating(uptr, uitem, ures, iptr, iuser, ires, cand_order, qu, qc, out, shrink):
    ni = iptr.shape[0] - 1
    num = np.zeros(ni); d1 = np.zeros(ni); d2 = np.zeros(ni); cn = np.zeros(ni)
    touched = np.zeros(ni, np.int64)
    nq = cand_order.shape[0]
    k = 0
    sims = np.zeros(20000); vals = np.zeros(20000)
    while k < nq:
        c = qc[cand_order[k]]
        k2 = k
        while k2 < nq and qc[cand_order[k2]] == c:
            k2 += 1
        nt = 0
        for p in range(iptr[c], iptr[c + 1]):
            v = iuser[p]; rc = ires[p]
            for q in range(uptr[v], uptr[v + 1]):
                h = uitem[q]
                if h == c:
                    continue
                if cn[h] == 0.0:
                    touched[nt] = h; nt += 1
                rh = ures[q]
                num[h] += rc * rh; d1[h] += rc * rc; d2[h] += rh * rh; cn[h] += 1.0
        for kk in range(k, k2):
            j = cand_order[kk]
            u = qu[j]
            s, e = uptr[u], uptr[u + 1]
            m = 0
            ws = 0.0; wa = 0.0; mx = 0.0; nn_r = np.nan; cs_num = 0.0; cs_den = 0.0; npos = 0
            for q in range(s, e):
                h = uitem[q]
                if h == c or cn[h] == 0.0:
                    continue
                den = np.sqrt(d1[h] * d2[h]) + 1e-9
                sim = num[h] / den * (cn[h] / (cn[h] + shrink))
                if m < 20000:
                    sims[m] = sim; vals[m] = ures[q]; m += 1
                ws += sim * ures[q]; wa += abs(sim)
                if sim > mx:
                    mx = sim; nn_r = ures[q]
                if sim > 0: npos += 1
                cosw = cn[h]
                cs_num += cosw * ures[q]; cs_den += cosw
            o = out[j]
            o[0] = ws / wa if wa > 0 else 0.0
            # top-20 by |sim|
            if m > 0:
                idx = np.argsort(-np.abs(sims[:m]))[:20]
                a = 0.0; b = 0.0
                for z in idx:
                    a += sims[z] * vals[z]; b += abs(sims[z])
                o[1] = a / b if b > 0 else 0.0
            else:
                o[1] = 0.0
            o[2] = wa; o[3] = mx; o[4] = nn_r if mx > 0 else np.nan
            o[5] = cs_num / cs_den if cs_den > 0 else 0.0
            o[6] = npos
        for z in range(nt):
            h = touched[z]; num[h] = 0.0; d1[h] = 0.0; d2[h] = 0.0; cn[h] = 0.0
        k = k2
    return out


def knn_rating_features(u, i, res, nu, ni, qu, qi, shrink=20.0):
    """u,i,res: training rows with residuals (r - baseline). qu,qi: queries. Item-based + user-based (by symmetry)."""
    out = {}
    for side in ('item', 'user'):
        if side == 'item':
            a, b, na, nb_, qa, qb = u, i, nu, ni, qu, qi
        else:
            a, b, na, nb_, qa, qb = i, u, ni, nu, qi, qu
        oa = np.argsort(a, kind='stable'); aptr = np.r_[0, np.cumsum(np.bincount(a, minlength=na))]
        ob = np.argsort(b, kind='stable'); bptr = np.r_[0, np.cumsum(np.bincount(b, minlength=nb_))]
        res_ = np.zeros((len(qa), 7))
        order = np.argsort(qb, kind='stable')
        _kernel_rating(aptr, b[oa].astype(np.int64), res[oa], bptr, a[ob].astype(np.int64), res[ob], order,
                qa.astype(np.int64), qb.astype(np.int64), res_, shrink)
        if side == 'item':
            for z, n in enumerate(NAMES[:7]): out[n] = res_[:, z]
        else:
            out['ku_pred'] = res_[:, 1]; out['ku_wsum'] = res_[:, 2]
    return out


# ===== TASKS 1 & 3: rating prediction =====
def run_rating(task, final=True, NOKNN=False, ZMODE="drop"):
    """Tasks 1, 3: rating prediction. Zero ratings (shelved, not rated) are not scored by the leaderboard;
    ZMODE="drop" removes them from the training data, "target" keeps them only as history for features."""
    t0 = time.time()
    log = lambda *a: print(f'[{time.time()-t0:5.0f}s]', *a, flush=True)
    trainf = 'tasks_1_2_train' if task == 1 else 'tasks_3_4_train'
    use_time = task == 3
    df = pd.read_csv(f'{DATA}/{trainf}.csv'); te = pd.read_csv(f'{DATA}/task_{task}_test.csv')
    uids = {x: k for k, x in enumerate(df.user.unique())}; iids = {x: k for k, x in enumerate(df.item.unique())}
    if ZMODE == 'drop':   # ids are built first, so users whose only ratings were 0 still exist (as cold-start users)
        df = df[df.rating > 0].reset_index(drop=True)
    nu, ni = len(uids), len(iids)


    def pack(d, with_r=True):
        o = dict(u=d.user.map(uids).values.astype(np.int64), i=d.item.map(iids).values.astype(np.int64))
        o['r'] = d.rating.values.astype(np.float64) if with_r else None
        o['t'] = d.timestamp.values.astype(np.int64) if 'timestamp' in d else None
        return o


    def biases(u, i, r, lu=5.0, li=5.0, it=10):
        mu = r.mean(); bu = np.zeros(nu); bi = np.zeros(ni)
        cu = np.bincount(u, minlength=nu); ci = np.bincount(i, minlength=ni)
        for _ in range(it):
            bi = np.bincount(i, weights=r - mu - bu[u], minlength=ni) / (ci + li)
            bu = np.bincount(u, weights=r - mu - bi[i], minlength=nu) / (cu + lu)
        return mu, bu, bi


    def build2(tr, q):
        F = rating_base_features(tr, q, nu, ni, mf_params, use_time)
        if not NOKNN:
            mu, bu, bi = biases(tr['u'], tr['i'], tr['r'])
            res = tr['r'] - (mu + bu[tr['u']] + bi[tr['i']])
            F.update(knn_rating_features(tr['u'], tr['i'], res, nu, ni, q['u'], q['i']))
            F['bias2'] = mu + bu[q['u']] + bi[q['i']]
            if use_time:
                keys, rs, gs, ts = _group_sorted(tr['u'], tr['t'], res)
                W = _window_feats(keys, rs, gs, ts, q['u'], q['t'], nu, (1, 3, 10), 'ures_')
                F.update({k: v for k, v in W.items() if 'gap' not in k})
                keys, rs, gs, ts = _group_sorted(tr['i'], tr['t'], res)
                W = _window_feats(keys, rs, gs, ts, q['i'], q['t'], ni, (5, 20), 'ires_')
                F.update({k: v for k, v in W.items() if 'gap' not in k})
                # zero-rating indicator windows
                keys, rs, gs, ts = _group_sorted(tr['u'], tr['t'], (tr['r'] == 0).astype(float))
                W = _window_feats(keys, rs, gs, ts, q['u'], q['t'], nu, (1, 3, 10), 'uz_')
                F.update({k: v for k, v in W.items() if 'gap' not in k})
        return F


    T = pack(df); Q = pack(te, False)
    mf_params = dict(k=20, lr=0.004, reg_b=0.02, reg_f=0.05, epochs=25, lr_decay=0.95)
    N = len(df)
    rng = np.random.default_rng(7)
    K = 8
    fold = rng.integers(0, K, N)
    sub = lambda d, m: {k: (v[m] if v is not None else None) for k, v in d.items()}
    oof = []
    for k in range(K):
        trm = fold != k
        F = pd.DataFrame(build2(sub(T, trm), sub(T, ~trm))); F['y'] = T['r'][~trm]; F['fold'] = k
        oof.append(F)
        log(f'fold {k} built')
    oof = pd.concat(oof, ignore_index=True)
    feat_cols = [c for c in oof.columns if c not in ('y', 'fold')]
    params = dict(objective='regression', learning_rate=0.03, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=8)
    nz = (oof.y > 0).values
    if 'compare' in sys.argv:   # previous approach: zeros used as targets, predictions clipped to [0,5]; scored on nonzero rows
        vm0 = (oof.fold == 0).values
        g0 = lgb.train(params, lgb.Dataset(oof.loc[~vm0, feat_cols], oof.loc[~vm0, 'y']), 5000,
                       valid_sets=[lgb.Dataset(oof.loc[vm0 & nz, feat_cols], oof.loc[vm0 & nz, 'y'])],
                       callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)])
        p0 = g0.predict(oof.loc[vm0 & nz, feat_cols], num_iteration=g0.best_iteration).clip(0, 5)
        log(f'OLD approach (zeros as targets) MSE on nonzero val rows {np.mean((p0 - oof.loc[vm0 & nz, "y"]) ** 2):.4f}')
    oof = oof[nz].reset_index(drop=True)          # never train or validate on zero ratings
    vm = oof.fold == 0
    g = lgb.train(params, lgb.Dataset(oof.loc[~vm, feat_cols], oof.loc[~vm, 'y']), 5000,
                  valid_sets=[lgb.Dataset(oof.loc[vm, feat_cols], oof.loc[vm, 'y'])],
                  callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)])
    p = g.predict(oof.loc[vm, feat_cols], num_iteration=g.best_iteration).clip(1, 5)
    log(f'STACK val MSE (nonzero rows, ZMODE={ZMODE}) {np.mean((p - oof.loc[vm, "y"]) ** 2):.4f} best_iter {g.best_iteration}')
    for c in ['mf', 'bias2', 'kr_pred', 'kr_pred_top20']:
        if c in oof:
            x = oof.loc[vm, c] + (oof.loc[vm, 'bias2'] if c.startswith('kr') else 0)
            log(f'  {c} alone MSE {np.mean((x.clip(1,5) - oof.loc[vm, "y"]) ** 2):.4f}')
    imp = pd.Series(g.feature_importance('gain'), feat_cols).sort_values(ascending=False)
    log('importance', imp.head(15).round(0).to_dict())
    if final:
        gf = lgb.train(params, lgb.Dataset(oof[feat_cols], oof['y']), int(g.best_iteration * 1.1))
        FQ = pd.DataFrame(build2(T, Q))[feat_cols]
        pq = gf.predict(FQ).clip(1, 5)
        out = te.copy(); out['rating'] = pq
        out.to_csv(f'task_{task}_predictions.csv', index=False)
        log('wrote', out.shape, out.rating.describe().to_dict())


# ===== TASKS 2, 4 & 5: interaction (pair) prediction =====
def run_pair(task, final=True, NSPLIT=1, NOFAC=False, USE_SESSION=True, TASK2_TBPR=True):
    """Tasks 2, 4, 5: which of (item1, item2) is the real interaction."""
    t0 = time.time()
    log = lambda *a: print(f'[{time.time()-t0:5.0f}s]', *a, flush=True)
    trainf = {2: 'tasks_1_2_train', 4: 'tasks_3_4_train', 5: 'task_5_train'}[task]
    df = pd.read_csv(f'{DATA}/{trainf}.csv'); te = pd.read_csv(f'{DATA}/task_{task}_test.csv')
    uids = {x: k for k, x in enumerate(df.user.unique())}; iids = {x: k for k, x in enumerate(df.item.unique())}
    nu, ni = len(uids), len(iids)
    U = df.user.map(uids).values.astype(np.int64); I = df.item.map(iids).values.astype(np.int64)
    R = df.rating.values.astype(np.float64); T = df.timestamp.values.astype(np.int64)
    N = len(df)
    rng = np.random.default_rng(11)


    def features(part, qu, qi, qt):
        u, i, r, t = U[part], I[part], R[part], T[part]
        ci = np.bincount(i, minlength=ni).astype(float); cu = np.bincount(u, minlength=nu).astype(float)
        si = np.bincount(i, weights=r, minlength=ni)
        mu = r.mean(); im = (si + 3 * mu) / (ci + 3)
        F = {'logpop': np.log1p(ci[qi]), 'im': im[qi], 'cu': cu[qu]}
        # user mean rating / item rating relative
        su = np.bincount(u, weights=r, minlength=nu); F['um'] = ((su + 3 * mu) / (cu + 3))[qu]
        X = sp.csr_matrix((np.ones(len(u), dtype=np.float32), (u, i)), shape=(nu, ni))
        if not NOFAC:
            als = AlternatingLeastSquares(factors=64, regularization=0.05, iterations=15, random_state=0, calculate_training_loss=False)
            als.fit(X, show_progress=False)
            uf, vf = np.asarray(als.user_factors), np.asarray(als.item_factors)
            F['als'] = np.einsum('ij,ij->i', uf[qu], vf[qi])
            bpr = BayesianPersonalizedRanking(factors=64, iterations=100, random_state=0)
            bpr.fit(X, show_progress=False)
            bu, bv = np.asarray(bpr.user_factors), np.asarray(bpr.item_factors)
            F['bpr'] = np.einsum('ij,ij->i', bu[qu], bv[qi])
            vn = vf / np.maximum(np.linalg.norm(vf, axis=1, keepdims=True), 1e-9)
            prof = (X @ vn) / np.maximum(cu[:, None], 1)
            F['hist_sim'] = np.einsum('ij,ij->i', prof[qu], vn[qi])
            P_, Q_, b_ = fit_popbpr(u, i, nu, ni, k=128, epochs=60, lr=0.1, reg=0.01)
            F['pbpr'] = pbscore(P_, Q_, b_, qu, qi); F['pbpr_b'] = b_[qi]
        # item-item co-occurrence features
        K = knn_features(u, i, t, nu, ni, qu, qi, qt if task in (4, 5) else None)
        if task == 5:   # sequential models for next-item prediction
            M = fit_fpmc(u, i, t, nu, ni, k=64, epochs=40, lr=0.05, reg=0.01)
            F['fpmc'], F['fpmc_mf'], F['fpmc_mc'] = fpmc_scores(M, qu, qi)
            model, S, dev = fit_sasrec(u, i, t, nu, ni, epochs=20, log=log)
            F['sasrec'] = sasrec_scores(model, S, dev, qu, qi)
            M = fit_fism(u, i, nu, ni); F['fism'] = fism_scores(M, qu, qi)
            log('fpmc + sasrec done')
        if task == 4:   # time-aware models: the query is a timestamped interaction from the middle of the history
            M = fit_tbpr(u, i, t, nu, ni)
            F['tbpr'], F['tbpr_hb'] = tbpr_scores(M, qu, qi, qt)
            M = fit_fism(u, i, nu, ni)
            F['fism'] = fism_scores(M, qu, qi)
            # time-local FISM: the user is represented by the books read close to the query time
            F.update(tfism_query_scores(M, u, i, t, nu, qu, qi, qt))    # same FISM model, history weighted by time
            M2 = fit_tlfism(u, i, t, nu, ni); F['tlfism'] = tlfism_scores(M2, u, i, t, nu, qu, qi, qt)  # trained time-local
            # time-aware BPR with user drift (2 seeds averaged) and EASE (plain and time-local)
            F['tbpr2'] = np.mean([tbpr2_scores(fit_tbpr2(u, i, t, nu, ni, k=128, epochs=60, regt=0.03, seed=s_), qu, qi, qt)
                                  for s_ in (0, 1)], 0)
            M3 = fit_ease_items(u, i, t, nu, ni, lam=500.0); E_ = ease_item_scores(M3, qu, qi, qt, (180, 730)); del M3
            sq_ = np.sqrt(np.maximum(ci[qi], 1.0))
            for z_, n_ in enumerate(['ease', 'ease_t180', 'ease_t730']):
                F[n_] = E_[:, z_]; F[n_ + '_n'] = E_[:, z_] / sq_
            model, data, dev = fit_bert4rec(u, i, t, nu, ni, epochs=20, log=log)
            F['b4r'] = bert4rec_scores(model, data, dev, ni, qu, qt, qi)
            if USE_SESSION:
                F.update(session_features(u, i, t, nu, ni, qu, qi, qt))
            log('time-aware BPR + FISM + BERT4Rec done')
        if task == 2:   # no query time: use each user's median activity time as the time context
            umed = pd.Series(t.astype(float)).groupby(u).median().reindex(np.arange(nu)).fillna(np.median(t)).values
            qtu = umed[qu]
            M = fit_fism(u, i, nu, ni)
            F['fism'] = fism_scores(M, qu, qi)
            if TASK2_TBPR:
                M = fit_tbpr(u, i, t, nu, ni)
                F['tbpr'], F['tbpr_hb'] = tbpr_scores(M, qu, qi, qtu)
            F.update(session_features(u, i, t, nu, ni, qu, qi, qtu))
            # EASE: raw score plus a popularity-normalised version
            M = fit_ease(u, i, nu, ni, lam=500.0)
            F['ease'] = ease_scores(M, qu, qi); F['ease_n'] = F['ease'] / np.sqrt(np.maximum(ci[qi], 1.0))
            del M
            log('FISM + session features + EASE done')
        F.update(K)
        # time features
        tf = t.astype(float)
        ik = i.astype(np.int64) * SH + (t + TOFF); ik.sort()
        tmin_u = np.full(nu, np.inf); tmax_u = np.full(nu, -np.inf)
        np.minimum.at(tmin_u, u, tf); np.maximum.at(tmax_u, u, tf)
        tmed_u = np.bincount(u, weights=tf, minlength=nu) / np.maximum(cu, 1)
        lo = np.searchsorted(ik, qi * SH + (tmin_u[qu].clip(-6e10, 6e10).astype(np.int64) + TOFF))
        hi = np.searchsorted(ik, qi * SH + (tmax_u[qu].clip(-6e10, 6e10).astype(np.int64) + TOFF), 'right')
        F['span_pop'] = np.log1p(hi - lo); F['span_frac'] = (hi - lo) / np.maximum(ci[qi], 1)
        imt = np.bincount(i, weights=tf, minlength=ni) / np.maximum(ci, 1)
        F['i_tmean'] = imt[qi]; F['u_tmean'] = tmed_u[qu]; F['ui_tdiff'] = tmed_u[qu] - imt[qi]
        tmin_i = np.full(ni, np.inf); np.minimum.at(tmin_i, i, tf)
        tmax_i = np.full(ni, -np.inf); np.maximum.at(tmax_i, i, tf)
        F['i_first'] = tmin_i[qi]; F['i_last'] = tmax_i[qi]
        if task in (4, 5):
            for nm, w in (('7d', 7 * 86400), ('30d', 30 * 86400), ('1y', 365 * 86400), ('5y', 5 * 365 * 86400)):
                lo = np.searchsorted(ik, qi * SH + (qt - w + TOFF)); mid = np.searchsorted(ik, qi * SH + (qt + TOFF))
                hi = np.searchsorted(ik, qi * SH + (qt + w + TOFF))
                F['tpop_' + nm] = np.log1p(hi - lo); F['tfrac_' + nm] = (hi - lo) / np.maximum(ci[qi], 1)
                F['tpop_after_' + nm] = np.log1p(hi - mid); F['tpop_before_' + nm] = np.log1p(mid - lo)
            F['i_trel'] = qt - imt[qi]; F['since_first'] = qt - tmin_i[qi]; F['until_last'] = tmax_i[qi] - qt
            F['qt'] = qt.astype(float)
        return pd.DataFrame(F)



    def make_split(seed):
        rng = np.random.default_rng(seed)
        if task == 5:
            kshift = seed - 10                      # split 0 -> hold out last item, split 1 -> second-to-last, ...
            o = np.lexsort((T, U))
            cntu = np.bincount(U, minlength=nu); ends = np.cumsum(cntu)
            rank = np.empty(N, np.int64); rank[o] = (ends[U[o]] - 1) - np.arange(N)   # 0 = user's last
            part = rank >= kshift; pos = np.where(rank == kshift - 1)[0]
            ltt = np.full(nu, -6e10); np.maximum.at(ltt, U[part], T[part].astype(float)); qt_pos = ltt[U[pos]].astype(np.int64)
        else:
            hold = rng.random(N) < 0.10
            part = ~hold; pos = np.where(hold)[0]
            qt_pos = T[pos] if task == 4 else np.zeros(len(pos), np.int64)
        inpart = np.zeros(ni, bool); inpart[I[part]] = True
        keep = inpart[I[pos]]
        pos, qt_pos = pos[keep], qt_pos[keep]
        pu, pi_ = U[pos], I[pos]
        known = set((U[part] * ni + I[part]).tolist())
        part_items = I[part]
        neg = part_items[rng.integers(0, len(part_items), len(pos))]
        for _ in range(20):
            bad = np.array([(a * ni + b) in known for a, b in zip(pu, neg)])
            if not bad.any(): break
            neg[bad] = part_items[rng.integers(0, len(part_items), bad.sum())]
        F = features(part, np.r_[pu, pu], np.r_[pi_, neg], np.r_[qt_pos, qt_pos])
        m = len(pu)
        RAW.append(dict(part=part, pu=pu, pi=pi_, neg=neg, qt=qt_pos, r=R[pos]))
        return F.iloc[:m].reset_index(drop=True), F.iloc[m:].reset_index(drop=True), pu


    RAW = []


    Fps, Fns, pus = [], [], []
    for sd in range(NSPLIT):
        a, b, c = make_split(11 + sd)
        c = np.c_[c, np.full(len(c), sd)]; Fps.append(a); Fns.append(b); pus.append(c)
        log('split', sd, 'pairs', len(a))
    Fp = pd.concat(Fps, ignore_index=True); Fn = pd.concat(Fns, ignore_index=True); pu_all = np.concatenate(pus)
    split_id = pu_all[:, 1]; pu_all = pu_all[:, 0]
    cols = list(Fp.columns)
    m = len(Fp)
    if 'dump' in sys.argv:
        import pickle
        pickle.dump(dict(Fp=Fp, Fn=Fn, pu_all=pu_all, split_id=split_id, RAW=RAW, U=U, I=I, T=T, nu=nu, ni=ni,
                         uids=uids, iids=iids), open(f'cache_task{task}.pkl', 'wb'))
        log('dumped cache')
    rng = np.random.default_rng(5)
    vu = (pu_all * 2654435761 % 1000) < 200          # validation = 20% of users (scored on split 0 only)
    vp = vu & (split_id == 0)
    trn = ~vu
    params = dict(objective='binary', learning_rate=0.05, num_leaves=127, min_data_in_leaf=100, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=6)
    X = pd.concat([Fp, Fn], ignore_index=True); y = np.r_[np.ones(m), np.zeros(m)]; vm = np.r_[vp, vp]
    tm = np.r_[trn, trn]
    g = lgb.train(params, lgb.Dataset(X[tm], y[tm]), 4000, valid_sets=[lgb.Dataset(X[vm], y[vm])],
                  callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)])
    sp_p = g.predict(Fp[vp], num_iteration=g.best_iteration); sp_n = g.predict(Fn[vp], num_iteration=g.best_iteration)
    log(f'POINTWISE ACC = {np.mean(sp_p > sp_n):.4f} best_iter {g.best_iteration}')


    def pairframe(A, B):
        A = A[cols].values; B = B[cols].values
        return pd.DataFrame(np.c_[A - B, A, B], columns=[c + '_d' for c in cols] + [c + '_1' for c in cols] + [c + '_2' for c in cols])


    def catboost_pair_scores(Fp, Fn, F1, F2, seed=0):
        """CatBoost pointwise + pairwise (A-B, A, B) model, like the LightGBM pair; returns log-odds that item 1 is the positive."""
        from catboost import CatBoostClassifier
        Av, Bv = Fp[cols].values.astype(np.float32), Fn[cols].values.astype(np.float32); m = len(Av)
        flip = np.random.default_rng(5).random(m) < 0.5
        AA = np.where(flip[:, None], Bv, Av); BB = np.where(flip[:, None], Av, Bv)
        kw = dict(iterations=1500, learning_rate=0.08, depth=8, l2_leaf_reg=5, thread_count=8, verbose=0, random_seed=seed)
        cb = CatBoostClassifier(**kw); cb.fit(np.r_[Av, Bv], np.r_[np.ones(m), np.zeros(m)].astype(int))
        cb2 = CatBoostClassifier(**kw); cb2.fit(np.c_[AA - BB, AA, BB], (~flip).astype(int))
        X1, X2 = F1[cols].values.astype(np.float32), F2[cols].values.astype(np.float32)
        raw = lambda mdl, Z: mdl.predict(Z, prediction_type='RawFormulaVal')
        log('catboost done')
        return raw(cb, X1) - raw(cb, X2) + raw(cb2, np.c_[X1 - X2, X1, X2])


    def mlp_pair_scores(Fp, Fn, F1, F2, epochs=12, seed=0):
        """Siamese MLP: logit(item 1 is positive) = f(item 1) - f(item 2), trained on (positive, negative) pairs."""
        import torch, torch.nn as nn
        from sklearn.preprocessing import QuantileTransformer
        clean = lambda Z: np.nan_to_num(Z.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        Av, Bv = clean(Fp[cols].values), clean(Fn[cols].values); m = len(Av)
        qt = QuantileTransformer(n_quantiles=200, output_distribution='normal', subsample=200000, random_state=0).fit(np.r_[Av, Bv])
        tt = lambda Z: torch.tensor(qt.transform(Z), dtype=torch.float32)
        Za, Zb = tt(Av), tt(Bv)
        dev = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(Za.shape[1], 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.GELU(),
                            nn.Dropout(0.1), nn.Linear(128, 1)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * (m // 1024 + 1))
        for e in range(epochs):
            net.train(); perm = np.random.default_rng(e).permutation(m)
            for k in range(0, m, 1024):
                b = perm[k:k + 1024]
                loss = nn.functional.softplus(-(net(Za[b].to(dev)) - net(Zb[b].to(dev)))).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            f = lambda Z: net(tt(clean(Z[cols].values)).to(dev)).squeeze(1).cpu().numpy()
            out = f(F1) - f(F2)
        log('mlp done')
        return out


    flip = rng.random(m) < 0.5
    A = pd.DataFrame(np.where(flip[:, None], Fn.values, Fp.values), columns=cols); B = pd.DataFrame(np.where(flip[:, None], Fp.values, Fn.values), columns=cols)
    D = pairframe(A, B); yd = (~flip).astype(float)
    g2 = lgb.train(params, lgb.Dataset(D[trn], yd[trn]), 4000, valid_sets=[lgb.Dataset(D[vp], yd[vp])],
                   callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)])
    pd_ = g2.predict(D[vp], num_iteration=g2.best_iteration)
    log(f'PAIRWISE ACC = {np.mean((pd_ > 0.5) == (yd[vp] > 0.5)):.4f} best_iter {g2.best_iteration}')
    lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
    bl = (lg(sp_p) - lg(sp_n)) + np.where(flip[vp], -lg(pd_), lg(pd_))
    log(f'BLEND ACC = {np.mean(bl > 0):.4f}')
    for c in ['als', 'bpr', 'pbpr', 'co_max', 'cow_max', 'tw_max', 'last1', 'tr1', 'tfrac_30d', 'tpop_after_30d']:
        if c in Fp: log(f'  single acc {c}: {np.mean(Fp.loc[vp, c].values > Fn.loc[vp, c].values):.4f}')
    imp = pd.Series(g.feature_importance('gain'), cols).sort_values(ascending=False)
    log('importance', imp.head(15).round(0).to_dict())

    if final:
        # ensemble: average the blended scores of 3 LightGBM pairs (different seeds / tree sizes)
        members = [(0, 127), (1, 63), (2, 255)]
        models = []
        for sd, nl in members:
            pm = dict(params, seed=sd, num_leaves=nl)
            gf = lgb.train(pm, lgb.Dataset(X, y), int(g.best_iteration * 1.1))
            flip = np.random.default_rng(100 + sd).random(m) < 0.5
            A = pd.DataFrame(np.where(flip[:, None], Fn.values, Fp.values), columns=cols); B = pd.DataFrame(np.where(flip[:, None], Fp.values, Fn.values), columns=cols)
            gf2 = lgb.train(pm, lgb.Dataset(pairframe(A, B), (~flip).astype(float)), int(g2.best_iteration * 1.1))
            models.append((gf, gf2))
        tu = te.user.map(uids).values.astype(np.int64); m1 = te.item1.map(iids); m2 = te.item2.map(iids)
        un1 = m1.isna().values; un2 = m2.isna().values
        t1 = m1.fillna(0).values.astype(np.int64); t2 = m2.fillna(0).values.astype(np.int64)
        if task == 4: qt = te.timestamp.values.astype(np.int64)
        elif task == 5:
            ltt = np.full(nu, -6e10); np.maximum.at(ltt, U, T.astype(float)); qt = ltt[tu].astype(np.int64)
        else: qt = np.zeros(len(te), np.int64)
        n = len(te)
        FT = features(np.ones(N, bool), np.r_[tu, tu], np.r_[t1, t2], np.r_[qt, qt])
        F1 = FT.iloc[:n].reset_index(drop=True); F2 = FT.iloc[n:].reset_index(drop=True)
        s = np.mean([lg(a.predict(F1[cols])) - lg(a.predict(F2[cols])) + lg(b.predict(pairframe(F1, F2))) for a, b in models], 0)
        if True:
            # add CatBoost and a siamese MLP on the same features; weights 2 (LightGBM) : 1 : 1 on scale-normalised scores
            s_cb = catboost_pair_scores(Fp, Fn, F1, F2)
            s_nn = mlp_pair_scores(Fp, Fn, F1, F2)
            log('test agreement with lgb: catboost', np.mean((s_cb > 0) == (s > 0)), 'mlp', np.mean((s_nn > 0) == (s > 0)))
            s = (2 * s / s.std() + s_cb / s_cb.std() + s_nn / s_nn.std()) / 4
        pick1 = s > 0
        known = set((U * ni + I).tolist())
        h1 = np.array([(a * ni + b) in known for a, b in zip(tu, t1)]) & ~un1
        h2 = np.array([(a * ni + b) in known for a, b in zip(tu, t2)]) & ~un2
        pick1 = np.where(h1 & ~h2, False, np.where(h2 & ~h1, True, pick1))     # item already in train history -> negative
        pick1 = np.where(un1 & ~un2, True, np.where(un2 & ~un1, False, pick1)) # unseen item -> positive (task 5)
        log('history-rule rows', (h1 ^ h2).sum(), 'unseen rows', (un1 ^ un2).sum())
        out = te.copy(); out['which'] = np.where(pick1, te.item1, te.item2)
        out.to_csv(f'task_{task}_predictions.csv', index=False)
        log('wrote', out.shape, 'frac item1', pick1.mean())


# ===== TASK 6: time-delta prediction =====
@nb.njit(cache=True)
def coreader_gaps(iptr, iuser, itime, qa, qc, out):
    """for each query (a = user's last item, c = target item): gaps t_c - t_a among users who have both."""
    buf = np.empty(100000)
    for j in range(qa.shape[0]):
        a = qa[j]; c = qc[j]
        if a < 0 or c < 0:
            out[j, :] = np.nan; out[j, 0] = 0; continue
        p, pe = iptr[a], iptr[a + 1]; q, qe = iptr[c], iptr[c + 1]
        n = 0
        while p < pe and q < qe and n < 100000:
            if iuser[p] < iuser[q]: p += 1
            elif iuser[p] > iuser[q]: q += 1
            else:
                buf[n] = itime[q] - itime[p]; n += 1; p += 1; q += 1
        out[j, 0] = n
        if n == 0:
            out[j, 1:] = np.nan
            continue
        x = np.sort(buf[:n])
        out[j, 1] = x[n // 2]
        npos = 0
        for z in range(n):
            if x[z] > 0: npos += 1
        out[j, 2] = npos / n
        if npos > 0:
            xp = x[n - npos:]
            out[j, 3] = xp[npos // 2]; out[j, 4] = xp[npos // 4]
        else:
            out[j, 3] = np.nan; out[j, 4] = np.nan
        out[j, 5] = np.median(np.abs(x))



def run_delta(final=True):
    """Task 6: time until the user's next interaction (MAE)."""
    KSHIFT = 3          # pseudo-target positions used for training (1 = user's last train interaction)
    t0 = time.time()
    log = lambda *a: print(f'[{time.time()-t0:5.0f}s]', *a, flush=True)
    df = pd.read_csv(f'{DATA}/task_6_train.csv'); te = pd.read_csv(f'{DATA}/task_6_test.csv')
    uids = {x: k for k, x in enumerate(df.user.unique())}; iids = {x: k for k, x in enumerate(df.item.unique())}
    nu, ni = len(uids), len(iids) + 1   # last index = dummy 'unseen item' with no interactions
    U = df.user.map(uids).values.astype(np.int64); I = df.item.map(iids).values.astype(np.int64)
    R = df.rating.values.astype(float); T = df.timestamp.values.astype(np.float64)
    N = len(df)
    o = np.lexsort((T, U)); U, I, R, T = U[o], I[o], R[o], T[o]
    uptr = np.r_[0, np.cumsum(np.bincount(U, minlength=nu))]
    rank_from_end = (uptr[U + 1] - 1) - np.arange(N)       # 0 = user's last interaction


    E_REAL = np.quantile(T, 0.999)        # robust end of the data (ignores a few garbage future dates)


    def build(mask, qu, qi, end_time=None):
        """History = rows where mask (a prefix of each user's sequence). Query = (user, next item)."""
        u, i, t, r = U[mask], I[mask], T[mask], R[mask]
        start = np.searchsorted(u, np.arange(nu), 'left'); end = np.searchsorted(u, np.arange(nu), 'right')
        cnt = end - start
        last_t = np.where(cnt > 0, t[np.maximum(end - 1, 0)], np.nan)
        last_i = np.where(cnt > 0, i[np.maximum(end - 1, 0)], -1)
        gaps = np.diff(t); same = u[1:] == u[:-1]
        gu = u[1:][same]; gv = gaps[same]
        gstart = np.searchsorted(gu, np.arange(nu), 'left'); gend = np.searchsorted(gu, np.arange(nu), 'right')
        gc = gend - gstart
        F = {}
        F['n_hist'] = cnt[qu].astype(float)
        for k in range(1, 9):
            idx = gend - k; ok = idx >= gstart
            F[f'gap_last{k}'] = np.where(ok, gv[np.maximum(idx, 0)], np.nan)[qu]
        lg = np.log1p(np.maximum(gv, 0))
        cs = np.r_[0.0, np.cumsum(gv)]; cl = np.r_[0.0, np.cumsum(lg)]; cl2 = np.r_[0.0, np.cumsum(lg ** 2)]
        F['gap_mean'] = np.where(gc > 0, (cs[gend] - cs[gstart]) / np.maximum(gc, 1), np.nan)[qu]
        lm = np.where(gc > 0, (cl[gend] - cl[gstart]) / np.maximum(gc, 1), np.nan)
        F['lgap_mean'] = lm[qu]
        F['lgap_std'] = np.sqrt(np.maximum((cl2[gend] - cl2[gstart]) / np.maximum(gc, 1) - lm ** 2, 0))[qu]
        # quantiles of gaps (per user; sort within user)
        og = np.lexsort((gv, gu)); gvs = gv[og]
        for qq in (0.1, 0.25, 0.5, 0.75, 0.9):
            idx = gstart + np.floor(qq * np.maximum(gc - 1, 0)).astype(np.int64)
            F[f'gap_q{int(qq*100)}'] = np.where(gc > 0, gvs[np.minimum(idx, len(gvs) - 1)], np.nan)[qu]
        F['gap_frac_small'] = (np.bincount(gu, weights=(gv < 3600).astype(float), minlength=nu) / np.maximum(gc, 1))[qu]
        F['gap_frac_day'] = (np.bincount(gu, weights=(gv < 86400).astype(float), minlength=nu) / np.maximum(gc, 1))[qu]
        # activity rate
        first_t = np.where(cnt > 0, t[np.minimum(start, len(t) - 1)], np.nan)
        F['last_t'] = last_t[qu]; F['since_first'] = (last_t - first_t)[qu]
        F['rate'] = (cnt / np.maximum(last_t - first_t, 86400))[qu]
        for nm, w in (('30d', 30 * 86400), ('1y', 365 * 86400)):
            key = u.astype(float) * 1e12 + t
            lo = np.searchsorted(key, qu * 1e12 + last_t[qu] - w)
            F['n_recent_' + nm] = (end[qu] - lo).astype(float)
        F['u_mean_r'] = (np.bincount(u, weights=r, minlength=nu) / np.maximum(cnt, 1))[qu]
        F['last_r'] = np.where(cnt > 0, r[np.maximum(end - 1, 0)], np.nan)[qu]
        # item timing relative to the user's last time
        ci = np.bincount(i, minlength=ni).astype(float)
        F['i_cnt'] = ci[qi]
        oi = np.lexsort((t, i)); isort = i[oi]; ts = t[oi]
        istart = np.searchsorted(isort, np.arange(ni), 'left'); iend = np.searchsorted(isort, np.arange(ni), 'right')
        ref = last_t[qu]
        keyi = isort.astype(float) * 1e12 + ts
        pos = np.searchsorted(keyi, qi * 1e12 + ref)
        na = iend[qi] - pos; nb_ = pos - istart[qi]
        F['i_n_after'] = na.astype(float); F['i_n_before'] = nb_.astype(float)
        F['i_frac_after'] = np.where(ci[qi] > 0, na / np.maximum(ci[qi], 1), np.nan)
        L = len(ts) - 1
        for qq in (0.0, 0.1, 0.25, 0.5, 0.75):
            idx = pos + np.floor(qq * np.maximum(na - 1, 0)).astype(np.int64)
            F[f'i_after_q{int(qq*100)}'] = np.where(na > 0, ts[np.clip(idx, 0, L)] - ref, np.nan)
        for k in (1, 2):
            ok = pos + k < iend[qi]
            F[f'i_after_{k+1}th'] = np.where(ok, ts[np.clip(pos + k, 0, L)] - ref, np.nan)
        F['i_prev_before'] = np.where(nb_ > 0, ref - ts[np.clip(pos - 1, 0, L)], np.nan)
        F['i_first_rel'] = np.where(ci[qi] > 0, ts[np.clip(istart[qi], 0, L)] - ref, np.nan)
        F['i_last_rel'] = np.where(ci[qi] > 0, ts[np.clip(iend[qi] - 1, 0, L)] - ref, np.nan)
        for nm, w in (('7d', 7 * 86400), ('30d', 30 * 86400), ('90d', 90 * 86400), ('1y', 365 * 86400)):
            hi = np.searchsorted(keyi, qi * 1e12 + ref + w)
            F['i_cdf_' + nm] = np.where(na > 0, (hi - pos) / np.maximum(na, 1), np.nan)
            lo = np.searchsorted(keyi, qi * 1e12 + ref - w)
            F['i_win_' + nm] = (hi - lo).astype(float)
        F['i_mean_r'] = (np.bincount(i, weights=r, minlength=ni) / np.maximum(ci, 1))[qi]
        # co-reader gaps between the user's last item(s) and the target item
        ou = np.lexsort((u, i)); iptr = np.r_[0, np.cumsum(np.bincount(i, minlength=ni))]
        for k in (1, 2):
            idx = end - k; ok = idx >= start
            li = np.where(ok, i[np.maximum(idx, 0)], -1)[qu]
            out = np.zeros((len(qu), 6))
            coreader_gaps(iptr, u[ou].astype(np.int64), t[ou], li.astype(np.int64), qi.astype(np.int64), out)
            for z, nm in enumerate(['n', 'med', 'fpos', 'medpos', 'q25pos', 'medabs']):
                F[f'co{k}_{nm}'] = out[:, z]
        F['data_end_rel'] = (E_REAL if end_time is None else end_time) - ref   # time left until the (real or virtual) end of the data
        # incoming gaps of the target item (gap before it in other users' sequences) / outgoing gaps of user's last item
        gi_in = i[1:][same]; gi_out = i[:-1][same]
        for nm, gi, qq in (('in', gi_in, qi), ('out', gi_out, last_i[qu])):
            cntg = np.bincount(gi, minlength=ni).astype(float)
            F[f'g{nm}_n'] = np.where(qq >= 0, cntg[np.maximum(qq, 0)], np.nan)
            F[f'g{nm}_lmean'] = np.where(qq >= 0, (np.bincount(gi, weights=lg, minlength=ni) / np.maximum(cntg, 1))[np.maximum(qq, 0)], np.nan)
            F[f'g{nm}_small'] = np.where(qq >= 0, (np.bincount(gi, weights=(gv < 86400).astype(float), minlength=ni) / np.maximum(cntg, 1))[np.maximum(qq, 0)], np.nan)
            o2 = np.lexsort((gv, gi)); gvs2 = gv[o2]; gs = np.searchsorted(gi[o2], np.arange(ni)); 
            for q in (0.25, 0.5, 0.75):
                idx = gs + np.floor(q * np.maximum(cntg - 1, 0)).astype(np.int64)
                v = np.where(cntg > 0, gvs2[np.clip(idx, 0, len(gvs2) - 1)], np.nan)
                F[f'g{nm}_q{int(q*100)}'] = np.where(qq >= 0, v[np.maximum(qq, 0)], np.nan)
        return pd.DataFrame(F), ref


    # pseudo-targets: remove the last k interactions of EVERY user (as in the test set) and predict the gap to the
    # k-th-from-last one. k = KSHIFT + 1 is only used to calibrate the end-of-activity correction below.
    Xs, ys, us, ks = [], [], [], []
    for k in range(1, KSHIFT + 2):
        hist = rank_from_end >= k
        tgt = np.where(rank_from_end == k - 1)[0]
        has = np.zeros(nu, bool); has[U[hist]] = True
        tgt = tgt[has[U[tgt]]]
        X, ref = build(hist, U[tgt], I[tgt])
        Xs.append(X); ys.append(T[tgt] - ref); us.append(U[tgt]); ks.append(np.full(len(tgt), k))
        log('shift', k)
    X = pd.concat(Xs, ignore_index=True); y = np.concatenate(ys); uu = np.concatenate(us); kk = np.concatenate(ks)
    cols = list(X.columns)
    year_seg = lambda F: np.select([pd.to_datetime(F['last_t'].clip(0, 2e9), unit='s').dt.year.values <= 2015,
                                    pd.to_datetime(F['last_t'].clip(0, 2e9), unit='s').dt.year.values == 2016], [0, 1], 2)
    vu = (uu * 2654435761 % 1000) < 200
    vm = vu & (kk == 1)
    trm = ~vu & (kk <= KSHIFT)
    mae = lambda a, b: np.mean(np.abs(a - b))
    base = X['gap_q50'].fillna(np.nanmedian(X['gap_q50'])).values
    log(f'BASELINE median-gap val MAE {mae(base[vm], y[vm]):.0f}')
    params = dict(objective='l1', learning_rate=0.03, num_leaves=127, min_data_in_leaf=50, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=8)
    # Ensemble: three LightGBM pairs (each = L1 on raw + L1 on log targets, averaged) plus an MLP, combined 2 : 1.
    MEMBERS = [(0, 127), (1, 63), (2, 255)]
    to_log = lambda v: np.sign(v) * np.log1p(np.abs(v))
    from_log = lambda v: np.sign(v) * np.expm1(np.abs(v))


    def lgb_pair(Xtr, ytr, Xte, seed, nl, iters=None, Xva=None, yva=None, lr=None):
        """L1 LightGBM on raw and on log targets (the median is preserved by the monotone transform), averaged.
        With iters=None the number of rounds is chosen by early stopping on (Xva, yva)."""
        out, used = 0, []
        for z, mode in enumerate(['raw', 'log']):
            tf = (lambda v: v) if mode == 'raw' else to_log
            pm = dict(params, seed=seed, num_leaves=nl)
            if lr is not None: pm['learning_rate'] = lr
            if iters is None:
                g = lgb.train(pm, lgb.Dataset(Xtr, tf(ytr)), 5000, valid_sets=[lgb.Dataset(Xva, tf(yva))],
                              callbacks=[lgb.early_stopping(200), lgb.log_evaluation(0)])
                it = g.best_iteration
            else:
                it = iters[z]
                g = lgb.train(pm, lgb.Dataset(Xtr, tf(ytr)), it)
            pr = g.predict(Xte, num_iteration=it)
            out = out + np.maximum(pr if mode == 'raw' else from_log(pr), 0) / 2
            used.append(it)
        return out, used, g


    def mlp_pred(Xtr, ytr, Xte, epochs=20, seed=0):
        """MLP regressor with an L1 loss on log targets; quantile-normalised features plus missing-value indicators."""
        import torch, torch.nn as nn
        from sklearn.preprocessing import QuantileTransformer
        prep = lambda A: np.c_[np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0), np.isnan(A)].astype(np.float32)
        A = prep(Xtr.values.astype(np.float32)); B = prep(Xte.values.astype(np.float32))
        qt = QuantileTransformer(n_quantiles=200, output_distribution='normal', subsample=200000, random_state=0).fit(A)
        Z = torch.tensor(qt.transform(A), dtype=torch.float32); Zt = torch.tensor(qt.transform(B), dtype=torch.float32)
        yl = to_log(ytr); Y = torch.tensor(yl, dtype=torch.float32)
        dev = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(Z.shape[1], 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.GELU(),
                            nn.Dropout(0.1), nn.Linear(128, 1)).to(dev)
        with torch.no_grad():
            net[-1].bias.fill_(float(np.median(yl)))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4); n = len(Z)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * (n // 512 + 1))
        for e in range(epochs):
            net.train(); perm = np.random.default_rng(e).permutation(n)
            for k in range(0, n, 512):
                b = perm[k:k + 512]
                loss = (net(Z[b].to(dev)).squeeze(1) - Y[b].to(dev)).abs().mean()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        with torch.no_grad():
            return np.maximum(from_log(net(Zt.to(dev)).squeeze(1).cpu().numpy()), 0)


    def ensemble(Xtr, ytr, Xte, iters):
        lgb_avg = np.mean([lgb_pair(Xtr, ytr, Xte, sd, nl, iters[(sd, nl)])[0] for sd, nl in MEMBERS], 0)
        return (2 * lgb_avg + mlp_pred(Xtr, ytr, Xte)) / 3


    # validation: pick the number of rounds for each LightGBM member and report held-out MAE
    ITERS, vps = {}, []
    for sd, nl in MEMBERS:
        p, ITERS[(sd, nl)], g = lgb_pair(X[trm], y[trm], X[vm], sd, nl, Xva=X[vm], yva=y[vm])
        vps.append(p); log(f'lgb seed {sd} leaves {nl}: val MAE {mae(p, y[vm]):.0f} iters {ITERS[(sd, nl)]}')
        if sd == 0:
            imp = pd.Series(g.feature_importance('gain'), cols).sort_values(ascending=False)
            log('importance', imp.head(15).round(0).to_dict())
    p_lgb = np.mean(vps, 0); p_nn = mlp_pred(X[trm], y[trm], X[vm])
    log(f'val MAE: lgb x3 {mae(p_lgb, y[vm]):.0f}  mlp {mae(p_nn, y[vm]):.0f}  blend {mae((2 * p_lgb + p_nn) / 3, y[vm]):.0f}')

    # End-of-activity correction: train on positions 2..KSHIFT+1, predict position 1, and fit the best multiplier
    # per group = last-activity year (<=2015, 2016, 2017) x tercile of i_frac_after.
    cal_tm = (kk >= 2) & (kk <= KSHIFT + 1); cal_vm = kk == 1
    cal_p = ensemble(X[cal_tm], y[cal_tm], X[cal_vm], ITERS)
    FA_EDGES = np.unique(np.quantile(X.loc[cal_vm, 'i_frac_after'].fillna(-1).values, [1 / 3, 2 / 3]))
    corr_group = lambda F: year_seg(F) * 10 + np.searchsorted(FA_EDGES, F['i_frac_after'].fillna(-1).values)
    cs = np.round(np.arange(0.8, 1.7, 0.01), 2); gcal = corr_group(X[cal_vm]); ycal = y[cal_vm]
    MULT = {g: cs[int(np.argmin([mae(c * cal_p[gcal == g], ycal[gcal == g]) for c in cs]))] for g in np.unique(gcal)}
    log('end-of-activity multipliers (10 x year segment + i_frac_after tercile):', {int(k): float(v) for k, v in MULT.items()})
    X, y, uu, kk = X[kk <= KSHIFT].reset_index(drop=True), y[kk <= KSHIFT], uu[kk <= KSHIFT], kk[kk <= KSHIFT]

    if final:
        tu = te.user.map(uids).values.astype(np.int64)
        ti = te.item.map(iids).fillna(ni - 1).values.astype(np.int64)
        Xt, _ = build(np.ones(N, bool), tu, ti)
        it_final = {m_: [int(v * 1.1) for v in its] for m_, its in ITERS.items()}
        pt = ensemble(X, y, Xt[cols], it_final) * np.array([MULT.get(g, 1.0) for g in corr_group(Xt)])
        # Second model on 'virtual end date' pseudo-targets: pretend the data ended at E' = end - d days, hide everything
        # after E', remove each user's last visible interaction and predict the gap to it. last_t is dropped.
        VCUTS = [91, 182, 273, 365, 456, 548, 639, 730, 912, 1095, 1277, 1460]
        VXs, Vys = [], []
        for d_ in VCUTS:
            Ep = E_REAL - d_ * 86400.0
            vis = T <= Ep; nvis = np.bincount(U[vis], minlength=nu)
            last_idx = uptr[:-1] + nvis - 1                  # rows are sorted by (user, time): visible rows are a prefix
            hist = vis.copy(); hist[last_idx[nvis >= 1]] = False
            tgt = last_idx[nvis >= 2]
            Xv, refv = build(hist, U[tgt], I[tgt], end_time=Ep)
            VXs.append(Xv); Vys.append(T[tgt] - refv)
        VX = pd.concat(VXs, ignore_index=True); Vy = np.concatenate(Vys); vcols = [c for c in cols if c != 'last_t']
        log('virtual-end-date training rows', VX.shape)
        pv = np.mean([lgb_pair(VX[vcols], Vy, Xt[vcols], sd, nl, [600, 600], lr=0.05)[0] for sd, nl in MEMBERS], 0)
        log(f'median prediction: k-shift model {np.median(pt):.0f}, virtual-end-date model {np.median(pv):.0f}')
        pt = 0.5 * pt + 0.5 * pv
        out = te.copy(); out['delta'] = pt
        out.to_csv('task_6_predictions.csv', index=False)
        log('wrote', out.shape, out.delta.describe().to_dict())


if __name__ == '__main__':
    tasks = [int(a) for a in sys.argv[1:] if a.isdigit()] or [1, 2, 3, 4, 5, 6]
    for task in tasks:
        print(f'========== TASK {task} ==========', flush=True)
        if task in (1, 3):
            run_rating(task)
        elif task in (2, 4):
            run_pair(task, NSPLIT=3)
        elif task == 5:
            run_pair(task, NSPLIT=2)
        elif task == 6:
            run_delta()
