"""Min-entropy estimators following NIST SP 800-90B, section 6.3 (non-IID track), and its IID permutation tests
(section 5.1). Implemented from the published specification; NOT yet validated against NIST's reference tool
(github.com/usnistgov/SP800-90B_EntropyAssessment). The collision (6.3.2) and compression (6.3.4) estimators are
not implemented yet. Sample alphabets up to 8 bits."""
import bz2
import math
from collections import Counter, defaultdict

import numpy as np

Z = 2.576   # 99% one-sided bound used throughout 90B


def _upper(p, n):
    return min(1.0, p + Z * math.sqrt(p * (1 - p) / (n - 1)))


def mcv(x):
    """6.3.1 Most Common Value."""
    L = len(x)
    p = np.bincount(x).max() / L
    return -math.log2(_upper(p, L))


def _tuple_counts(x, t):
    if t == 1:
        return Counter(x.tolist())
    b = x.astype(np.uint8).tobytes()
    return Counter(b[i:i + t] for i in range(len(b) - t + 1))


def _prefix_histograms(x):
    """Exact prefix multiplicities via suffix array/LCP and descending union-find."""
    x=np.asarray(x,np.int64); n=len(x)
    if n<2: return np.zeros(n+1,np.int64),np.ones(n+1,np.int64)
    rank=np.unique(x,return_inverse=True)[1].astype(np.int64)
    k=1
    while k<n:
        second=np.full(n,-1,np.int64); second[:n-k]=rank[k:]
        sa=np.lexsort((second,rank)); new=np.empty(n,np.int64)
        new[sa]=np.r_[0,np.cumsum((rank[sa[1:]]!=rank[sa[:-1]])|(second[sa[1:]]!=second[sa[:-1]]))]
        rank=new
        if rank.max()==n-1: break
        k*=2
    xs,order,r=x.tolist(),sa.tolist(),rank.tolist()
    lcp=np.zeros(n-1,np.int64);h=0
    for i in range(n):
        pos=r[i]
        if pos==0: h=0;continue
        j=order[pos-1]
        while i+h<n and j+h<n and xs[i+h]==xs[j+h]:h+=1
        lcp[pos-1]=h;h=max(0,h-1)
    parents=list(range(n));sizes=[1]*n
    def find(i):
        while parents[i]!=i: parents[i]=parents[parents[i]];i=parents[i]
        return i
    pairs=np.zeros(n+1,np.int64);largest=np.ones(n+1,np.int64)
    edges=np.argsort(lcp)[::-1].tolist();total=0;big=1;j=0
    for t in range(int(lcp.max()),0,-1):
        while j<len(edges) and lcp[edges[j]]>=t:
            e=edges[j];j+=1;a,b=find(e),find(e+1)
            if a==b:continue
            if sizes[a]<sizes[b]:a,b=b,a
            total+=sizes[a]*sizes[b];parents[b]=a;sizes[a]+=sizes[b];big=max(big,sizes[a])
        pairs[t]=total;largest[t]=big
    return pairs,largest

def tuple_and_lrs(x):
    """Experimental non-IID t-tuple and LRS estimates; exact prefix counts."""
    x=np.asarray(x,np.int64);L=len(x)
    if L<2:return float("nan"),float("nan")
    pairs,largest=_prefix_histograms(x);ts=np.arange(1,L,dtype=np.int64)
    eligible=ts[largest[1:L]>=35]
    if len(eligible):
        pmax=np.max((largest[eligible]/(L-eligible+1.0))**(1.0/eligible))
        h=-math.log2(_upper(float(pmax),L));u=int(eligible[-1])+1
    else:h=float("nan");u=1
    ws=ts[(ts>=u)&(pairs[1:L]>0)]
    if not len(ws):return h,float("nan")
    n=L-ws+1.0;pmax=np.max((pairs[ws]/(n*(n-1)/2))**(1.0/ws))
    return h,-math.log2(_upper(float(pmax),L))


def markov_binary(bits):
    """6.3.3 Markov estimate, binary samples only. Returns min-entropy per bit."""
    b = np.asarray(bits, np.int8)
    L = len(b)
    p1 = b.mean(); p0 = 1 - p1
    a, c = b[:-1], b[1:]
    n0, n1 = (a == 0).sum(), (a == 1).sum()
    p00 = ((a == 0) & (c == 0)).sum() / n0 if n0 else 0.0
    p01 = 1 - p00 if n0 else 0.0
    p11 = ((a == 1) & (c == 1)).sum() / n1 if n1 else 0.0
    p10 = 1 - p11 if n1 else 0.0
    seqs = [p0 * p00**127, p0 * p01**64 * p10**63, p0 * p01 * p11**126,
            p1 * p10 * p00**126, p1 * p10**64 * p01**63, p1 * p11**127]
    pm = max(seqs)
    return min(1.0, -math.log2(pm) / 128) if pm > 0 else 1.0


def _local(N, r):
    """P_local for a longest run r of correct predictions out of N (90B 6.3.7, solved by bisection)."""
    r += 1
    def log_rhs(p):
        q, x = 1 - p, 1.0
        for _ in range(10):
            x = 1 + q * p**r * x**(r + 1)
        a, b = 1 - p * x, (r + 1 - r * x) * q
        if a <= 0 or b <= 0:
            return -math.inf
        return math.log(a) - math.log(b) - (N + 1) * math.log(x)
    lo, hi, target = 1e-12, 1 - 1e-12, math.log(0.99)
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if log_rhs(mid) > target else (lo, mid)
    return (lo + hi) / 2


def _predictor_h(correct, k):
    """Turn a list of correct/incorrect predictions into a min-entropy estimate (90B 6.3.7-6.3.10)."""
    c = np.asarray(correct, bool)
    N, C = len(c), int(c.sum())
    if N <= 1:
        return float("nan")
    pg = C / N
    pg_u = 1 - 0.01 ** (1 / N) if C == 0 else min(1.0, pg + Z * math.sqrt(pg * (1 - pg) / (N - 1)))
    r, run = 0, 0
    for v in c:
        run = run + 1 if v else 0
        r = max(r, run)
    pl = _local(N, r)
    return -math.log2(max(pg_u, pl, 1 / k))


def multi_mcw(x, k):
    """6.3.7 Multi Most Common in Window predictor."""
    W = (63, 255, 1023, 4095)
    L = len(x)
    if L <= W[0] + 1:
        return float("nan")
    counts = [np.zeros(256, np.int64) for _ in W]
    last = np.full(256, -1, np.int64)                 # most recent position of each value, for tie breaks
    score, winner, correct = [0] * len(W), 0, []
    for i in range(L):
        if i >= W[0] + 1 - 1 and i > W[0]:
            preds = []
            for j, w in enumerate(W):
                if i >= w:
                    cn = counts[j]
                    m = cn.max()
                    cand = np.flatnonzero(cn == m)
                    preds.append(int(cand[np.argmax(last[cand])]))
                else:
                    preds.append(None)
            p = preds[winner]
            correct.append(p == x[i])
            for j, q in enumerate(preds):
                if q is not None and q == x[i]:
                    score[j] += 1
                    if score[j] >= score[winner]:
                        winner = j
        v = x[i]
        last[v] = i
        for j, w in enumerate(W):
            counts[j][v] += 1
            if i - w >= 0:
                counts[j][x[i - w]] -= 1
    return _predictor_h(correct, k)


def lag(x, k, D=128):
    """6.3.8 Lag predictor."""
    L = len(x)
    score, winner, correct = np.zeros(D, np.int64), 0, []
    for i in range(1, L):
        d = min(i, D)
        hits = x[i - 1::-1][:d] == x[i]              # hits[j]: lag j+1 predicted correctly
        if i > 1 or True:
            correct.append(bool(winner < d and x[i - winner - 1] == x[i]))
        score[:d] += hits
        best = int(np.argmax(score[::-1]))           # ties go to the larger index? 90B: winner = highest score,
        best = D - 1 - best                          # most recent winner among ties is not specified; use largest lag
        if score[best] >= score[winner]:
            winner = best
    return _predictor_h(correct[1:], k)


def multi_mmc(x, k, D=16, cap=100000):
    """6.3.9 Multi Markov Model with Counting predictor."""
    L = len(x)
    xs = x.tolist()
    M = [defaultdict(Counter) for _ in range(D)]
    sizes = [0] * D
    score, winner, correct = [0] * D, 0, []
    for i in range(2, L):
        # update models with the transition ending at i-1
        for d in range(1, D + 1):
            if i - 1 - d >= 0:
                ctx = tuple(xs[i - 1 - d:i - 1])
                m = M[d - 1]
                if ctx in m or sizes[d - 1] < cap:
                    if ctx not in m:
                        sizes[d - 1] += 1
                    m[ctx][xs[i - 1]] += 1
        preds = []
        for d in range(1, D + 1):
            if i - d < 0:
                preds.append(None); continue
            m = M[d - 1].get(tuple(xs[i - d:i]))
            if not m:
                preds.append(None); continue
            top = max(m.values())
            preds.append(max(v for v, c in m.items() if c == top))
        if i >= 3:
            correct.append(preds[winner] is not None and preds[winner] == xs[i])
        for d, p in enumerate(preds):
            if p is not None and p == xs[i]:
                score[d] += 1
                if score[d] >= score[winner]:
                    winner = d
    return _predictor_h(correct, k)


def lz78y(x, k, B=16, cap=65536):
    """6.3.10 LZ78Y predictor."""
    xs = x.tolist()
    L = len(xs)
    D, size, correct = {}, 0, []
    for i in range(B + 1, L):
        for j in range(B, 0, -1):
            ctx = tuple(xs[i - j - 1:i - 1])
            if ctx not in D and size < cap:
                D[ctx] = Counter(); size += 1
            if ctx in D:
                D[ctx][xs[i - 1]] += 1
        pred, best = None, 0
        for j in range(B, 0, -1):
            ctx = tuple(xs[i - j:i])
            if ctx in D and D[ctx]:
                top = max(D[ctx].values())
                if top > best:
                    best = top
                    pred = max(v for v, c in D[ctx].items() if c == top)
        correct.append(pred is not None and pred == xs[i])
    return _predictor_h(correct, k)


def to_bits(x, bits):
    x = np.asarray(x, np.uint8)
    return np.unpackbits(x[:, None], axis=1)[:, 8 - bits:].ravel()


def non_iid(x, bits):
    """All implemented 90B non-IID estimators. Returns dict with per-estimator values and the assessed
    H_original, H_bitstring (per bit) and H = min(H_original, bits x H_bitstring) per sample."""
    x = np.asarray(x, np.int64)
    if not isinstance(bits,int) or not 1 <= bits <= 8 or x.ndim != 1 or len(x) < 2:
        raise ValueError("Need at least two samples, 1..8 bit alphabet")
    k = 2 ** bits
    if np.any(x < 0) or np.any(x >= k): raise ValueError("Sample outside alphabet")
    if np.all(x == x[0]):
        return dict(original={"constant": 0.0}, bitstring={"constant": 0.0}, h_original=0.0,
                    h_bitstring=0.0, h=0.0, samples=len(x), bits_per_sample=bits,
                    note="Constant source rejected; experimental descriptors only.")
    t, l = tuple_and_lrs(x)
    orig = dict(mcv=mcv(x), t_tuple=t, lrs=l, multi_mcw=multi_mcw(x, k), lag=lag(x, k),
                multi_mmc=multi_mmc(x, k), lz78y=lz78y(x, k))
    b = to_bits(x, bits).astype(np.int64)
    tb, lb = tuple_and_lrs(b)
    bit = dict(mcv=mcv(b), markov=markov_binary(b), t_tuple=tb, lrs=lb, multi_mcw=multi_mcw(b, 2), lag=lag(b, 2),
               multi_mmc=multi_mmc(b, 2), lz78y=lz78y(b, 2))
    finite = lambda d: [v for v in d.values() if v == v]
    h_orig, h_bit = min(finite(orig)), min(finite(bit))
    return dict(original=orig, bitstring=bit, h_original=h_orig, h_bitstring=h_bit,
                h=min(h_orig, bits * h_bit), samples=len(x), bits_per_sample=bits,
                note="SP 800-90B estimators implemented from the specification; collision and compression "
                     "estimators not implemented; not validated against NIST's reference tool.")


# ---------- IID permutation testing, SP 800-90B section 5.1
def _runs(s):
    """number of runs and longest run of a +/-1 sequence"""
    if len(s) == 0:
        return 0, 0
    ch = np.flatnonzero(np.diff(s) != 0)
    lens = np.diff(np.r_[-1, ch, len(s) - 1])
    return len(lens), int(lens.max())


def _collisions(x):
    lens, seen, start = [], set(), 0
    for i, v in enumerate(x):
        if v in seen:
            lens.append(i - start + 1); seen = set(); start = i + 1
        else:
            seen.add(v)
    return (float(np.mean(lens)), max(lens)) if lens else (0.0, 0)


def iid_statistics(x, median=None):
    x = np.asarray(x, np.int64)
    out = {}
    xm = x.mean()
    out["excursion"] = float(np.abs(np.cumsum(x - xm)).max())
    d = np.where(x[1:] >= x[:-1], 1, -1)
    out["directional_runs"], out["longest_directional_run"] = _runs(d)
    out["increases_decreases"] = int(max((d == 1).sum(), (d == -1).sum()))
    m = np.median(x) if median is None else median
    s = np.where(x < m, -1, 1)
    out["median_runs"], out["longest_median_run"] = _runs(s)
    out["avg_collision"], out["max_collision"] = _collisions(x.tolist())
    for p in (1, 2, 8, 16, 32):
        out[f"periodicity_{p}"] = int((x[:-p] == x[p:]).sum())
        out[f"covariance_{p}"] = int((x[:-p] * x[p:]).sum())
    out["compression"] = len(bz2.compress(" ".join(map(str, x.tolist())).encode()))
    return out


def permutation_test(x, permutations=10000, rng=None, max_samples=10000):
    """90B 5.1: a statistic fails if the original ranks in the extreme 0.05% (C0+C1 <= 5 or C0 >= 9995 for 10,000
    permutations; scaled for other counts). Uses at most max_samples samples. Returns dict."""
    rng = rng or np.random.default_rng()
    x = np.asarray(x, np.int64)[:max_samples]
    med = float(np.median(x))
    orig = iid_statistics(x, med)
    c0 = dict.fromkeys(orig, 0); c1 = dict.fromkeys(orig, 0)
    y = x.copy()
    for _ in range(permutations):
        rng.shuffle(y)
        st = iid_statistics(y, med)
        for k, v in st.items():
            if v > orig[k]: c0[k] += 1
            elif v == orig[k]: c1[k] += 1
    lo, hi = 5 * permutations / 10000, 9995 * permutations / 10000
    res = {k: dict(value=orig[k], above=c0[k], equal=c1[k], passed=not (c0[k] + c1[k] <= lo or c0[k] >= hi))
           for k in orig}
    return dict(statistics=res, passed=all(r["passed"] for r in res.values()), permutations=permutations,
                samples=len(x))
