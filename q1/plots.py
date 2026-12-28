"""Optional figures for an analysis (needs matplotlib)."""
import os


def save_plots(a, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    os.makedirs(outdir, exist_ok=True)
    files = []
    h = a["intervals"]["histogram"]
    e = np.array(h["edges_s"]); mid = (e[:-1] + e[1:]) / 2
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(mid, h["counts"], width=np.diff(e), color="#2f8f7d", label="Observed")
    ax.plot(mid, h["expected"], color="#c0392b", lw=2, label="Exponential fit")
    ax.set_xlabel("Interval between events (s)"); ax.set_ylabel("Events"); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    files.append(os.path.join(outdir, "intervals.png")); fig.savefig(files[-1], dpi=150); plt.close(fig)
    r = a["autocorrelation"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    lags = np.arange(1, len(r["r"]) + 1)
    ax.axhspan(-r["bound_99"], r["bound_99"], color="#dddddd", label="99% band for independence")
    ax.vlines(lags, 0, r["r"], color="#17211f"); ax.axhline(0, color="#17211f", lw=0.8)
    ax.set_xlabel("Lag (events)"); ax.set_ylabel("Autocorrelation of intervals"); ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    files.append(os.path.join(outdir, "autocorrelation.png")); fig.savefig(files[-1], dpi=150); plt.close(fig)
    d = a["drift"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = (np.arange(d["windows"]) + 0.5) * d["window_s"] / 3600
    ax.plot(x, d["rate_per_min"], "o-", color="#2f8f7d")
    ax.set_xlabel("Time (h)"); ax.set_ylabel("Rate (events/min)"); ax.set_ylim(0, None)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    files.append(os.path.join(outdir, "drift.png")); fig.savefig(files[-1], dpi=150); plt.close(fig)
    return files
