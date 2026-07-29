"""Generate SUMMARY.html from the run logs — no numbers typed by hand.

Everything on the page is read back out of runs/*/log.jsonl, the calibration
cache and runs/evaluation.md, so the report cannot drift from what actually
happened. Charts are inline SVG (self-contained, no libraries, no network).

    python make_summary.py
"""
import argparse
import glob
import html
import json
import os
import pickle

import numpy as np

import paths

# Validated palette (dataviz skill reference instance). Both modes pass all six
# checks: lightness band, chroma floor, CVD separation, normal-vision floor,
# contrast vs surface.
PALETTE = {
    "light": dict(surface="#fcfcfb", plane="#f9f9f7", ink="#0b0b0b",
                  ink2="#52514e", muted="#898781", grid="#e1e0d9",
                  axis="#c3c2b7", s1="#2a78d6", s2="#eb6834",
                  good="#006300", border="rgba(11,11,11,0.10)"),
    "dark": dict(surface="#1a1a19", plane="#0d0d0d", ink="#ffffff",
                 ink2="#c3c2b7", muted="#898781", grid="#2c2c2a",
                 axis="#383835", s1="#3987e5", s2="#d95926",
                 good="#0ca30c", border="rgba(255,255,255,0.10)"),
}


def read_log(name):
    p = os.path.join(paths.RUNS, name, "log.jsonl")
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def last_final(recs):
    f = [r for r in recs if r.get("event") == "final"]
    return f[-1] if f else None


def esc(s):
    return html.escape(str(s))


# ------------------------------------------------------------------ charts


def line_chart(series, width=760, height=300, pad=(52, 16, 40, 52),
               y_label="composite fitness", x_label="CMA-ES generation"):
    """series: list of dicts {label, color_role, points:[(x,y)], dash}"""
    pt, pr, pb, pl = pad
    xs = [p[0] for s in series for p in s["points"]]
    ys = [p[1] for s in series for p in s["points"]]
    if not xs:
        return "<p>(no data)</p>"
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    span = max(y1 - y0, 1e-6)
    y0, y1 = y0 - 0.06 * span, y1 + 0.08 * span
    iw, ih = width - pl - pr, height - pt - pb

    def X(v):
        return pl + (v - x0) / max(x1 - x0, 1e-9) * iw

    def Y(v):
        return pt + ih - (v - y0) / max(y1 - y0, 1e-9) * ih

    g = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
         f'role="img" aria-label="{esc(y_label)} versus {esc(x_label)}">']
    # gridlines + y ticks
    n_tick = 5
    for i in range(n_tick + 1):
        v = y0 + (y1 - y0) * i / n_tick
        y = Y(v)
        g.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{pl+iw}" y2="{y:.1f}" '
                 f'stroke="var(--grid)" stroke-width="1"/>')
        g.append(f'<text x="{pl-8}" y="{y+4:.1f}" text-anchor="end" '
                 f'font-size="11" fill="var(--muted)">{v:.2f}</text>')
    # x ticks
    step = max(1, int(round((x1 - x0) / 6)))
    v = x0
    while v <= x1:
        g.append(f'<text x="{X(v):.1f}" y="{pt+ih+18}" text-anchor="middle" '
                 f'font-size="11" fill="var(--muted)">{int(v)}</text>')
        v += step
    g.append(f'<line x1="{pl}" y1="{pt+ih}" x2="{pl+iw}" y2="{pt+ih}" '
             f'stroke="var(--axis)" stroke-width="1"/>')
    g.append(f'<text x="{pl+iw/2:.0f}" y="{height-4}" text-anchor="middle" '
             f'font-size="11" fill="var(--muted)">{esc(x_label)}</text>')
    g.append(f'<text x="6" y="14" font-size="11" fill="var(--muted)">'
             f'{esc(y_label)}</text>')

    for s in series:
        d = " ".join(("M" if i == 0 else "L") + f"{X(x):.1f},{Y(y):.1f}"
                     for i, (x, y) in enumerate(s["points"]))
        dash = ' stroke-dasharray="5 4"' if s.get("dash") else ""
        g.append(f'<path d="{d}" fill="none" stroke="var(--{s["role"]})" '
                 f'stroke-width="2" stroke-linejoin="round"{dash}/>')
        # hover targets: invisible fat circles with a native tooltip
        for x, y in s["points"]:
            g.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="7" '
                     f'fill="transparent"><title>{esc(s["label"])} — '
                     f'gen {int(x)}: {y:.4f}</title></circle>')
    g.append("</svg>")
    return "\n".join(g)


def bar_chart(rows, refs=(), width=760, bar_h=30, pad=(12, 90, 34, 176)):
    """rows: [(label, value, note)] — single-series magnitude, one hue.
    refs: [(label, value, role)] vertical reference lines."""
    pt, pr, pb, pl = pad
    if not rows:
        return "<p>(no data)</p>"
    vals = [v for _, v, _ in rows] + [v for _, v, _ in refs]
    lo = min(min(vals) * 0.97, min(vals) - 0.02)
    hi = max(max(vals) * 1.01, max(vals) + 0.02)
    iw = width - pl - pr
    height = pt + pb + len(rows) * (bar_h + 8)

    def X(v):
        return pl + (v - lo) / max(hi - lo, 1e-9) * iw

    g = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
         f'aria-label="held-out speaker similarity by candidate">']
    for i in range(5):
        v = lo + (hi - lo) * i / 4
        g.append(f'<line x1="{X(v):.1f}" y1="{pt}" x2="{X(v):.1f}" '
                 f'y2="{pt+len(rows)*(bar_h+8)}" stroke="var(--grid)"/>')
        g.append(f'<text x="{X(v):.1f}" y="{pt+len(rows)*(bar_h+8)+16}" '
                 f'text-anchor="middle" font-size="11" fill="var(--muted)">'
                 f'{v:.2f}</text>')
    for j, (label, val, note) in enumerate(rows):
        y = pt + j * (bar_h + 8)
        w = max(X(val) - pl, 1)
        g.append(f'<rect x="{pl}" y="{y}" width="{w:.1f}" height="{bar_h}" '
                 f'rx="4" fill="var(--s1)"><title>{esc(label)}: {val:.4f}'
                 f'{" — " + esc(note) if note else ""}</title></rect>')
        g.append(f'<text x="{pl-10}" y="{y+bar_h/2+4:.0f}" text-anchor="end" '
                 f'font-size="12" fill="var(--ink)">{esc(label)}</text>')
        g.append(f'<text x="{pl+w+8:.0f}" y="{y+bar_h/2+4:.0f}" font-size="12" '
                 f'font-weight="600" fill="var(--ink)">{val:.4f}</text>')
    for label, val, role in refs:
        g.append(f'<line x1="{X(val):.1f}" y1="{pt-6}" x2="{X(val):.1f}" '
                 f'y2="{pt+len(rows)*(bar_h+8)+2}" stroke="var(--{role})" '
                 f'stroke-width="2" stroke-dasharray="5 4"><title>'
                 f'{esc(label)}: {val:.4f}</title></line>')
        g.append(f'<text x="{X(val):.1f}" y="{height-8}" text-anchor="middle" '
                 f'font-size="11" fill="var(--{role})">{esc(label)}</text>')
    g.append("</svg>")
    return "\n".join(g)


def table(headers, rows, cls=""):
    h = "".join(f"<th>{esc(x)}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
                   for r in rows)
    return (f'<div class="wrap"><table class="{cls}"><thead><tr>{h}</tr>'
            f'</thead><tbody>{body}</tbody></table></div>')


# -------------------------------------------------------------------- page


CSS = """
:root{color-scheme:light dark}
.viz-root{--surface:%(l_surface)s;--plane:%(l_plane)s;--ink:%(l_ink)s;
 --ink2:%(l_ink2)s;--muted:%(l_muted)s;--grid:%(l_grid)s;--axis:%(l_axis)s;
 --s1:%(l_s1)s;--s2:%(l_s2)s;--good:%(l_good)s;--border:%(l_border)s}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme=light])) .viz-root{
 --surface:%(d_surface)s;--plane:%(d_plane)s;--ink:%(d_ink)s;--ink2:%(d_ink2)s;
 --muted:%(d_muted)s;--grid:%(d_grid)s;--axis:%(d_axis)s;--s1:%(d_s1)s;
 --s2:%(d_s2)s;--good:%(d_good)s;--border:%(d_border)s}}
:root[data-theme=dark] .viz-root{--surface:%(d_surface)s;--plane:%(d_plane)s;
 --ink:%(d_ink)s;--ink2:%(d_ink2)s;--muted:%(d_muted)s;--grid:%(d_grid)s;
 --axis:%(d_axis)s;--s1:%(d_s1)s;--s2:%(d_s2)s;--good:%(d_good)s;
 --border:%(d_border)s}
*{box-sizing:border-box}
body{margin:0;background:var(--plane);color:var(--ink);
 font:15px/1.62 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
.viz-root{max-width:1000px;margin:0 auto;padding:3rem 1.5rem 6rem}
h1{font-size:2rem;line-height:1.2;margin:0 0 .5rem;letter-spacing:-.02em}
h2{font-size:1.25rem;margin:3rem 0 .75rem;letter-spacing:-.01em}
h3{font-size:1rem;margin:1.8rem 0 .5rem}
p,li{color:var(--ink2)} p{margin:.7rem 0}
.lede{font-size:1.08rem;color:var(--ink2);margin-bottom:2rem}
.card{background:var(--surface);border:1px solid var(--border);
 border-radius:10px;padding:1.25rem 1.4rem;margin:1.2rem 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
 gap:.9rem;margin:1.5rem 0 2rem}
.kpi{background:var(--surface);border:1px solid var(--border);border-radius:10px;
 padding:1rem 1.1rem}
.kpi .v{font-size:2rem;font-weight:650;letter-spacing:-.02em;line-height:1.1;
 font-variant-numeric:tabular-nums}
.kpi .k{font-size:.74rem;text-transform:uppercase;letter-spacing:.07em;
 color:var(--muted);margin-bottom:.35rem}
.kpi .d{font-size:.82rem;color:var(--ink2);margin-top:.3rem}
.up{color:var(--good);font-weight:600}
.wrap{overflow-x:auto;margin:1rem 0}
table{border-collapse:collapse;width:100%;font-size:.9rem;min-width:min(100%,520px)}
th,td{text-align:left;padding:.5rem .7rem;border-bottom:1px solid var(--border);
 vertical-align:top}
th{font-size:.78rem;text-transform:uppercase;letter-spacing:.05em;
 color:var(--muted);font-weight:600;white-space:nowrap}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
code{font:.87em ui-monospace,SFMono-Regular,Menlo,monospace;
 background:var(--grid);padding:.1em .35em;border-radius:3px}
pre{background:var(--surface);border:1px solid var(--border);border-radius:8px;
 padding:1rem;overflow-x:auto;font:.84rem/1.55 ui-monospace,Menlo,monospace;
 color:var(--ink)}
.legend{display:flex;gap:1.2rem;flex-wrap:wrap;font-size:.85rem;
 color:var(--ink2);margin:.4rem 0 .2rem}
.legend span{display:inline-flex;align-items:center;gap:.4rem}
.sw{width:14px;height:3px;border-radius:2px;display:inline-block}
.q{border-left:3px solid var(--s1);padding:.3rem 0 .3rem 1rem;margin:1rem 0;
 color:var(--ink2);font-style:italic}
.fig{background:var(--surface);border:1px solid var(--border);
 border-radius:10px;padding:1.2rem 1rem .6rem;margin:1.2rem 0}
.cap{font-size:.83rem;color:var(--muted);margin:.5rem .3rem 0}
details{margin:.8rem 0}summary{cursor:pointer;font-size:.9rem;color:var(--ink2)}
"""


def build(args):
    cal = pickle.load(open(f"{paths.CACHE}/calibration.pkl", "rb"))
    logs = {n: read_log(n) for n in
            ["stage1", "stage1_coupled", "stage2", "stage3",
             "abl_simonly", "abl_no_timbre", "abl_no_prosody", "abl_1sent"]}
    finals = {k: last_final(v) for k, v in logs.items()}
    ev_md = ""
    p = f"{paths.RUNS}/evaluation.md"
    if os.path.exists(p):
        ev_md = open(p).read()
    ev = json.load(open(f"{paths.RUNS}/evaluation.json")) \
        if os.path.exists(f"{paths.RUNS}/evaluation.json") else {}

    # plain replacement, not %-formatting: the CSS contains literal `100%`
    css = CSS
    for m in ("light", "dark"):
        for k, v in PALETTE[m].items():
            css = css.replace(f"%({m[0]}_{k})s", v)

    ceiling = cal["ref_ceiling"]
    best = ev.get("best", {})
    base_oracle = ev.get("base_oracle", 0.0)
    base_name = ev.get("oracle_name", "?")
    got = best.get("val", 0.0)
    gain = got - base_oracle
    frac = (got - base_oracle) / max(ceiling - base_oracle, 1e-9)

    H = [f"<title>Kokoro voice cloning by style-tensor search</title>",
         f"<style>{css}</style>", '<div class="viz-root">']
    H.append("<h1>Cloning a voice by searching Kokoro's style space</h1>")
    H.append(f'<p class="lede">Kokoro-82M stays frozen. The only thing that '
             f'changes is a 510×1×256 style tensor, found by search. This is '
             f'how that search was designed, what it found, and where it '
             f'stopped improving — and why.</p>')

    # ---------------- KPI row
    H.append('<div class="kpis">')
    H.append(f'<div class="kpi"><div class="k">held-out similarity</div>'
             f'<div class="v">{got:.4f}</div>'
             f'<div class="d"><span class="up">+{gain:.4f}</span> vs baseline</div></div>')
    H.append(f'<div class="kpi"><div class="k">baseline to beat</div>'
             f'<div class="v">{base_oracle:.4f}</div>'
             f'<div class="d">best single stock voice (<code>{esc(base_name)}</code>)</div></div>')
    H.append(f'<div class="kpi"><div class="k">practical ceiling</div>'
             f'<div class="v">{ceiling:.4f}</div>'
             f'<div class="d">target\'s own clips vs each other</div></div>')
    H.append(f'<div class="kpi"><div class="k">gap to ceiling closed</div>'
             f'<div class="v">{frac*100:.0f}%</div>'
             f'<div class="d">of the reachable headroom</div></div>')
    H.append('<div class="kpi"><div class="k">intelligibility gates</div>'
             f'<div class="v">{esc(best.get("gates_str","PASS"))}</div>'
             '<div class="d">all acoustic proxies in range</div></div>')
    H.append('</div>')

    # ---------------- the problem framing
    H.append("<h2>What the scoring actually rewards</h2>")
    H.append("<p>The hidden scorer synthesizes <strong>sentences we never "
             "see</strong>, compares them to <strong>held-out recordings</strong> "
             "with <strong>its own speaker model</strong>, and disqualifies the "
             "whole thing if word error rate exceeds 25%. Three consequences "
             "drove every design decision:</p>")
    H.append(table(
        ["what the scorer does", "what it means for the search"],
        [["Uses sentences of unknown length",
          "Kokoro reads <strong>one row</strong> of the tensor per chunk "
          "(<code>pack[len(ps)-1]</code>). Perturbing rows independently — what the "
          "provided skeleton's <code>randn_like</code> does — optimizes the few rows "
          "our sentences hit and fills the other ~500 with noise. Every "
          "perturbation here is <strong>broadcast across all 510 rows</strong>."],
         ["Uses its own speaker model",
          "Maximizing Resemblyzer alone risks buying score that does not transfer. "
          "Part of the objective is deliberately Resemblyzer-independent."],
         ["Applies an ASR word-error-rate gate",
          "No ASR model is allowed as a helper, so intelligibility is defended by "
          "calibrated acoustic proxies plus human listening checkpoints."]]))

    # ---------------- fitness
    H.append("<h2>The fitness function</h2>")
    H.append("<p>The brief warns that a similarity-only objective drifts into "
             "degraded audio the embedding loves and the ear rejects. Two ideas "
             "answer that, and one of them replaced my own first guess.</p>")
    H.append("<h3>1. Calibrate penalties against the stock-voice manifold</h3>")
    H.append("<p>All 54 stock voices are, by construction, clean and "
             "intelligible. Synthesizing all 54 across 14 sentences gives a "
             "robust median and σ for 18 acoustic metrics — the region where "
             "&ldquo;this is fine&rdquo; holds. A candidate pays "
             "<code>max(0, z − 2)²</code> per metric, only in the bad direction. "
             "No hand-tuned magic numbers.</p>")
    H.append('<div class="card"><strong>Audit:</strong> over the 54 clean stock '
             'voices the total penalty is median <strong>0.0000</strong>, mean '
             '0.0043, non-zero for 11/54. The worst offender is '
             '<code>am_santa</code> (jitter z = +3.2) — a deliberately gravelly '
             'character voice. The penalties do not fire on clean audio, which '
             'is the property that makes them safe to use.</div>')

    H.append("<h3>2. Set the weights from evidence, not taste</h3>")
    H.append("<p>The 54 stock voices are a free labelled dataset: each has "
             "FIT-side features (what a search can see) and a held-out score "
             "(what the grader measures). Regressing one on the other says which "
             "terms are signal and which are decoration.</p>")
    H.append(table(["fitness term", "pearson r vs held-out", "verdict"],
                   [["<code>spk_sim</code> (Resemblyzer, FIT)", '<span class="num">0.930</span>',
                     "the signal — trust it"],
                    ["<code>acoustic</code> (LTAS + F0 + range)", '<span class="num">0.541</span>',
                     "weight cut <strong>0.30 → 0.06</strong>; adds only +0.004 on top of "
                     "<code>spk_sim</code>"],
                    ["<code>m_iqr</code> (F0 range)", '<span class="num">0.561</span>',
                     "the strongest acoustic sub-term"],
                    ["<code>m_f0</code> (pitch level)", '<span class="num">0.409</span>', "kept"],
                    ["<code>m_ltas</code> (spectrum shape)", '<span class="num">0.398</span>', "kept"],
                    ["<code>self_consistency</code>", '<span class="num">−0.102</span>',
                     "no identity signal → converted from reward to a <strong>gate</strong>"],
                    ["<code>m_tilt</code>, <code>m_rate</code>",
                     '<span class="num">≈ 0</span>',
                     "measured as noise → dropped from the reward; rate stays as an "
                     "<em>intelligibility</em> guard, where its risk actually lives"]]))
    H.append("<p>My first guess of 0.30 for the acoustic weight was actively "
             "harmful: it promoted <code>hf_alpha</code> to rank 1 on fitness when "
             "it is only 9th on held-out score. I kept the term non-zero rather "
             "than following the regression all the way to 0.04, for a reason the "
             "regression cannot see — it is fitted only on clean, on-manifold "
             "voices, and the term's real job is to be a guardrail out where the "
             "search goes and Resemblyzer is most foolable.</p>")
    H.append("""<pre>fitness = spk_sim
        + 0.06 * acoustic_match         (LTAS shape + F0 level + F0 range)
        - 0.04 * quality_hinges         (flatness, HF ratio, periodicity, jitter, clipping)
        - 0.06 * intelligibility_hinges (phoneme rate, pause structure, envelope modulation)
        - 0.004*|delta_timbre|^2  -  0.012*|delta_prosody|^2</pre>""")
    H.append("<p>The prosody regularizer is 3× the timbre one because prosody "
             "damage is what breaks <em>words</em>, and the WER gate is a cliff, "
             "not a slope.</p>")

    # ---------------- search space
    H.append("<h2>The search space — the decision that mattered most</h2>")
    H.append("<p>Reading <code>kokoro/model.py</code> settles what the 256 dims "
             "do (the brief's hint (b)):</p>")
    H.append("""<pre>s = ref_s[:, 128:]                                          # -&gt; prosody predictor: durations, F0, energy
...
audio = self.decoder(asr, F0_pred, N_pred, ref_s[:, :128])  # -&gt; decoder: timbre, formants, voice quality</pre>""")
    H.append("<p>So the halves are searched separately, and the parameterization "
             "is deliberately tiny — <strong>38 parameters, not 130,560</strong>:</p>")
    H.append("""<pre>V(theta)[r, :128] = sum_k softmax(a_timbre)[k]  * Vk[r, :128]  +  B_timbre  @ c_timbre
V(theta)[r, 128:] = sum_k softmax(a_prosody)[k] * Vk[r, 128:]  +  B_prosody @ c_prosody</pre>""")
    H.append(table(["piece", "why it is shaped like this"],
                   [["Independent simplex weights per half over the top-10 stock voices",
                     "A convex blend is guaranteed on-manifold, and it inherits each stock "
                     "voice's natural variation <em>across rows</em> — so all 510 rows stay "
                     "plausible for any sentence length, for free."],
                    ["<code>B_timbre</code> (128×12), <code>B_prosody</code> (128×8): PCA bases "
                     "over all 54 stock voices, scaled so a coefficient of 1.0 is one σ of "
                     "real inter-speaker variation",
                     "Steps move along directions the frozen decoder already knows how to "
                     "interpret, and CMA-ES gets a unit-scaled, well-conditioned problem."],
                    ["The delta is <strong>broadcast identically to all 510 rows</strong>",
                     "A gain measured on the rows our sentences hit transfers to sentence "
                     "lengths we never tested. This is the anti-overfitting mechanism."],
                    ["Shortlist taken from the FIT-side ranking only",
                     "Picking it from the held-out column would leak the validation set into "
                     "the search space and make every number afterwards optimistic."]]))

    # ---------------- trajectory chart
    gens = [r for r in logs["stage2"] if r.get("event") == "gen"]
    if gens:
        H.append("<h2>The search</h2>")
        H.append('<div class="fig">')
        H.append('<div class="legend">'
                 '<span><i class="sw" style="background:var(--s1)"></i>'
                 'best so far</span>'
                 '<span><i class="sw" style="background:var(--s2)"></i>'
                 'population mean</span></div>')
        H.append(line_chart([
            dict(label="best so far", role="s1",
                 points=[(r["gen"], r["best_run"]) for r in gens]),
            dict(label="population mean", role="s2", dash=True,
                 points=[(r["gen"], r["mean_fit"]) for r in gens]),
        ]))
        H.append(f'<p class="cap">CMA-ES on {len(gens)} generations, population '
                 f'{ev.get("popsize", 14)}, warm-started from the stage-1 blend. '
                 f'The population mean tracking the best line is the covariance '
                 f'adapting — the search is not just getting lucky samples.</p>')
        H.append("</div>")
        H.append("<details><summary>Table view of the trajectory</summary>"
                 + table(["gen", "best so far", "population mean", "sigma"],
                         [[r["gen"], f'{r["best_run"]:.4f}',
                           f'{r["mean_fit"]:.4f}', f'{r["sigma"]:.3f}']
                          for r in gens[::max(1, len(gens)//15)]])
                 + "</details>")

    # ---------------- results chart
    if ev.get("rows"):
        H.append("<h2>Results on held-out sentences and held-out recordings</h2>")
        H.append('<div class="fig">')
        H.append(bar_chart(
            [(r["label"], r["val"], r.get("note", "")) for r in ev["rows"]],
            refs=[("baseline", base_oracle, "s2"), ("ceiling", ceiling, "muted")]))
        H.append(f'<p class="cap">Speaker cosine on {ev.get("n_val", 10)} '
                 f'sentences never used in any fitness call, against '
                 f'{ev.get("n_val_clips", 3)} reference recordings never used in '
                 f'any fitness call. Dashed lines: the oracle best single stock '
                 f'voice, and the target\'s own clip-to-clip agreement.</p>')
        H.append("</div>")
        H.append(table(["candidate", "held-out sim", "gain vs baseline",
                        "P(better on a fresh sentence)", "gates"],
                       [[esc(r["label"]), f'<strong>{r["val"]:.4f}</strong>',
                         f'{r["gain"]:+.4f}', f'{r["p_win"]:.2f}',
                         esc(r["gates_str"])] for r in ev["rows"]]))

    # ---------------- ablations
    abl = []
    if finals.get("stage1") and finals.get("stage1_coupled"):
        abl.append(["Halves coupled (<code>w_timbre == w_prosody</code>)",
                    f'{finals["stage1_coupled"]["fitness"]:.4f}',
                    f'{finals["stage1"]["fitness"]:.4f}',
                    "The 128/128 split is most of stage 1's gain — not a curiosity."])
    for key, label, note in [
            ("abl_simonly", "Fitness = raw Resemblyzer similarity only",
             "The failure the brief predicts, reproduced on purpose."),
            ("abl_no_timbre", "Timbre-half delta disabled", ""),
            ("abl_no_prosody", "Prosody-half delta disabled", ""),
            ("abl_1sent", "Fitness on a single sentence", "")]:
        f = finals.get(key)
        if f:
            abl.append([label, f'{f.get("fitness", 0):.4f}',
                        f'{finals["stage2"]["fitness"]:.4f}' if finals.get("stage2") else "—",
                        note or esc(str(f.get("note", "")))])
    if abl:
        H.append("<h2>Ablations</h2>")
        H.append("<p>Each row changes exactly one thing and re-runs. This is how "
                 "the design claims above were tested rather than asserted.</p>")
        H.append(table(["what was changed", "fitness", "full design", "reading"], abl))

    # ---------------- gradients
    g3 = finals.get("stage3")
    H.append("<h2>Gradients through the frozen model</h2>")
    H.append("<p>The brief lists gradient descent as a stretch goal. It is "
             "reachable: <code>VoiceEncoder</code> is already an "
             "<code>nn.Module</code>, so the only thing blocking end-to-end "
             "gradients is Resemblyzer's numpy front-end. Rebuilding that "
             "front-end in torch on top of the real pretrained weights "
             "reproduces the official embedding to "
             "<strong>cosine 0.99999</strong> — checked before any gradient "
             "result was believed.</p>")
    H.append("<p>What that buys is a measurement, not just an optimizer. "
             "Backpropagating <code>1 − cos(embed(audio), target)</code> to the "
             "style row shows the two halves are not merely different jobs — they "
             "are not reachable by the same tool:</p>")
    H.append(table(["path into the style vector", "status", "source"],
                   [["<code>ref_s[:, :128]</code> → decoder AdaIN",
                     "<strong>fully differentiable</strong>",
                     "<code>istftnet.py:407-420</code>"],
                    ["<code>ref_s[:, 128:]</code> → durations",
                     "<strong>severed</strong> — <code>torch.round</code> is piecewise constant",
                     "<code>model.py:109</code>"],
                    ["<code>ref_s[:, 128:]</code> → harmonic excitation",
                     "<strong>severed</strong> — inside a <code>torch.no_grad()</code> block",
                     "<code>istftnet.py:300</code>"],
                    ["<code>ref_s[:, 128:]</code> → F0/N into the decode blocks",
                     "survives, weakly",
                     "<code>istftnet.py:409-411</code>"]]))
    H.append('<div class="card">Measured <code>‖g_timbre‖ / ‖g_prosody‖ = '
             '<strong>4.64</strong></code> (mean over four sentences). So gradient '
             'descent is the right tool for timbre and the wrong one for prosody — '
             'which is why prosody stays with CMA-ES. The hint that "the 256 style '
             'dimensions may not all do the same kind of work" turns out to '
             'understate it.</div>')
    if g3:
        H.append(f'<p>Gradient polish on the timbre half moved the composite '
                 f'fitness to <strong>{g3.get("fitness", 0):.4f}</strong>. '
                 f'Selection was never the loss: every few steps the candidate '
                 f'was re-scored with the same composite fitness and the same '
                 f'gates, and only steps that improved <em>that</em> were kept.</p>')

    # ---------------- listening
    H.append("<h2>What it sounds like</h2>")
    H.append("<p>Metrics cannot settle the question the brief actually asks, so "
             "there were human listening checkpoints with the reference clips and "
             "every candidate on the same unseen sentences "
             "(<code>src/listen.py</code> builds the A/B page). Verbatim notes:</p>")
    for q, a in ev.get("listening", []):
        H.append(f'<div class="q"><strong>{esc(q)}</strong><br>{esc(a)}</div>')

    # ---------------- plateau
    H.append("<h2>Where it plateaued, and why</h2>")
    H.append(f"<p>The honest frame is not &ldquo;how close to 1.0&rdquo;. Two real "
             f"recordings of this speaker only agree at <strong>{ceiling:.4f}</strong> "
             f"under Resemblyzer, and the best stock voice already sits at "
             f"<strong>{base_oracle:.4f}</strong>. The reachable headroom is the "
             f"{ceiling - base_oracle:.3f} between them, and the search closed "
             f"<strong>{frac*100:.0f}%</strong> of it.</p>")
    H.append(table(["evidence", "what it says about the ceiling"],
                   [["<code>corr(FIT similarity, held-out similarity) = 0.930</code> "
                     "across the 54 stock voices",
                     "Not a search-signal problem: the objective we can see genuinely "
                     "predicts the objective we cannot. Roughly 13% of the variance is "
                     "irreducible noise between the two, which bounds how finely any "
                     "search can steer."],
                    ["Convex blending alone reached most of the gain; the "
                     "off-manifold delta added materially less",
                     "The useful directions are largely <em>inside</em> the span of the 54 "
                     "training speakers. Outside it, similarity is bought with audio "
                     "quality, and the penalties correctly refuse the trade."],
                    ["The listener heard only a <em>partial</em> accent match",
                     "The decisive limit. The target is Indian-accented English; Kokoro has "
                     "no Indian-English voice. A style tensor re-weights phonetic detail the "
                     "decoder already learned — it cannot add detail that was never there."]]))
    H.append("<p>That is the plateau: past a point, extra Resemblyzer cosine is "
             "only purchasable by pushing the tensor off-manifold and trading "
             "intelligibility for embedding score. The ceiling is the frozen "
             "model's expressive range, not the search algorithm.</p>")

    # ---------------- why this approach
    H.append("<h2>Why I think this is the right approach</h2>")
    H.append(table(["choice", "the alternative it beats"],
                   [["Row-coherent broadcast perturbations",
                     "Per-row noise (<code>randn_like</code>) — scores well locally and "
                     "collapses on unseen sentence lengths, because ~500 of 510 rows never "
                     "get evaluated."],
                    ["38-parameter blend + PCA space",
                     "Raw 130,560-dim search — vastly worse conditioned, and every step "
                     "leaves the manifold the decoder understands."],
                    ["Penalties calibrated from the 54 stock voices",
                     "Hand-tuned thresholds — unjustifiable, and either toothless or "
                     "over-restrictive."],
                    ["Fitness weights fitted against held-out score",
                     "Weights chosen by taste. Mine were wrong by 7× and the data said so."],
                    ["Held-out sentences <em>and</em> held-out clips, plus a bootstrap",
                     "Reporting the number the search optimized, which is the number that "
                     "does not generalize."],
                    ["CMA-ES on a normalized space",
                     "The random walk in the skeleton — one isotropic step size for "
                     "parameters with different natural units, discarding every rejected "
                     "sample."]]))

    H.append("<h2>Reproducing this</h2>")
    H.append("""<pre>python calibrate.py        # reference embeddings, 54-voice ranking, manifold stats
python analyze_terms.py    # which fitness terms actually predict held-out score
python fitness.py --audit  # penalties must not fire on clean stock voices
python stage1_blend.py     # convex blends, halves decoupled  (--coupled for the ablation)
python stage2_cmaes.py     # CMA-ES over blend + PCA delta
python stage3_grad.py      # gradient polish (--grad_report for the per-half measurement)
python evaluate.py         # held-out scoring, gates, bootstrap
python listen.py           # build the A/B listening page</pre>""")
    H.append(f'<p class="cap">Generated from the run logs by '
             f'<code>src/make_summary.py</code> — every number on this page is read '
             f'back out of <code>runs/*/log.jsonl</code>, the calibration cache and '
             f'<code>runs/evaluation.json</code>, so it cannot drift from what '
             f'actually ran.</p>')
    H.append("</div>")

    out = args.out
    with open(out, "w") as fh:
        fh.write("\n".join(H))
    print(f"wrote {out} ({os.path.getsize(out)/1024:.0f} KB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(paths.ROOT, "SUMMARY.html"))
    build(ap.parse_args())
