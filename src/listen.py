"""Build a listening pack: an HTML page with the reference clips and every
candidate side by side, on the same sentences.

The brief is explicit that a similarity-only search drifts into audio the
embedding loves and the ear rejects, and that RUNLOG.md should record what
was HEARD. Objective metrics cannot settle that, so this produces something a
human can actually sit down with: same sentence across candidates, in one row,
one click each.

    python listen.py --candidates stage1=../runs/stage1.pt stage2=../runs/stage2.pt \
                     --stock hf_beta,zm_yunxia,if_sara --out ../runs/listen_pack
"""
import argparse
import html
import os
import shutil

import numpy as np
import soundfile as sf

import paths
import evalset
import worker

TEMPLATE_HEAD = """<!doctype html>
<meta charset="utf-8">
<title>Voice cloning — listening pack</title>
<style>
  :root {{ color-scheme: light dark; --bd:#8883; --mut:#8888; }}
  body {{ font: 15px/1.5 -apple-system, system-ui, sans-serif; margin: 0 auto;
         padding: 2rem 1.5rem 6rem; max-width: 1100px; }}
  h1 {{ font-size: 1.5rem; margin: 0 0 .25rem; }}
  h2 {{ font-size: 1.05rem; margin: 2.2rem 0 .6rem; }}
  p.sub {{ color: var(--mut); margin: 0 0 1.5rem; }}
  .wrap {{ overflow-x: auto; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ border-bottom: 1px solid var(--bd); padding: .5rem .6rem;
            text-align: left; vertical-align: top; }}
  th {{ font-weight: 600; font-size: .85rem; white-space: nowrap; }}
  td.txt {{ min-width: 15rem; max-width: 22rem; font-size: .9rem; }}
  audio {{ width: 210px; height: 32px; }}
  .tag {{ display:inline-block; font: 600 .7rem/1 ui-monospace, monospace;
          padding: .25rem .4rem; border: 1px solid var(--bd);
          border-radius: 4px; color: var(--mut); }}
  .note {{ background: #8881; border-left: 3px solid var(--mut);
           padding: .8rem 1rem; margin: 1.5rem 0; font-size: .9rem; }}
  ol.q {{ font-size: .92rem; }} ol.q li {{ margin: .4rem 0; }}
</style>
<h1>Voice cloning — listening pack</h1>
<p class="sub">{sub}</p>
"""

QUESTIONS = """
<div class="note">
<strong>What I need from you (goes verbatim into RUNLOG.md):</strong>
<ol class="q">
  <li>For each candidate: are all the <em>words</em> clean and intelligible?
      Any smearing, buzzing, clipped syllables, weird pauses? (This is the
      WER gate — it disqualifies us if it fails.)</li>
  <li>Which candidate sounds <em>most like the reference speaker</em> to you —
      ignoring quality, purely identity?</li>
  <li>Anything that sounds worse than the plain stock voices, even if the
      numbers say it improved?</li>
</ol>
</div>
"""


def _rel(path, root):
    return os.path.relpath(path, root).replace(os.sep, "/")


def add_reference(root):
    """Copy the target's own recordings in, with their transcripts."""
    dst = os.path.join(root, "reference")
    os.makedirs(dst, exist_ok=True)
    tx = {}
    tpath = os.path.join(paths.REFERENCE, "transcripts.txt")
    if os.path.exists(tpath):
        lines = [l.strip() for l in open(tpath) if l.strip()]
        for i, l in enumerate(lines, 1):
            tx[f"{i:02d}.wav"] = l
    rows = []
    for f in evalset.all_clips():
        base = os.path.basename(f)
        shutil.copy(f, os.path.join(dst, base))
        held = " (held out)" if base in evalset.VAL_CLIPS else ""
        rows.append((base + held, tx.get(base, ""),
                     _rel(os.path.join(dst, base), root)))
    return rows


def render(root, sentences, cands, ref_rows, sub):
    parts = [TEMPLATE_HEAD.format(sub=html.escape(sub)), QUESTIONS]

    parts.append("<h2>Target speaker — the real recordings</h2>")
    parts.append('<div class="wrap"><table><tr><th>clip</th>'
                 '<th>audio</th><th>transcript</th></tr>')
    for name, text, rel in ref_rows:
        parts.append(f'<tr><td><span class="tag">{html.escape(name)}</span></td>'
                     f'<td><audio controls preload="none" src="{rel}"></audio></td>'
                     f'<td class="txt">{html.escape(text)}</td></tr>')
    parts.append("</table></div>")

    parts.append("<h2>Candidates — identical sentences, none seen by the search</h2>")
    parts.append('<div class="wrap"><table><tr><th>sentence</th>')
    for label in cands:
        parts.append(f"<th>{html.escape(label)}</th>")
    parts.append("</tr>")
    for si, sent in enumerate(sentences):
        parts.append(f'<tr><td class="txt">{html.escape(sent)}</td>')
        for label in cands:
            rel = cands[label][si]
            parts.append(f'<td><audio controls preload="none" src="{rel}">'
                         f'</audio></td>' if rel else "<td>—</td>")
        parts.append("</tr>")
    parts.append("</table></div>")

    out = os.path.join(root, "index.html")
    with open(out, "w") as fh:
        fh.write("\n".join(parts))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", nargs="*", default=[],
                    help="label=path.pt pairs")
    ap.add_argument("--stock", default="",
                    help="comma-separated stock voice names to include")
    ap.add_argument("--sentences", default="val",
                    help="'val', 'fit', or an index list like 0,2,6")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", default=f"{paths.RUNS}/listen_pack")
    ap.add_argument("--sub", default="")
    args = ap.parse_args()

    paths.quiet()
    root = args.out
    os.makedirs(root, exist_ok=True)

    if args.sentences == "fit":
        sentences = evalset.FIT[:args.n]
    elif args.sentences == "val":
        sentences = evalset.VAL[:args.n]
    else:
        idx = [int(i) for i in args.sentences.split(",")]
        sentences = [evalset.VAL[i] for i in idx]

    items = []
    for name in filter(None, args.stock.split(",")):
        items.append((f"stock:{name}",
                      os.path.join(paths.VOICES_DIR, f"{name}.pt")))
    for spec in args.candidates:
        label, _, path = spec.partition("=")
        items.append((label or os.path.basename(path), path))

    print(f">> synthesizing {len(sentences)} sentences x {len(items)} voices ...")
    worker.init_worker()
    cands = {}
    for label, path in items:
        if not os.path.exists(path):
            print(f"   !! missing {path} — skipped")
            continue
        import torch
        v = torch.load(path, map_location="cpu", weights_only=True)
        sub = os.path.join(root, label.replace(":", "_").replace("/", "_"))
        os.makedirs(sub, exist_ok=True)
        rels = []
        for i, s in enumerate(sentences):
            wav, _ = worker.synth_one(s, v)
            p = os.path.join(sub, f"{i+1}.wav")
            sf.write(p, wav, paths.SR)
            rels.append(_rel(p, root))
        cands[label] = rels
        print(f"   {label}")

    ref_rows = add_reference(root)
    sub = args.sub or (f"{len(cands)} candidates, {len(sentences)} unseen "
                       f"sentences. Reference clips at top for comparison.")
    out = render(root, sentences, cands, ref_rows, sub)
    print(f"\n>> open {out}")


if __name__ == "__main__":
    main()
