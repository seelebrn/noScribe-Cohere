"""
Merge several compare_asr.py runs into one table per corpus.

Each argument is a results folder (or a parent folder: every results.csv below it is read).
The corpus name is taken from the first part of the folder name before "_" (e.g. summre_gpu
-> summre), or "default".

  python benchmark/aggregate.py ../bench_results --out ../bench_results/overview.md
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def fnum(x):
    return None if x in ("", "None", None) else float(x)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--exclude", default="", help="Comma-separated substrings of folder names to skip.")
    args = p.parse_args()
    excl = [e for e in args.exclude.split(",") if e]

    groups = defaultdict(list)
    for base in args.paths:
        for f in sorted(base.rglob("results.csv")):
            run_folder = f.parent.parent.name  # <set>_<device...>/<timestamp>/results.csv
            if any(e in str(f) for e in excl):
                continue
            corpus = run_folder.split("_")[0] if "_" in run_folder else "default"
            for r in csv.DictReader(open(f, encoding="utf-8")):
                if r.get("excerpt") == "True":
                    continue
                groups[(corpus, r["engine"], r["variant"], r["device"])].append(r)

    lines = []
    for corpus in sorted({k[0] for k in groups}):
        lines += [f"## {corpus}", "",
                  "| Engine | Variant | Device | Files | Audio (min) | WER | WER w/o fillers | CER | RTF | Peak RAM | Peak GPU |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        rows = []
        for (c, eng, var, dev), rs in groups.items():
            if c != corpus:
                continue
            # Keep the latest run per file.
            latest = {r["file"]: r for r in rs}
            rs = list(latest.values())
            audio = sum(fnum(r["audio_s"]) for r in rs)
            scored = [r for r in rs if fnum(r["wer"]) is not None]
            def wmean(key):
                vals = [(fnum(r[key]), fnum(r["audio_s"])) for r in scored if fnum(r[key]) is not None]
                return sum(v * w for v, w in vals) / sum(w for _, w in vals) if vals else None
            wer = wmean("wer")
            rtf = sum(fnum(r["transcribe_s"]) for r in rs) / audio
            ram = max(fnum(r.get("ram_gb")) or 0 for r in rs)
            vram = max(fnum(r.get("vram_gb")) or 0 for r in rs)
            rows.append((wer if wer is not None else 9, eng, var, dev, len(rs), audio, wer,
                         wmean("wer_no_fillers"), wmean("cer"), rtf, ram, vram))
        pct = lambda x: "–" if x is None else f"{100 * x:.1f}%"
        for _, eng, var, dev, n, audio, wer, wnf, cer, rtf, ram, vram in sorted(rows):
            lines.append(f"| {eng} | {var} | {dev} | {n} | {audio / 60:.1f} | {pct(wer)} | {pct(wnf)} | {pct(cer)} "
                         f"| {rtf:.3f} | {ram:.1f} GB | {'–' if dev != 'cuda' else f'{vram:.1f} GB'} |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
