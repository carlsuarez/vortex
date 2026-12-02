#!/usr/bin/env python3
"""Decode-rate estimate (tokens/s) from the roofline sweep.

  tokens.py roofline.csv [more.csv ...] [--mhz 800] [--weights 15187968] [-o tokens.md]

tokens/s = weights/cycle x clock / weights per token, for the sweep's GEMV (8 cores, see the
README) standing in for the model's matmuls: an estimate, as no llama.cpp backend runs the
whole decode on Vortex yet. `--weights` is the quantized weights one token multiplies, by
default stories15M's 15.19 M (6 layers of four 288x288, two 768x288 and one 288x768 plus the
32000x288 output). It reads the CSVs plot.py reads, so a later file overrides an earlier row.
"""
import argparse
import csv
from collections import defaultdict


def load(paths):
    by = {}
    for p in paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                if r["status"] != "PASSED":
                    continue
                key = (r["type"], r["engine"], float(r["peak_Bpc"]))
                by[key] = int(r["M"]) * int(r["K"]) / int(r["cycles"])
    return by


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--mhz", type=float, default=800.0)
    ap.add_argument("--weights", type=float, default=15187968.0)
    ap.add_argument("-o", "--out", default="")
    args = ap.parse_args()
    by = load(args.csvs)
    bws = sorted({k[2] for k in by}, reverse=True)
    # one row per bit width: its formats and engines, best per bandwidth
    groups = [("8-bit (q8_0, 8.5 b/w)", ["q8_0"]),
              ("4-bit (q4_0 / iq4_nl / mxfp4, 4.25-4.5 b/w)", ["q4_0", "iq4_nl", "mxfp4"]),
              ("3-bit (q3_k, 3.44 b/w)", ["q3_k"])]
    out = ["Decode-rate estimate: tokens/s = weights/cycle x %g MHz / %.2f M weights per token "
           "(8 cores; a GEMV sweep standing in for the model's matmuls)." % (args.mhz, args.weights / 1e6), ""]
    out.append("| width | engine | " + " | ".join(f"{b:g} B/c" for b in bws) + " |")
    out.append("|---|---|" + "---|" * len(bws))
    best_of = defaultdict(dict)
    for label, types in groups:
        for engine in ("scalar", "tcu", "dcmp"):
            cells = []
            any_row = False
            for b in bws:
                vals = [by[(t, engine, b)] for t in types if (t, engine, b) in by]
                if not vals:
                    cells.append("-")
                    continue
                any_row = True
                wpc = max(vals)
                tps = wpc * args.mhz * 1e6 / args.weights
                cells.append("%.0f" % tps)
                best_of[label][(engine, b)] = tps
            if any_row:
                out.append(f"| {label} | {engine} | " + " | ".join(cells) + " |")
    out += ["", "Speedup of the dcmp engine over the best software engine (scalar or tcu) of the same width:", ""]
    out.append("| width | " + " | ".join(f"{b:g} B/c" for b in bws) + " |")
    out.append("|---|" + "---|" * len(bws))
    for label, _ in groups:
        cells = []
        for b in bws:
            sw = [v for (e, bb), v in best_of[label].items() if bb == b and e in ("scalar", "tcu")]
            d = best_of[label].get(("dcmp", b))
            cells.append("%.2fx" % (d / max(sw)) if d and sw else "-")
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    text = "\n".join(out) + "\n"
    print(text)
    if args.out:
        open(args.out, "w").write(text)


if __name__ == "__main__":
    main()
