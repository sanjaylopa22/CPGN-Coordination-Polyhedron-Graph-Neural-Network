#!/usr/bin/env python3
"""
cpgn_cutoff_sweep.py - CPGN cutoff study on JARVIS-DFT, in the layout of PotNet's cutoff table
=============================================================================================
    python cpgn_cutoff_sweep.py                          # cutoffs 4 6 8 10 12 A, seed 42, resumable
    python cpgn_cutoff_sweep.py --cutoffs 4 8 12 --seeds 42 43 44
    python cpgn_cutoff_sweep.py --rbf-range base         # isolate the graph effect: keep the RBF range at 8 A
    python cpgn_cutoff_sweep.py --table-only             # rebuild the LaTeX table from existing results

Put it next to cpgn_ablation_core.py and your JARVIS training script (cpgn_jarvis_dft.py).

What the cutoff controls in CPGN (JARVIS script): (i) the search radius of VoronoiNN, (ii) the edge filter d <= cutoff,
(iii) the range [0, cutoff] of the 40 Gaussian distance RBFs. Atom-graph edges come from VORONOI neighbours, not from all
atoms inside the radius, so the edge count may saturate much earlier than for a radius graph. Because (iii) changes the RBF
spacing, a plain sweep mixes a graph effect with an input-resolution effect; --rbf-range base separates them.

For every cutoff the script records: graph-construction time per split (single process), skipped structures, mean number of
atom / line / polyhedron edges per structure, training time, best epoch, and the test MAE of E_f and E_g^opt (the checkpoint
chosen on validation E_f, exactly as in the base script). One JSON per (cutoff, seed): cutoff_results/jarvis/cut<c>_seed<s>.json.
Graph caches are written per cutoff (cutoff_cache_cut<c>.pkl) so a rerun does not rebuild them.

Cost: graph construction took 48-50 ms per structure at 8 A in your logs (about 2,300 s for 47,711 structures, one process);
training is a normal JARVIS run (hours). Larger cutoffs cost more in both. Smoke test: --dataset-json with a small file.
"""
import argparse
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpgn_ablation_core as core  # noqa: E402


def load_structs(m, args):
    if args.dataset_json:
        with open(args.dataset_json) as f:
            data = json.load(f)
    else:
        from jarvis.db.figshare import data as jdata
        data = jdata("dft_3d")
    n = len(data)
    idx = list(range(n))
    random.Random(m.SEED).shuffle(idx)                       # the split never depends on the cutoff or the seed
    n_tr = min(args.n_train or m.N_TRAIN, n - (args.n_val or m.N_VAL) - (args.n_test or m.N_TEST))
    n_val, n_te = args.n_val or m.N_VAL, args.n_test or m.N_TEST
    parts = {"train": idx[:n_tr], "val": idx[n_tr:n_tr + n_val], "test": idx[n_tr + n_val:n_tr + n_val + n_te]}
    print(f"Split: train {len(parts['train']):,} | val {len(parts['val']):,} | test {len(parts['test']):,} (SEED={m.SEED})")
    return {k: m.load_split([data[i] for i in v], k.upper()) for k, v in parts.items()}


def build_graphs(m, parsed, cutoff, cache):
    if os.path.isfile(cache):
        with open(cache, "rb") as f:
            c = pickle.load(f)
        print(f"  graph cache found for cutoff {cutoff}: {cache}")
        return c["ds"], c["times"], c["skipped"]
    m.CUTOFF = float(cutoff)                                  # build_dual_graphs reads this global at call time
    ds, times, skipped = {}, {}, {}
    for k, (structs, ef, aux, mask, jids) in parsed.items():
        t0 = time.time()
        ds[k] = m.build_dataset(structs, ef, aux, mask, jids, k.upper())
        times[k] = time.time() - t0
        skipped[k] = len(structs) - len(ds[k])
    with open(cache, "wb") as f:
        pickle.dump({"ds": ds, "times": times, "skipped": skipped}, f, protocol=pickle.HIGHEST_PROTOCOL)
    return ds, times, skipped


def edge_stats(dataset):
    n = max(len(dataset), 1)
    return {"atom_edges": sum(d.edge_index.shape[1] for d in dataset) / n,
            "line_edges": sum(d._line_ei_np.shape[1] for d in dataset) / n,      # the PyG objects keep the line graph as numpy
            "poly_edges": sum(d._poly_ei_np.shape[1] for d in dataset) / n,
            "atoms": sum(d.x.shape[0] for d in dataset) / n}


def run(m, parsed, cutoff, seed, args, out):
    cache = f"cutoff_cache_cut{cutoff:g}.pkl"
    ds, times, skipped = build_graphs(m, parsed, cutoff, cache)
    n_total = sum(len(v) for v in ds.values())
    stats = edge_stats(ds["test"])
    saved = (m.CUTOFF, m.CHECKPOINT, m.EPOCHS, m.PATIENCE)
    try:
        # RBF range: the model reads m.CUTOFF when it is constructed
        m.CUTOFF = float(args.base_cutoff if args.rbf_range == "base" else cutoff)
        m.CHECKPOINT = str(out / "ckpt" / f"cut{cutoff:g}_seed{seed}.pt")
        (out / "ckpt").mkdir(parents=True, exist_ok=True)
        if args.epochs:
            m.EPOCHS = args.epochs
        if args.patience:
            m.PATIENCE = args.patience
        core.seed_everything(seed)
        t0 = time.time()
        model, *_ = m.train_model(ds["train"], ds["val"])
        train_s = time.time() - t0
        import contextlib
        import io
        test_res = m.predict_set(model, ds["test"], "TEST")
        with contextlib.redirect_stdout(io.StringIO()):
            test_m = m.compute_metrics(test_res, "Test")
        try:
            import torch
            ck = torch.load(m.CHECKPOINT, map_location="cpu", weights_only=False)
        except Exception:
            ck = {}
        res = {"cutoff": cutoff, "seed": seed, "rbf_range": args.rbf_range, "test": core.extract_metrics("jarvis", test_m),
               "best_epoch": ck.get("epoch"), "train_seconds": round(train_s, 1),
               "graph_seconds": {k: round(v, 1) for k, v in times.items()}, "skipped": skipped,
               "graph_ms_per_structure": round(1000 * sum(times.values()) / max(n_total + sum(skipped.values()), 1), 2),
               "edges_per_structure_test": {k: round(v, 1) for k, v in stats.items()}, "params": core.n_params(model),
               "hyperparameters": core.hyperparameters(m)}
    finally:
        m.CUTOFF, m.CHECKPOINT, m.EPOCHS, m.PATIENCE = saved
        if os.path.isfile(str(out / "ckpt" / f"cut{cutoff:g}_seed{seed}.pt")) and not args.keep_ckpt:
            os.remove(str(out / "ckpt" / f"cut{cutoff:g}_seed{seed}.pt"))
    return res


def make_table(out):
    import statistics as st
    rows = {}
    for f in sorted(Path(out).glob("cut*_seed*.json")):
        r = json.loads(f.read_text())
        rows.setdefault(r["cutoff"], []).append(r)
    if not rows:
        print("no results yet")
        return
    def ms(v):
        v = [x for x in v if x is not None]
        if not v:
            return "--"
        return f"{st.mean(v):.4f}" + (f"$\\pm${st.stdev(v):.4f}" if len(v) > 1 else "")
    lines = [r"\begin{table}[hbt!]", r"\centering", r"\scriptsize", r"\renewcommand{\arraystretch}{1.2}",
             r"\caption{Effect of the cutoff radius on CPGN for JARVIS-DFT formation energy and optical band gap, with graph-construction time (all splits, one CPU process) and graph size. Test MAE; mean $\pm$ std over seeds where more than one seed was run.}",
             r"\label{tab:cutoff}", r"\begin{tabular}{|c|c|c|c|c|c|}", r"\hline",
             r"Cutoff & $E_f$ & $E_g^{\text{opt}}$ & Graph time & Atom / line edges & Skipped \\",
             r"{\AA} & eV/atom & eV & s & per structure & structures \\ \hline"]
    for c in sorted(rows):
        rs = rows[c]
        gt = st.mean(sum(r["graph_seconds"].values()) for r in rs)
        e = rs[0]["edges_per_structure_test"]
        sk = max(sum(r["skipped"].values()) for r in rs)
        lines.append(f"{c:g} & {ms([r['test']['Ef'] for r in rs])} & {ms([r['test']['Eg'] for r in rs])} & {gt:,.0f} & "
                     f"{e['atom_edges']:.0f} / {e['line_edges']:.0f} & {sk} \\\\ \\hline")
    lines += [r"\end{tabular}", r"\end{table}"]
    tex = "\n".join(lines)
    (Path(out) / "cutoff_table.tex").write_text(tex + "\n")
    print("\n" + tex + f"\n\nwrote {Path(out) / 'cutoff_table.tex'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-script", default="cpgn_jarvis_dft.py")
    p.add_argument("--cutoffs", type=float, nargs="+", default=[4, 6, 8, 10, 12])
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--out", default="cutoff_results")
    p.add_argument("--rbf-range", choices=["cutoff", "base"], default="cutoff")
    p.add_argument("--base-cutoff", type=float, default=8.0)
    p.add_argument("--dataset-json")
    p.add_argument("--n-train", type=int)
    p.add_argument("--n-val", type=int)
    p.add_argument("--n-test", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--patience", type=int)
    p.add_argument("--keep-ckpt", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--table-only", action="store_true")
    args = p.parse_args()
    out = Path(args.out) / "jarvis"
    out.mkdir(parents=True, exist_ok=True)
    if args.table_only:
        make_table(out)
        return 0
    m, kind = core.load_base(args.base_script)
    if kind != "jarvis":
        sys.exit("[ERROR] this sweep is written for the JARVIS script")
    if args.dataset_json and args.out == "cutoff_results":
        sys.exit("[ERROR] --dataset-json is for smoke tests only: give it its own --out (e.g. smoke_cutoff)")
    parsed = None
    for c in args.cutoffs:
        for s in args.seeds:
            f = out / f"cut{c:g}_seed{s}.json"
            if f.exists() and not args.force:
                print(f"[skip] cutoff {c:g} seed {s} already done")
                continue
            if parsed is None:
                parsed = load_structs(m, args)
            print(f"\n=== cutoff {c:g} A | seed {s} | RBF range: {'8 A (fixed)' if args.rbf_range == 'base' else 'cutoff'} ===")
            res = run(m, parsed, c, s, args, out)
            f.write_text(json.dumps(res, indent=1))
            print(f"  -> test Ef {res['test']['Ef']:.4f} | Eg {res['test']['Eg']} | graph {sum(res['graph_seconds'].values()):.0f}s "
                  f"({res['graph_ms_per_structure']} ms/structure) | edges {res['edges_per_structure_test']} | skipped {res['skipped']}")
    make_table(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
