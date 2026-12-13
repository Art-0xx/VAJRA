#!/usr/bin/env python
"""Repeat-trial evaluation of the live replay pipeline (priority 2).

For each attack spec (DDoS, DoS Hulk, ...) it replays the clean flow and the
wire-perturbed flow N times, scores both through the same code path as
attacker_console.py (imported, not copied), and reports mean +/- std, the
paired change (adv - clean) with a 95% CI, and detected/evaded counts.

Run from /mnt/d/VAJRA (needs raw sockets, so sudo, like attacker_console):
  sudo $(which python) scripts/repeat_trials.py --trials 10 --specs DDoS "DoS Hulk"
  sudo $(which python) scripts/repeat_trials.py --trials 10 --specs DDoS "DoS Hulk" --defend
  sudo $(which python) scripts/repeat_trials.py --trials 10 --row-seeds 7 11 23   # vary the CSV row too

NOTE: trials of one row differ only by replay timing jitter, so they test
REPRODUCIBILITY, not generalisation across attacks. --row-seeds varies the row.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import attacker_console as ac  # noqa: E402
from vajra.config import load_config  # noqa: E402
from vajra.console_helpers import load_default_config  # noqa: E402
from vajra.flows.builder import FlowBuilder  # noqa: E402
from vajra.models.registry import get_model  # noqa: E402

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
       10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 19: 2.093, 29: 2.045}


def t_crit(df):
    ks = [k for k in T95 if k <= df]
    return T95[max(ks)] if ks else 1.96


def score_flow(packets, pre, model, device, iface, flow_timeout):
    fb = FlowBuilder(feature_columns=pre.feature_columns, flow_timeout_sec=flow_timeout)
    feats, _, _, prob = ac.replay_flow_and_score(packets, fb, pre, model, device, iface)
    if feats is None:
        expired = fb.flush_expired(current_time=time.time() + flow_timeout + 1.0)
        if expired:
            _, feats = expired[0]
            _, _, prob = ac.score_completed_flow(feats, pre, model, device)
    return prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--specs", nargs="+", default=["DDoS", "DoS Hulk"])
    ap.add_argument("--row-seeds", nargs="+", type=int, default=[ac.ROW_SEED])
    ap.add_argument("--mode", default="heuristic")
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--iface", default="lo")
    ap.add_argument("--defend", action="store_true")
    ap.add_argument("--flow-timeout", type=float, default=3.0)
    args = ap.parse_args()

    cfg0 = load_default_config()
    config = load_config(cfg0.get("models", {}).get("config", "configs/model_transformer.yaml"))
    pre = joblib.load(cfg0.get("models", {}).get("preprocessor", "artifacts/preprocessor.joblib"))
    th = cfg0.get("thresholds", {"baseline": 0.880, "defended": 0.500})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = "defended_model.pt" if args.defend else "baseline_model.pt"
    tau = th.get("defended" if args.defend else "baseline", 0.5 if args.defend else 0.88)
    model = get_model(config, len(pre.feature_columns)).to(device)
    model.load_state_dict(torch.load(f"artifacts/checkpoints/{name}", map_location=device))
    model.eval()
    print(f"[*] {name} | tau={tau} | mode={args.mode} | trials={args.trials} | row seeds={args.row_seeds}\n")

    by_name = {s["name"]: s for s in ac.ATTACK_SPECS}
    src, dst = "192.168.1.105", "192.168.1.1"
    results = []
    for seed in args.row_seeds:
        for sname in args.specs:
            spec = by_name.get(sname)
            if spec is None:
                print(f"[!] unknown spec '{sname}'. Available: {list(by_name)}")
                continue
            ac.ROW_SEED = seed
            spec.pop("row", None)
            ac.load_attack_rows()
            r = spec["row"]
            clean_p, adv_p = [], []
            for k in range(args.trials):
                sport = 20000 + 1000 * len(results) + 10 * k
                clean = ac.build_flow_from_csv_row(spec, src, dst, sport, spec["port"])
                adv = ac.apply_wire_perturbation(
                    ac.build_flow_from_csv_row(spec, src, dst, sport + 5, spec["port"]), args.mode, args.eps)
                pc = score_flow(clean, pre, model, device, args.iface, args.flow_timeout)
                pa = score_flow(adv, pre, model, device, args.iface, args.flow_timeout)
                if pc is None or pa is None:
                    print(f"    trial {k+1}: flow did not complete, skipped")
                    continue
                clean_p.append(pc); adv_p.append(pa)
            c, a = np.array(clean_p), np.array(adv_p)
            n = len(c)
            if n < 2:
                print(f"[!] {sname}: fewer than 2 completed trials")
                continue
            d = a - c
            se = d.std(ddof=1) / np.sqrt(n)
            ci = t_crit(n - 1) * se
            det_c, det_a = int((c > tau).sum()), int((a > tau).sum())
            evaded = int(((c > tau) & (a <= tau)).sum())
            row = dict(spec=sname, row_seed=seed, n=n, csv_fwd=int(r["Total Fwd Packets"]),
                       csv_bwd=int(r["Total Backward Packets"]), csv_dur_us=float(r["Flow Duration"]),
                       clean_mean=float(c.mean()), clean_std=float(c.std(ddof=1)),
                       adv_mean=float(a.mean()), adv_std=float(a.std(ddof=1)),
                       delta_mean=float(d.mean()), delta_ci95=float(ci),
                       detected_clean=det_c, detected_adv=det_a, evaded=evaded)
            results.append(row)
            sig = "CI excludes 0" if abs(d.mean()) > ci else "CI includes 0 (no clear effect)"
            print(f"=== {sname} (row seed {seed}; CSV row fwd={row['csv_fwd']} bwd={row['csv_bwd']} dur={row['csv_dur_us']:.0f}us) n={n}")
            print(f"    clean  P(attack): {c.mean():.2%} +/- {c.std(ddof=1):.2%}   detected {det_c}/{n}")
            print(f"    perturbed       : {a.mean():.2%} +/- {a.std(ddof=1):.2%}   detected {det_a}/{n}")
            print(f"    paired change   : {d.mean()*100:+.2f} pts  (95% CI +/- {ci*100:.2f})  -> {sig}")
            print(f"    evaded (clean detected, perturbed not): {evaded}/{det_c if det_c else n}\n")

    out = ROOT / "artifacts" / "results"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"repeat_trials_{datetime.now():%Y%m%d_%H%M%S}.json"
    f.write_text(json.dumps(dict(model=name, tau=tau, mode=args.mode, eps=args.eps, results=results), indent=2))
    print(f"[+] Saved {f}")
    print("[*] Trials of one row vary only by replay timing; this shows reproducibility, not generalisation across attacks.")


if __name__ == "__main__":
    main()