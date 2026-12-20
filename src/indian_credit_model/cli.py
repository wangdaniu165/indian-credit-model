"""CLI entry point for the `icr` command.

All subcommands drive one calibrated pipeline with a fixed seed, so the
artifacts they write (originations.csv, params.json, models.json,
validation.csv, report.md) are mutually consistent.
"""
import argparse
import json
import os

import numpy as np

from indian_credit_model.anchors.anchor_store import load_anchor_table
from indian_credit_model.anchors.rbi_fetcher import (
    fetch_rbi_anchors,
    refresh_anchor_csvs,
    save_sectoral_series,
)
from indian_credit_model.data_structures import Segment, SynthesisConfig
from indian_credit_model.pd_model.scorecard import fit_scorecard
from indian_credit_model.prepayment.cpr_model import fit_cpr
from indian_credit_model.reporting.report import write_report
from indian_credit_model.roll_rate.transition_matrix import estimate_transition_matrix
from indian_credit_model.synthesis.calibrator import calibrate
from indian_credit_model.synthesis.origination import generate_originations
from indian_credit_model.synthesis.simulator import simulate_portfolio
from indian_credit_model.validation.validate import validate

_DEFAULT_ANCHORS = "data/anchors_consumer.csv"
_DEFAULT_SEED = 42
_DEFAULT_N_LOANS = 80000


def _ensure(out: str) -> str:
    os.makedirs(out, exist_ok=True)
    return out


def _calibrated_portfolio(anchors_path: str, seed: int, n_loans: int):
    """Calibrate + synthesize with one deterministic seed (coherent artifacts)."""
    anchors = load_anchor_table(anchors_path)
    rng = np.random.default_rng(seed)
    cfg = SynthesisConfig(n_months=120, segment=Segment.CONSUMER)
    params = calibrate(anchors, cfg, rng)
    orig = generate_originations(n_loans, Segment.CONSUMER, rng)
    port = simulate_portfolio(orig, params, cfg, rng)
    return anchors, params, port


def _cmd_generate(args):
    out = _ensure(args.out)
    _, _, port = _calibrated_portfolio(args.anchors, args.seed, args.n_loans)
    port.originations.to_csv(os.path.join(out, "originations.csv"), index=False)
    port.panel.to_csv(os.path.join(out, "panel.csv"), index=False)
    print(f"generated {args.n_loans} loans -> {out}/originations.csv")


def _cmd_calibrate(args):
    out = _ensure(args.out)
    _, params, _ = _calibrated_portfolio(args.anchors, args.seed, _DEFAULT_N_LOANS)
    with open(os.path.join(out, "params.json"), "w") as f:
        json.dump({"base_logit_default": params.base_logit_default,
                   "prepay_base": params.prepay_base}, f)
    print(f"calibrated -> {out}/params.json")


def _cmd_run_models(args):
    out = _ensure(args.out)
    _, _, port = _calibrated_portfolio(args.anchors, _DEFAULT_SEED, _DEFAULT_N_LOANS)
    sc = fit_scorecard(port.originations)
    cpr = fit_cpr(port.panel)
    estimate_transition_matrix(port.panel)
    with open(os.path.join(out, "models.json"), "w") as f:
        json.dump({"auc": sc.auc, "auc_out_of_time": sc.auc_out_of_time,
                   "ks": sc.ks, "annual_cpr": cpr.annual_cpr}, f)
    print(f"models -> {out}/models.json")


def _cmd_validate(args):
    out = _ensure(args.out)
    anchors, _, port = _calibrated_portfolio(args.anchors, _DEFAULT_SEED, _DEFAULT_N_LOANS)
    rep = validate(port, anchors, {})
    rep.comparisons.to_csv(os.path.join(out, "validation.csv"), index=False)
    print(f"validation passed={rep.passed} -> {out}/validation.csv")


def _cmd_report(args):
    out = _ensure(args.out)
    anchors, _, port = _calibrated_portfolio(args.anchors, _DEFAULT_SEED, _DEFAULT_N_LOANS)
    rep = validate(port, anchors, {})
    path = write_report(rep, out)
    print(f"report -> {path}")


def _cmd_download_anchors(args):
    out = _ensure(args.out)
    series = save_sectoral_series("data/rbi_sectoral_gnpa.csv")
    anchors = refresh_anchor_csvs("data/anchors_consumer.csv", "data/anchors_sme.csv")
    with open(os.path.join(out, "anchors.json"), "w") as f:
        json.dump(anchors, f)
    print(f"consumer_gnpa_ratio={anchors['consumer_gnpa_ratio']:.4f} "
          f"sme_gnpa_ratio={anchors['sme_gnpa_ratio']:.4f} "
          f"as_of={anchors['as_of']} -> data/rbi_sectoral_gnpa.csv "
          f"({len(series)} quarters) + anchor CSVs refreshed")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="icr")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate")
    p.add_argument("--n-loans", type=int, default=_DEFAULT_N_LOANS)
    p.add_argument("--anchors", default=_DEFAULT_ANCHORS)
    p.add_argument("--out", default="output")
    p.add_argument("--seed", type=int, default=_DEFAULT_SEED)
    p.set_defaults(func=_cmd_generate)

    p = sub.add_parser("calibrate")
    p.add_argument("--anchors", default=_DEFAULT_ANCHORS)
    p.add_argument("--out", default="output")
    p.add_argument("--seed", type=int, default=_DEFAULT_SEED)
    p.set_defaults(func=_cmd_calibrate)

    p = sub.add_parser("run-models")
    p.add_argument("--anchors", default=_DEFAULT_ANCHORS)
    p.add_argument("--out", default="output")
    p.set_defaults(func=_cmd_run_models)

    p = sub.add_parser("validate")
    p.add_argument("--anchors", default=_DEFAULT_ANCHORS)
    p.add_argument("--out", default="output")
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser("report")
    p.add_argument("--anchors", default=_DEFAULT_ANCHORS)
    p.add_argument("--out", default="output")
    p.set_defaults(func=_cmd_report)

    p = sub.add_parser("download-anchors")
    p.add_argument("--out", default="output")
    p.set_defaults(func=_cmd_download_anchors)

    args = parser.parse_args(argv)
    args.func(args)
