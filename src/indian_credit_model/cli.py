"""CLI entry point for the `icr` command."""
import argparse
import json
import os

import numpy as np

from indian_credit_model.anchors.anchor_store import load_anchor_table
from indian_credit_model.data_structures import Segment, SynthesisConfig, SynthesisParams
from indian_credit_model.pd_model.scorecard import fit_scorecard
from indian_credit_model.prepayment.cpr_model import fit_cpr
from indian_credit_model.roll_rate.transition_matrix import estimate_transition_matrix
from indian_credit_model.synthesis.calibrator import calibrate
from indian_credit_model.synthesis.origination import generate_originations
from indian_credit_model.synthesis.simulator import simulate_portfolio
from indian_credit_model.validation.validate import validate


def _ensure(out: str) -> str:
    os.makedirs(out, exist_ok=True)
    return out


def _cmd_generate(args):
    out = _ensure(args.out)
    rng = np.random.default_rng(args.seed)
    cfg = SynthesisConfig(n_months=120, segment=Segment.CONSUMER)
    orig = generate_originations(args.n_loans, Segment.CONSUMER, rng)
    port = simulate_portfolio(orig, SynthesisParams(), cfg, rng)
    port.originations.to_csv(os.path.join(out, "originations.csv"), index=False)
    port.panel.to_csv(os.path.join(out, "panel.csv"), index=False)
    print(f"generated {args.n_loans} loans -> {out}/originations.csv")


def _cmd_calibrate(args):
    out = _ensure(args.out)
    anchors = load_anchor_table(args.anchors)
    rng = np.random.default_rng(args.seed)
    cfg = SynthesisConfig(n_months=120, segment=Segment.CONSUMER)
    params = calibrate(anchors, cfg, rng)
    with open(os.path.join(out, "params.json"), "w") as f:
        json.dump({"base_logit_default": params.base_logit_default,
                   "prepay_base": params.prepay_base}, f)
    print(f"calibrated -> {out}/params.json")


def _cmd_run_models(args):
    out = _ensure(args.out)
    rng = np.random.default_rng(42)
    cfg = SynthesisConfig(n_months=120, segment=Segment.CONSUMER)
    orig = generate_originations(20000, Segment.CONSUMER, rng)
    port = simulate_portfolio(orig, SynthesisParams(), cfg, rng)
    sc = fit_scorecard(port.originations)
    cpr = fit_cpr(port.panel)
    estimate_transition_matrix(port.panel)
    with open(os.path.join(out, "models.json"), "w") as f:
        json.dump({"auc": sc.auc, "auc_out_of_time": sc.auc_out_of_time,
                   "ks": sc.ks, "annual_cpr": cpr.annual_cpr}, f)
    print(f"models -> {out}/models.json")


def _cmd_validate(args):
    out = _ensure(args.out)
    anchors = load_anchor_table(args.anchors)
    rng = np.random.default_rng(7)
    cfg = SynthesisConfig(n_months=120, segment=Segment.CONSUMER)
    params = calibrate(anchors, cfg, rng)
    orig = generate_originations(50000, Segment.CONSUMER, rng)
    port = simulate_portfolio(orig, params, cfg, rng)
    rep = validate(port, anchors, {})
    rep.comparisons.to_csv(os.path.join(out, "validation.csv"), index=False)
    print(f"validation passed={rep.passed} -> {out}/validation.csv")


def _cmd_report(args):
    print("report: implemented in Task 12 (reporting module)")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="icr")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate")
    p.add_argument("--n-loans", type=int, default=5000)
    p.add_argument("--out", default="output")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=_cmd_generate)

    p = sub.add_parser("calibrate")
    p.add_argument("--anchors", default="data/anchors_consumer.csv")
    p.add_argument("--out", default="output")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=_cmd_calibrate)

    p = sub.add_parser("run-models")
    p.add_argument("--out", default="output")
    p.set_defaults(func=_cmd_run_models)

    p = sub.add_parser("validate")
    p.add_argument("--anchors", default="data/anchors_consumer.csv")
    p.add_argument("--out", default="output")
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser("report")
    p.add_argument("--out", default="output")
    p.set_defaults(func=_cmd_report)

    args = parser.parse_args(argv)
    args.func(args)
