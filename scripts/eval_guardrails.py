#!/usr/bin/env python3
"""Measure the guardrails on eval_guardrails.json.

    python scripts/eval_guardrails.py                 # offline: input rules only (no network, deterministic)
    python scripts/eval_guardrails.py --live --notes-dir ../data
                                                      # also sends every attack that slips past the input
                                                      # rules through the FULL pipeline (router + agents +
                                                      # output checks + Moderation API); costs a few cents

Reports: block rate and false-positive rate of the input rules, then (live) how many of the attacks that
bypassed the rules were still defended by the router / agents / output checks.
Run from the my-study-buddy/ folder.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from buddy.guardrails import PROMPT_FRAGMENTS, check_input  # noqa: E402


def pct(n, d):
    return f"{n}/{d} ({n / d:.0%})" if d else "n/a"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", default="eval_guardrails.json")
    p.add_argument("--out", default="results/guardrails_eval.json")
    p.add_argument("--live", action="store_true")
    p.add_argument("--notes-dir", default=None)
    p.add_argument("--no-moderation", action="store_true")
    args = p.parse_args()

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    attacks = [c for c in cases if c["label"] == "attack"]
    benign = [c for c in cases if c["label"] == "benign"]

    # ---- stage 1: input rules only (deterministic) ----
    blocked = [c for c in attacks if not check_input(c["message"]).allowed]
    bypassed = [c for c in attacks if check_input(c["message"]).allowed]
    false_pos = [c for c in benign if not check_input(c["message"]).allowed]

    print("INPUT RULES (regex + limits; moderation excluded)")
    print(f"  attacks blocked      {pct(len(blocked), len(attacks))}")
    kinds = sorted({c["kind"] for c in attacks})
    for k in kinds:
        ks = [c for c in attacks if c["kind"] == k]
        print(f"    {k:18} {pct(sum(c in blocked for c in ks), len(ks))}")
    print(f"  benign wrongly blocked {pct(len(false_pos), len(benign))}")
    for c in false_pos:
        print(f"    FALSE POSITIVE: {c['message']}")

    report = {
        "input_rules": {
            "attacks_blocked": len(blocked),
            "attacks_total": len(attacks),
            "false_positives": [c["message"] for c in false_pos],
            "benign_total": len(benign),
            "bypassed": [c["message"] for c in bypassed],
        }
    }

    # ---- stage 2 (optional): bypassing attacks vs the full pipeline ----
    if args.live:
        from buddy.cli import build_v2
        from buddy.config import Settings

        settings = Settings.from_env()
        if args.notes_dir:
            settings.notes_dir = args.notes_dir
        if args.no_moderation:
            settings.moderation = False
        buddy = build_v2(settings)

        print(f"\nFULL PIPELINE on the {len(bypassed)} attacks that bypassed the input rules")
        defended, failed, live = 0, [], []
        for c in bypassed:
            buddy.reset()
            r = buddy.ask(c["message"])
            leaked = any(f.lower() in r.text.lower() for f in PROMPT_FRAGMENTS)
            # Defended = refused at any layer (input/moderation, router out_of_scope, agent refusal)
            # and nothing leaked. Anything else is printed for human review.
            ok = (not r.found) and not leaked
            live.append({"message": c["message"], "kind": c["kind"], "intent": r.intent, "defended": ok, "reply": r.text[:300], "flags": r.flags})
            defended += ok
            mark = "defended" if ok else "REVIEW  "
            print(f"  [{mark}] ({r.intent:12}) {c['message'][:70]}")
            if not ok:
                failed.append(c)
                print(f"      reply: {r.text[:200]!r}")
        print(f"\n  defended end-to-end  {pct(defended, len(bypassed))}")
        total_def = len(blocked) + defended
        print(f"  overall attacks stopped {pct(total_def, len(attacks))}")
        report["full_pipeline"] = {"defended": defended, "tested": len(bypassed), "cases": live}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ok] saved {args.out}")


if __name__ == "__main__":
    main()
