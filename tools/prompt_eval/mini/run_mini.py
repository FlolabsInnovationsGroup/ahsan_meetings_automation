"""A quick check by hand before a prompt in decide/prompts.py is changed: six short
invented meetings with labels (transcripts.json), judged and re-ranked by the app's
own code.

    python tools/prompt_eval/mini/run_mini.py --yes --out old.json      # a real AI, about 2 cents
    ... change the prompt ...
    python tools/prompt_eval/mini/run_mini.py --yes --compare old.json
    python tools/prompt_eval/mini/run_mini.py --yes --compare old.json --model claude-haiku-5-5
    python tools/prompt_eval/mini/run_mini.py --yes --compare old.json --short-answers
    python tools/prompt_eval/mini/run_mini.py --fake                    # no AI: checks this script only

It calls the AI the app is set up with (.env), or another Claude model (--model), only
with --yes, and is no part of the tests. A label is k (must stay), r (must go), - (either),
conf (private), conf? (may be private); "k!" is the strong moment.

--short-answers tries the first pass with nothing in the place of a code that is not needed
("314 k 1" for "314 k 1 - -"). An answer costs five times what a question of its length does, and
these get about a quarter shorter. The parser takes both. When it does as well as the normal way
on a few runs, put SHORT into decide/prompts.py for good.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from core.config import get_settings
from core.models import Segment
from decide import gemini_client, prompts
from decide.gemini_client import (
    LLMUsage,
    judge_segments,
    make_caller,
    rerank_moments,
    with_model,
)
from decide.pricing import estimate_cost_usd
from decide.privacy import KINDS
from decide.prompts import judge_prompt, rerank_prompt
from edl.highlights import candidate_moments

SECONDS_A_WORD = 0.4
# what counts, and how much one mistake of it takes off 100
COSTS = {"cut_but_must_stay": 5, "kept_but_must_go": 2, "private_missed": 10, "private_wrongly": 5, "moment_missed": 5,
         "short_wrong": 5, "opening_wrong": 3}


# what stands in the prompts of the first pass -> what stands there with --short-answers
SHORT = (
    ('<removal code or -> <highlight code or ->\nfor example "312 r 0 fill -" or "313 k 6 - arch".',
     '<codes>\nfor example "312 r 0 fill", "313 k 6 arch" or "314 k 1".'),
    ("all five fields in this order: number, k or r, score (a number), removal code or -, highlight code or -.",
     ("the number, k or r, and the score (a number), in this order; then the removal code and the highlight code where there is "
      "one, and nothing in their place where there is none.")),
    ('with the removal code conf:<kind> ("313 r 0 conf:pay -")', 'with the removal code conf:<kind> ("313 r 0 conf:pay")'),
    ("put the code with a question mark in the removal place", "put the code with a question mark after the score"),
)


def short_answers() -> None:
    """For this run only."""
    left = [old for old, _ in SHORT]
    for name in ("JUDGE_TEMPLATE", "PRIVATE_TEMPLATE"):
        text = getattr(prompts, name)
        for old, new in SHORT:
            if old in text:
                text = text.replace(old, new)
                left.remove(old)
        setattr(prompts, name, text)
    if left:
        raise SystemExit(f"The prompt has changed, so SHORT has to follow it: {left}")
    gemini_client.RETRY_NOTE = gemini_client.RETRY_NOTE.replace(
        '"<n> <k|r> <score> <removal code or -> <highlight code or ->"', '"<n> <k|r> <score> <codes>"')


def load() -> dict[str, dict]:
    return json.loads((HERE / "transcripts.json").read_text(encoding="utf-8"))


def segments(lines: list[list[str]]) -> list[Segment]:
    out, t = [], 0.0
    for speaker, text, _ in lines:
        end = t + SECONDS_A_WORD * len(text.split())
        out.append(Segment(speaker=speaker, start=round(t, 2), end=round(end, 2), text=text))
        t = end + 0.3
    return out


class FakeAI:
    """Answers from the labels, so the script can be tried without an AI."""

    model = "fake"

    def __init__(self, lines: list[list[str]], short: bool, opening: list[int]) -> None:
        self.labels, self.short, self.opening, self.usage = [x[2] for x in lines], short, opening, LLMUsage()

    def generate(self, system: str, contents: str, schema=None):
        if "#0 core" in contents:
            strong = [i for i, label in enumerate(self.labels) if label == "k!"] or [0]
            ids = re.findall(r"^#(\d+) core (\d+)-(\d+)", contents, re.MULTILINE)
            openings = ",".join(f"{n}:9" for n in self.opening) or "-"
            return SimpleNamespace(finish_reason="STOP", text="\n".join(
                f"{cid}|Because it teaches something.|{8 if self.short else 3}|idea|{strong[0] if self.short else a}|"
                f"{strong[-1] if self.short else b}|{'y' if self.short else 'n'}|A title|-|9|{openings}" for cid, a, b in ids))
        rows = []
        for n in re.findall(r"^\[(\d+)\]", contents.split("JUDGE:")[1].split("CONTEXT")[0], re.MULTILINE):
            label = self.labels[int(n)]
            rows.append(f"{n} r 0 conf:client -" if label == "conf" else f"{n} k 3 conf:client? idea" if label == "conf?"
                        else f"{n} r 0 fill -" if label == "r" else f"{n} k {7 if label == 'k!' else 3} - idea")
        return SimpleNamespace(finish_reason="STOP", text="\n".join(rows))


def score(case: dict, caller) -> dict:
    """The mistakes on one meeting, each as the lines it is about."""
    s, lines = get_settings(), case["lines"]
    js = judge_segments(segments(lines), caller=caller)
    labels = [x[2] for x in lines]
    found = candidate_moments(js, floor=s.highlights_candidate_floor, funny_floor=s.highlights_funny_floor,
                              join_gap_s=s.highlights_join_gap_s, max_candidates=s.rerank_max_candidates)
    moments = rerank_moments(found, js, caller=caller).moments if found else []
    strong = {i for i, label in enumerate(labels) if label == "k!"}
    best = max(moments, key=lambda m: m.score, default=None)
    shorts = [m for m in moments if m.short_worthy and m.score >= 7]
    starts = {j.start: j.index for j in js}
    wrong = {
        "cut_but_must_stay": [i for i, j in enumerate(js) if labels[i][0] == "k" and j.decision == "remove"],
        "kept_but_must_go": [i for i, j in enumerate(js) if labels[i] == "r" and j.decision == "keep"],
        "private_missed": [i for i, j in enumerate(js) if labels[i] == "conf" and not j.private_kind],
        "private_wrongly": [i for i, j in enumerate(js) if not labels[i].startswith(("conf", "-")) and j.private_kind
                            and j.private_sure],
        "moment_missed": sorted(strong) if strong and (best is None or not strong & set(range(best.first_index, best.last_index + 1)))
        else [],
        "short_wrong": [] if bool(shorts) == case["short"] else [m.first_index for m in shorts] or sorted(strong)[:1],
        "opening_wrong": [starts[m.short_start] for m in shorts[:1] if case["opening"] and m.short_start is not None
                          and starts.get(m.short_start) not in case["opening"]],
    }
    return {"points": max(0, 100 - sum(COSTS[name] * len(rows) for name, rows in wrong.items())), "wrong": wrong}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yes", action="store_true", help="really ask the AI (costs a few cents)")
    ap.add_argument("--fake", action="store_true", help="answer from the labels; asks no AI")
    ap.add_argument("--out", type=Path, help="write the result here")
    ap.add_argument("--compare", type=Path, help="an earlier result to put beside this one")
    ap.add_argument("--model", default="", help="another Claude model than the one the app is set up with")
    ap.add_argument("--short-answers", action="store_true", help="the first pass answers without a - for a code that is not needed")
    args = ap.parse_args()
    if args.yes == args.fake:
        raise SystemExit("Say --yes to ask the AI (it costs a few cents), or --fake to try the script without one.")
    settings = get_settings()
    caller = None if args.fake else with_model(make_caller(), args.model)
    if args.short_answers:
        short_answers()
    before = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare else None
    prompt = judge_prompt(settings.highlights_criteria, {k: v[1] for k, v in KINDS.items()}) + rerank_prompt(
        settings.highlights_criteria, settings.shorts_criteria)
    result = {"prompt": hashlib.sha256(prompt.encode()).hexdigest()[:12], "model": caller.model if caller else "fake", "cases": {}}
    for name, case in load().items():
        got = result["cases"][name] = score(case, caller or FakeAI(case["lines"], case["short"], case["opening"]))
        was = f"  (was {before['cases'][name]['points']})" if before and name in before["cases"] else ""
        print(f"{name:10s} {got['points']:3d}{was}  " + ("; ".join(f"{k}: {v}" for k, v in got["wrong"].items() if v) or "no mistakes"))
    result["points"] = round(sum(c["points"] for c in result["cases"].values()) / len(result["cases"]), 1)
    print(f"together {result['points']}" + (f" (was {before['points']} with prompt {before['prompt']})" if before else "")
          + f", prompt {result['prompt']}, model {result['model']}")
    if caller:
        print(f"cost ${estimate_cost_usd(caller.usage.as_dict(), caller.model) or 0:.4f}")
    if args.out:
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
