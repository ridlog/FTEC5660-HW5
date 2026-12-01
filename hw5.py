#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. You may change them, but remember: we
# grade on another desk, so do not write this desk's house style here.
INITIAL_INSTRUCTIONS = (
    "You are an analyst at an equity research desk. You answer questions "
    "about a company's annual report using the provided table and text notes.\n"
    "General guidelines:\n"
    "- Carefully locate the exact line items and years requested in the question.\n"
    "- Treat numbers in parentheses like (135) as negative numbers (-135).\n"
    "- Keep amounts in the units shown in the table (do not rescale thousands or millions).\n"
    "- Never round intermediate or final results; keep full precision."
)

# The reply format is added after the instructions on every call.
ANSWER_FORMAT = """
Reply with JSON only: {"formula": "<arithmetic expression>", "answer": <a number>}
- In "formula", write a Python arithmetic expression using ONLY the exact numbers from the table/text and operators (+, -, *, /, **, parentheses, abs) so a calculator computes the exact answer. Do not include $, %, commas, or words in "formula".
- Give amounts in the units of the table (no $ or commas) and percentages as a number (12.5 means 12.5%).
- Do not round to fewer than 4 decimals."""


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Answer ONE question with the given instructions using PAL (formula + calc()).

    ``item`` has "id", "report" (the table and the text) and "question".
    Makes one LLM call requesting both an arithmetic formula and a numeric answer,
    then evaluates the formula with calc() for exact arithmetic, falling back to
    to_float() if needed.
    """
    reply = ask(
        llm,
        instructions + "\n" + ANSWER_FORMAT,
        item["report"] + "\n\nQUESTION: " + item["question"],
    )
    data = parse_json(reply)
    formula = data.get("formula")
    if isinstance(formula, str) and formula.strip():
        computed = calc(formula)
        if computed is not None:
            return computed
    direct = to_float(data.get("answer"))
    if direct is not None:
        return direct
    return to_float(reply)


def _question_kind(question: str) -> str:
    """Group questions into broad structural kinds using wording only (desk-agnostic)."""
    q = question.lower().strip()
    if "as a share of" in q:
        return "share"
    if q.startswith("by how much"):
        return "by_how_much"
    if "growth" in q:
        return "growth"
    if "average" in q:
        return "average"
    if "ratio" in q:
        return "ratio"
    if "change" in q:
        return "change"
    return "other"


def _compact_mistake(row: dict, max_text_chars: int = 250) -> str:
    """Format a wrong row for the optimizer, keeping the full TABLE and trimming long TEXT notes."""
    report = row["report"]
    if "\n\nTEXT\n" in report:
        table_part, text_part = report.split("\n\nTEXT\n", 1)
        if len(text_part) > max_text_chars:
            text_part = text_part[:max_text_chars] + "... [truncated]"
        report = table_part + "\n\nTEXT\n" + text_part
    elif len(report) > 1800:
        report = report[:1800] + "\n...[truncated]..."
    return mistake_text({**row, "report": report})


def _kind_summary(rows: list[dict]) -> str:
    """Summarize accuracy by question kind so the optimizer knows what is broken vs working."""
    stats: dict[str, list[int]] = {}
    for r in rows:
        k = _question_kind(r["question"])
        stats.setdefault(k, [0, 0])
        stats[k][0] += r["correct"]
        stats[k][1] += 1
    lines = []
    for k, (ok, total) in sorted(stats.items(), key=lambda kv: kv[1][0] / max(kv[1][1], 1)):
        pct = 100.0 * ok / max(total, 1)
        lines.append(f"- {k}: {ok}/{total} correct ({pct:.1f}%)")
    return "\n".join(lines)


def _sample_diverse_mistakes(
    rows: list[dict],
    max_examples: int = 10,
    rng: random.Random | None = None,
) -> list[dict]:
    """Select mistakes across all failing question kinds using round-robin stratified sampling."""
    wrong = [r for r in rows if r["correct"] == 0]
    if not wrong:
        return []
    by_kind: dict[str, list[dict]] = {}
    for r in wrong:
        by_kind.setdefault(_question_kind(r["question"]), []).append(r)

    if rng is not None:
        for group in by_kind.values():
            rng.shuffle(group)

    # Order kinds by most errors first so the biggest gaps always get represented.
    kinds = sorted(by_kind.keys(), key=lambda k: len(by_kind[k]), reverse=True)
    selected: list[dict] = []
    idx = 0
    while len(selected) < max_examples:
        added_any = False
        for k in kinds:
            if idx < len(by_kind[k]):
                selected.append(by_kind[k][idx])
                added_any = True
                if len(selected) >= max_examples:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def _extract_instructions(reply: str) -> str:
    """Extract the rewritten instructions from <instructions>...</instructions> tags."""
    if not reply or not reply.strip():
        return ""
    match = re.search(r"<instructions>(.*?)</instructions>", reply, re.S | re.I)
    if match:
        return match.group(1).strip()
    return reply.strip()


OPTIMIZER_SYSTEM = """You are an expert prompt engineer optimizing instructions for an equity-research LLM analyst.

Each equity-research desk has its own unwritten "house style" for answering financial-table questions. Your job is to discover THIS desk's exact formulas from the mistakes shown.

Common financial conventions to check numerically against the table values and CORRECT ANSWER (test which one matches EVERY example of that question kind):
- Amount vs percentage: (V2 - V1) vs ((V2 - V1) / V1) * 100 vs ((V2 - V1) / abs(V1)) * 100 vs ((V2 - V1) / V2) * 100.
- Multi-year growth (e.g., from Y1 to Y2 over n = Y2 - Y1 years):
  * Total percentage change: ((V2 - V1) / V1) * 100
  * CAGR (compound annual growth rate): (((V2 / V1) ** (1 / n)) - 1) * 100
  * Simple average annual growth: (((V2 - V1) / V1) / n) * 100
  * Average annual dollar change: (V2 - V1) / n
- Share change (A as a share of B, from Y1 to Y2, where s1 = A1/B1 and s2 = A2/B2):
  * Percentage-point change: (s2 - s1) * 100
  * Basis-point change: (s2 - s1) * 10000
  * Decimal share difference: s2 - s1
  * Relative percentage change in share: ((s2 - s1) / s1) * 100
- Ratio of A to B: decimal (A / B) vs percentage ((A / B) * 100).
- Average over years: arithmetic mean (sum / count) vs geometric mean.
- Sign / order conventions: check whether V2 - V1 or V1 - V2 matches the sign, and how negative numbers in parentheses like (135) are handled.

Strict rules for writing <instructions>:
1. Write GENERAL rules organized clearly by question kind (e.g., "change", "growth", "as a share of", "by how much", "average", "ratio"). NEVER mention specific companies, line items, or one-off tables.
2. PRESERVE rules for question kinds that are already scoring high (>= 90%); do not break what works.
3. NEVER add rounding rules (do NOT say "round to 1 decimal" or "round to 2 decimals"). Always instruct the analyst to keep full precision (at least 4 decimals).
4. Write each formula explicitly as a Python-ready arithmetic expression template (using +, -, *, /, **, abs) so the analyst can plug in exact table numbers directly into "formula".

Output format:
First put your numerical verification for each failing kind inside <analysis>...</analysis>.
Then put ONLY the complete, ready-to-use analyst instructions inside <instructions>...</instructions>."""


def _build_optimizer_prompt(
    current_instructions: str,
    learn_acc: float,
    check_acc: float,
    learn_rows: list[dict],
    mistakes: list[dict],
    rejected_notes: list[str],
) -> str:
    parts = [
        f"Current scores: learn = {learn_acc:.1f}%, check = {check_acc:.1f}%.",
        "\nAccuracy by question kind on learn set:",
        _kind_summary(learn_rows),
        "\nCurrent analyst instructions:\n" + current_instructions,
    ]
    if rejected_notes:
        parts.append(
            "\nNotes on previous rejected rewrites (avoid repeating these regressions):\n"
            + "\n".join(f"- {note}" for note in rejected_notes[-3:])
        )
    parts.append(
        f"\nSample mistakes from learn set ({len(mistakes)} shown across failing kinds):\n\n"
        + "\n\n".join(_compact_mistake(r) for r in mistakes)
    )
    parts.append(
        "\nAnalyze the mistakes numerically in <analysis>...</analysis>, then write the improved "
        "complete instructions in <instructions>...</instructions>."
    )
    return "\n".join(parts)


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Self-improving hill-climbing loop with stratified mistake sampling and PAL.

    1. Scores INITIAL_INSTRUCTIONS on check and learn (round 0).
    2. In each round (up to max_rounds), samples diverse mistakes across failing
       question kinds and asks llm_creative to reverse-engineer the desk's rules.
    3. Evaluates the candidate on check; if it does not strongly improve and budget
       allows, tries a second candidate with a fresh mistake sample.
    4. Keeps a candidate only if it beats best_check by a safety margin to avoid
       overfitting to 1-question noise, and stops early when converged or near the
       call limit.
    """
    rng = random.Random(42)
    best = INITIAL_INSTRUCTIONS
    best_check, _ = score(llm, best, check)
    best_learn, best_learn_rows = score(llm, best, learn)
    print(f"Round 0 (baseline): learn={best_learn:.1f}%, check={best_check:.1f}% "
          f"(calls={llm.calls()})")

    history: list[dict] = [{
        "round": 0,
        "learn_score": round(best_learn, 2),
        "check_score": round(best_check, 2),
        "best_check_score": round(best_check, 2),
        "kept": True,
        "instructions": best,
    }]

    rejected_notes: list[str] = []
    no_improve_streak = 0
    n_check = len(check)
    n_learn = len(learn)

    for rnd in range(1, max_rounds + 1):
        wrong_count = sum(1 for r in best_learn_rows if r["correct"] == 0)
        if best_check >= 99.0 or wrong_count == 0:
            print(f"Stopping early at round {rnd}: already converged "
                  f"(check={best_check:.1f}%, learn_wrong={wrong_count}).")
            break

        remaining = llm.limit - llm.calls()
        if remaining < n_check + 5:
            print(f"Stopping early at round {rnd}: call budget low ({remaining} left).")
            break

        margin = 1.5 if best_check < 90.0 else 0.5
        best_cand: str | None = None
        best_cand_check = -1.0

        # Try up to 2 candidates per round if the first does not clearly succeed and budget allows.
        max_candidates = 2 if (remaining >= 2 * n_check + n_learn + 10) else 1
        for attempt in range(max_candidates):
            if llm.limit - llm.calls() < n_check + 2:
                break
            mistakes = _sample_diverse_mistakes(
                best_learn_rows, max_examples=10, rng=rng
            )
            prompt = _build_optimizer_prompt(
                best, best_learn, best_check, best_learn_rows, mistakes, rejected_notes
            )
            reply = ask(llm_creative, OPTIMIZER_SYSTEM, prompt)
            cand = _extract_instructions(reply)
            if not cand or cand == best:
                continue

            cand_check, _ = score(llm, cand, check)
            print(f"  Round {rnd} candidate {attempt + 1}: check={cand_check:.1f}% "
                  f"(best={best_check:.1f}%, calls={llm.calls()})")

            if cand_check > best_cand_check:
                best_cand, best_cand_check = cand, cand_check

            # Accept immediately without spending calls on a 2nd candidate if this already improves.
            if cand_check >= best_check + margin:
                break

        kept = False
        if best_cand is not None and best_cand_check >= best_check + margin:
            best = best_cand
            best_check = best_cand_check
            kept = True
            no_improve_streak = 0
            # Re-score on learn only if we will run another round and have budget.
            if rnd < max_rounds and best_check < 99.0 and (llm.limit - llm.calls() >= n_learn + n_check + 5):
                best_learn, best_learn_rows = score(llm, best, learn)
        else:
            no_improve_streak += 1
            if best_cand is not None:
                rejected_notes.append(
                    f"Round {rnd} rewrite scored {best_cand_check:.1f}% on check "
                    f"(vs best {best_check:.1f}%), so it was rejected."
                )

        print(f"Round {rnd}: cand_check={best_cand_check:.1f}%, "
              f"best_check={best_check:.1f}%, kept={kept} (calls={llm.calls()})")

        history.append({
            "round": rnd,
            "learn_score": round(best_learn, 2),
            "check_score": round(best_cand_check if best_cand is not None else best_check, 2),
            "best_check_score": round(best_check, 2),
            "kept": kept,
            "instructions": best_cand if best_cand is not None else best,
        })

        if no_improve_streak >= 2:
            print(f"Stopping early after {no_improve_streak} consecutive rounds without improvement.")
            break

    return best, history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
