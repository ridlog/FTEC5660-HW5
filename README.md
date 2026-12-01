# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

### Task 2: Report

#### 1. Self-Improving Loop Design

```mermaid
flowchart TD
    A["Start: INITIAL_INSTRUCTIONS (desk-agnostic)"] --> B["Round 0: Score on check.json (100) & learn.json (80)"]
    B --> C{"Converged (check >= 99% or 0 learn errors) or low call budget?"}
    C -- Yes --> Z["Return best instructions & history"]
    C -- No --> D["Stratified round-robin sampling: up to 12 mistakes across all failing question kinds"]
    D --> E["Optimizer LLM (llm_creative, temp=0.8): per-kind accuracy + mistakes + rejected notes"]
    E --> F["Parse <instructions>...</instructions> candidate"]
    F --> G["Score candidate on check.json using PAL answer() (formula -> calc())"]
    G --> H{"Big win (+8% or >=97%) or budget low?"}
    H -- No --> I["Try 2nd candidate with fresh mistake sample & score on check.json"]
    H -- Yes --> J{"Best candidate >= best_check + margin? (1.5% if <90%, else 0.5%)"}
    I --> J
    J -- Yes --> K["Keep new best; re-score on learn.json if more rounds remain"]
    J -- No --> L["Reject candidate; record regression note; increment no-improve streak"]
    K --> M{"Round < max_rounds (5) and no-improve streak < 2?"}
    L --> M
    M -- Yes --> C
    M -- No --> Z
```

Our self-improving loop (`improve()` in `hw5.py`) starts from a desk-agnostic `INITIAL_INSTRUCTIONS` and evaluates it on both `check.json` and `learn.json` (Round 0). In each round (up to 5 rounds), it computes an accuracy breakdown by question kind (`change`, `growth`, `share`, `by_how_much`, `average`, `ratio`, `other`) and uses round-robin stratified sampling to select up to 12 mistakes spread across all failing kinds (trimming overly long footnote text while preserving the full table). The optimizer prompt feeds `llm_creative` (temperature 0.8) the current instructions, per-kind accuracy summary, sampled mistakes, and any prior rejected-attempt notes, asking it to first verify exact formulas numerically in `<analysis>` and then emit clean, general rules in `<instructions>` without rounding rules or company-specific rules. To guard against bad rewrites and 1-question noise, we evaluate candidates on `check.json`, optionally sample a second candidate if the first does not yield a large gain (`+8%` or `>= 97%`) and call budget allows, and keep a candidate only if it beats `best_check` by a safety margin (`1.5%` below 90%, `0.5%` at or above 90%). The loop stops early if `best_check >= 99%`, if there are zero `learn` mistakes, if two consecutive rounds fail to improve, or if the remaining call budget approaches `MAX_CALLS` (1,500). Finally, `answer()` uses Program-Aided Language (PAL) answering in a single LLM call: it asks the analyst for JSON containing both an exact Python arithmetic `"formula"` and a fallback `"answer"`, evaluates `"formula"` with the provided `calc()` to eliminate arithmetic slips, and falls back to `to_float()` only if needed.

#### 2. Check Score per Round & Test Score

> **Pending live run:** Fill in your OpenRouter API key in `.env` (`DEEPSEEK_API_KEY=...`) and run `python3 hw5.py --desk public_desk`, then paste the resulting scores from `history.csv` and `results.csv` below and commit `best_instructions.txt` and `history.csv`.

| Round | Learn Score (%) | Candidate Check Score (%) | Best Check Score (%) | Kept |
| --- | --- | --- | --- | --- |
| 0 (baseline) | _TBD_ | _TBD_ | _TBD_ | True |
| 1 | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| 2 | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| ... | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

- **Final `test.json` score:** _TBD_ (`/100`, _TBD_%)

#### 3. Analysis of Learned Instructions (`best_instructions.txt`)

- **Rules discovered:** _TBD after running `python3 hw5.py --desk public_desk` and inspecting `best_instructions.txt`._
- **Potential imperfections (formula / sign / rounding):** _TBD after inspecting `best_instructions.txt`._

#### 4. One Remaining Mistake on `test.json`

- **Question ID & details:** _TBD after inspecting `results.csv`._
- **Root cause:** _TBD._

---

### Task 3: Reflection — Best Practices for Human-AI Collaboration

#### 1. Principles for an Ideal Human-AI Partnership
An ideal human-AI partnership is **complementary rather than substitutive**: humans provide intent, values, domain framing, and accountability, while AI provides speed, breadth of synthesis, and tireless execution. Four guiding principles keep this partnership healthy:
- **Clear ownership of judgment:** AI can propose options, draft analyses, and surface patterns, but the human remains accountable for final decisions and real-world consequences.
- **Verifiability over blind trust:** Treat AI outputs as hypotheses to be tested against ground truth, deterministic tools (like calculators, compilers, or test suites), and primary sources.
- **Explicit feedback loops:** Just as our self-improving analyst only improves when mistakes are measured against a holdout check set, human-AI workflows work best when goals, evaluation criteria, and failure modes are made explicit.
- **Transparency and humility:** Know where the model is strong (pattern extraction, rapid iteration) and where it is brittle (silent rounding, subtle sign errors, unstated conventions).

#### 2. Balancing Reliance on AI with Human Intelligence, Creativity, and Independence
Over-reliance on AI erodes the very skills needed to supervise it. To stay sharp while benefiting from AI leverage:
- **Think first, prompt second:** Form an initial mental model, architecture, or thesis before asking AI to critique or expand it.
- **Use AI as a sparring partner, not a crutch:** Ask for counterarguments, edge cases, and alternative designs rather than only asking for finished answers.
- **Practice "no-AI" fundamentals:** Periodically solve core problems, write proofs, or read primary documents without assistance so foundational intuition stays calibrated.
- **Audit the reasoning, not just the output:** Reading *why* an agent reached a conclusion teaches transferable mental models and catches subtle flaws early.

#### 3. Ensuring AI Expands Human Potential, Agency, and Freedom
AI expands human agency when it removes mechanical drudgery so people can focus on higher-order thinking, creativity, and relationships—and diminishes agency when it turns people into passive rubber-stampers of opaque recommendations.
- **Keep humans in the steering seat:** Design systems with meaningful checkpoints, inspectable intermediate artifacts (like formulas and explicit rules), and reversible actions.
- **Preserve optionality and skill portability:** Avoid workflows where no human understands how the result was produced or how to recover when the system fails.
- **Use saved time intentionally:** Reinvest the time freed by automation into deeper learning, creative exploration, and human connection rather than simply increasing busywork.

#### 4. How Building AI Agents Transforms You Into a Better Person
Building reliable AI agents is unexpectedly a discipline in **clarity, patience, and self-awareness**:
- **Clarity of thought:** An agent can only follow instructions as clearly as you can articulate them. Debugging vague prompts forces you to confront vagueness in your own thinking.
- **Empirical humility:** Watching a "clever" rewrite drop validation accuracy teaches you to trust evidence over ego, test assumptions systematically, and embrace iterative improvement.
- **Systems thinking and empathy:** Designing guardrails, failure recovery, and feedback loops for an agent mirrors good leadership and mentorship—setting clear expectations, giving concrete examples of mistakes, preserving what works, and creating a safe environment to learn.
