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
    C -- No --> D["Stratified round-robin sampling: up to 10 mistakes across failing kinds (full TABLE, trimmed TEXT)"]
    D --> E["Optimizer LLM (llm_creative, temp=0.8): per-kind accuracy + mistakes + formula checklist + rejected notes"]
    E --> F["Parse <instructions>...</instructions> candidate"]
    F --> G["Score candidate on check.json using PAL answer() (formula -> calc())"]
    G --> H{"Candidate >= best_check + margin? (1.5% if <90%, else 0.5%)"}
    H -- No --> I{"Budget allows 2nd candidate?"}
    I -- Yes --> D2["Try 2nd candidate with fresh mistake sample & score on check.json"] --> J{"Best candidate >= best_check + margin?"}
    I -- No --> J
    H -- Yes --> K["Keep new best; re-score on learn.json if more rounds remain"]
    J -- Yes --> K
    J -- No --> L["Reject candidate; record regression note; increment no-improve streak"]
    K --> M{"Round < max_rounds (5) and no-improve streak < 2?"}
    L --> M
    M -- Yes --> C
    M -- No --> Z
```

Our self-improving loop (`improve()` in `hw5.py`) starts from a desk-agnostic `INITIAL_INSTRUCTIONS` and evaluates it on `check.json` and `learn.json` (Round 0). In each round (up to 5 rounds), it computes accuracy by question kind (`change`, `growth`, `share`, `by_how_much`, `average`, `ratio`, `other`) and uses round-robin stratified sampling to select up to 10 mistakes spread across all failing kinds, preserving the full `TABLE` while trimming long `TEXT` footnotes to 250 characters so the optimizer focuses on the numbers. The optimizer prompt gives `llm_creative` (temperature 0.8) the current instructions, per-kind accuracy breakdown, sampled mistakes, a desk-agnostic checklist of standard financial formula candidates (amount vs percentage, total growth vs CAGR vs simple annual average, percentage points vs basis points vs relative share change, etc.), and any prior rejected-attempt notes; it asks the optimizer to verify formulas numerically in `<analysis>` and emit clean, general rules in `<instructions>` without rounding rules or company-specific rules. Each candidate is evaluated on `check.json`, accepted immediately if it beats `best_check` by a safety margin (`1.5%` below 90%, `0.5%` at or above 90%)—otherwise a second candidate is tried with a fresh mistake sample if budget allows. The loop stops early if `best_check >= 99%`, if there are zero `learn` mistakes, if two consecutive rounds fail to improve, or if remaining calls approach `MAX_CALLS` (1,500). Finally, `answer()` uses single-call Program-Aided Language (PAL) answering: it requests JSON with both an exact Python arithmetic `"formula"` and a fallback `"answer"`, evaluates `"formula"` with `calc()` to prevent arithmetic slips, and falls back to `to_float()` only when needed.

#### 2. Check Score per Round & Test Score

```mermaid
xychart-beta
    title "Check Score per Round (public_desk / history.csv)"
    x-axis ["Round 0", "Round 1", "Round 2", "Round 3", "Round 4", "Round 5"]
    y-axis "Accuracy (%)" 40 --> 100
    bar [51.0, 79.0, 89.0, 96.0, 95.0, 76.0]
    line [51.0, 79.0, 89.0, 96.0, 96.0, 96.0]
```
*(Bars = candidate `check_score` per round; line = `best_check_score` kept so far.)*

| Round | Learn Score (%) | Candidate Check Score (%) | Best Check Score (%) | Kept |
| --- | ---: | ---: | ---: | :---: |
| 0 (baseline) | 55.00 | 51.00 | 51.00 | True |
| 1 | 81.25 | 79.00 | 79.00 | True |
| 2 | 82.50 | 89.00 | 89.00 | True |
| 3 | 88.75 | 96.00 | 96.00 | True |
| 4 | 88.75 | 95.00 | 96.00 | False |
| 5 | 88.75 | 76.00 | 96.00 | False |

- **Loop efficiency:** 1,127 model calls (within the 1,500 limit), 981,841 input / 55,764 output tokens, 11.5 minutes total; stopped early after 2 consecutive non-improving rounds (Rounds 4 and 5, where Round 5's candidate regressed to 76.0% and was safely rejected).
- **Final `test.json` score:** **81 / 100 (81.0%)**
  - Per-kind breakdown on `test.json`: `ratio` 11/11 (100.0%), `share` 19/20 (95.0%), `by_how_much` 14/15 (93.3%), `average` 9/10 (90.0%), `change` 16/24 (66.7%), `growth` 12/20 (60.0%).

#### 3. Analysis of Learned Instructions (`best_instructions.txt`)

The final kept instructions (from Round 3, `check = 96.0%`) successfully discovered Harbour Equity Research's house style across all six question kinds without any rounding rules:

```text
Formulas by question kind:
1. "change" questions (difference between two years):
   formula = ((V2 - V1) / V1) * 100
2. "growth" questions (multi-year development):
   For n = Y2-Y1 years:
   formula = (((V2 / V1) ** (1 / n)) - 1) * 100
3. "share" questions (A as share of B):
   For share change from Y1 to Y2:
   s1 = A1 / B1
   s2 = A2 / B2
   formula = (s2 - s1) * 100
4. "average" questions:
   formula = arithmetic mean (sum values / count)
5. "by_how_much" questions:
   formula = V1 - V2
6. "ratio" questions:
   formula = A / B
```

- **What the loop found accurately:**
  - `change`: percentage change `((V2 - V1) / V1) * 100` (not raw dollar difference).
  - `growth`: multi-year **CAGR** `(((V2 / V1) ** (1 / n)) - 1) * 100` where `n = Y2 - Y1` (not total growth).
  - `share`: **percentage-point** change `(s2 - s1) * 100` (not relative percentage change or decimal difference).
  - `average`: simple arithmetic mean, and `ratio`: decimal ratio `A / B` (not percentage).
  - No harmful rounding rules were introduced; full precision was preserved.
- **Slightly wrong / imprecise rules:**
  1. **Sign convention in `by_how_much` (`formula = V1 - V2`)**: The desk asks both *"By how much did X increase..."* (positive `V2 - V1`) and *"By how much did X decrease..."* (positive `V1 - V2`, i.e., `abs(V2 - V1)`). Writing `V1 - V2` without defining `V1` (earlier year) vs `V2` (later year) or distinguishing increase vs decrease is slightly wrong and caused a sign flip on `T024`.
  2. **Terse variable definitions**: `V1`/`V2` are not explicitly defined as `V1 = earlier year, V2 = later year`, and the `change` / `growth` rules do not explicitly warn against falling back to raw differences or total percentage growth. Because the rules are very terse, the analyst occasionally reverted to its default behavior (raw difference on `change`, total % growth on `growth`) on `test.json`, explaining the gap between `check.json` (96.0%) and `test.json` (81.0%).

#### 4. One Remaining Mistake on `test.json`

- **Example (`T011` — `growth` question):**
  - **Question:** *"What was the growth in United States from 2017 to 2019?"*
  - **Table values:** United States revenue was `$198,250` in 2017 and `$292,980` in 2019 (`n = 2` years).
  - **Analyst answer:** `47.7831` vs **Desk's correct answer:** `21.5661`.
  - **Why:** Instead of applying the learned 2-year CAGR formula `(((292980 / 198250) ** (1 / 2)) - 1) * 100 = 21.5661`, the analyst fell back to total percentage change `((292980 - 198250) / 198250) * 100 = 47.7831`. (A second clear example is `T024`, *"By how much did Net income decrease from 2018 to 2019?"*, where the analyst answered `-93149.0` instead of `93149.0` due to the imprecise `V1 - V2` sign rule in item 5.)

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
