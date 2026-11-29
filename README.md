# AI-stock-council-sim (Stock Council Simulator)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ai-stock-council-sim.streamlit.app/)

**Language:** **English** | [ภาษาไทย](README.th.md)

An experimental **multi-agent LLM simulation**: five investor personas read the same recent news + 7-day price change for one stock, vote, debate under information limits, and vote again. The project measures *how the agents behave* (opinion shift, herding, polarization). It does **not** have evidence of predicting stock prices yet.

Built with Python, `google-genai` (Pydantic structured outputs), optional OpenAI / Anthropic / Ollama adapters, `yfinance`, `asyncio`, Streamlit, and `pytest`.

---

## Current Status (read first)

| Area | Status |
| :--- | :--- |
| Authorship | Code written almost entirely by an AI coding assistant; the author designed the experiment, constraints, and UX, and ran/reviewed live sessions |
| Size | ~10,700 lines of Python (`app.py` alone ~3,000 lines; not yet refactored) |
| Tests | 29 `pytest` tests with **mocked LLM responses** (all pass). They check pipeline logic, not prediction quality |
| Live demo | Streamlit Community Cloud (link above); needs your own Gemini API key for live runs, or use Preview mode |
| Predictive evidence | **None yet.** 6 saved sessions locally, 0 forward-evaluated. Brier/hit-rate numbers are not reportable until n ≥ 30–60 |

---

## What It Does

1. **Stage 0 — News ranking + Researcher:** `src/news_ranker.py` first sorts each headline into Tier 1–4 using a hand-written publisher list and clickbait keyword rules (e.g., Reuters/SEC = T1, CNBC = T2, Motley Fool = T3, listicle headlines = T4 and dropped), applies a recency decay, and computes an evidence-quality score (0–100). An LLM then turns the remaining headlines + the computed 7-day % change into a short `FactBriefing`. Both steps are rule/prompt-based, not trained classifiers.
2. **Stage 1 — Blind vote:** 5 personas (Retail FOMO, Fundamentalist, Paranoid Bear, Contrarian, Macro Analyst) vote concurrently (`asyncio.gather`) with confidence and a 5-day up-probability.
3. **Stage 2 — Limited-information debate:** each agent sees only the briefing, an anonymized vote tally, its own prior vote, and earlier debate turns. Other agents' Stage 1 reasoning is not passed into the prompt (covered by unit tests).
4. **Stage 3 — Final secret vote + telemetry:** opinion shift rate, herding rate, confidence polarization, vote entropy.
5. **Counterfactual branches (optional):** the same briefing is run through 4 setups (single agent / isolated crowd / limited debate / full social pressure) to compare outcomes.
6. **Meta-judges:** 3 LLM evaluators on different models score the branches; a final judge summarizes.
7. **Forward evaluator:** after T+1/5/10 trading days, compares the verdict with realized returns vs SPY. Uses only prices after the session date.

**Two run modes:** `Research Lab` (all branches + 3 judges) or `Live Signal` (skips the extra branches/judges for a faster, cheaper run).

```mermaid
flowchart TD
    YF["yfinance: news + 7D % change"] --> S0["Stage 0: Researcher -> FactBriefing"]
    S0 --> S1["Stage 1: 5 agents blind vote"]
    S1 --> FW{"Prompt firewall: anonymized tally only"}
    FW --> S2["Stage 2: debate"]
    S2 --> S3["Stage 3: final vote + telemetry"]
    S0 -.-> LAB["Counterfactual branches A-D"]
    S3 --> LAB
    LAB --> MJ["3 meta-judges"]
    MJ --> STORE["data/history/*.json"]
    STORE --> EVAL["Forward evaluator T+1/5/10 vs SPY"]
    STORE --> UI["Streamlit dashboard"]
```

### Screenshots
![God View Overview](docs/screenshots/god_view_overview.png)
![Counterfactual Lab and Meta-Judges](docs/screenshots/counterfactual_lab_meta_judges.png)

---

## Experimental / Unfinished Parts

- **`scripts/batch_run.py` (Path A):** daily collector to accumulate forward-evaluated sessions. Not yet run long enough to produce results.
- **`src/historical_dataset.py` + `scripts/train_calibrator.py` (Path B):** builds a masked dataset from SEC 8-K press releases and fits a small logistic calibrator. Not yet run at a sample size that supports any conclusion.
- **Unsloth export:** only exports ChatML files. **No model has been fine-tuned.**
- **`src/strategy.py` / `src/paper_portfolio.py`:** rule-based paper-trading ticket + ledger, including an evidence gate (no trade unless evidence score ≥ 35 or at least one Tier 1 source). The tier lists and the 35 threshold are hand-picked, not tuned on data. No paper-trade track record yet.

---

## Quick Start

```powershell
python -m pip install -r requirements.txt
Copy-Item .env.example .env      # add GEMINI_API_KEY
python -m streamlit run app.py   # or run_dashboard.bat
python -m pytest -q              # 29 tests, no API key needed
```

Default models are set in `.env` (`DEFAULT_MODEL`, `META_JUDGE_MODELS`) and can be changed from the sidebar.

---

## Project Structure

```text
app.py                      Streamlit dashboard
config.py                   env / st.secrets settings
src/orchestrator.py         stage pipeline, counterfactual branches, meta-judges
src/prompts.py              persona + stage prompts (information limits enforced here)
src/llm_client.py           Gemini / OpenAI / Anthropic / Ollama clients, retry on 429/503
src/schemas.py              Pydantic models
src/data_fetcher.py         yfinance news + 7D change
src/news_ranker.py          rule-based source tiering, recency decay, evidence score
src/evaluator.py            forward evaluation vs SPY
src/historical_dataset.py   SEC 8-K masked dataset (experimental)
src/strategy.py, src/paper_portfolio.py   paper-trading rules (experimental)
scripts/                    batch collector, calibrator
tests/                      29 tests (orchestrator, news ranker, training pipeline, strategy, chart, translator)
```

---

## Human vs. AI Roles

| Human (author) | AI coding assistant |
| :--- | :--- |
| Chose the research question (does debate structure change LLM investor behavior?), the "news + 7D change only" constraint, the stage design, the counterfactual idea, and the forward-evaluation rule | Wrote nearly all code: schemas, prompts, orchestrator, clients, evaluator, Streamlit UI, tests |
| Ran live sessions, reviewed output and UI, decided what to cut or keep, checked for leaked secrets before publishing | Diagnosed runtime errors (timeouts, 429/503, slow yfinance calls) and implemented fixes |

---

## Roadmap

1. **Collect evidence:** run `batch_run.py` until ≥ 60 forward-evaluated sessions, then report hit rate and Brier score **with confidence intervals**, compared against a simple baseline (e.g., "always predict up" or a single-agent run).
2. **Answer the research question with data:** does the debate branch actually differ from the single-agent baseline? Report it even if the answer is "no".
3. **Refactor `app.py`** into page modules; keep the orchestrator UI-independent.
4. **Cost/latency report:** tokens and seconds per session, so the design trade-offs are measurable.
5. **Hand-written understanding:** document the prompt firewall and telemetry formulas in your own words (`docs/`).
