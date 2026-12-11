# Talent Market Scout Agent

A human-in-the-loop AI agent, built with **LangGraph** and **LangChain**, that turns a hiring request ("Data Analyst, Bangalore") into an evidence-backed talent market brief: how many jobs are open, what they pay, which skills employers ask for, and how hard the role will be to hire. It asks clarifying questions when the request is ambiguous, pulls live postings from the **Adzuna** jobs API through a tool the model calls, and outputs the brief as **JSON and Markdown**.

The rule behind the design: **the LLM reads text and writes prose, while Python computes every number.** Posting counts, pay percentiles, skill counts and confidence tags all come from code applied to the fetched postings, and every brief is saved together with the list of postings behind it.

## What it does

1. **Intake.** Accepts a role, a location and optional details (seniority, work mode, currency, pay period) into a typed graph state.
2. **Clarify (human-in-the-loop).** If the role or location is ambiguous ("Engineer, Texas"), the graph pauses with `interrupt()` and shows 1 to 3 targeted questions, then resumes with `Command(resume=...)` on the same thread. Clear requests skip the pause. If an answer is still vague, it asks one more round, then continues on stated assumptions.
3. **Plan.** Drafts a search plan (title variants, location, date window, target count). With `--review-plan` the graph pauses a second time so the user can approve or edit the plan.
4. **Gather.** The model is given a `search_jobs` `@tool` and decides which calls to make (which titles, how many pages). Results are deduplicated (by Adzuna id, then by title + company + location) and filtered to postings whose title actually matches the role.
5. **Broaden if thin.** Fewer than 30 relevant postings means the graph broadens and fetches again, **at most twice** (first: synonym titles and a wider date window; then: the whole country and 120 days). After that it carries on with what it has and says so in the brief.
6. **Analyse.** Demand and pay statistics are computed in Python. Skills are extracted by the LLM in batches of 50 that run **in parallel via the Send API**, then merged in code ("Postgres" and "PostgreSQL" count as one skill, at most once per posting).
7. **Brief.** The LLM writes the summary, insights and outlook through a Pydantic schema. Code then attaches the confidence tags, posting counts, salary band and run notes, checks that every number in the prose exists in the statistics, and renders the Markdown.

## The graph

```mermaid
graph TD
    START([start]) --> intake
    intake -->|unclear| clarify["clarify<br/>(interrupt: ask 1-3 questions)"]
    clarify -->|resume with answers| intake
    intake -->|clear| plan
    intake -->|location not covered by Adzuna| compute_stats
    plan -->|--review-plan| review_plan["review_plan<br/>(interrupt: approve or edit)"]
    plan -->|default| scout
    review_plan --> scout
    scout["scout<br/>(LLM with search_jobs bound)"] -->|tool calls| tools["tools<br/>(ToolNode: search_jobs)"]
    tools --> scout
    scout -->|done| consolidate["consolidate<br/>(dedupe + relevance filter)"]
    consolidate -->|"fewer than 30 and retries left"| broaden
    broaden --> scout
    consolidate -->|"enough, or 2 retries used"| compute_stats["compute_stats<br/>(demand + pay, in code)"]
    compute_stats -->|"Send, one per batch of 50"| extract_skills["extract_skills<br/>(parallel LLM batches)"]
    compute_stats -->|no postings| aggregate
    extract_skills --> aggregate["aggregate<br/>(merge skill variants)"]
    aggregate --> write_brief["write_brief<br/>(Pydantic output + grounding check)"]
    write_brief --> END([end])
```

The wiring lives in [`scout/graph.py`](scout/graph.py) (about 40 lines), and each node is a plain function in [`scout/nodes.py`](scout/nodes.py).

## Project layout

```
scout/
  graph.py      StateGraph wiring: nodes, edges, the two routing decisions
  state.py      ScoutState (TypedDict) with reducers, explained field by field
  nodes.py      every node and routing function
  tools.py      search_jobs @tool (returns a Command that updates state)
  jobs_api.py   Adzuna client: retries, backoff, Retry-After, error classes
  schemas.py    Pydantic models for LLM outputs and the final MarketBrief
  llm.py        init_chat_model + retries + optional fallback model
  prompts.py    every prompt in one place
  analysis.py   dedupe, relevance, demand stats, confidence rules
  salary.py     pay normalisation (hourly/monthly/annual, predicted pay excluded)
  skills.py     skill alias merging, counted once per posting
  memory.py     LangGraph Store: remembers currency / pay period per user
  render.py     MarketBrief -> Markdown
  runner.py     start / resume helpers shared by the CLI, UI and tests
run.py          command-line interface
app.py          Streamlit web UI (handles both pauses)
tests/          24 offline tests with a scripted fake LLM and a fake Adzuna API
samples/        two real runs (clear and ambiguous)
WRITEUP.md      one-page write-up
```

## Setup

Requires Python 3.11 or newer.

```bash
git clone <this repo> && cd talent-market-scout
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # then fill in the keys
```

Keys you need:

- **Adzuna:** free `app_id` and `app_key` from https://developer.adzuna.com/signup
- **One LLM provider:** set `LLM_MODEL` (any `provider:model` string that LangChain's `init_chat_model` accepts) and that provider's key. Gemini is the default because it has a free tier; Claude and OpenAI work by changing the two lines in `.env`.

## Running it

Command line:

```bash
# clear request: goes straight through
python run.py --role "Data Analyst" --location "Bangalore" --out samples/01_clear_data_analyst_bangalore

# ambiguous request: pauses and asks questions in the terminal
python run.py --role "Engineer" --location "Texas" --out samples/02_ambiguous_engineer_texas

# also pause to approve or edit the search plan before fetching
python run.py --role "Nurse" --location "London" --review-plan

# optional details
python run.py --role "Backend Developer" --location "Pune" --seniority senior --work-mode hybrid --pay-period monthly
```

A paused run is checkpointed to SQLite in `.scout/`, so you can stop the process and continue later with `python run.py --resume <thread_id>`. For scripted (non-interactive) runs, pass answers as JSON: `--answers '["software", "Austin"]'`.

Each run writes four files to `--out` (default `runs/<id>/`): `brief.json`, `brief.md`, `postings.json` (every posting analysed, with its URL and normalised pay) and `interaction.json` (the questions asked and answers given).

Web UI:

```bash
streamlit run app.py
```

The sidebar takes the request; the clarifying questions and the plan review appear as forms, and the final brief can be downloaded as Markdown or JSON. To deploy on Streamlit Community Cloud, point it at `app.py` and put the `.env` values in the app's Secrets.

Tests (no keys or network needed):

```bash
pytest -q
```

They cover: the clear and ambiguous paths, vague answers, the plan-review pause, broadening twice then continuing, zero postings, more than 200 postings in parallel batches, rate limits (429 with Retry-After), bad credentials, server errors, unsupported countries, malformed LLM output, the fallback model, a full LLM outage, invented numbers in the prose, and the long-term preference store.

## Design decisions

**State.** `ScoutState` in [`scout/state.py`](scout/state.py) is a `TypedDict`. Fields with reducers are appended to, the rest are overwritten. `raw_postings` and `fetch_log` use `operator.add` because several parallel tool calls write to them in the same step; `skill_results` uses `operator.add` because parallel Send branches write to it; `messages` uses `add_messages` and is cleared between fetch attempts with `RemoveMessage(REMOVE_ALL_MESSAGES)`; `fatal_error` keeps the first error when two parallel calls fail at once.

**Why the tool returns a `Command`.** A tool call can return 200 postings. Sending them back to the model would waste context and money, and the model only needs a summary to decide its next call. So `search_jobs` returns a `Command` that appends the full postings to state and gives the model a one-line `ToolMessage` ("Found 150 postings... more pages probably available").

**Why the pause node does nothing before `interrupt()`.** When a run resumes, the paused node re-executes from its first line. The questions are therefore generated in `intake` and stored in state, and `clarify` only calls `interrupt()`. That way resuming never repeats an LLM or API call.

**Confidence tags** (set in [`scout/analysis.py`](scout/analysis.py)):

- Demand, employer, recency and skills insights: **High** with 50 or more postings behind them, **Medium** with 15 to 49, **Low** below 15.
- Salary insights: **High** needs at least 30 postings with disclosed pay *and* a tight middle 50% (75th / 25th percentile at most 2.0); **Medium** needs 10 or more; otherwise **Low**.
- If broadening widened the search beyond the requested city, nothing can be High: those postings describe a bigger market than the one asked about.

**Pay.** Adzuna fills in *predicted* salaries for ads without one; these are excluded because they are a model's estimate, not market evidence. Remaining values are converted to annual using wording in the ad ("per hour", "LPA") or, failing that, per-currency magnitude thresholds, then implausible values are dropped. The brief states how many were excluded or converted. Pay is reported in the market's currency (Adzuna gives one per country); a different requested currency is noted rather than converted with made-up exchange rates.

**Grounding check.** After the LLM writes the brief, code pulls every number out of the prose and checks it against the statistics. If one is not there, the model is asked once to rewrite; if it persists, the brief carries a run note flagging it.

**Robustness.** HTTP 429/5xx and timeouts are retried with exponential backoff and Retry-After; bad credentials stop the run early (broadening would not help); every LLM call is retried on malformed output and can fall back to `FALLBACK_MODEL`; if the LLM is unavailable entirely, the agent still calls the tool directly for each planned title and produces a template brief from the computed numbers.

## Known limitations

- **Adzuna returns a short description snippet** (about 500 characters), not the full ad, so skill counts under-count skills mentioned further down an ad.
- **A jobs board measures demand, not supply.** The hiring outlook is judged from demand signals (volume, recency, employer spread, pay range); there is no candidate-supply data.
- **Pay coverage varies a lot by market.** In India few ads disclose pay, so salary bands are often Medium or Low confidence.
- **Period detection is heuristic.** An ambiguous figure (for example INR 1,20,000 with no wording) can be misread as monthly or annual.
- **Duplicate detection is conservative.** The same title at the same company and location counts once, which can under-count a company hiring several people into one role.
- **Adzuna covers 19 countries.** Other locations get a "no data" brief explaining why.

## Security

API keys live only in `.env` (ignored by git); `.env.example` has placeholders only. The assessment document is not part of this repository.
