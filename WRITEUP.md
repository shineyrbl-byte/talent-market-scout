# Talent Market Scout: Write-up

## Architecture

The agent is a LangGraph `StateGraph` over one typed state (`ScoutState`). I split the work into small nodes so that every decision the brief depends on is an explicit, testable edge rather than something hidden inside one long prompt.

The flow is: `intake` → (`clarify` ⇄ `intake`) → `plan` → (`review_plan`) → `scout` ⇄ `tools` → `consolidate` → (`broaden` → `scout`) → `compute_stats` → parallel `extract_skills` → `aggregate` → `write_brief`.

The two decisions the spec asks for are conditional edges: `route_after_intake` (clear, or pause and ask) and `route_after_consolidate` (enough postings, or broaden and fetch again, at most twice). Gathering is a standard tool-calling loop: the model has `search_jobs` bound and chooses titles and page counts, and a `ToolNode` executes the calls in parallel. The tool returns a `Command`, so the full postings go straight into state while the model only sees a one-line summary. This keeps hundreds of postings out of the context window.

The most important structural choice is **who computes what**. The LLM does language work: interpreting the request, choosing title variants, extracting skills from ad text, and writing prose. Python does arithmetic: deduplication, relevance filtering, pay normalisation and percentiles, skill counting, and confidence tags. The LLM's brief schema (`BriefDraft`) contains no numeric fields at all; code assembles the final `MarketBrief` and fills in the counts, the salary band and the confidence tags. So every number traces back to the postings, which are saved next to each brief.

State fields that are written in parallel use reducers: postings and fetch logs from parallel tool calls, skill results from parallel Send branches. The rest are simply overwritten by the node that owns them.

## Human-in-the-loop

The first pause is in `clarify`. `intake` asks the LLM (through a Pydantic `ClarityCheck`) whether the role and the location are specific enough to search, and writes 1 to 3 questions to state. Deterministic guards override the model when the role or location is missing or the country isn't supported by Adzuna. If the request is unclear, `clarify` calls `interrupt()`; the `MemorySaver`/SQLite checkpointer saves the state, and the caller later resumes the same `thread_id` with `Command(resume=answers)`. Because a resumed node re-runs from the top, `clarify` does nothing except call `interrupt()`, so resuming never repeats an LLM call. The answers go back through `intake`; a vague answer ("not sure") triggers one more round, and after two rounds the agent proceeds on its best interpretation and records that in the run notes.

The optional second pause (`review_plan`) lets the user approve or edit the search plan before any API calls are made. A LangGraph `Store` remembers each user's currency and pay period across runs.

## Failure modes (honest)

- **Skills are under-counted.** Adzuna's API returns a description snippet, not the full ad, so a skill mentioned at the bottom of an ad is missed. Shares are "share of snippets mentioning X", not of full ads.
- **The outlook rests on demand only.** A job board tells me how many employers are hiring, not how many candidates exist. "Hard to fill" versus "Competitive" is therefore a judgement from volume, recency, employer spread and pay range, and the reason line says so.
- **Pay can be thin or misread.** Few Indian ads disclose pay, and when an ad gives a bare number, deciding monthly versus annual is a heuristic. I exclude Adzuna's predicted salaries and drop implausible values, but a misclassified figure still shifts the percentiles.
- **The relevance filter is lexical.** It keeps postings whose title contains all the core words of a title variant. It drops oddly worded titles that are relevant, and it can keep "Data Analyst Intern" in a senior search.
- **Deduplication is conservative.** Same title, company and location count once, which under-counts employers hiring several people into one role.
- **The LLM can still be wrong in prose.** The grounding check catches invented numbers, but not a wrong qualitative claim built on correct numbers.

## What's next

1. Fetch full ad text (where the publisher's terms allow it) to fix skill under-counting.
2. Add a supply signal (for example candidate-profile counts from a professional network API) so the outlook compares supply and demand.
3. Replace the lexical relevance filter with embedding similarity plus a seniority classifier.
4. Track the same role over time to report trends ("postings up 20% month on month") instead of a snapshot.
5. Cache API responses per query and day to cut cost and make reruns reproducible, and add LangSmith tracing for debugging prompts.
