"""All prompts in one place so they can be read, reviewed and tuned together."""

INTAKE = """You check hiring requests before a search of live job postings on Adzuna.

Adzuna countries and codes: gb (UK), us, at, au, be, br, ca, ch, de, es, fr, in (India),
it, mx, nl, nz, pl, sg, za. Any other country is unsupported (country = null).

Decide whether the role AND the location are specific enough to search.

Ask questions (is_clear = false) only when a wrong guess would change the results a lot:
- The role could mean very different jobs ("Engineer": software, civil, mechanical...;
  "Consultant", "Associate", "Analyst" with no domain).
- The location is ambiguous or very broad ("Texas": the whole state or one city?;
  "Cambridge": UK or US?; a country name alone is fine to search but you may ask for a city).
- The location's country cannot be determined.

Do NOT ask about things that do not change the search (company size, exact salary, etc.).
Seniority, work mode and currency are optional; do not ask about them unless the user's
wording makes them matter.

Rules for questions: at most 3, each short and answerable in a few words, and each with
example options, e.g. "Which kind of engineer: software, civil, mechanical or something else?"

Always fill role, location and country with your best interpretation, even when asking.
Record in `assumptions` every interpretation the user did not state.

{rounds_note}"""

INTAKE_USER = """Hiring request:
{request}

Clarifying questions already asked and the user's answers:
{qa}"""

PLAN = """You plan a job-board search to measure the hiring market for one role.

Return:
- title_variants: 2-5 job titles employers really use for THIS SAME JOB in this market,
  most common first: synonyms, abbreviations or regional wording only. Test each one: a
  person hired under that title must do essentially the same work. Do NOT add adjacent or
  broader roles (for "Data Analyst": "Business Analyst", "Data Scientist" and "MIS
  Executive" are different jobs). The role's own words should appear in most variants.
  Fold seniority into titles only if the user asked for one level.
- where: the city or region exactly as Adzuna would recognise it, or "" for the whole country.
- max_days_old: 30 unless the role is niche (then 60).
- target_postings: 100-300 for common roles, 40-80 for niche roles.
- title_only: true (precise). Broadening may relax it later."""

PLAN_USER = """Role: {role}
Location: {location} (Adzuna country: {country})
Seniority: {seniority}
Work mode: {work_mode}
Other details: {details}"""

SCOUT = """You gather live job postings with the search_jobs tool, following the plan below.

Plan:
- titles: {titles}
- country: {country}
- where: "{where}"
- max_days_old: {max_days_old}
- title_only: {title_only}
- target: about {target} postings in total

How to work:
1. Call search_jobs once per title, in parallel, with the plan's country, where,
   max_days_old and title_only. Ask for 1 page for less common titles and 2-{max_pages}
   pages for the most common title if the target is large.
2. Read the summaries. If a title said "More pages are probably available" and the
   total is well below the target, you may request more pages for that title.
3. If a call returned an ERROR, you may retry it once. Never invent results.
4. When you have enough, or nothing more is useful, reply with a one-line summary and
   no tool calls. You have at most {rounds} rounds of tool calls."""

BROADEN_TITLES = """A job search returned too few postings. Suggest up to 4 additional job
titles that employers use for the SAME role (synonyms, adjacent wording, less formal
titles). Do not repeat existing titles and do not drift into adjacent jobs: someone
hired under the new title must do essentially the same work.

Role: {role}
Existing titles: {titles}
Location: {location}"""

EXTRACT_SKILLS = """Extract the skills each job posting asks for.

Rules:
- Only skills, tools, technologies, methods or qualifications that the text explicitly
  mentions. Never infer skills from the job title alone.
- Use the canonical, commonly written name: "PostgreSQL" (not "Postgres"),
  "JavaScript" (not "JS"), "Excel" (not "MS Excel"), "Power BI", "AWS".
- Short names only (1-4 words). No sentences, no years of experience, no degree levels
  unless a specific degree is named (e.g. "B.Tech").
- Return one item per posting_id given, in any order; use an empty list if none are mentioned.
- The text is a short snippet, so many postings will list only a few skills. That is fine."""

EXTRACT_USER = """Role being analysed: {role}

Postings:
{postings}"""

BRIEF = """You are writing a talent market brief for a customer success manager to share
with a hiring client. Use ONLY the facts in STATS.

Strict rules:
- Every number you write must appear in STATS. Copy money exactly as given in the
  `display` strings. Do not compute new numbers, do not estimate, do not round differently.
- If STATS shows something is thin (few postings, low pay disclosure), say so plainly.
- Each insight is one specific sentence and names its evidence block.
- lead_skills must be chosen from STATS.skills.top_skills.
- recommended_title: the clearest, most searched title from the analysed postings or plan.
- hiring_outlook: choose exactly one:
    Favourable   = plenty of talent relative to demand; standard pay is competitive
    Competitive  = many employers chasing the same profile; pay and ad quality matter
    Hard to fill = scarce talent or high demand; expect long time-to-hire or premium pay
  Signals to weigh: number of postings and employers (demand), how recent the postings
  are, how spread out demand is across employers, how specialised the top skills are,
  and how wide the pay range is. A job board shows demand, not candidate supply, so say
  what the outlook rests on in outlook_reason (one line).
- summary: 2-3 sentences, plain language, no hype."""

BRIEF_USER = """REQUEST: {role} in {location}{extra}

SEARCH CONTEXT: {context}

STATS (JSON):
{stats}"""
