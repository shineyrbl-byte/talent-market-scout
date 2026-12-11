"""End-to-end graph tests with the fake model and fake Adzuna API."""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from scout import ScoutContext, build_graph
from scout.runner import resume, start
from scout.schemas import MarketBrief
from tests.fakes import FakeAdzuna, FakeLLM
from scout import llm


def test_clear_request_goes_straight_through(fake_llm, adzuna):
    adzuna(FakeAdzuna(lambda what, where, days: 80))
    step = start(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, "t-clear")
    assert step.interrupt is None
    brief = MarketBrief.model_validate(step.state["brief"])
    assert brief.run_notes.questions_asked == []
    assert brief.run_notes.postings_analysed >= 30
    assert not brief.run_notes.broadened
    assert brief.hiring_outlook.rating in {"Favourable", "Competitive", "Hard to fill"}
    for i in brief.insights:
        assert i.confidence in {"High", "Medium", "Low"} and i.postings_behind_it > 0
    # lead skills are filtered to skills actually found in postings
    assert "Made-up Skill" not in brief.recommendations.lead_skills
    assert "# Talent Market Brief" in step.state["brief_markdown"]


def test_ambiguous_request_pauses_and_resumes_on_same_thread(fake_llm, adzuna):
    adzuna(FakeAdzuna(lambda what, where, days: 80))
    graph = build_graph(checkpointer=InMemorySaver())
    step = start(graph, {"role": "Engineer", "location": "Texas"}, "t-amb")
    assert step.interrupt["type"] == "clarify"
    assert 1 <= len(step.interrupt["questions"]) <= 3
    # the paused run is stored in the checkpointer
    assert graph.get_state({"configurable": {"thread_id": "t-amb"}}).next == ("clarify",)

    step = resume(graph, ["software", "Austin"], "t-amb")
    assert step.interrupt is None
    brief = step.state["brief"]
    assert brief["role"] == "Software Engineer" and brief["location"] == "Austin"
    qa = brief["run_notes"]["questions_asked"]
    assert [q["answer"] for q in qa] == ["software", "Austin"]


def test_vague_answer_asks_again_then_assumes(fake_llm, adzuna):
    adzuna(FakeAdzuna(lambda what, where, days: 80))
    graph = build_graph()
    step = start(graph, {"role": "Engineer", "location": "Texas"}, "t-vague")
    step = resume(graph, ["idk", "not sure"], "t-vague")       # vague -> second round
    assert step.interrupt and step.interrupt["round"] == 2
    step = resume(graph, "", "t-vague")                          # still vague -> stop asking
    assert step.interrupt is None
    notes = step.state["brief"]["run_notes"]
    assert len(notes["questions_asked"]) >= 3
    assert any("Assumed" in a or "best interpretation" in a for a in notes["assumptions"])


def test_few_postings_broadens_twice_then_continues(fake_llm, adzuna):
    # Only a whole-country search with a long window finds anything.
    def volume(what, where, days):
        return 6 if (where == "" and days >= 120) else 2
    adzuna(FakeAdzuna(volume))
    step = start(build_graph(), {"role": "Data Analyst", "location": "Goa"}, "t-few")
    notes = step.state["brief"]["run_notes"]
    assert [a["attempt"] for a in notes["search_attempts"]] == [0, 1, 2]
    assert notes["broadened"] and notes["below_target"]
    assert "Thin data" in step.state["brief_markdown"]
    assert step.state["location_widened"] is True
    assert all(i["confidence"] != "High" for i in step.state["brief"]["insights"])


def test_zero_postings_still_produces_a_brief(fake_llm, adzuna):
    adzuna(FakeAdzuna(lambda *a: 0))
    step = start(build_graph(), {"role": "Data Analyst", "location": "Goa"}, "t-zero")
    b = step.state["brief"]
    assert b["run_notes"]["postings_analysed"] == 0
    assert b["recommendations"]["salary_band"]["low"] is None
    assert all(i["confidence"] == "Low" for i in b["insights"])


def test_more_than_200_postings_are_batched_in_parallel(fake_llm, adzuna, monkeypatch):
    monkeypatch.setenv("BATCH_SIZE", "50")
    adzuna(FakeAdzuna(lambda *a: 200))
    step = start(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, "t-big")
    n = step.state["stats"]["demand"]["postings"]
    assert n > 200
    batches = step.state["skill_results"]
    assert len(batches) == -(-n // 50)
    assert sorted(b["batch_id"] for b in batches) == list(range(len(batches)))
    # skills are counted once per posting and spelling variants merged
    top = {t["skill"]: t["postings"] for t in step.state["stats"]["skills"]["top_skills"]}
    assert "Postgres" not in top and top["PostgreSQL"] <= n


def test_rate_limit_is_retried(fake_llm, adzuna):
    fake = adzuna(FakeAdzuna(lambda *a: 60, fail_first=2))
    step = start(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, "t-429")
    assert step.state["brief"]["run_notes"]["postings_analysed"] > 0
    assert fake.calls > 2


def test_bad_credentials_stop_without_crashing(fake_llm, adzuna):
    adzuna(FakeAdzuna(lambda *a: 60, status=401))
    step = start(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, "t-401")
    notes = step.state["brief"]["run_notes"]
    assert notes["postings_analysed"] == 0
    assert len(notes["search_attempts"]) == 1      # no pointless broadening
    assert any("credentials" in e for e in notes["errors"])


def test_server_errors_exhaust_retries_gracefully(fake_llm, adzuna):
    adzuna(FakeAdzuna(lambda *a: 60, status=503))
    step = start(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, "t-503")
    assert step.state["brief"]["run_notes"]["postings_analysed"] == 0
    assert step.state["brief"]["run_notes"]["errors"]


def test_unsupported_country_gives_no_data_brief(fake_llm, adzuna):
    adzuna(FakeAdzuna(lambda *a: 60))
    graph = build_graph()
    step = start(graph, {"role": "Data Analyst", "location": "Reykjavik"}, "t-is")
    assert step.interrupt and step.interrupt["type"] == "clarify"
    step = resume(graph, "Iceland", "t-is")
    step = resume(graph, "", "t-is") if step.interrupt else step
    assert step.interrupt is None
    assert "not covered by Adzuna" in " ".join(step.state["brief"]["run_notes"]["errors"])


def test_plan_review_pause_edits_plan(fake_llm, adzuna):
    adzuna(FakeAdzuna(lambda *a: 60))
    graph = build_graph()
    ctx = ScoutContext(review_plan=True)
    step = start(graph, {"role": "Data Analyst", "location": "Bangalore"}, "t-plan", ctx)
    assert step.interrupt["type"] == "review_plan"
    step = resume(graph, {"action": "edit", "plan": {"title_variants": ["Data Analyst", "BI Analyst"],
                                                     "max_days_old": 14}}, "t-plan", ctx)
    attempts = step.state["brief"]["run_notes"]["search_attempts"]
    assert attempts[-1]["title_variants"] == ["Data Analyst", "BI Analyst"]
    assert attempts[-1]["max_days_old"] == 14


def test_store_remembers_currency_preference(fake_llm, adzuna):
    adzuna(FakeAdzuna(lambda *a: 60))
    store = InMemoryStore()
    graph = build_graph(store=store)
    ctx = ScoutContext(user_id="avisha")
    start(graph, {"role": "Data Analyst", "location": "Bangalore", "pay_period": "monthly"}, "t-m1", ctx)
    step = start(graph, {"role": "Data Analyst", "location": "Mumbai"}, "t-m2", ctx)
    assert step.state["stats"]["compensation"]["period"] == "monthly"
    assert any("saved preference" in a for a in step.state["brief"]["run_notes"]["assumptions"])


def test_malformed_llm_output_is_retried(adzuna):
    model = FakeLLM(malformed_once={"BriefDraft", "PlanDraft"})
    llm.set_model_factory(lambda name: model)
    adzuna(FakeAdzuna(lambda *a: 60))
    step = start(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, "t-malformed")
    assert model.calls["BriefDraft"] >= 2 and model.calls["PlanDraft"] == 2
    assert not step.state["brief"]["run_notes"]["errors"]


def test_fallback_model_is_used_when_primary_fails(adzuna, monkeypatch):
    broken, backup = FakeLLM(fail={"BriefDraft"}), FakeLLM()
    monkeypatch.setenv("FALLBACK_MODEL", "fake:backup")
    llm.set_model_factory(lambda name: backup if name == "fake:backup" else broken)
    adzuna(FakeAdzuna(lambda *a: 60))
    step = start(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, "t-fallback")
    assert backup.calls.get("BriefDraft") == 1
    assert "Template summary" not in step.state["brief"]["summary"]


def test_llm_outage_degrades_to_template_brief(adzuna):
    model = FakeLLM(fail={"ClarityCheck", "PlanDraft", "BatchSkillsOut", "BriefDraft", "TitleVariants", "tools"})
    llm.set_model_factory(lambda name: model)
    adzuna(FakeAdzuna(lambda *a: 60))
    step = start(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, "t-outage")
    b = step.state["brief"]
    assert b["run_notes"]["postings_analysed"] > 0      # tools were still called directly
    assert "Template summary" in b["summary"]
    assert b["run_notes"]["errors"]


def test_invented_numbers_trigger_a_corrective_retry(adzuna):
    model = FakeLLM(bad_numbers=True)
    llm.set_model_factory(lambda name: model)
    adzuna(FakeAdzuna(lambda *a: 60))
    step = start(build_graph(), {"role": "Data Analyst", "location": "Bangalore"}, "t-ground")
    assert model.calls["BriefDraft"] == 2
    assert "4567" not in step.state["brief"]["summary"]
