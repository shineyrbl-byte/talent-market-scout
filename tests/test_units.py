"""Unit tests for the deterministic parts: salary, skills, dedupe, confidence."""

from scout import analysis, salary as sal
from scout.nodes import _pair_answers, ungrounded_numbers
from scout.skills import canonical, count_once_per_posting


def P(i, lo=None, hi=None, desc="", predicted=False, title="Data Analyst", company="Acme", loc="Bangalore"):
    return {"id": str(i), "title": title, "company": company, "location": loc, "description": desc,
            "salary_min": lo, "salary_max": hi, "salary_is_predicted": predicted}


def test_salary_period_detection_and_annualising():
    assert sal.detect_period(45, "USD") == "hourly"
    assert sal.detect_period(6000, "USD") == "monthly"
    assert sal.detect_period(90000, "USD") == "annual"
    assert sal.detect_period(60000, "INR") == "monthly"
    assert sal.detect_period(800000, "INR") == "annual"
    assert sal.detect_period(45, "USD", "Pay: $45 per hour") == "hourly"          # text cue
    assert sal.detect_period(90000, "USD", "Pay: $90,000 per hour") == "annual"   # cue implausible: ignored
    assert sal.detect_period(150000, "INR", "Rs 1,50,000 per month") == "monthly"
    assert sal.annualise(P(1, 40, 50), "USD")[0] == 45 * 2080
    assert sal.annualise(P(1, 50000, 70000), "INR")[0] == 60000 * 12


def test_salary_summary_excludes_predicted_missing_and_implausible():
    ps = [P(1, 600000, 800000), P(2, 900000, 1100000), P(3), P(4, 700000, 700000, predicted=True),
          P(5, 1, 2)]
    s = sal.summarise(ps, "INR")
    assert s["postings_with_pay"] == 2
    assert s["excluded"] == {"missing": 1, "predicted": 1, "implausible": 1}
    assert s["disclosure_share"] == 0.4
    assert s["median"] == 850000
    assert sal.summarise(ps, "INR", "monthly")["median"] == round(850000 / 12, 2)


def test_inr_formatting():
    assert sal.fmt_money(850000, "INR") == "₹8.5 L"
    assert sal.fmt_money(25000000, "INR") == "₹2.50 Cr"
    assert sal.fmt_money(95000, "USD") == "$95,000"


def test_skill_aliases_and_once_per_posting():
    assert canonical("Postgres") == canonical("PostgreSQL") == "PostgreSQL"
    assert canonical("MS Excel") == "Excel"
    assert canonical("python programming") == "Python"
    counts, where = count_once_per_posting({
        "a": ["Postgres", "PostgreSQL", "SQL"],     # same skill twice in one posting -> 1
        "b": ["postgresql", "Sql"],
        "c": ["Kafka"],
    })
    assert counts["PostgreSQL"] == 2 and counts["SQL"] == 2 and counts["Kafka"] == 1


def test_dedupe_and_relevance():
    raw = [P(1), P(1), P(2), P(3, title="Senior Data Analysts"), P(4, title="Data Engineer"),
           P(5, title="Analyst, Data & Insights", company="Other")]
    kept, stats = analysis.consolidate(raw, ["Data Analyst"])
    assert stats["duplicates_removed"] == 2          # same id, then same title+company+place
    assert stats["irrelevant_removed"] == 1          # Data Engineer
    assert {p["id"] for p in kept} == {"1", "3", "5"}


def test_confidence_thresholds():
    def stats(n, pay_n, spread, widened=False):
        return {"demand": {"postings": n}, "compensation": {"postings_with_pay": pay_n, "spread_ratio": spread},
                "skills": {"postings_with_skills": n}, "location_widened": widened}
    assert analysis.support_and_confidence("demand_volume", stats(80, 0, None))[1] == "High"
    assert analysis.support_and_confidence("demand_volume", stats(20, 0, None))[1] == "Medium"
    assert analysis.support_and_confidence("demand_volume", stats(5, 0, None))[1] == "Low"
    assert analysis.support_and_confidence("salary", stats(80, 40, 1.5))[1] == "High"
    assert analysis.support_and_confidence("salary", stats(80, 40, 3.0))[1] == "Medium"
    assert analysis.support_and_confidence("salary", stats(80, 4, 1.2))[1] == "Low"
    assert analysis.support_and_confidence("demand_volume", stats(80, 0, None, widened=True))[1] == "Medium"


def test_answer_pairing():
    qs = ["Which engineer?", "Which city?"]
    assert [x["answer"] for x in _pair_answers(qs, ["software", "Austin"])] == ["software", "Austin"]
    assert [x["answer"] for x in _pair_answers(qs, {"Which city?": "Austin"})] == ["", "Austin"]
    assert _pair_answers(qs, "software in Austin")[0]["answer"] == "software in Austin"
    assert _pair_answers(["Q?"], "idk")[0]["answer"] == ""


def test_grounding_check():
    allowed = {120.0, 0.45, 45.0, 850000.0}
    assert ungrounded_numbers("120 postings, 45% disclose pay, top 5 employers", allowed) == []
    assert ungrounded_numbers("pay rose 37% this year", allowed) == ["37"]


def test_misleading_text_cue_falls_back_to_magnitude():
    # "monthly" in the snippet (e.g. "monthly reports") must not turn 16 L/yr into 1.9 Cr/yr
    assert sal.detect_period(1600000, "INR", "Prepare monthly reports in Excel") == "annual"
    assert sal.detect_period(60000, "INR", "Stipend 60,000 per month") == "monthly"
    assert sal.detect_period(900000, "INR", "Join at 5 p.m. for the PM sync") == "annual"


def test_skill_variants_merged():
    assert canonical("Artificial Intelligence") == canonical("AI") == "AI"
    assert canonical(".NET") == canonical("dotnet") == ".NET"
    assert canonical("Analytics") == canonical("data analytics") == "Data Analytics"
    assert canonical("Python.") == "Python"
