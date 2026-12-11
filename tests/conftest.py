import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scout import jobs_api, llm  # noqa: E402
from tests.fakes import FakeAdzuna, FakeLLM  # noqa: E402


@pytest.fixture(autouse=True)
def offline_env(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "test")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test")
    monkeypatch.setenv("LLM_MODEL", "fake:model")
    monkeypatch.delenv("FALLBACK_MODEL", raising=False)
    monkeypatch.setattr(jobs_api, "_sleep", lambda s: None)
    yield
    llm.set_model_factory(None)


@pytest.fixture
def fake_llm():
    model = FakeLLM()
    llm.set_model_factory(lambda name: model)
    return model


@pytest.fixture
def adzuna(monkeypatch):
    def install(fake: FakeAdzuna) -> FakeAdzuna:
        monkeypatch.setattr(jobs_api.requests, "get", fake)
        return fake
    return install
