"""Long-term memory with a LangGraph Store.

The checkpointer remembers one *thread* (one run). The Store remembers things
*across* runs, keyed by user: here, the reporting currency and pay period. If a user
asks for monthly INR once, later runs default to that without asking.

Namespace: ("users", <user_id>, "preferences"), key "defaults".
"""

from __future__ import annotations

from typing import Any

from langgraph.store.base import BaseStore

PREF_FIELDS = ("currency", "pay_period")


def _ns(user_id: str) -> tuple[str, ...]:
    return ("users", user_id or "default", "preferences")


def load_prefs(store: BaseStore | None, user_id: str) -> dict[str, Any]:
    if store is None:
        return {}
    item = store.get(_ns(user_id), "defaults")
    return dict(item.value) if item else {}


def save_prefs(store: BaseStore | None, user_id: str, updates: dict[str, Any]) -> None:
    if store is None:
        return
    clean = {k: v for k, v in updates.items() if k in PREF_FIELDS and v}
    if not clean:
        return
    current = load_prefs(store, user_id)
    current.update(clean)
    store.put(_ns(user_id), "defaults", current)
