"""A helper call (a title, a summary) on a spent Nous plan follows ``fallback.on_usage_window``, as the chat does."""
from unittest.mock import MagicMock, patch

import pytest

from agent.auxiliary_client import call_llm
from hermes_constants import get_hermes_home
from tests.agent.test_auxiliary_error_policy import sdk

_PLAN_LIMIT = "usage_window_and_credits_exhausted"
_BACKUP = "{provider: custom, model: backup, base_url: 'http://127.0.0.1:9/v1', api_key: k}"
_SAME_CHAT = {"provider": "nous", "model": "big"}


@pytest.mark.parametrize(("config", "helper", "chat", "code", "answered_by"), [
    pytest.param("", "auto", _SAME_CHAT, _PLAN_LIMIT, None, id="default-stops"),
    pytest.param("fallback: {on_usage_window: true}", "auto", _SAME_CHAT, _PLAN_LIMIT, "backup", id="opted-in"),
    pytest.param("", "auto", _SAME_CHAT, "", "backup", id="out-of-credits-unchanged"),
    pytest.param(f"auxiliary: {{title_generation: {{fallback_chain: [{_BACKUP.replace('backup', 'own')}]}}}}",
                 "auto", _SAME_CHAT, _PLAN_LIMIT, "own", id="helpers-own-backup"),
    pytest.param("", "nous", {"provider": "openrouter", "model": "chat-model"}, _PLAN_LIMIT, "chat-model", id="chat-elsewhere"),
    pytest.param("", "nous", {"provider": "nous", "model": "free"}, _PLAN_LIMIT, "free", id="chat-on-another-nous-model"),
])
def test_only_the_users_choice_moves_a_helper_off_a_spent_plan(config, helper, chat, code, answered_by):
    (get_hermes_home() / "config.yaml").write_text(f"fallback_providers: [{_BACKUP}]\n{config}\n", encoding="utf-8")
    nous = MagicMock(base_url="https://inference-api.nousresearch.com/v1", api_key="sk-nous")
    nous.chat.completions.create.side_effect = sdk(402, "Usage window used up", wrapped=True, code=code)
    used = []

    def resolve(provider=None, model=None, **_kw):
        client = MagicMock(base_url=f"https://{provider}.test/v1", api_key="k")
        client.chat.completions.create.side_effect = lambda **kw: used.append(kw["model"]) or MagicMock()
        return client, model

    with (patch("agent.auxiliary_client._get_cached_client", return_value=(nous, "big")),
          patch("agent.auxiliary_client.resolve_provider_client", side_effect=resolve),
          patch("agent.auxiliary_client._recover_provider_pool", return_value=False),
          patch("agent.auxiliary_client._validate_llm_response", side_effect=lambda resp, _task, **_kw: resp),
          patch("agent.auxiliary_client._mark_provider_unhealthy") as benched):
        try:
            call_llm("title_generation", provider=helper, model="big", main_runtime=chat,
                     messages=[{"role": "user", "content": "hi"}])
        except Exception as exc:
            assert "Usage window used up" in str(exc)
    assert used == ([answered_by] if answered_by else [])
    assert benched.called is (code != _PLAN_LIMIT or bool("on_usage_window" in config))  # Nous answers again after a top-up
