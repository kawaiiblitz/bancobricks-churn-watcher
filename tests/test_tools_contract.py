"""Hermetic tests for the shared core (no workspace needed)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pytest
from churn_watcher_core.config import Settings
from churn_watcher_core.prompts import PROMPTS, system_prompt
from churn_watcher_core.publisher import slack_payload
from churn_watcher_core.tools import alert_key, initial_status


def test_settings_defaults_and_names():
    s = Settings(catalog="cat")
    assert s.uc_function_names == ["cat.agent_tools.detect_churn_anomalies", "cat.agent_tools.decompose_churn_change",
                                   "cat.agent_tools.get_business_context", "cat.agent_tools.get_at_risk_customers"]
    assert s.drafts_table == "cat.agent_tools.alert_drafts"
    assert s.knowledge_index == "cat.bb_gold.knowledge_index"


def test_rollout_mode_validated():
    with pytest.raises(ValueError):
        Settings(rollout_mode="yolo")


@pytest.mark.parametrize("mode,sev,expected", [("shadow", "high", "SHADOW"), ("gated", "low", "PROPOSED"),
                                               ("auto", "low", "APPROVED"), ("auto", "medium", "PROPOSED")])
def test_initial_status(mode, sev, expected):
    assert initial_status(mode, sev) == expected


def test_alert_key_is_day_level():
    assert alert_key("account_closures", "Monterrey", "2026-12-01 00:00:00", "spike") == "account_closures|Monterrey|2026-12-01|spike"


def test_prompts_render_in_spanish():
    for v in PROMPTS:
        p = system_prompt(v, as_of_date="2026-12-08", data_end_date="2026-12-07")
        assert "2026-12-08" in p and "{" not in p and "BancoBricks" in p
    assert "propose_retention_alert" in PROMPTS["v2"] and "get_at_risk_customers" in PROMPTS["v2"]


def test_slack_payload_has_retention_line():
    actions = json.dumps({"offer_id": "O01", "offer": "Fee waiver 6 months", "customers_high_risk_pct": 31.5,
                          "approval_level": "retention_analyst"})
    p = slack_payload(":rotating_light: Cierres payroll Monterrey +70%", "cuerpo", "high", actions)
    texts = json.dumps(p, ensure_ascii=False)
    assert "O01" in texts and "31.5%" in texts and p["blocks"][0]["type"] == "header"


def test_sql_files_have_no_customer_names():
    banned = ("bitso", "bitizen", "buen fin")
    for f in (ROOT / "notebooks" / "Includes" / "sql").glob("*.sql"):
        text = f.read_text().lower()
        assert not any(b in text for b in banned), f.name
