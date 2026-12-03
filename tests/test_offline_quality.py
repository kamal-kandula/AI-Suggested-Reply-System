import json
from pathlib import Path

from evaluate import check_rules
from validate_metric import degrade_reply


def test_rule_checker_rewards_required_facts_and_structure():
    email = {
        "id": "case-001",
        "category": "shipping_delay",
        "urgency": "normal",
        "customer_name": "Sam Rivera",
        "subject": "Package delayed",
        "body": "My package has not moved for three days.",
        "required_facts": [
            "acknowledge the delay",
            "mention checking with carrier or providing an update",
        ],
    }
    reply = """Hi Sam,

I'm sorry about the delay. I understand this is frustrating.
I'll check with the carrier and send you a tracking update within one business day. If the parcel is still delayed, I'll explain the available next steps and keep you informed.

Best,
Support Team"""

    result = check_rules(email, reply)

    assert result["has_greeting"] is True
    assert result["has_signoff"] is True
    assert result["no_placeholders"] is True
    assert result["facts_coverage_ratio"] == 1.0
    assert result["rule_score_0_1"] == 1.0


def test_rule_checker_flags_missing_required_facts():
    email = {
        "id": "case-002",
        "category": "shipping_delay",
        "urgency": "normal",
        "customer_name": "Sam Rivera",
        "subject": "Package delayed",
        "body": "My package has not moved.",
        "required_facts": [
            "acknowledge the delay",
            "mention checking with carrier or providing an update",
        ],
    }
    reply = "Hi Sam,\n\nThanks for writing.\n\nBest,\nSupport Team"

    result = check_rules(email, reply)

    assert result["facts_coverage_ratio"] == 0.0
    assert result["rule_score_0_1"] < 1.0


def test_degrade_reply_removes_middle_resolution_content():
    reply = """Hi Sam,

I'm sorry about the delay. I understand this is frustrating.
I'll check with the carrier and send you a tracking update within one business day.

Best,
Support Team"""

    degraded = degrade_reply(reply)

    assert "Hi Sam" in degraded
    assert "Support Team" in degraded
    assert "check with the carrier" not in degraded
