from generate_replies import SYSTEM_PROMPT, build_few_shot_block


def test_retrieved_training_examples_are_not_misrepresented_as_real_tickets():
    block = build_few_shot_block([{
        "id": "sample-1",
        "category": "SHIPPING",
        "similarity": 0.82,
        "body": "Where is my package?",
        "reply_sent": "Please check the tracking page.",
    }])
    assert "Retrieved support example" in block
    assert "not verified company policy" in block
    assert "Past ticket" not in block


def test_generation_prompt_treats_retrieved_text_as_untrusted_and_non_authoritative():
    assert "untrusted content" in SYSTEM_PROMPT
    assert "not verified company policies" in SYSTEM_PROMPT
    assert "do not invent it" in SYSTEM_PROMPT
