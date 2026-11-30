import json

from g4f.har import sanitize_har_text, strip_har_binary


def test_strip_har_binary_keeps_non_dict_log():
    har = {"log": None}
    assert strip_har_binary(har) == {"log": None}


def test_sanitize_har_text_keeps_non_dict_log():
    text = '{"log": "invalid"}'
    assert json.loads(sanitize_har_text(text)) == {"log": "invalid"}
