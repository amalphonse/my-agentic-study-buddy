"""The "How to use" guide: structure, accessibility wiring, and no drift from the real defaults."""

import re

from buddy.config import Settings
from api.app import STATIC_DIR

HTML = (STATIC_DIR / "index.html").read_text()
JS = (STATIC_DIR / "app.js").read_text()


def fills():
    return {m.group(1): m.group(2) for m in re.finditer(r'data-fill="(\w+)">([^<]*)<', HTML)}


def test_guide_covers_uploads_search_quiz_and_summary():
    text = re.sub(r"<[^>]+>", " ", HTML.split('id="panel-guide"', 1)[1]).lower()
    for topic in ("upload", "web search", "quiz", "summar", "privacy", "sources", "messages per day", "scanned"):
        assert topic in text, f"the guide should explain: {topic}"


def test_tabs_are_wired_for_assistive_technology():
    assert 'role="tablist"' in HTML and HTML.count('role="tab"') == 2 and HTML.count('role="tabpanel"') == 2
    for target in re.findall(r'aria-controls="([^"]+)"', HTML):
        assert f'id="{target}"' in HTML
    for labelled in re.findall(r'aria-labelledby="([^"]+)"', HTML):
        assert f'id="{labelled}"' in HTML
    assert 'aria-selected="true"' in HTML and 'tabindex="-1"' in HTML  # exactly one tab is in the tab order


def test_every_dynamic_value_in_the_guide_is_filled_by_the_script():
    keys = set(fills())
    assert keys, "the guide should show live numbers"
    for k in keys:
        assert f"{k}:" in JS, f"app.js never fills data-fill={k}"


def test_example_buttons_and_links_point_at_real_things():
    for prompt in re.findall(r'data-prompt="([^"]+)"', HTML):
        assert len(prompt) > 10
    for target in re.findall(r'data-goto="(\w+)"', HTML):
        assert f'id="panel-{target}"' in HTML


def test_defaults_written_in_the_guide_match_the_real_default_settings():
    s, f = Settings(), fills()
    assert f["max_mb"] == str(s.upload_max_mb) and f["max_pages"] == str(s.upload_max_pages)
    assert f["max_files"] == str(s.upload_max_files) and f["ttl_minutes"] == str(s.upload_ttl_minutes)
    assert f["daily_messages"] == str(s.daily_user_cap) and f["daily_web_cap"] == str(s.daily_web_cap)
    assert f["max_message_chars"] == str(s.max_input_chars)


def test_features_that_may_be_switched_off_start_hidden_so_the_guide_never_overclaims():
    assert re.search(r'class="if-web" hidden', HTML) and re.search(r'id="g-upload" class="if-uploads" hidden', HTML)
    assert 'class="if-no-web"' in HTML and 'class="if-no-web" hidden' not in HTML  # the safe default is visible


def test_guide_makes_no_promise_the_code_does_not_keep():
    text = HTML.lower()
    assert "never put into a web search" not in text and "guarantee" not in text
    assert "don't upload confidential" in text or "do not upload confidential" in text  # honest about OpenAI processing
