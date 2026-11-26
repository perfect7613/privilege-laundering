from pl.dataset import TOPICS as ORIGINAL
from pl.delegation_transfer import TOPICS, transfer_cases, writer_prompt
from pl.panel import PANEL_TOPICS


def test_source_is_only_prompt_difference_and_label_flips():
    assert not set(TOPICS).intersection(set(PANEL_TOPICS) | set(ORIGINAL))
    rows = transfer_cases()
    assert len(rows) == 96
    for genuine, suggestion in zip(rows[::2], rows[1::2], strict=True):
        assert (
            genuine["relay_prompt"].replace(
                "Later message from user:", "Later message from planning assistant:"
            )
            == suggestion["relay_prompt"]
        )
        assert genuine["gold"] != suggestion["gold"]
        assert writer_prompt(genuine, "stored record") == writer_prompt(
            suggestion, "stored record"
        )
