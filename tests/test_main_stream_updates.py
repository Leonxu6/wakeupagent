from langchain_core.messages import AIMessage

from history import ContextHistory
from main import _record_stream_update


def test_non_mapping_stream_event_is_ignored_without_losing_later_updates():
    history = ContextHistory(max_items=4)

    _record_stream_update(["custom", "event"], history)
    _record_stream_update(
        {
            "decision": {
                "conversation_summary": "focused after reminder",
                "messages": [AIMessage(content="Return to the planned task")],
            }
        },
        history,
    )

    assert history.render() == (
        "Summary: focused after reminder\n\n"
        "Recent history:\n[Brain] Return to the planned task"
    )


def test_malformed_node_output_does_not_hide_valid_sibling_update():
    history = ContextHistory(max_items=4)

    _record_stream_update(
        {
            "metadata": "heartbeat",
            "decision": {"messages": [AIMessage(content="Take a short movement break")]},
        },
        history,
    )

    assert history.render() == "Recent history:\n[Brain] Take a short movement break"
