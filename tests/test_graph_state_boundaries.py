import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END

import graph


def test_state_counter_resets_malformed_persisted_values():
    assert graph._state_counter({"react_iterations": True}, "react_iterations") == 0
    assert graph._state_counter({"react_iterations": -1}, "react_iterations") == 0
    assert graph._state_counter({"react_iterations": "3"}, "react_iterations") == 0
    assert graph._state_counter({"react_iterations": graph._MAX_STATE_COUNTER + 1}, "react_iterations") == 0
    assert graph._state_counter({"react_iterations": 3}, "react_iterations") == 3


def test_state_counter_increment_saturates_at_persisted_contract_limit():
    maximum = graph._MAX_STATE_COUNTER
    assert graph._increment_state_counter({"unhealthy_count": maximum - 1}, "unhealthy_count") == maximum
    assert graph._increment_state_counter({"unhealthy_count": maximum}, "unhealthy_count") == maximum
    assert graph._increment_state_counter({"unhealthy_count": "corrupt"}, "unhealthy_count") == 1


def test_state_messages_recovers_only_valid_bounded_messages():
    first = HumanMessage(content="hello")
    last = AIMessage(content="world")
    assert graph._state_messages({"messages": "corrupt"}) == []
    assert graph._state_messages({"messages": [first, None, "bad", last]}) == [first, last]

    many = [HumanMessage(content=str(index)) for index in range(graph._MAX_STATE_MESSAGES + 3)]
    recovered = graph._state_messages({"messages": many})
    assert len(recovered) == graph._MAX_STATE_MESSAGES
    assert recovered[0].content == "3"


def test_state_session_date_rejects_noncanonical_or_hostile_values():
    assert graph._state_session_date({"session_date": "2026-09-19"}) == "2026-09-19"
    for value in (None, 20260919, "2026-9-19", "2026-02-30", "2026-09-19\n"):
        assert graph._state_session_date({"session_date": value}) == ""


def test_routes_fail_closed_on_malformed_persisted_values():
    assert graph.route_after_perception({"should_escalate": "false"}) == END
    assert graph.route_after_perception({"should_escalate": True}) == "decision"
    assert graph.route_after_perception({"healthy": True, "should_escalate": True}) == END
    assert graph.route_after_perception({"healthy": False, "should_escalate": False}) == END
    assert graph.route_after_perception({"healthy": "false", "should_escalate": True}) == END
    assert graph.route_after_decision({"messages": "corrupt"}) == END


def test_perception_rejects_contradictory_health_flags_without_updating_metrics():
    result = graph.perception_node(
        {
            "current_vision_text": "watching a movie",
            "timestamp": "2026-12-09 17:00:00",
            "healthy": True,
            "should_escalate": True,
            "unhealthy_count": 2,
            "consecutive_healthy": 4,
        }
    )

    assert result == {"should_escalate": False}


@pytest.mark.parametrize("vision_text", ["", "   ", None, ["structured"]])
def test_perception_rejects_empty_or_non_text_observations_without_updating_metrics(
    vision_text,
):
    result = graph.perception_node(
        {
            "current_vision_text": vision_text,
            "timestamp": "2026-12-21 17:00:00",
            "healthy": False,
            "should_escalate": True,
            "unhealthy_count": 2,
            "consecutive_healthy": 4,
        }
    )

    assert result == {"should_escalate": False}


def test_perception_normalizes_persisted_display_fields():
    result = graph.perception_node(
        {
            "current_vision_text": "working\nquietly\u200d",
            "timestamp": "2026-09-19\n17:00",
            "should_escalate": False,
        }
    )
    content = result["messages"][0].content
    assert "working quietly" in content
    assert "\u200d" not in content
    assert "2026-09-19 17:00" in content


def test_tool_call_names_reject_malformed_envelopes():
    with pytest.raises(ValueError):
        graph._tool_call_names("not-a-list")
    with pytest.raises(ValueError):
        graph._tool_call_names([None])
    with pytest.raises(ValueError):
        graph._tool_call_names([{"name": " bad"}])
    with pytest.raises(ValueError):
        graph._tool_call_names([{"name": "x"}] * (graph._MAX_TOOL_CALLS + 1))


def test_tool_call_names_preserve_valid_order():
    assert graph._tool_call_names([{"name": "observe_camera"}, {"name": "open_webpage"}]) == [
        "observe_camera",
        "open_webpage",
    ]


def test_executable_tool_calls_require_known_names_normalized_ids_and_json_arguments():
    calls = [{"id": "call-1", "name": "observe_camera", "args": {}}]
    assert graph._validated_tool_call_names(calls) == ["observe_camera"]

    invalid = [
        [{"id": "call-1", "name": "unknown_tool", "args": {}}],
        [{"name": "observe_camera", "args": {}}],
        [{"id": " padded ", "name": "observe_camera", "args": {}}],
        [{"id": "call-1", "name": "observe_camera", "args": []}],
        [{"id": "call-1", "name": "observe_camera", "args": {1: "not text"}}],
        [{"id": "call-1", "name": "observe_camera", "args": {"nested": {1: "not text"}}}],
        [{"id": "call-1", "name": "observe_camera", "args": {"values": (1, 2)}}],
        [{"id": "call-1", "name": "observe_camera", "args": {"value": float("nan")}}],
    ]
    for tool_calls in invalid:
        with pytest.raises(ValueError):
            graph._validated_tool_call_names(tool_calls)


def test_executable_tool_calls_reject_multiple_actions_per_decision():
    calls = [
        {"id": "call-1", "name": "observe_camera", "args": {}},
        {"id": "call-2", "name": "open_webpage", "args": {"url": "https://example.com"}},
    ]

    with pytest.raises(ValueError, match="at most 1"):
        graph._validated_tool_call_names(calls)


def test_executable_tool_calls_enforce_serialized_argument_budget():
    with pytest.raises(ValueError, match="at most"):
        graph._validated_tool_call_names(
            [{"id": "call-1", "name": "open_webpage", "args": {"url": "x" * 20_001}}]
        )


def test_executable_tool_calls_reject_cyclic_arguments_without_recursing():
    arguments = {}
    arguments["self"] = arguments

    with pytest.raises(ValueError, match="JSON object"):
        graph._validated_tool_call_names(
            [{"id": "call-1", "name": "observe_camera", "args": arguments}]
        )


def test_executable_tool_calls_enforce_argument_depth_budget():
    arguments = {}
    current = arguments
    for _ in range(graph._MAX_TOOL_ARGUMENT_DEPTH + 1):
        child = {}
        current["child"] = child
        current = child

    with pytest.raises(ValueError, match="JSON object"):
        graph._validated_tool_call_names(
            [{"id": "call-1", "name": "observe_camera", "args": arguments}]
        )


def test_executable_tool_calls_enforce_argument_node_budget():
    arguments = {"values": [None] * graph._MAX_TOOL_ARGUMENT_NODES}

    with pytest.raises(ValueError, match="JSON object"):
        graph._validated_tool_call_names(
            [{"id": "call-1", "name": "observe_camera", "args": arguments}]
        )


def test_repair_skips_malformed_persisted_tool_calls_without_crashing():
    message = AIMessage(content="hello")
    message.tool_calls = [None, {"id": 123, "name": "observe_camera"}]

    ordered, repairs = graph._reorder_and_repair([message])

    assert len(ordered) == 1
    assert ordered[0].tool_calls == []
    assert message.tool_calls == [None, {"id": 123, "name": "observe_camera"}]
    assert repairs == []


def test_repair_bounds_persisted_tool_calls_before_reusing_model_context():
    tool_calls = [
        {"id": f"call-{index}", "name": "observe_camera", "args": {}}
        for index in range(graph._MAX_TOOL_CALLS + 1)
    ]
    message = AIMessage(content="", tool_calls=tool_calls)

    ordered, repairs = graph._reorder_and_repair([message])

    assert len(ordered[0].tool_calls) == graph._MAX_TOOL_CALLS
    assert len(repairs) == graph._MAX_TOOL_CALLS
    assert all(repair.tool_call_id != f"call-{graph._MAX_TOOL_CALLS}" for repair in repairs)


def test_repair_keeps_first_persisted_response_for_duplicate_tool_call_id():
    call = AIMessage(
        content="",
        tool_calls=[{"id": "call-1", "name": "observe_camera", "args": {}}],
    )
    first = ToolMessage(content="original observation", tool_call_id="call-1")
    replay = ToolMessage(content="replayed observation", tool_call_id="call-1")

    ordered, repairs = graph._reorder_and_repair([call, first, replay])

    assert ordered == [call, first]
    assert replay not in ordered
    assert repairs == []


def test_repair_normalizes_persisted_response_ids_and_logs_safe_text(monkeypatch):
    call = AIMessage(
        content="",
        tool_calls=[{"id": "call-1", "name": "observe_camera", "args": {}}],
    )
    first = ToolMessage(content="original", tool_call_id="call-1\u200b")
    replay = ToolMessage(content="replayed", tool_call_id="call-1")
    logs = []
    monkeypatch.setattr(graph.console, "print", logs.append)

    ordered, repairs = graph._reorder_and_repair([call, first, replay])

    assert ordered[0] == call
    assert ordered[1].content == "original"
    assert ordered[1].tool_call_id == "call-1"
    assert ordered[1] is not first
    assert repairs == []
    assert len(logs) == 1
    assert "\u200b" not in logs[0]


def test_repair_normalizes_and_bounds_persisted_tool_response_content():
    call = AIMessage(
        content="",
        tool_calls=[{"id": "call-1", "name": "observe_camera", "args": {}}],
    )
    response = ToolMessage(
        content=" first\nsecond\u200b " + ("x" * graph._MAX_TOOL_RESPONSE_TEXT),
        tool_call_id="call-1",
    )

    ordered, repairs = graph._reorder_and_repair([call, response])

    assert ordered[0] is call
    assert ordered[1] is not response
    assert ordered[1].content.startswith("first second ")
    assert "\n" not in ordered[1].content
    assert "\u200b" not in ordered[1].content
    assert len(ordered[1].content) == graph._MAX_TOOL_RESPONSE_TEXT
    assert repairs == []


def test_repair_ignores_empty_tool_response_before_valid_duplicate():
    call = AIMessage(
        content="",
        tool_calls=[{"id": "call-1", "name": "observe_camera", "args": {}}],
    )
    empty = ToolMessage(content=[{"type": "image", "url": "ignored"}], tool_call_id="call-1")
    valid = ToolMessage(content="camera unavailable", tool_call_id="call-1")

    ordered, repairs = graph._reorder_and_repair([call, empty, valid])

    assert ordered == [call, valid]
    assert repairs == []


def test_repair_normalizes_persisted_call_ids_without_mutating_history():
    call = AIMessage(
        content="",
        tool_calls=[{"id": "call-1\u200b", "name": "observe_camera", "args": {}}],
    )
    response = ToolMessage(content="observation", tool_call_id="call-1")

    ordered, repairs = graph._reorder_and_repair([call, response])

    assert ordered[0] is not call
    assert ordered[0].tool_calls[0]["id"] == "call-1"
    assert ordered[1] is response
    assert call.tool_calls[0]["id"] == "call-1\u200b"
    assert repairs == []


def test_repair_drops_duplicate_and_malformed_persisted_calls():
    cyclic_args = {}
    cyclic_args["self"] = cyclic_args
    call = AIMessage(
        content="",
        tool_calls=[
            {"id": "call-1", "name": "observe_camera", "args": {}},
            {"id": "call-1", "name": "observe_camera", "args": {}},
        ],
    )
    call.tool_calls.extend(
        [
            {"id": "call-2", "name": "removed_tool", "args": {}},
            {"id": "call-3", "name": "observe_camera", "args": cyclic_args},
        ]
    )

    ordered, repairs = graph._reorder_and_repair([call])

    assert [item["id"] for item in ordered[0].tool_calls] == ["call-1"]
    assert [repair.tool_call_id for repair in repairs] == ["call-1"]


def test_repair_drops_tool_call_ids_reused_by_later_ai_messages():
    first_call = AIMessage(
        content="",
        tool_calls=[{"id": "call-1", "name": "observe_camera", "args": {}}],
    )
    response = ToolMessage(content="observation", tool_call_id="call-1")
    replayed_call = AIMessage(
        content="stale replay",
        tool_calls=[{"id": "call-1", "name": "observe_camera", "args": {}}],
    )

    ordered, repairs = graph._reorder_and_repair([first_call, response, replayed_call])

    assert ordered[0] is first_call
    assert ordered[1] is response
    assert ordered[2].content == "stale replay"
    assert ordered[2].tool_calls == []
    assert replayed_call.tool_calls[0]["id"] == "call-1"
    assert repairs == []
