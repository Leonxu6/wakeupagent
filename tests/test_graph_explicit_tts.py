import os
from unittest.mock import patch

from langchain_core.messages import AIMessage

import graph
import tools


class _Model:
    def __init__(self, response: AIMessage):
        self._response = response

    def invoke(self, _messages):
        return self._response


def test_plain_decision_text_does_not_invoke_tts_implicitly():
    model = _Model(AIMessage(content="Return to the task."))

    with (
        patch.object(graph, "_get_llm", return_value=model),
        patch.dict(os.environ, {"WAKEUP_ALLOW_TTS": "true"}),
        patch.object(tools.subprocess, "run") as run_subprocess,
    ):
        result = graph.decision_node({"messages": []})

    run_subprocess.assert_not_called()
    assert result["react_iterations"] == 0
    assert result["messages"][-1].content == "Return to the task."


def test_other_tool_decision_does_not_add_an_implicit_tts_action():
    response = AIMessage(
        content="Opening the requested page.",
        tool_calls=[
            {
                "name": "open_webpage",
                "args": {"url": "https://example.com"},
                "id": "call-browser-1",
                "type": "tool_call",
            }
        ],
    )
    model = _Model(response)

    with (
        patch.object(graph, "_get_llm", return_value=model),
        patch.dict(os.environ, {"WAKEUP_ALLOW_TTS": "true"}),
        patch.object(tools.subprocess, "run") as run_subprocess,
    ):
        result = graph.decision_node({"messages": []})

    run_subprocess.assert_not_called()
    assert result["react_iterations"] == 1
    assert result["messages"][-1].tool_calls[0]["name"] == "open_webpage"
