import unittest
from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import HumanMessage, RemoveMessage

import graph
from main import _observation_state


class FixedDate(date):
    @classmethod
    def today(cls):
        return cls(2026, 8, 1)


def test_failed_report_does_not_claim_date_before_replayed_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "daily.md"
    monkeypatch.setattr(graph, "DAILY_REPORT_PATH", str(path))
    monkeypatch.setattr(graph, "date", FixedDate)
    state = {
        "messages": [HumanMessage(content="previous observation", id="message-1")],
        "session_date": "2026-07-31",
        "unhealthy_count": 2,
    }
    llm = SimpleNamespace()
    monkeypatch.setattr(graph, "_get_llm_plain", lambda: llm)

    def unavailable(_messages):
        raise TimeoutError("model unavailable")

    llm.invoke = unavailable
    failed = graph.daily_reset_node(state)
    assert failed["messages"] == []
    assert not path.exists()

    llm.invoke = lambda _messages: SimpleNamespace(content="completed report")
    retried = graph.daily_reset_node(state)
    assert path.read_text(encoding="utf-8") == "\n## 2026-07-31\ncompleted report\n"
    assert [message.id for message in retried["messages"]] == ["message-1"]


class DailyResetTests(unittest.TestCase):
    @patch.object(graph, "_save_daily_report")
    @patch.object(graph, "_generate_daily_report")
    def test_first_run_initializes_without_empty_report(self, generate_report, save_report):
        with patch.object(graph, "date", FixedDate):
            result = graph.daily_reset_node({"messages": []})

        self.assertEqual(result["session_date"], "2026-08-01")
        self.assertEqual(result["unhealthy_count"], 0)
        self.assertEqual(result["consecutive_healthy"], 0)
        self.assertEqual(result["react_iterations"], 0)
        generate_report.assert_not_called()
        save_report.assert_not_called()

    def test_same_day_is_a_noop(self):
        with patch.object(graph, "date", FixedDate):
            result = graph.daily_reset_node({"session_date": "2026-08-01"})

        self.assertEqual(result, {})

    @patch.object(graph, "_save_daily_report")
    @patch.object(graph, "_generate_daily_report")
    def test_future_checkpoint_resets_without_future_dated_report(
        self, generate_report, save_report
    ):
        state = {
            "messages": [HumanMessage(content="preserve this", id="message-1")],
            "session_date": "2026-08-02",
            "unhealthy_count": 2,
            "consecutive_healthy": 3,
            "react_iterations": 4,
            "conversation_summary": "preserve this summary",
        }

        with patch.object(graph, "date", FixedDate):
            result = graph.daily_reset_node(state)

        self.assertEqual(
            result,
            {
                "session_date": "2026-08-01",
                "unhealthy_count": 0,
                "consecutive_healthy": 0,
                "react_iterations": 0,
            },
        )
        generate_report.assert_not_called()
        save_report.assert_not_called()

    @patch.object(graph, "_save_daily_report")
    @patch.object(graph, "_generate_daily_report", return_value="daily summary")
    def test_new_day_archives_previous_state(self, generate_report, save_report):
        message = HumanMessage(content="previous observation", id="message-1")
        state = {
            "messages": [message],
            "session_date": "2026-07-31",
            "unhealthy_count": 2,
            "consecutive_healthy": 3,
            "react_iterations": 4,
        }

        with patch.object(graph, "date", FixedDate):
            result = graph.daily_reset_node(state)

        generate_report.assert_called_once_with([message], "2026-07-31", state)
        save_report.assert_called_once_with("daily summary", "2026-07-31")
        self.assertEqual(result["session_date"], "2026-08-01")
        self.assertEqual(result["conversation_summary"], "daily summary")
        self.assertEqual(result["unhealthy_count"], 0)
        self.assertEqual(result["consecutive_healthy"], 0)
        self.assertEqual(result["react_iterations"], 0)
        self.assertEqual(len(result["messages"]), 1)
        self.assertIsInstance(result["messages"][0], RemoveMessage)
        self.assertEqual(result["messages"][0].id, "message-1")

    @patch.object(graph.console, "print")
    @patch.object(graph, "_save_daily_report", side_effect=OSError("private path"))
    @patch.object(graph, "_generate_daily_report", return_value="recoverable summary")
    def test_new_day_continues_and_preserves_messages_when_report_write_fails(
        self, generate_report, save_report, print_log
    ):
        message = HumanMessage(content="previous observation", id="message-1")
        state = {
            "messages": [message],
            "session_date": "2026-07-31",
            "unhealthy_count": 2,
        }

        with patch.object(graph, "date", FixedDate):
            result = graph.daily_reset_node(state)

        generate_report.assert_called_once_with([message], "2026-07-31", state)
        save_report.assert_called_once_with("recoverable summary", "2026-07-31")
        self.assertEqual(result["session_date"], "2026-08-01")
        self.assertEqual(result["conversation_summary"], "recoverable summary")
        self.assertEqual(result["messages"], [])
        self.assertEqual(result["unhealthy_count"], 0)
        rendered = " ".join(str(call.args[0]) for call in print_log.call_args_list)
        self.assertIn("OSError", rendered)
        self.assertNotIn("private path", rendered)

    @patch.object(graph.console, "print")
    @patch.object(graph, "_save_daily_report")
    @patch.object(graph, "_get_llm_plain", side_effect=TimeoutError("private endpoint"))
    def test_new_day_preserves_messages_when_report_generation_fails(
        self, get_llm, save_report, print_log
    ):
        message = HumanMessage(content="previous observation", id="message-1")
        state = {
            "messages": [message],
            "session_date": "2026-07-31",
            "unhealthy_count": 2,
            "conversation_summary": "last usable summary",
        }

        with patch.object(graph, "date", FixedDate):
            result = graph.daily_reset_node(state)

        save_report.assert_not_called()
        self.assertEqual(result["messages"], [])
        self.assertNotIn("conversation_summary", result)
        self.assertEqual(result["session_date"], "2026-08-01")
        self.assertEqual(result["unhealthy_count"], 0)
        rendered = " ".join(str(call.args[0]) for call in print_log.call_args_list)
        self.assertIn("TimeoutError", rendered)
        self.assertNotIn("private endpoint", rendered)

    def test_observation_input_preserves_checkpointed_daily_state(self):
        result = _observation_state("reading", "12:00:00", True, False)

        self.assertNotIn("session_date", result)
        self.assertEqual(result["current_vision_text"], "reading")
        self.assertTrue(result["healthy"])
        self.assertFalse(result["should_escalate"])


if __name__ == "__main__":
    unittest.main()
