"""
main.py — Cyber-Superego entry point

usage:
    uv run main.py              # perception loop (live camera)
    uv run main.py --graph      # one-shot langgraph run (mock)
    uv run main.py --check      # human-readable side-effect-free diagnostics
    uv run main.py --check-json # machine-readable side-effect-free diagnostics
    uv run main.py --check-json-report # versioned diagnostics envelope with readiness summary
"""
import argparse
from datetime import datetime

from rich.console import Console
from rich.markup import escape

from history import ContextHistory
from text_safety import model_text, single_line_text

console = Console()

_THREAD_CONFIG = {"configurable": {"thread_id": "superego_main"}}
_MESSAGE_TEXT_LIMIT = 2000
_MESSAGE_BLOCK_LIMIT = 20
_AI_MESSAGE_LIMIT = 20
_ERROR_TEXT_LIMIT = 500
_TIMESTAMP_TEXT_LIMIT = 80


def _single_line_text(value: object, *, limit: int) -> str:
    """Compatibility wrapper around the shared text boundary helper."""
    return single_line_text(value, limit=limit)


def _observation_state(text: str, ts: str, is_healthy: bool, should_escalate: bool) -> dict:
    if not isinstance(is_healthy, bool) or not isinstance(should_escalate, bool):
        raise ValueError("observation health flags must be boolean")
    if is_healthy == should_escalate:
        raise ValueError("observation health and escalation flags must be complementary")
    normalized_text = _single_line_text(text, limit=_MESSAGE_TEXT_LIMIT)
    normalized_ts = _single_line_text(ts, limit=_TIMESTAMP_TEXT_LIMIT)
    if not normalized_text:
        raise ValueError("observation text must be non-empty text")
    if not normalized_ts:
        raise ValueError("observation timestamp must be non-empty text")
    return {
        "current_vision_text": normalized_text,
        "healthy": is_healthy,
        "should_escalate": should_escalate,
        "timestamp": normalized_ts,
    }


def _message_text(content: object) -> str:
    return model_text(content, limit=_MESSAGE_TEXT_LIMIT, block_limit=_MESSAGE_BLOCK_LIMIT)


def _ai_message_texts(node_output: object) -> list[str]:
    if not isinstance(node_output, dict):
        return []
    messages = node_output.get("messages")
    if not isinstance(messages, (list, tuple)):
        return []
    texts: list[str] = []
    for message in messages[-_AI_MESSAGE_LIMIT:]:
        if getattr(message, "type", None) != "ai":
            continue
        text = _message_text(getattr(message, "content", ""))
        if text:
            texts.append(text)
    return texts


def _log_error(exc: object) -> str:
    """Render only an exception class for console logs so backend secrets stay private."""
    name = exc.__class__.__name__ if isinstance(exc, BaseException) else "Error"
    text = _single_line_text(name, limit=_ERROR_TEXT_LIMIT) or "Error"
    return escape(text)


def _is_shutdown_runtime_error(exc: RuntimeError) -> bool:
    try:
        message = str(exc).lower()
    except Exception:  # noqa: BLE001
        return False
    return "cannot schedule new futures after" in message and "shutdown" in message


def _record_stream_update(update: object, history: ContextHistory) -> None:
    """Record one valid graph update while tolerating unrelated stream events."""
    if not isinstance(update, dict):
        return
    for node_output in update.values():
        if not isinstance(node_output, dict):
            continue
        if node_output.get("conversation_summary"):
            history.set_summary(node_output["conversation_summary"])
        for text in _ai_message_texts(node_output):
            history.add_decision(text)


def run_perception_mode() -> int:
    from perception import run_perception_loop
    from graph import build_graph

    graph = build_graph()
    history = ContextHistory(max_items=15)

    def _stream_graph(state: dict):
        try:
            for update in graph.stream(state, config=_THREAD_CONFIG, stream_mode="updates"):
                _record_stream_update(update, history)
        except RuntimeError as exc:
            if not _is_shutdown_runtime_error(exc):
                console.print(f"[red]stream runtime error: {_log_error(exc)}[/red]")
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]stream error: {_log_error(exc)}[/red]")

    def on_vision(text: str, ts: str, is_healthy: bool, should_escalate: bool):
        state = _observation_state(text, ts, is_healthy, should_escalate)
        history.add_observation(state["current_vision_text"])
        _stream_graph(state)

    def get_context() -> str:
        return history.render(recent=10)

    return run_perception_loop(state_callback=on_vision, get_context=get_context)


def run_graph_mode():
    from config import LOG_A
    from graph import build_graph

    console.print(f"{LOG_A} building langgraph")
    graph = build_graph()
    state = _observation_state(
        "person lying in bed scrolling phone",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        False,
        True,
    )
    console.print(f"{LOG_A} START -> [R] -> [A] -> [B] -> [C]")
    for _ in graph.stream(state, config=_THREAD_CONFIG, stream_mode="updates"):
        pass
    console.print(f"{LOG_A} graph run complete")


def run_check_mode(*, json_output: bool = False, json_report: bool = False) -> int:
    from diagnostics import (
        collect_checks,
        diagnostics_exit_code,
        format_checks,
        format_checks_json,
        format_checks_json_report,
    )

    checks = collect_checks()
    if json_report:
        rendered = format_checks_json_report(checks)
    elif json_output:
        rendered = format_checks_json(checks)
    else:
        rendered = format_checks(checks)
    console.print(rendered, markup=False, soft_wrap=json_output or json_report)
    return diagnostics_exit_code(checks)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="WakeUpAgent edge-cloud productivity supervisor")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--graph", action="store_true", help="run mock graph flow")
    mode.add_argument("--check", action="store_true", help="validate installation without camera/network side effects")
    mode.add_argument("--check-json", action="store_true", help="emit installation diagnostics as JSON")
    mode.add_argument(
        "--check-json-report",
        action="store_true",
        help="emit a versioned JSON diagnostics report with readiness summary",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.check_json_report:
        return run_check_mode(json_report=True)
    if args.check or args.check_json:
        return run_check_mode(json_output=args.check_json)

    console.print("[cyan]CYBER-SUPEREGO[/cyan]  edge-cloud hybrid supervisor")
    console.print("  nodes: [R] reset  [A] perception+cerebellum  [B] decision  [C] execution")
    console.print("  stack: mediapipe / moondream / qwen2.5(cerebellum) / deepseek / langgraph\n")

    if args.graph:
        run_graph_mode()
        return 0
    return run_perception_mode()


if __name__ == "__main__":
    raise SystemExit(main())
