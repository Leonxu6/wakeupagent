"""
graph.py — LangGraph 状态机定义 v3
架构：daily_reset → perception → decision ⇌ execution(ToolNode, ReAct loop)
特性：
  - SqliteSaver 持久化 checkpointer（跨进程状态保存）
  - qwen2.5 小脑替代 Planner，动态路由决策
  - trim_messages 防止 context 爆炸，summarize 做记忆压缩
  - ToolNode 原生 ReAct 循环（execution → decision），最多 4 轮
  - 每日自动清空 + 生成日报存档
"""
from __future__ import annotations

import fcntl
import json
import os
import stat
from datetime import datetime, date
from pathlib import Path
from typing import Annotated

from langchain_core.messages import (
    BaseMessage, HumanMessage, AIMessage, SystemMessage, RemoveMessage,
    ToolMessage, trim_messages,
)
from langchain_openai import ChatOpenAI
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from rich.console import Console
from typing_extensions import TypedDict, NotRequired

from config import (
    LOG_A, LOG_B, LOG_C,
    DEEPSEEK_API_KEY, DEEPSEEK_MODEL, DEEPSEEK_BASE_URL,
    CHECKPOINT_DB_PATH, DAILY_REPORT_PATH,
    CONTEXT_MAX_MESSAGES, SUMMARIZE_THRESHOLD, REACT_MAX_ITERATIONS,
)
from text_safety import model_text, single_line_text
from tools import ALL_TOOLS

LOG_PERCEPTION = LOG_A
LOG_DECISION   = LOG_B
LOG_EXECUTION  = LOG_C
LOG_RESET      = "[blue][R][/blue]"

console = Console()
_ERROR_DETAIL_LIMIT = 120
_REPORT_TEXT_LIMIT = 1000
_REPORT_ENTRY_MAX_BYTES = 4096
_REPORT_FILE_MAX_BYTES = 5 * 1024 * 1024
_SUMMARY_TEXT_LIMIT = 2000
_SUMMARY_BATCH_MESSAGES = 20
_SUMMARY_RECENT_MESSAGES = 5
_RESPONSE_TEXT_LIMIT = 2000
_MAX_TOOL_CALLS = 20
_MAX_EXECUTABLE_TOOL_CALLS = 1
_MAX_TOOL_NAME = 80
_MAX_TOOL_CALL_ID = 200
_MAX_TOOL_RESPONSE_TEXT = 5_000
_MAX_TOOL_ARGUMENT_BYTES = 20_000
_MAX_TOOL_ARGUMENT_DEPTH = 32
_MAX_TOOL_ARGUMENT_NODES = 2_000
_MAX_STATE_COUNTER = 10_000
_MAX_STATE_MESSAGES = 10_000
_MAX_VISION_TEXT = 2000
_MAX_TIMESTAMP_TEXT = 80
_CHECKPOINT_LOCK_TIMEOUT_SEC = 30.0
_KNOWN_TOOL_NAMES = frozenset(tool.name for tool in ALL_TOOLS)


def _persistence_path(path: Path, *, field: str) -> Path:
    """Return an absolute path after rejecting symbolic links in existing parents."""
    try:
        absolute = Path(os.path.abspath(path))
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"{field} path is invalid") from exc
    current = Path(absolute.anchor)
    for part in absolute.parts[1:-1]:
        current /= part
        try:
            metadata = current.lstat()
        except FileNotFoundError:
            break
        except OSError as exc:
            raise ValueError(f"{field} parent metadata is unreadable") from exc
        if stat.S_ISLNK(metadata.st_mode):
            raise ValueError(f"{field} parent must not be a symbolic link")
        if not stat.S_ISDIR(metadata.st_mode):
            raise ValueError(f"{field} parent must be a directory")
    return absolute


def _safe_error_detail(exc: object) -> str:
    """Return a bounded error class label without backend message contents."""
    name = exc.__class__.__name__ if isinstance(exc, BaseException) else "Error"
    return name[:_ERROR_DETAIL_LIMIT]


def _state_counter(state: object, field: str, *, maximum: int = _MAX_STATE_COUNTER) -> int:
    """Read one persisted non-negative counter, resetting malformed state to zero."""
    if not isinstance(state, dict):
        return 0
    value = state.get(field, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > maximum:
        return 0
    return value


def _increment_state_counter(state: object, field: str, *, maximum: int = _MAX_STATE_COUNTER) -> int:
    """Increment one counter without persisting a value its reader will reject later."""
    current = _state_counter(state, field, maximum=maximum)
    return min(current + 1, maximum)


def _state_messages(state: object) -> list[BaseMessage]:
    """Recover a bounded sequence of valid LangChain messages from persisted state."""
    if not isinstance(state, dict):
        return []
    value = state.get("messages", [])
    if not isinstance(value, (list, tuple)):
        return []
    recent = value[-_MAX_STATE_MESSAGES:]
    return [message for message in recent if isinstance(message, BaseMessage)]


def _state_session_date(state: object) -> str:
    """Return a canonical persisted ISO date, or an empty sentinel when state is corrupt."""
    if not isinstance(state, dict):
        return ""
    value = state.get("session_date", "")
    if not isinstance(value, str) or len(value) != 10:
        return ""
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return ""
    return value if parsed.isoformat() == value else ""


def _state_observation_flags(state: object) -> tuple[bool, bool]:
    """Return ``(valid, should_escalate)`` for new and legacy graph inputs."""
    if not isinstance(state, dict):
        return False, False
    should_escalate = state.get("should_escalate")
    if not isinstance(should_escalate, bool):
        return False, False
    if "healthy" not in state:
        return True, should_escalate
    healthy = state.get("healthy")
    if not isinstance(healthy, bool) or healthy == should_escalate:
        return False, False
    return True, should_escalate


def _tool_call_names(tool_calls: object) -> list[str]:
    """Validate the bounded tool-call envelope returned by the model."""
    if not isinstance(tool_calls, (list, tuple)):
        raise ValueError("tool calls must be a list or tuple")
    if len(tool_calls) > _MAX_TOOL_CALLS:
        raise ValueError(f"tool calls must contain at most {_MAX_TOOL_CALLS} values")
    names: list[str] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            raise ValueError("tool calls must contain objects")
        name = single_line_text(call.get("name"), limit=_MAX_TOOL_NAME)
        if not name or name != call.get("name"):
            raise ValueError("tool call names must be normalized text")
        names.append(name)
    return names


def _strict_json_shape(value: object) -> bool:
    """Validate JSON structure iteratively so hostile depth cannot exhaust Python's stack."""
    stack: list[tuple[object, int, bool]] = [(value, 0, False)]
    active_containers: set[int] = set()
    nodes = 0
    while stack:
        current, depth, leaving = stack.pop()
        if leaving:
            active_containers.remove(id(current))
            continue
        nodes += 1
        if nodes > _MAX_TOOL_ARGUMENT_NODES or depth > _MAX_TOOL_ARGUMENT_DEPTH:
            return False
        if type(current) is str:
            continue
        if current is None or type(current) in {int, float, bool}:
            continue
        if type(current) not in {list, dict}:
            return False
        container_id = id(current)
        if container_id in active_containers:
            return False
        active_containers.add(container_id)
        stack.append((current, depth, True))
        if type(current) is dict:
            if not all(isinstance(key, str) for key in current):
                return False
            nodes += len(current)
            if nodes > _MAX_TOOL_ARGUMENT_NODES:
                return False
            children = list(current.values())
        else:
            children = list(current)
        if len(children) > _MAX_TOOL_ARGUMENT_NODES - nodes:
            return False
        stack.extend((item, depth + 1, False) for item in reversed(children))
    return True


def _validated_tool_call_names(tool_calls: object) -> list[str]:
    """Validate executable model output before it can reach ``ToolNode``."""
    names = _tool_call_names(tool_calls)
    if len(names) > _MAX_EXECUTABLE_TOOL_CALLS:
        raise ValueError(
            f"executable tool calls must contain at most {_MAX_EXECUTABLE_TOOL_CALLS} value"
        )
    seen_ids: set[str] = set()
    for index, (call, name) in enumerate(zip(tool_calls, names)):
        if name not in _KNOWN_TOOL_NAMES:
            raise ValueError(f"tool call {index} names an unavailable tool")
        raw_id = call.get("id") if "id" in call else call.get("tool_call_id")
        call_id = single_line_text(raw_id, limit=_MAX_TOOL_CALL_ID)
        if not call_id or call_id != raw_id:
            raise ValueError(f"tool call {index} id must be normalized bounded text")
        if call_id in seen_ids:
            raise ValueError(f"tool call {index} reuses an earlier id")
        seen_ids.add(call_id)

        arguments = call.get("args")
        if not isinstance(arguments, dict) or not _strict_json_shape(arguments):
            raise ValueError(f"tool call {index} arguments must be a JSON object with text keys")
        try:
            encoded = json.dumps(
                arguments,
                ensure_ascii=False,
                sort_keys=True,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
        except (OverflowError, TypeError, ValueError, RecursionError) as exc:
            raise ValueError(f"tool call {index} arguments must be strict JSON") from exc
        if len(encoded) > _MAX_TOOL_ARGUMENT_BYTES:
            raise ValueError(
                f"tool call {index} arguments must be at most {_MAX_TOOL_ARGUMENT_BYTES} bytes"
            )
    return names


# ── 全局状态定义 ──────────────────────────────────────────────
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    current_vision_text: NotRequired[str]
    healthy:             NotRequired[bool]
    timestamp:           NotRequired[str]
    should_escalate:     NotRequired[bool]
    react_iterations:    NotRequired[int]
    session_date:        NotRequired[str]
    unhealthy_count:     NotRequired[int]
    consecutive_healthy: NotRequired[int]
    conversation_summary: NotRequired[str]


_llm_with_tools = None

def _get_llm():
    global _llm_with_tools
    if _llm_with_tools is None:
        llm = ChatOpenAI(
            model=DEEPSEEK_MODEL,
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL,
            temperature=0.7,
            timeout=30,
            max_retries=1,
        )
        _llm_with_tools = llm.bind_tools(ALL_TOOLS, parallel_tool_calls=False)
    return _llm_with_tools


def _get_llm_plain():
    """不带工具的 LLM，用于摘要/日报生成"""
    return ChatOpenAI(
        model=DEEPSEEK_MODEL,
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
        temperature=0.3,
        timeout=30,
        max_retries=1,
    )


def daily_reset_node(state: AgentState) -> dict:
    """检测日期变更并生成昨日摘要，随后重置每日计数。"""
    today = date.today().isoformat()
    session_date = _state_session_date(state)
    if not session_date:
        return {
            "session_date": today,
            "unhealthy_count": 0,
            "consecutive_healthy": 0,
            "react_iterations": 0,
        }
    if session_date == today:
        return {}
    if session_date > today:
        console.print(
            f"{LOG_RESET} future checkpoint date detected ({session_date} > {today}); resetting counters"
        )
        return {
            "session_date": today,
            "unhealthy_count": 0,
            "consecutive_healthy": 0,
            "react_iterations": 0,
        }

    messages = _state_messages(state)
    console.print(f"{LOG_RESET} new day detected ({session_date} → {today}), generating report...")
    report_text = _generate_daily_report(messages, session_date, state)
    generation_failed = report_text == _failed_daily_report(
        session_date,
        _state_counter(state, "unhealthy_count"),
    )
    try:
        _save_daily_report(report_text, session_date)
    except Exception as exc:  # noqa: BLE001
        # A full/read-only report target must not take the live supervisor offline.
        # Keep raw messages so the unsaved history remains recoverable.
        console.print(
            f"{LOG_RESET} report save failed ({_safe_error_detail(exc)}); preserving messages"
        )
        delete_ops = []
    else:
        console.print(f"{LOG_RESET} report saved → {DAILY_REPORT_PATH}")
        delete_ops = (
            []
            if generation_failed
            else [RemoveMessage(id=m.id) for m in messages if hasattr(m, 'id') and m.id]
        )
        if generation_failed:
            console.print(f"{LOG_RESET} preserving messages after report generation failure")
    updates = {
        "messages": delete_ops,
        "session_date": today,
        "unhealthy_count": 0,
        "consecutive_healthy": 0,
        "react_iterations": 0,
    }
    if not generation_failed:
        updates["conversation_summary"] = report_text
    return updates


def _failed_daily_report(date_str: str, unhealthy: int) -> str:
    return f"{date_str}: 检测到 {unhealthy} 次需要重新聚焦的时刻，报告生成失败。"


def _generate_daily_report(messages: list[BaseMessage], date_str: str, state: AgentState) -> str:
    if not messages and not date_str:
        return ""
    unhealthy = _state_counter(state, "unhealthy_count")
    summary_prompt = (
        f"请用50字以内总结 {date_str} 的专注情况。"
        f"今日共检测到 {unhealthy} 次需要重新聚焦的时刻。"
        f"给出中性、具体、可执行的明日建议。"
    )
    try:
        llm = _get_llm_plain()
        context = messages[-10:] if len(messages) > 10 else messages
        response = llm.invoke(context + [HumanMessage(content=summary_prompt)])
        report = model_text(response.content, limit=_REPORT_TEXT_LIMIT, block_limit=20)
        if report:
            return report
        raise ValueError("daily report model response contained no usable text")
    except Exception as exc:  # noqa: BLE001
        console.print(f"{LOG_RESET} report generation failed ({_safe_error_detail(exc)})")
        return _failed_daily_report(date_str, unhealthy)


def _save_daily_report(report: str, date_str: str):
    try:
        parsed_date = date.fromisoformat(date_str)
    except (TypeError, ValueError) as exc:
        raise ValueError("daily report date must be a canonical ISO date") from exc
    if parsed_date.isoformat() != date_str:
        raise ValueError("daily report date must be a canonical ISO date")
    report_text = single_line_text(report, limit=_REPORT_TEXT_LIMIT)
    if not report_text:
        raise ValueError("daily report text must not be empty")
    payload = f"\n## {date_str}\n{report_text}\n".encode("utf-8")
    if len(payload) > _REPORT_ENTRY_MAX_BYTES:
        raise ValueError("daily report entry is too large")

    path = _persistence_path(Path(DAILY_REPORT_PATH), field="daily report")
    path.parent.mkdir(parents=True, exist_ok=True)
    path = _persistence_path(path, field="daily report")
    flags = os.O_RDWR | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    try:
        metadata = os.fstat(fd)
        if not stat.S_ISREG(metadata.st_mode):
            raise OSError("daily report target must be a regular file")
        if metadata.st_nlink != 1:
            raise OSError("daily report target must not have hard links")
        if hasattr(os, "fchmod"):
            os.fchmod(fd, stat.S_IMODE(metadata.st_mode) & 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        original_size = os.fstat(fd).st_size
        try:
            if original_size > _REPORT_FILE_MAX_BYTES:
                raise OSError("daily report file exceeds its size limit")
            os.lseek(fd, 0, os.SEEK_SET)
            remaining = original_size
            chunks: list[bytes] = []
            while remaining:
                chunk = os.read(fd, min(64 * 1024, remaining))
                if not chunk:
                    raise OSError("daily report changed while checking existing entries")
                chunks.append(chunk)
                remaining -= len(chunk)
            content = b"".join(chunks)
            heading = f"## {date_str}\n".encode("utf-8")
            if content.startswith(heading) or b"\n" + heading in content:
                return
            if original_size + len(payload) > _REPORT_FILE_MAX_BYTES:
                raise OSError("daily report append would exceed its size limit")
            offset = 0
            while offset < len(payload):
                written = os.write(fd, payload[offset:])
                if written <= 0:
                    raise OSError(f"daily report append stalled after {offset}/{len(payload)} bytes")
                offset += written
            os.fsync(fd)
        except Exception:
            try:
                os.ftruncate(fd, original_size)
                os.fsync(fd)
            except OSError as rollback_error:
                raise OSError("daily report append failed and could not be rolled back") from rollback_error
            raise
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def perception_node(state: AgentState) -> dict:
    valid_observation, should_escalate = _state_observation_flags(state)
    if not valid_observation:
        console.print(f"{LOG_PERCEPTION} rejected malformed observation health flags")
        return {"should_escalate": False}
    vision_text = single_line_text(state.get("current_vision_text", ""), limit=_MAX_VISION_TEXT)
    if not vision_text:
        console.print(f"{LOG_PERCEPTION} rejected empty observation text")
        return {"should_escalate": False}
    timestamp = single_line_text(state.get("timestamp", ""), limit=_MAX_TIMESTAMP_TEXT)
    if not timestamp:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    console.print(f"{LOG_PERCEPTION} t={timestamp} vision=\"{vision_text[:80]}\"")
    route = "escalate -> [B]" if should_escalate else "pass -> END"
    console.print(f"{LOG_PERCEPTION} cerebellum decision: {route}")
    parts = [
        f"[系统时间: {timestamp}]",
        f"【摄像头报告】{vision_text}",
        "根据宿主当前行为判断是否需要温和提醒或经用户明确启用的辅助动作。",
    ]
    updates = {"timestamp": timestamp, "messages": [HumanMessage(content="\n".join(parts))]}
    if should_escalate:
        updates["unhealthy_count"] = _increment_state_counter(state, "unhealthy_count")
        updates["consecutive_healthy"] = 0
    else:
        updates["consecutive_healthy"] = _increment_state_counter(state, "consecutive_healthy")
    return updates


_SYSTEM_PROMPT = """你是一个简短、明确的专注监督助手。目标是帮助用户重新聚焦，而不是羞辱、威胁或制造破坏。

## 多轮行动原则
你可以连续行动多次，但优先使用最小干预。每次工具执行后根据结果决定是否还需要下一步。

## 工具调用规则
- play_tts_punishment 可以用于简短的语音提醒，但内容应直接、克制、不辱骂用户。
- send_wechat_shame_message、open_webpage、force_close_app 都属于明显副作用能力。只有工具本身已通过本地配置显式启用时才可能执行；不要尝试绕过工具返回的 disabled/error 状态。
- observe_camera 必须单独调用，不能与其他工具同时调用。
- legacy chaos mode 已移除且不得请求、描述或模拟。不要尝试通过其他工具组合复现其效果。

## 推荐流程
1. 初次发现偏离计划：给出一句具体提醒，必要时单独调用语音提醒。
2. 需要确认状态：单独调用 observe_camera，再根据新观察判断。
3. 若用户已明确启用某个副作用能力，可在必要时选择一个最小影响的动作；不要一次堆叠多个干扰动作。
4. 一旦用户回到计划中的活动，停止工具调用。

## 内容风格
- 口语化、简短，通常不超过两三句。
- 聚焦当前行为和下一步动作，不进行人身攻击、羞辱、威胁或贬低。
- 每次调用工具时在 content 中说明为什么需要该动作。
- 工具失败或被禁用时接受该结果，不重复强行调用。

## 自律行为处理
如果一开始就在学习、工作、锻炼、休息或其他用户计划中的活动，简短确认后结束，不调用任何工具。"""


def _reorder_and_repair(messages: list[BaseMessage]) -> tuple[list[BaseMessage], list[ToolMessage]]:
    tool_response_map: dict[str, ToolMessage] = {}
    duplicate_response_ids: set[str] = set()
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        raw_response_id = getattr(message, "tool_call_id", None)
        if not isinstance(raw_response_id, str):
            continue
        response_id = single_line_text(raw_response_id, limit=_MAX_TOOL_CALL_ID)
        if not response_id:
            continue
        response_text = model_text(
            getattr(message, "content", None),
            limit=_MAX_TOOL_RESPONSE_TEXT,
            block_limit=20,
        )
        if not response_text:
            continue
        normalized_message = (
            message
            if response_id == raw_response_id and response_text == message.content
            else message.model_copy(
                update={"tool_call_id": response_id, "content": response_text}
            )
        )
        if response_id in tool_response_map:
            duplicate_response_ids.add(response_id)
            continue
        tool_response_map[response_id] = normalized_message
    for response_id in sorted(duplicate_response_ids):
        console.print(f"{LOG_DECISION} ignored duplicate tool response id={response_id[:12]}...")
    result: list[BaseMessage] = []
    new_repairs: list[ToolMessage] = []
    placed_ids: set[str] = set()
    seen_call_ids: set[str] = set()
    for msg in messages:
        if isinstance(msg, ToolMessage):
            continue
        tool_calls = getattr(msg, "tool_calls", None)
        if not isinstance(msg, AIMessage) or not isinstance(tool_calls, (list, tuple)):
            result.append(msg)
            continue
        normalized_calls = []
        calls_changed = len(tool_calls) > _MAX_TOOL_CALLS
        for tc in tool_calls[:_MAX_TOOL_CALLS]:
            if not isinstance(tc, dict):
                calls_changed = True
                continue
            id_key = "id" if tc.get("id") else "tool_call_id"
            raw_tc_id = tc.get(id_key)
            if not isinstance(raw_tc_id, str):
                calls_changed = True
                continue
            tc_id = single_line_text(raw_tc_id, limit=_MAX_TOOL_CALL_ID)
            candidate = tc if tc_id == raw_tc_id else {**tc, id_key: tc_id}
            try:
                _validated_tool_call_names([candidate])
            except ValueError:
                calls_changed = True
                continue
            if tc_id in seen_call_ids:
                calls_changed = True
                continue
            seen_call_ids.add(tc_id)
            normalized_calls.append(candidate)
            calls_changed = calls_changed or candidate is not tc
        normalized_msg = (
            msg.model_copy(update={"tool_calls": normalized_calls}) if calls_changed else msg
        )
        result.append(normalized_msg)
        for tc in normalized_calls:
            if not isinstance(tc, dict):
                continue
            tc_id = tc.get("id") or tc.get("tool_call_id")
            if not isinstance(tc_id, str):
                continue
            tc_id = single_line_text(tc_id, limit=_MAX_TOOL_CALL_ID)
            if not tc_id or tc_id in placed_ids:
                continue
            if tc_id in tool_response_map:
                result.append(tool_response_map[tc_id])
            else:
                repair = ToolMessage(
                    content="[aborted: interrupted by max_iterations limit]",
                    tool_call_id=tc_id,
                    id=f"repair_{tc_id}",
                )
                result.append(repair)
                new_repairs.append(repair)
                console.print(f"{LOG_DECISION} repair orphaned tool_call id={tc_id[:12]}...")
            placed_ids.add(tc_id)
    return result, new_repairs


def decision_node(state: AgentState) -> dict:
    iteration = _state_counter(state, "react_iterations", maximum=REACT_MAX_ITERATIONS)
    if iteration >= REACT_MAX_ITERATIONS:
        console.print(f"{LOG_DECISION} max iterations ({REACT_MAX_ITERATIONS}) reached, ending gracefully")
        return {"react_iterations": 0}
    console.print(f"{LOG_DECISION} calling DeepSeek... [react iter={iteration}]")
    raw_messages = _state_messages(state)
    trimmed = trim_messages(
        raw_messages,
        strategy="last",
        token_counter=len,
        max_tokens=CONTEXT_MAX_MESSAGES,
        start_on="human",
        end_on=("human", "tool"),
        include_system=False,
    )
    trimmed, new_repairs = _reorder_and_repair(trimmed)
    summary = single_line_text(state.get("conversation_summary", ""), limit=_SUMMARY_TEXT_LIMIT)
    system_content = _SYSTEM_PROMPT
    if summary:
        system_content += f"\n\n[历史摘要] {summary}"
    messages = [SystemMessage(content=system_content)] + trimmed
    llm = _get_llm()
    try:
        response = llm.invoke(messages)
    except Exception as exc:  # noqa: BLE001
        console.print(f"{LOG_DECISION} LLM error ({_safe_error_detail(exc)})")
        return {"react_iterations": 0}
    if not isinstance(response, AIMessage):
        console.print(f"{LOG_DECISION} rejected non-message model response")
        return {"react_iterations": 0}
    response_text = model_text(response.content, limit=_RESPONSE_TEXT_LIMIT, block_limit=20)
    try:
        tool_names = _validated_tool_call_names(response.tool_calls) if response.tool_calls else []
    except ValueError as exc:
        console.print(f"{LOG_DECISION} rejected malformed tool calls ({_safe_error_detail(exc)})")
        return {"react_iterations": 0}
    persisted_tool_calls = [
        {
            "name": name,
            "args": call["args"],
            "id": call.get("id") if "id" in call else call["tool_call_id"],
            "type": "tool_call",
        }
        for call, name in zip(response.tool_calls, tool_names)
    ]
    persisted_response = AIMessage(content=response_text, tool_calls=persisted_tool_calls)
    updates: dict = {"messages": new_repairs + [persisted_response]}
    if tool_names:
        console.print(f"{LOG_DECISION} tools={tool_names} -> [C] (iter {iteration+1})")
        updates["react_iterations"] = iteration + 1
    else:
        console.print(f"{LOG_DECISION} verdict=done -> END (total iters={iteration})")
        if response_text:
            console.print(f"{LOG_DECISION} {response_text[:100]}")
        updates["react_iterations"] = 0
    if len(raw_messages) >= SUMMARIZE_THRESHOLD and iteration == 0:
        summarize_result = _summarize_messages(raw_messages, state)
        updates["messages"] = updates.get("messages", []) + summarize_result.pop("messages", [])
        updates.update(summarize_result)
    return updates


def _summarize_messages(messages: list[BaseMessage], state: AgentState) -> dict:
    """Compress one bounded oldest batch and delete only successfully summarized messages."""
    console.print(f"{LOG_DECISION} summarizing {len(messages)} messages...")
    summary_so_far = single_line_text(state.get("conversation_summary", ""), limit=_SUMMARY_TEXT_LIMIT)
    prefix = f"已有摘要：{summary_so_far}\n\n请在此基础上更新：" if summary_so_far else "请总结以下对话："
    deletable = messages[:-_SUMMARY_RECENT_MESSAGES]
    batch = deletable[:_SUMMARY_BATCH_MESSAGES]
    try:
        llm = _get_llm_plain()
        response = llm.invoke(
            batch + [HumanMessage(content=prefix + "（50字以内，记录关键偏离与重新聚焦动作）")]
        )
        new_summary = model_text(response.content, limit=_SUMMARY_TEXT_LIMIT, block_limit=20)
    except Exception:  # noqa: BLE001
        new_summary = ""
    if not new_summary:
        return {"conversation_summary": summary_so_far, "messages": []}
    delete_ops = [RemoveMessage(id=m.id) for m in batch if hasattr(m, 'id') and m.id]
    return {"conversation_summary": new_summary, "messages": delete_ops}


def route_after_perception(state: AgentState) -> str:
    valid_observation, should_escalate = _state_observation_flags(state)
    return "decision" if valid_observation and should_escalate else END


def route_after_decision(state: AgentState) -> str:
    messages = _state_messages(state)
    last = messages[-1] if messages else None
    if last and isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "execution"
    return END


def _validate_checkpoint_target(path: Path) -> tuple[int, int] | None:
    """Reject unsafe checkpoint targets and return an existing file's identity."""
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError("checkpoint target metadata is unreadable") from exc
    if stat.S_ISLNK(metadata.st_mode):
        raise ValueError("checkpoint target must not be a symbolic link")
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("checkpoint target must be a regular file")
    if metadata.st_nlink != 1:
        raise ValueError("checkpoint target must not have hard links")
    return metadata.st_dev, metadata.st_ino


def _tighten_checkpoint_permissions(path: Path) -> tuple[int, int]:
    """Keep persisted observations private and return the opened file's identity."""
    flags = os.O_RDONLY
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise ValueError("checkpoint target must be a regular file")
        if metadata.st_nlink != 1:
            raise ValueError("checkpoint target must not have hard links")
        if hasattr(os, "fchmod"):
            os.fchmod(descriptor, stat.S_IMODE(metadata.st_mode) & 0o600)
        return metadata.st_dev, metadata.st_ino
    finally:
        os.close(descriptor)


def _connect_checkpoint(path: Path):
    """Open one bounded SQLite connection and revalidate its filesystem target."""
    path = _persistence_path(path, field="checkpoint")
    initial_identity = _validate_checkpoint_target(path)
    conn = sqlite3.connect(
        path,
        timeout=_CHECKPOINT_LOCK_TIMEOUT_SEC,
        check_same_thread=False,
    )
    try:
        connected_identity = _validate_checkpoint_target(path)
        if initial_identity is not None and connected_identity != initial_identity:
            raise ValueError("checkpoint target changed identity while opening")
        hardened_identity = _tighten_checkpoint_permissions(path)
        if hardened_identity != connected_identity:
            raise ValueError("checkpoint target changed identity while securing")
    except Exception:
        conn.close()
        raise
    return conn


def build_graph():
    builder = StateGraph(AgentState)
    builder.add_node("daily_reset", daily_reset_node)
    builder.add_node("perception",  perception_node)
    builder.add_node("decision",    decision_node)
    builder.add_node("execution",   ToolNode(ALL_TOOLS))
    builder.add_edge(START,         "daily_reset")
    builder.add_conditional_edges(
        "perception", route_after_perception,
        {"decision": "decision", END: END},
    )
    builder.add_edge("daily_reset", "perception")
    builder.add_conditional_edges(
        "decision", route_after_decision,
        {"execution": "execution", END: END},
    )
    builder.add_edge("execution", "decision")
    conn = _connect_checkpoint(Path(CHECKPOINT_DB_PATH))
    try:
        checkpointer = SqliteSaver(conn=conn)
        return builder.compile(checkpointer=checkpointer)
    except Exception:
        conn.close()
        raise
