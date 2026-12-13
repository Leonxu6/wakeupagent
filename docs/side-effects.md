# Side-effect boundaries

WakeUpAgent mixes perception with optional desktop automation. The project treats those capabilities as separate trust boundaries.

## Default behavior

Side-effecting capabilities are opt-in. External messaging, process control, local TTS, and browser control remain disabled until their corresponding environment flags are explicitly enabled. Browser navigation also accepts only validated HTTP(S) URLs.

Each model decision may dispatch at most one tool call. The runtime enforces this even when a model provider ignores the serialized-tool hint, so observation and side-effecting actions must be separated by a fresh decision that can account for the previous result.

A malformed capability flag never enables its side effect. Runtime tools fail closed and emit a bounded configuration diagnostic without echoing the raw environment value; `uv run main.py --check` also treats an invalid capability flag as a failed installation check and exits nonzero. This makes a typo visible without turning it into an accidental permission grant.

The legacy `chaos_terminal_punishment` symbol remains importable only so old checkpoints can deserialize safely. It is intentionally inert, is not registered in `ALL_TOOLS`, and must not be advertised by prompts or documentation as a supported escalation path. Do not recreate its disruptive terminal/process behavior through combinations of other tools.

## External messaging

Enable `WAKEUP_ALLOW_EXTERNAL_MESSAGING=true` only after reviewing the contact mapping and macOS Accessibility permissions. Targets must resolve through configured aliases. Message text is bounded and control characters are rejected before AppleScript runs.

For a real installation, prefer `WAKEUP_WECHAT_CONTACTS_JSON` in `.env` instead of editing `config.py`, for example `{"family":"Mom","mentor":"Dr Xu"}`. The mapping parser requires a bounded JSON object with clean string keys and values; malformed JSON, padded names, control characters, non-string values, and oversized maps fail during configuration loading. Do not commit real private contact names to the repository.

## Process control

Enable `WAKEUP_ALLOW_PROCESS_CONTROL=true` only on a machine where closing an explicitly named application is acceptable. Application names are validated before subprocess execution. The AppleScript quit request is delivered to `osascript` over standard input, keeping the application name and script out of the child process argument vector. WakeUpAgent intentionally does not use fuzzy `pkill` matching because a partial process-name match can terminate unrelated work.

## TTS and browser control

Enable local TTS with `WAKEUP_ALLOW_TTS=true` or browser control with `WAKEUP_ALLOW_BROWSER_CONTROL=true` only when foreground interruptions are acceptable. Both flags default to `false`. TTS reminder text is delivered to macOS `say` over standard input, and browser control similarly sends a minimal `open location` AppleScript to `osascript` over standard input. This keeps reminder text and URLs out of process arguments, where other local processes may be able to inspect them. TTS also discards child-process output so operating-system diagnostics cannot echo private reminder context or produce unbounded terminal output. Browser launch requests have a ten-second timeout; unsupported platforms and failed subprocesses fail closed. A model decision never overrides these local feature gates. If a tool reports that a capability is disabled, orchestration should accept that result rather than retrying or finding another side-effect path.

Decision text is printed to the console without being spoken automatically. Speech occurs only when the model emits an explicit `play_tts_punishment` tool call, so every attempted TTS side effect follows the same persisted tool-call path as the other capabilities.

## Testing expectations

Tests for side-effecting tools must mock browser and subprocess boundaries. Invalid inputs and disabled feature flags must be proven to return before external calls. Prompts, README examples, and architecture docs must describe only capabilities that are actually registered. Pull requests should call out any new camera, filesystem, browser, contact, subprocess, or secret handling explicitly.

