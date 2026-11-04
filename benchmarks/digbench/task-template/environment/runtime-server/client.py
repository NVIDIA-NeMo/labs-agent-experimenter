# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rate-governed client and state machine for the DiG-bench Agent API."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, NotRequired, TypedDict

USER_AGENT = "nvidia-harbor-digbench/1.0 (+https://digbench.ai)"
RETRYABLE_HTTP_STATUS = {408, 429, 500, 502, 503, 504}


class DigbenchAPIError(RuntimeError):
    """Raised when the upstream benchmark API cannot complete a request."""


class GameState(TypedDict):
    """Game-independent state exposed to agents."""

    observation: str
    level: int
    max_level: int | None
    lives_left: int | None
    steps_remaining: int | str | None
    status: str
    done: bool
    legal_actions: list[str]
    mode: NotRequired[str]
    creative_toggle: NotRequired[str | None]
    creative_toggle_available: NotRequired[bool | None]
    creative_unavailable_reason: NotRequired[str | None]
    transition: NotRequired[str]


class StartResult(TypedDict):
    """Result of starting the task's one game session."""

    task_description: str
    state: GameState


class MoveResult(TypedDict):
    """Result of one game action; rejected actions preserve the current state."""

    state: GameState
    invalid_action: bool


class _RefuseRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        request: Any,
        file_pointer: Any,
        code: int,
        message: str,
        headers: Any,
        url: str,
    ) -> None:
        return None


def urlopen_no_redirect(request: urllib.request.Request, timeout: float) -> Any:
    return urllib.request.build_opener(_RefuseRedirect()).open(request, timeout=timeout)


def _retry_after_seconds(value: str | None, *, now: float | None = None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value).timestamp()
        except (TypeError, ValueError, OverflowError):
            return None
        return max(0.0, retry_at - (time.time() if now is None else now))


class DigbenchClient:
    """Small HTTP client with serialized, rate-limited, bounded retries."""

    def __init__(
        self,
        *,
        base_url: str,
        token: str,
        timeout_seconds: float = 20.0,
        max_attempts: int = 3,
        min_request_interval_seconds: float = 0.25,
        host_header: str | None = None,
        opener: Callable[[urllib.request.Request, float], Any] = urlopen_no_redirect,
        sleeper: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not token:
            raise ValueError("DIGBENCH_API_TOKEN is required")
        if not 1 <= max_attempts <= 10:
            raise ValueError("max_attempts must be in [1, 10]")
        if min_request_interval_seconds < 0:
            raise ValueError("min_request_interval_seconds must be non-negative")
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts
        self.min_request_interval_seconds = min_request_interval_seconds
        self.host_header = host_header
        self._opener = opener
        self._sleep = sleeper
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._last_request_at: float | None = None

    def _pace(self) -> None:
        now = self._monotonic()
        if self._last_request_at is not None:
            delay = self.min_request_interval_seconds - (now - self._last_request_at)
            if delay > 0:
                self._sleep(delay)
        self._last_request_at = self._monotonic()

    def request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        encoded = json.dumps(payload).encode() if payload is not None else None
        last_error = "unknown error"
        with self._lock:
            for attempt in range(self.max_attempts):
                self._pace()
                headers = {
                    "Authorization": f"Bearer {self.token}",
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                    "User-Agent": USER_AGENT,
                }
                if self.host_header:
                    headers["Host"] = self.host_header
                request = urllib.request.Request(
                    f"{self.base_url}{path}",
                    data=encoded,
                    method=method,
                    headers=headers,
                )
                retry_delay: float | None = None
                try:
                    with self._opener(request, self.timeout_seconds) as response:
                        decoded = json.loads(response.read().decode("utf-8"))
                    if not isinstance(decoded, dict):
                        raise DigbenchAPIError("DiG-bench API returned a non-object response")
                    return decoded
                except urllib.error.HTTPError as exc:
                    body = exc.read().decode("utf-8", "replace")[:500]
                    last_error = f"HTTP {exc.code}: {body}"
                    if exc.code not in RETRYABLE_HTTP_STATUS:
                        raise DigbenchAPIError(f"{method} {path} failed: {last_error}") from exc
                    retry_delay = _retry_after_seconds(exc.headers.get("Retry-After"))
                except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                    last_error = f"{type(exc).__name__}: {exc}"

                if attempt < self.max_attempts - 1:
                    if retry_delay is not None and retry_delay > 60.0:
                        raise DigbenchAPIError(
                            f"{method} {path} rate limited with Retry-After={retry_delay:.1f}s; refusing an early retry"
                        )
                    delay = retry_delay if retry_delay is not None else min(float(2**attempt), 30.0)
                    self._sleep(delay)
        raise DigbenchAPIError(f"{method} {path} failed after {self.max_attempts} attempts: {last_error}")


def _required_field(state: dict[str, Any], key: str, expected_type: type) -> Any:
    value = state.get(key)
    if not isinstance(value, expected_type) or (expected_type is int and isinstance(value, bool)):
        raise DigbenchAPIError(f"Game state field {key!r} must be {expected_type.__name__}")
    return value


def _optional_int(state: dict[str, Any], key: str) -> int | None:
    value = state.get(key)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise DigbenchAPIError(f"Game state field {key!r} must be an integer or null")
    return value


def state_for_agent(state: dict[str, Any]) -> GameState:
    raw_actions = _required_field(state, "actions", list)
    if not all(isinstance(action, str) for action in raw_actions):
        raise DigbenchAPIError("Game state field 'actions' must contain only strings")
    steps_remaining = state.get("steps_remaining")
    if not isinstance(steps_remaining, int | str | type(None)) or isinstance(steps_remaining, bool):
        raise DigbenchAPIError("Game state field 'steps_remaining' must be an integer, string, or null")

    result: GameState = {
        "observation": _required_field(state, "observation", str),
        "level": _required_field(state, "level", int),
        "max_level": _optional_int(state, "max_level"),
        "lives_left": _optional_int(state, "lives_left"),
        "steps_remaining": steps_remaining,
        "status": _required_field(state, "status", str),
        "done": _required_field(state, "done", bool),
        "legal_actions": raw_actions,
    }
    mode = state.get("mode")
    if mode is not None:
        if not isinstance(mode, str):
            raise DigbenchAPIError("Game state field 'mode' must be a string or null")
        result["mode"] = mode
    creative_toggle = state.get("creative_toggle")
    if creative_toggle is not None:
        if not isinstance(creative_toggle, str):
            raise DigbenchAPIError("Game state field 'creative_toggle' must be a string or null")
        result["creative_toggle"] = creative_toggle
    creative_toggle_available = state.get("creative_toggle_available")
    if creative_toggle_available is not None:
        if not isinstance(creative_toggle_available, bool):
            raise DigbenchAPIError("Game state field 'creative_toggle_available' must be a boolean or null")
        result["creative_toggle_available"] = creative_toggle_available
    creative_unavailable_reason = state.get("creative_unavailable_reason")
    if creative_unavailable_reason is not None:
        if not isinstance(creative_unavailable_reason, str):
            raise DigbenchAPIError("Game state field 'creative_unavailable_reason' must be a string or null")
        result["creative_unavailable_reason"] = creative_unavailable_reason
    transition = state.get("transition")
    if transition is not None:
        if not isinstance(transition, str):
            raise DigbenchAPIError("Game state field 'transition' must be a string or null")
        result["transition"] = transition
    return result


class GameRuntime:
    """Own one immutable game identity and at most one upstream session."""

    def __init__(self, *, game: str, client: DigbenchClient, state_path: Path, max_api_calls: int = 3001) -> None:
        if max_api_calls < 1:
            raise ValueError("max_api_calls must be positive")
        self.game = game
        self.client = client
        self.state_path = state_path
        self.max_api_calls = max_api_calls
        self.session_id: str | None = None
        self.description = ""
        self.state: dict[str, Any] | None = None
        self.step_index = 0
        self.api_calls = 0
        self._start_attempted = False
        self._lock = threading.Lock()

    def _request(self, method: str, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.api_calls >= self.max_api_calls:
            raise RuntimeError(f"DiG-bench API call budget exhausted ({self.max_api_calls})")
        self.api_calls += 1
        return self.client.request(method, path, payload)

    def _write_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "game": self.game,
            "description": self.description,
            "state": self.state,
            "step_index": self.step_index,
            "api_calls": self.api_calls,
        }
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(self.state_path)

    def start_game(self) -> StartResult:
        with self._lock:
            if self.session_id is None:
                if self._start_attempted:
                    raise RuntimeError("start_game already failed; refusing another upstream session attempt")
                self._start_attempted = True
                response = self._request(
                    "POST",
                    "/sessions",
                    {"game": self.game, "model_name": "harbor-nooa", "model_version": "1.0.0"},
                )
                session_id = response.get("session_id")
                state = response.get("state")
                if not isinstance(session_id, str) or not isinstance(state, dict):
                    raise DigbenchAPIError("Start response is missing session_id or state")
                self.session_id = session_id
                self.description = str(response.get("description") or "")
                self.state = state
                self.step_index = int(response.get("step_index", 0))
                self._write_state()
            return {"task_description": self.description, "state": state_for_agent(self.state or {})}

    def make_move(self, action: str) -> MoveResult:
        with self._lock:
            if self.session_id is None or self.state is None:
                raise RuntimeError("Call start_game() before make_move()")
            if self.state.get("done"):
                raise RuntimeError("The game session is already complete")
            legal_actions = self.state.get("actions")
            if isinstance(legal_actions, list) and legal_actions and action not in legal_actions:
                return {"state": state_for_agent(self.state), "invalid_action": True}

            response = self._request(
                "POST",
                f"/sessions/{self.session_id}/step",
                {"step_index": self.step_index + 1, "action": action},
            )
            next_state = response.get("state")
            if not isinstance(next_state, dict):
                raise DigbenchAPIError("Step response is missing state")
            invalid = bool(response.get("invalid_action"))
            expected_index = self.step_index if invalid else self.step_index + 1
            next_index = response.get("step_index")
            if next_index != expected_index:
                raise DigbenchAPIError(f"Unexpected step_index {next_index!r}; expected {expected_index}")
            self.state = next_state
            self.step_index = expected_index
            self._write_state()
            return {"state": state_for_agent(next_state), "invalid_action": invalid}


def runtime_from_environment() -> GameRuntime:
    client = DigbenchClient(
        base_url=os.environ.get("DIGBENCH_API_BASE", "https://api.digbench.ai/api/agent"),
        token=os.environ.get("DIGBENCH_API_TOKEN", ""),
        timeout_seconds=float(os.environ.get("DIGBENCH_API_TIMEOUT_SECONDS", "20")),
        max_attempts=int(os.environ.get("DIGBENCH_API_MAX_ATTEMPTS", "3")),
        min_request_interval_seconds=float(os.environ.get("DIGBENCH_MIN_REQUEST_INTERVAL_SECONDS", "0.25")),
        host_header=os.environ.get("DIGBENCH_API_HOST_HEADER") or None,
    )
    return GameRuntime(
        game=os.environ["DIGBENCH_GAME"],
        client=client,
        state_path=Path(os.environ.get("DIGBENCH_STATE_PATH", "/logs/agent/digbench_state.json")),
        max_api_calls=int(os.environ.get("DIGBENCH_MAX_API_CALLS", "3001")),
    )
