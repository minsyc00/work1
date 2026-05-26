from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, TextIO


class RunPhase:
    MAP_GEN = "MAP_GEN"
    II_A_DECOMPOSE = "II_A_DECOMPOSE"
    GRAPH_BUILD = "GRAPH_BUILD"
    GRAPH_COMPONENT = "GRAPH_COMPONENT"
    PARTITION = "PARTITION"
    TRAJ_ALG3 = "TRAJ_ALG3"
    TRACK_UAV = "TRACK_UAV"
    PLOT = "PLOT"
    DONE = "DONE"


def _format_hhmmss(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


@dataclass
class _ProgressState:
    phase: str = ""
    detail: str = ""
    sub_current: int = 0
    sub_total: int = 0
    # When non-empty, appended after "i/n" in heartbeat (e.g. "nodes"); empty => "PHASE i/n" only.
    sub_tail: str = "nodes"


class ProgressReporter:
    """CLI heartbeat (stderr) + optional UTF-8 text log file. Thread-safe."""

    def __init__(
        self,
        *,
        log_path: Optional[str] = None,
        heartbeat_interval_s: float = 10.0,
        heartbeat_enabled: bool = True,
        run_label: str = "",
    ) -> None:
        self._log_path = log_path
        self._heartbeat_interval_s = float(heartbeat_interval_s)
        self._heartbeat_enabled = bool(heartbeat_enabled) and self._heartbeat_interval_s > 0
        self._run_label = run_label

        self._lock = threading.Lock()
        self._state = _ProgressState()
        self._run_start_mono: Optional[float] = None
        self._phase_start_mono: Optional[float] = None
        self._prev_phase: Optional[str] = None

        self._log_file: Optional[TextIO] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._started = False
        self._closed = False

    def configure(
        self,
        *,
        log_path: Optional[str] = None,
        heartbeat_interval_s: Optional[float] = None,
        heartbeat_enabled: Optional[bool] = None,
        run_label: Optional[str] = None,
    ) -> None:
        with self._lock:
            if log_path is not None:
                self._log_path = log_path
            if heartbeat_interval_s is not None:
                self._heartbeat_interval_s = float(heartbeat_interval_s)
            if heartbeat_enabled is not None:
                self._heartbeat_enabled = bool(heartbeat_enabled) and self._heartbeat_interval_s > 0
            if run_label is not None:
                self._run_label = run_label

    def start(self) -> None:
        with self._lock:
            if self._started or self._closed:
                return
            self._started = True
            self._run_start_mono = time.monotonic()
            if self._log_path:
                self._log_file = open(self._log_path, "a", encoding="utf-8")
            self._ts_log("INFO", "run_start", f"label={self._run_label!r}")
            if self._heartbeat_enabled:
                self._stop.clear()
                self._thread = threading.Thread(target=self._heartbeat_loop, name="paper1-heartbeat", daemon=True)
                self._thread.start()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._prev_phase is not None and self._phase_start_mono is not None:
                dur = time.monotonic() - self._phase_start_mono
                self._ts_log("INFO", f"phase_end phase={self._prev_phase}", f"duration_s={dur:.3f}")
            self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._heartbeat_interval_s + 2.0)
            self._thread = None
        with self._lock:
            if self._log_file is not None:
                self._log_file.close()
                self._log_file = None

    def __enter__(self) -> ProgressReporter:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _ts_log(self, level: str, tag: str, message: str = "") -> None:
        now = datetime.now(timezone.utc).astimezone()
        ts = now.isoformat(timespec="milliseconds")
        line = f"{ts} {level} [{tag}] {message}".rstrip() + "\n"
        if self._log_file is not None:
            self._log_file.write(line)
            self._log_file.flush()

    def info(self, message: str) -> None:
        with self._lock:
            self._ts_log("INFO", "info", message)
        _eprint(f"[paper1] {message}")

    def set_phase(self, phase: str, detail: Optional[str] = None) -> None:
        detail_s = (detail or "").strip()
        with self._lock:
            now_mono = time.monotonic()
            if self._run_start_mono is None:
                self._run_start_mono = now_mono
            if self._phase_start_mono is not None and self._prev_phase is not None:
                dur = now_mono - self._phase_start_mono
                self._ts_log("INFO", f"phase_end phase={self._prev_phase}", f"duration_s={dur:.3f}")
            self._prev_phase = phase
            self._state.phase = phase
            self._state.detail = detail_s
            self._state.sub_current = 0
            self._state.sub_total = 0
            self._state.sub_tail = "nodes"
            self._phase_start_mono = now_mono
            self._ts_log(
                "INFO",
                f"phase_start phase={phase}",
                f"detail={detail_s!r}" if detail_s else "start",
            )

        if self._run_label and detail_s:
            line = f"[paper1] -> {phase} | {self._run_label} | {detail_s}"
        elif self._run_label:
            line = f"[paper1] -> {phase} | {self._run_label}"
        elif detail_s:
            line = f"[paper1] -> {phase} | {detail_s}"
        else:
            line = f"[paper1] -> {phase}"
        _eprint(line)

    def set_subprogress(self, current: int, total: int, *, tail: str = "nodes") -> None:
        with self._lock:
            self._state.sub_current = int(current)
            self._state.sub_total = int(total)
            self._state.sub_tail = tail

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(timeout=self._heartbeat_interval_s):
            self._emit_heartbeat()

    def _emit_heartbeat(self) -> None:
        with self._lock:
            if self._closed or self._run_start_mono is None:
                return
            total_elapsed = time.monotonic() - self._run_start_mono
            in_phase = 0.0
            if self._phase_start_mono is not None:
                in_phase = time.monotonic() - self._phase_start_mono
            st = self._state
            if st.sub_total > 0:
                sub = f"{st.sub_current}/{st.sub_total}"
                if st.sub_tail:
                    phase_part = f"{st.phase} {sub} {st.sub_tail}"
                else:
                    phase_part = f"{st.phase} {sub}"
            elif st.detail:
                phase_part = f"{st.phase} | {st.detail}"
            else:
                phase_part = st.phase
            label = self._run_label + " | " if self._run_label else ""
            msg = (
                f"[paper1] heartbeat {_format_hhmmss(total_elapsed)} | {label}{phase_part} "
                f"| in-phase {_format_hhmmss(in_phase)}"
            )
        _eprint(msg)


def _eprint(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)
