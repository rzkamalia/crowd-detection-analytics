import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


def _format_timestamp(ts: str | datetime | None = None) -> str:
    if ts is None:
        dt = datetime.now(timezone.utc).astimezone()
    elif isinstance(ts, datetime):
        dt = ts
    else:
        raw = ts.strip()
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            return raw
    return dt.strftime("%Y%m%d-%H:%M:%S")


@dataclass
class CameraAlertState:
    ema_count: float | None = None
    high_streak: int = 0
    low_streak: int = 0
    is_crowd: bool = False
    alert_started_at: str | None = None
    peak_count: float = 0.0
    snapshot_path: str | None = None


class CrowdLogger:
    """Event-driven crowd logger: updates active_alerts.json and appends alert_events.jsonl on transitions."""

    def __init__(
        self,
        alerts_json_path: str = "logs/active_alerts.json",
        events_jsonl_path: str | None = None,
        enter_threshold: float = 150.0,
        exit_threshold: float = 110.0,
        enter_frames: int = 3,
        exit_frames: int = 5,
        ema_alpha: float = 0.35,
    ) -> None:
        self.alerts_json_path = Path(alerts_json_path)
        self.events_jsonl_path = (
            Path(events_jsonl_path)
            if events_jsonl_path is not None
            else self.alerts_json_path.with_name("alert_events.jsonl")
        )
        self.enter_threshold = enter_threshold
        self.exit_threshold = exit_threshold
        self.enter_frames = enter_frames
        self.exit_frames = exit_frames
        self.ema_alpha = ema_alpha

        self.alerts_json_path.parent.mkdir(parents=True, exist_ok=True)
        self.events_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

        self._states: dict[str, CameraAlertState] = {}
        self._alert_version = 0

        if not self.alerts_json_path.exists():
            self._write_active_alerts(updated_at=_format_timestamp())

    def set_snapshot_path(
        self,
        camera_id: str,
        snapshot_path: str,
        updated_at: str | None = None,
    ) -> None:
        st = self._states.get(camera_id)
        if st is None:
            return
        st.snapshot_path = snapshot_path
        self._write_active_alerts(updated_at=_format_timestamp(updated_at))

    def log_inference(
        self,
        camera_id: str,
        raw_count: float,
        timestamp: str | None = None,
        snapshot_path: str | None = None,
    ) -> dict:
        ts = _format_timestamp(timestamp)
        state = self._states.setdefault(camera_id, CameraAlertState())

        if state.ema_count is None:
            state.ema_count = raw_count
        else:
            state.ema_count = (
                self.ema_alpha * raw_count + (1.0 - self.ema_alpha) * state.ema_count
            )

        event = ""
        if not state.is_crowd:
            if state.ema_count >= self.enter_threshold:
                state.high_streak += 1
                state.low_streak = 0
                if state.high_streak >= self.enter_frames:
                    state.is_crowd = True
                    state.alert_started_at = ts
                    state.peak_count = state.ema_count
                    state.snapshot_path = snapshot_path
                    event = "ALERT_OPEN"
            else:
                state.high_streak = 0
        else:
            state.peak_count = max(state.peak_count, state.ema_count)
            if snapshot_path is not None:
                state.snapshot_path = snapshot_path
            if state.ema_count <= self.exit_threshold:
                state.low_streak += 1
                if state.low_streak >= self.exit_frames:
                    state.is_crowd = False
                    event = "ALERT_RESOLVED"
                    state.alert_started_at = None
                    state.high_streak = 0
                    state.low_streak = 0
            else:
                state.low_streak = 0

        status = "CROWD" if state.is_crowd else "NOT_CROWD"

        if event:
            self._alert_version += 1
            snap_for_event = (
                snapshot_path if snapshot_path is not None else state.snapshot_path
            )
            event_record = {
                "version": self._alert_version,
                "timestamp": ts,
                "camera_id": camera_id,
                "event": event,
                "status": status,
                "ema_count": round(state.ema_count, 2),
                "peak_count": round(state.peak_count, 2),
                "snapshot_path": snap_for_event,
            }
            with self.events_jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event_record) + "\n")
            self._write_active_alerts(updated_at=ts)

        return {
            "timestamp": ts,
            "camera_id": camera_id,
            "status": status,
            "ema_count": state.ema_count,
            "event": event,
            "snapshot_path": state.snapshot_path,
        }

    def _write_active_alerts(self, updated_at: str) -> None:
        formatted_updated = _format_timestamp(updated_at)
        active = [
            {
                "timestamp": _format_timestamp(st.alert_started_at or formatted_updated),
                "updated_at": formatted_updated,
                "camera_id": cam_id,
                "status": "CROWD",
                "ema_count": round(st.ema_count or 0.0, 2),
                "peak_count": round(st.peak_count, 2),
                "snapshot_path": st.snapshot_path,
            }
            for cam_id, st in self._states.items()
            if st.is_crowd
        ]
        payload = {
            "version": self._alert_version,
            "updated_at": formatted_updated,
            "active_alerts": active,
        }
        tmp_path = self.alerts_json_path.with_name(
            f"{self.alerts_json_path.stem}.tmp"
        )
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        for attempt in range(5):
            try:
                tmp_path.replace(self.alerts_json_path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
