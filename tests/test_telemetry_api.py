from datetime import datetime, timezone

import pandas as pd
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from scooter_imu.api.routes import telemetry


class _IdentityDetector:
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return df


def _patch_detectors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(telemetry, "TurnIndicator", _IdentityDetector)
    monkeypatch.setattr(telemetry, "FallDetector", _IdentityDetector)
    monkeypatch.setattr(telemetry, "RoadQualityAnalyzer", _IdentityDetector)
    monkeypatch.setattr(telemetry, "RidingStyleScorer", _IdentityDetector)


def _processed_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "turn_level": [1, 0, 2],
            "fall_event_start": [True, False, False],
            "road_severity": [0.1, 0.2, 0.3],
            "smooth_score": [80.0, 70.0, 60.0],
        }
    )


def _reading(second: int, device_uuid: str) -> telemetry.GyroReading:
    return telemetry.GyroReading(
        timestamp=datetime(2026, 12, 2, 7, 0, second, tzinfo=timezone.utc),
        device_uuid=device_uuid,
        gyr_x=1.1,
        gyr_y=2.2,
        gyr_z=3.3,
    )


def test_ingest_builds_three_axis_rows_per_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, pd.DataFrame] = {}

    def fake_preprocess(raw: pd.DataFrame) -> pd.DataFrame:
        captured["raw"] = raw.copy()
        return _processed_frame()

    monkeypatch.setattr(telemetry, "preprocess", fake_preprocess)
    _patch_detectors(monkeypatch)

    readings = [_reading(1, "scooter-a"), _reading(2, "scooter-b")]
    telemetry.ingest(telemetry.IngestRequest(readings=readings))

    raw = captured["raw"]
    assert len(raw) == 6
    assert raw["data_item_name"].tolist() == [
        "GYR_X_DEG",
        "GYR_Y_DEG",
        "GYR_Z_DEG",
        "GYR_X_DEG",
        "GYR_Y_DEG",
        "GYR_Z_DEG",
    ]
    assert raw["value"].tolist() == [1.1, 2.2, 3.3, 1.1, 2.2, 3.3]
    assert raw.iloc[0]["ts"] == readings[0].timestamp
    assert raw.iloc[0]["received_ts"] == readings[0].timestamp
    assert raw.iloc[0]["device_uuid"] == "scooter-a"
    assert raw.iloc[3]["device_uuid"] == "scooter-b"


def test_ingest_returns_processed_count_and_event_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(telemetry, "preprocess", lambda _: _processed_frame())
    _patch_detectors(monkeypatch)

    response = telemetry.ingest(
        telemetry.IngestRequest(readings=[_reading(1, "scooter-a")])
    )

    assert response.processed == 3
    assert response.events == {
        "turn_events": 2,
        "fall_events": 1,
        "mean_road_severity": 0.2,
        "mean_smooth_score": 70.0,
    }


def test_ingest_maps_preprocess_errors_to_422(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_preprocess(_: pd.DataFrame) -> pd.DataFrame:
        raise ValueError("missing gyro axes")

    monkeypatch.setattr(telemetry, "preprocess", fail_preprocess)

    with pytest.raises(HTTPException) as exc_info:
        telemetry.ingest(
            telemetry.IngestRequest(readings=[_reading(1, "scooter-a")])
        )

    assert exc_info.value.status_code == 422
    assert exc_info.value.detail == "missing gyro axes"


def test_ingest_request_rejects_empty_readings() -> None:
    with pytest.raises(ValidationError):
        telemetry.IngestRequest(readings=[])
