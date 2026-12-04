import base64

import recorder


def test_payload_decodes_to_an_uploadedfile_like_recording():
    payload = {
        "audio": base64.b64encode(b"webm-bytes").decode(),
        "mime": "audio/webm;codecs=opus",
        "seconds": 12.345,
        "settings": {"sampleRate": 48000, "autoGainControl": False, "deviceId": "secret-id"},
    }
    rec = recorder.from_payload(payload)
    assert rec.getvalue() == b"webm-bytes"
    assert rec.name == "recording.webm"
    assert rec.seconds == 12.35
    assert rec.settings == {"sampleRate": 48000, "autoGainControl": False}  # no device id
    assert rec.file_id == recorder.from_payload(payload).file_id
    other = recorder.from_payload({**payload, "audio": base64.b64encode(b"other").decode()})
    assert other.file_id != rec.file_id


def test_safari_mp4_gets_m4a_extension():
    rec = recorder.from_payload({"audio": base64.b64encode(b"x").decode(), "mime": "audio/mp4"})
    assert rec.name == "recording.m4a"


def test_empty_or_missing_payload_is_no_recording():
    assert recorder.from_payload(None) is None
    assert recorder.from_payload({}) is None
    assert recorder.from_payload({"audio": ""}) is None


def test_recorder_asks_for_raw_audio():
    assert recorder.RAW_AUDIO["autoGainControl"] is False
    assert recorder.RAW_AUDIO["noiseSuppression"] is False
    assert recorder.RAW_AUDIO["echoCancellation"] is False


def test_browser_stats_are_kept_and_cleaned():
    payload = {
        "audio": base64.b64encode(b"x").decode(),
        "stats": {
            "started_at": "2026-12-04T10:00:00.000Z",
            "muted_s": 73.04,
            "mute_events": 1,
            "track_ended": False,
            "peak_db": None,
            "deviceLabel": "secret",
        },
    }
    rec = recorder.from_payload(payload)
    assert rec.stats == {
        "started_at": "2026-12-04T10:00:00.000Z",
        "muted_s": 73.0,
        "mute_events": 1,
        "track_ended": False,
    }
    assert recorder.from_payload({"audio": payload["audio"]}).stats == {}


def test_recorder_shows_a_level_meter_and_silence_hint():
    assert "createAnalyser" in recorder.JS and 'class="meter"' in recorder.JS
    assert "No sound from the microphone" in recorder.JS
    assert "track.onmute" in recorder.JS and "track.onended" in recorder.JS
    assert recorder.SILENT_DB < -40 and recorder.SILENT_HINT_S > 0
