"""Characterization tests for voxscribe.tracks (numpy/soundfile only)."""

import numpy as np
import pytest
import soundfile as sf

from voxscribe import tracks

SR = tracks.SAMPLE_RATE


def _signal(loud_ranges, seconds=40.0, seed=0):
    """Noise at 0.5 amplitude inside loud_ranges (seconds), near-silence elsewhere."""
    rng = np.random.default_rng(seed)
    audio = rng.standard_normal(int(seconds * SR)).astype(np.float32) * 0.001
    for a, b in loud_ranges:
        audio[int(a * SR):int(b * SR)] = rng.standard_normal(int((b - a) * SR)) * 0.5
    return audio


def _tracks():
    # Mic is loud 0-20s, system is loud 20-40s.
    return _signal([(0, 20)], seed=1), _signal([(20, 40)], seed=2)


def _seg(start, end, speaker):
    return {"start": start, "end": end, "text": "x", "speaker": speaker,
            "words": [{"start": start, "end": end, "word": "x", "speaker": speaker}]}


def test_tracks_path_for_swaps_extension():
    assert tracks.tracks_path_for("recordings/x.wav") == "recordings/x.tracks.flac"


def test_load_tracks_returns_none_without_sidecar(tmp_path):
    assert tracks.load_tracks(str(tmp_path / "missing.wav")) is None


def test_save_then_load_roundtrip(tmp_path):
    audio_path = str(tmp_path / "meeting.wav")
    mic = np.array([0, 1000, -1000, 5], dtype=np.float32)
    system = np.array([7, 7], dtype=np.float32)  # shorter track is zero-padded

    saved = tracks.save_tracks(audio_path, mic, system)
    loaded_mic, loaded_sys = tracks.load_tracks(audio_path)

    assert saved == tracks.tracks_path_for(audio_path)
    assert len(loaded_mic) == len(loaded_sys) == 4
    np.testing.assert_allclose(loaded_mic * 32768, mic, atol=1)
    np.testing.assert_allclose(loaded_sys * 32768, [7, 7, 0, 0], atol=1)


def test_no_segments_means_no_split():
    mic, system = _tracks()
    assert tracks.split_speakers_by_track({"segments": []}, mic, system) == {}


def test_speaker_on_both_sides_is_split():
    mic, system = _tracks()
    result = {
        "segments": [
            _seg(0, 10, "SPEAKER_00"),    # mic side
            _seg(10, 20, "SPEAKER_00"),   # mic side
            _seg(20, 30, "SPEAKER_00"),   # system side: 10s >= 8s and >= 10%
            _seg(30, 40, "SPEAKER_01"),   # system side only
        ],
        "word_segments": [
            {"start": 20.5, "end": 21.0, "word": "x", "speaker": "SPEAKER_00"},
            {"start": 5.0, "end": 5.5, "word": "x", "speaker": "SPEAKER_00"},
        ],
    }

    split = tracks.split_speakers_by_track(result, mic, system)

    assert split == {"SPEAKER_02": "SPEAKER_00"}
    assert [s["speaker"] for s in result["segments"]] == [
        "SPEAKER_00", "SPEAKER_00", "SPEAKER_02", "SPEAKER_01"]
    assert result["segments"][2]["words"][0]["speaker"] == "SPEAKER_02"
    assert [w["speaker"] for w in result["word_segments"]] == ["SPEAKER_02", "SPEAKER_00"]


def test_small_minority_share_is_not_split():
    mic, system = _tracks()
    result = {"segments": [
        _seg(0, 10, "SPEAKER_00"),
        _seg(10, 20, "SPEAKER_00"),
        _seg(20, 25, "SPEAKER_00"),   # only 5s on the other side (< 8s)
    ]}

    assert tracks.split_speakers_by_track(result, mic, system) == {}
    assert {s["speaker"] for s in result["segments"]} == {"SPEAKER_00"}


def test_save_tracks_stores_setup_and_load_setup_reads_it(tmp_path):
    audio_path = str(tmp_path / "x.wav")
    mic, system = _tracks()
    tracks.save_tracks(audio_path, mic * 1000, system * 1000, setup="loudspeaker")
    assert tracks.load_setup(audio_path) == "loudspeaker"
    assert tracks.load_tracks(audio_path) is not None


def test_load_setup_is_none_for_untagged_or_missing_sidecar(tmp_path):
    audio_path = str(tmp_path / "x.wav")
    assert tracks.load_setup(audio_path) is None
    mic, system = _tracks()
    tracks.save_tracks(audio_path, mic, system)
    assert tracks.load_setup(audio_path) is None


def _loudspeaker_call(seconds=20.0):
    """(mic, playback) in int16 value range: remote speech-like noise bursts
    on the playback track, and on the microphone only their Echo - 300 ms
    late, low-passed, at a third of the level."""
    rng = np.random.default_rng(5)
    n = int(seconds * SR)
    bursts = (rng.uniform(size=n // 4000 + 1) < 0.7).repeat(4000)[:n]
    playback = np.convolve(rng.standard_normal(n), np.hanning(7), mode="same") * bursts * 3000
    delay = int(0.3 * SR)
    mic = np.convolve(np.concatenate([np.zeros(delay), playback[:-delay]]), [0.3, 0.15, 0.05])[:n]
    return mic.astype(np.float32), playback.astype(np.float32)


def _raw_sidecar(audio_path):
    data, _ = sf.read(tracks.tracks_path_for(audio_path), dtype="float32", always_2d=True)
    return data[:, 0], data[:, 1]


def test_loudspeaker_sidecar_loads_the_mic_track_without_echo(tmp_path):
    audio_path = str(tmp_path / "x.wav")
    mic, playback = _loudspeaker_call()
    tracks.save_tracks(audio_path, mic, playback, setup="loudspeaker")
    raw_mic, raw_playback = _raw_sidecar(audio_path)

    loaded_mic, loaded_playback = tracks.load_tracks(audio_path)

    def level_db(x):
        x = x[2 * SR:].astype(np.float64)  # after the canceller has adapted
        return 10 * np.log10(np.mean(x ** 2) + 1e-20)

    assert len(loaded_mic) == len(raw_mic)
    assert level_db(loaded_mic) <= level_db(raw_mic) - 15.0
    np.testing.assert_array_equal(loaded_playback, raw_playback)


@pytest.mark.parametrize("setup", ["headset", None])
def test_headset_and_pre_setup_sidecars_load_unchanged(tmp_path, setup):
    audio_path = str(tmp_path / "x.wav")
    mic, playback = _loudspeaker_call()
    tracks.save_tracks(audio_path, mic, playback, setup=setup)
    raw_mic, raw_playback = _raw_sidecar(audio_path)

    loaded_mic, loaded_playback = tracks.load_tracks(audio_path)

    np.testing.assert_array_equal(loaded_mic, raw_mic)
    np.testing.assert_array_equal(loaded_playback, raw_playback)


# --- Speaker changes inside long segments (#36) ---------------------------

def _long_seg(start, end, speaker, word_seconds=0.5):
    """One long segment (as Apple SpeechAnalyzer returns them) with a word
    every word_seconds."""
    words = [{"start": t, "end": t + word_seconds * 0.8, "word": f"w{t:g}", "speaker": speaker}
             for t in np.arange(start, end, word_seconds).tolist()]
    return {"start": start, "end": end, "text": " ".join(w["word"] for w in words),
            "speaker": speaker, "words": words}


def _alternating_tracks():
    # Mic loud 0-10s and 20-30s, system loud 10-20s and 30-40s.
    return _signal([(0, 10), (20, 30)], seed=1), _signal([(10, 20), (30, 40)], seed=2)


def test_a_speaker_change_inside_a_long_segment_is_split_at_the_words():
    mic, system = _alternating_tracks()
    result = {"segments": [_long_seg(0, 20, "SPEAKER_00"), _long_seg(20, 40, "SPEAKER_00")]}
    result["word_segments"] = [dict(w) for s in result["segments"] for w in s["words"]]

    split = tracks.split_speakers_by_track(result, mic, system)

    # The system side has slightly more speech (20 s vs 19.8 s), so it keeps
    # SPEAKER_00 and the microphone parts move.
    assert split == {"SPEAKER_01": "SPEAKER_00"}
    segs = result["segments"]
    assert [(s["start"], s["end"], s["speaker"]) for s in segs] == [
        (0, 9.9, "SPEAKER_01"), (10.0, 20, "SPEAKER_00"),
        (20, 29.9, "SPEAKER_01"), (30.0, 40, "SPEAKER_00")]
    assert segs[1]["text"].startswith("w10 w10.5") and segs[1]["text"].endswith("w19.5")
    assert all(w["speaker"] == s["speaker"] for s in segs for w in s["words"])
    assert {w["speaker"] for w in result["word_segments"] if w["start"] >= 30} == {"SPEAKER_00"}
    assert {w["speaker"] for w in result["word_segments"] if w["start"] < 10} == {"SPEAKER_01"}


def test_a_long_segment_whose_speaker_is_not_split_stays_whole():
    # Both sides inside one segment, but only 4 s on the minority side (< 8 s).
    mic, system = _signal([(0, 16)], seed=1), _signal([(16, 20)], seed=2)
    seg = _long_seg(0, 20, "SPEAKER_00")
    result = {"segments": [seg]}

    assert tracks.split_speakers_by_track(result, mic, system) == {}
    assert result["segments"] == [seg] and len(seg["words"]) == 40


def test_a_short_blip_from_the_other_side_does_not_cut_a_segment():
    # 0.5 s of system audio inside the local speech is not a speaker change.
    mic = _signal([(0, 10), (10.5, 20), (20, 30)], seed=1)
    system = _signal([(10, 10.5), (30, 40)], seed=2)
    result = {"segments": [_long_seg(0, 30, "SPEAKER_00"), _long_seg(30, 40, "SPEAKER_00")]}

    tracks.split_speakers_by_track(result, mic, system)

    assert [(s["start"], s["end"], s["speaker"]) for s in result["segments"]] == [
        (0, 30, "SPEAKER_00"), (30, 40, "SPEAKER_01")]


# --- Speaker labels follow the words in a Call (#61) ------------------------

def _turns_seg(start, end, speaker, turns, word_seconds=0.5):
    """One long segment labelled `speaker` (whisperx's segment label: the
    speaker it overlaps most) whose words carry the speaker of their turn:
    turns = [(start, end, speaker)], as diarization assigns them."""
    def turn_speaker(t):
        return next(spk for a, b, spk in turns if a <= t < b)
    words = [{"start": t, "end": t + word_seconds * 0.8, "word": f"w{t:g}", "speaker": turn_speaker(t)}
             for t in np.arange(start, end, word_seconds).tolist()]
    return {"start": start, "end": end, "text": " ".join(w["word"] for w in words),
            "speaker": speaker, "words": words}


def test_a_two_person_call_whose_segments_mix_both_people_keeps_two_speakers():
    # Local person on the Microphone 0-10 s and 20-30 s, remote person on the
    # Playback 10-20 s and 30-40 s. The words' speakers are right, but each
    # long segment holds several turns and is labelled with only one of them.
    mic, system = _alternating_tracks()
    turns = [(0, 10, "SPEAKER_00"), (10, 20, "SPEAKER_01"), (20, 30, "SPEAKER_00"), (30, 40, "SPEAKER_01")]
    result = {"segments": [_turns_seg(0, 15, "SPEAKER_00", turns),
                           _turns_seg(15, 40, "SPEAKER_01", turns)]}
    result["word_segments"] = [dict(w) for s in result["segments"] for w in s["words"]]

    assert tracks.split_speakers_by_track(result, mic, system) == {}

    segs = result["segments"]
    assert [(s["start"], s["speaker"]) for s in segs] == [
        (0, "SPEAKER_00"), (10.0, "SPEAKER_01"), (15, "SPEAKER_01"),
        (20.0, "SPEAKER_00"), (30.0, "SPEAKER_01")]
    assert segs[1]["text"].startswith("w10 ") and segs[3]["text"].startswith("w20 ")
    assert all(w["speaker"] == s["speaker"] for s in segs for w in s["words"])
    assert {w["speaker"] for w in result["word_segments"]} == {"SPEAKER_00", "SPEAKER_01"}


def test_a_call_with_two_remote_people_keeps_three_speakers():
    # One local person (Microphone 0-10 s, 20-30 s), two remote people on the
    # Playback: SPEAKER_01 at 10-20 s, SPEAKER_02 at 30-40 s.
    mic, system = _alternating_tracks()
    turns = [(0, 10, "SPEAKER_00"), (10, 20, "SPEAKER_01"), (20, 30, "SPEAKER_00"), (30, 40, "SPEAKER_02")]
    result = {"segments": [_turns_seg(0, 20, "SPEAKER_00", turns),
                           _turns_seg(20, 40, "SPEAKER_02", turns)]}

    assert tracks.split_speakers_by_track(result, mic, system) == {}
    assert [(s["start"], s["speaker"]) for s in result["segments"]] == [
        (0, "SPEAKER_00"), (10.0, "SPEAKER_01"), (20, "SPEAKER_00"), (30.0, "SPEAKER_02")]


def test_a_single_misassigned_word_does_not_cut_a_segment():
    mic, system = _tracks()
    seg = _turns_seg(0, 20, "SPEAKER_00", [(0, 9.9, "SPEAKER_00"), (9.9, 10.4, "SPEAKER_01"),
                                           (10.4, 20, "SPEAKER_00")])
    result = {"segments": [seg]}

    tracks.split_speakers_by_track(result, mic, system)

    assert [(s["start"], s["end"], s["speaker"]) for s in result["segments"]] == [(0, 20, "SPEAKER_00")]


def test_a_segment_labelled_with_none_of_its_words_speakers_is_relabelled():
    mic, system = _tracks()
    seg = _turns_seg(20, 30, "SPEAKER_00", [(20, 30, "SPEAKER_01")])
    result = {"segments": [_seg(0, 20, "SPEAKER_00"), seg]}

    assert tracks.split_speakers_by_track(result, mic, system) == {}
    assert [s["speaker"] for s in result["segments"]] == ["SPEAKER_00", "SPEAKER_01"]


def test_a_sparse_segment_counts_on_the_side_of_its_words():
    # 4-23.5 s spans mostly Microphone speech (0-20 s) that the Backend didn't
    # transcribe; its only words lie on the Playback side (21-23 s). By its
    # span it would count 19.5 s on the Microphone and split SPEAKER_01.
    mic, system = _tracks()
    sparse = {"start": 4.0, "end": 23.5, "text": "a b", "speaker": "SPEAKER_01", "words": [
        {"start": 21.0, "end": 22.0, "word": "a", "speaker": "SPEAKER_01"},
        {"start": 22.0, "end": 23.0, "word": "b", "speaker": "SPEAKER_01"}]}
    result = {"segments": [_seg(0, 4, "SPEAKER_00"), sparse, _seg(24, 40, "SPEAKER_01")]}

    assert tracks.split_speakers_by_track(result, mic, system) == {}
    assert [s["speaker"] for s in result["segments"]] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_01"]


def test_a_picked_track_file_stands_for_its_recording(tmp_path):
    recording = tmp_path / "261218_0900_Meeting.wav"
    recording.write_bytes(b"")
    (tmp_path / "261218_0900_Meeting.tracks.flac").write_bytes(b"")

    assert tracks.recording_for(str(tmp_path / "261218_0900_Meeting.tracks.flac")) == str(recording)


def test_a_track_file_without_its_recording_stays_as_picked(tmp_path):
    lone = tmp_path / "copied_alone.tracks.flac"
    lone.write_bytes(b"")

    assert tracks.recording_for(str(lone)) == str(lone)
