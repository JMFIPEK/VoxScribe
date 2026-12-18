"""Tests for qt_app.speaker_view: stable speaker colours, ranks, shares and
the top 5 / Others split (pure, no Qt), on synthetic result dicts."""

from qt_app.speaker_view import SpeakerView

PALETTE = ["red", "blue", "green", "yellow", "purple", "teal", "orange"]


def _seg(start, end, speaker):
    return {"start": start, "end": end, "text": "x", "speaker": speaker,
            "words": [{"start": start, "end": end, "word": "x", "speaker": speaker}]}


def _result(seconds_by_id, embeddings=None):
    """One segment per Diarization ID, back to back, labelled with the ID."""
    segments, t = [], 0.0
    for spk, seconds in seconds_by_id.items():
        segments.append(_seg(t, t + seconds, spk))
        t += seconds
    return {
        "segments": segments,
        "word_segments": [w for s in segments for w in s["words"]],
        "speaker_id_map": {spk: spk for spk in seconds_by_id},
        "speaker_embeddings": embeddings or {},
    }


def test_colours_follow_speaking_time():
    view = SpeakerView(_result({"SPEAKER_00": 5, "SPEAKER_01": 30, "SPEAKER_02": 12}), PALETTE)

    assert view.color_of("SPEAKER_01") == "red"
    assert view.color_of("SPEAKER_02") == "blue"
    assert view.color_of("SPEAKER_00") == "green"


def test_renames_do_not_change_colours():
    result = _result({"SPEAKER_00": 5, "SPEAKER_01": 30, "SPEAKER_02": 12})
    view = SpeakerView(result, PALETTE)

    view.rename("SPEAKER_00", "Anna")
    view.rename("SPEAKER_01", "Ben")

    assert view.color_of("Anna") == "green"
    assert view.color_of("Ben") == "red"
    assert view.color_of("SPEAKER_02") == "blue"
    assert [s["speaker"] for s in result["segments"]] == ["Anna", "Ben", "SPEAKER_02"]
    assert [w["speaker"] for w in result["word_segments"]] == ["Anna", "Ben", "SPEAKER_02"]
    assert result["speaker_id_map"]["SPEAKER_00"] == "Anna"


def test_merge_keeps_the_larger_speakers_colour():
    result = _result({"SPEAKER_00": 5, "SPEAKER_01": 30, "SPEAKER_02": 12})
    view = SpeakerView(result, PALETTE)
    view.rename("SPEAKER_02", "Anna")

    # Anna (12s, blue) absorbs SPEAKER_01 (30s, red): the merged speaker is red.
    view.rename("SPEAKER_01", "Anna")

    assert view.color_of("Anna") == "red"
    assert [(s.label, s.color, s.seconds) for s in view.speakers()] == [
        ("Anna", "red", 42), ("SPEAKER_00", "green", 5)]
    assert set(s["speaker"] for s in result["segments"]) == {"Anna", "SPEAKER_00"}


def test_speakers_ranked_by_share():
    view = SpeakerView(_result({"SPEAKER_00": 10, "SPEAKER_01": 60, "SPEAKER_02": 30}), PALETTE)

    speakers = view.speakers()

    assert [s.label for s in speakers] == ["SPEAKER_01", "SPEAKER_02", "SPEAKER_00"]
    assert [s.rank for s in speakers] == [0, 1, 2]
    assert [round(s.share, 2) for s in speakers] == [0.6, 0.3, 0.1]


def test_top_five_get_lanes_and_the_rest_share_others():
    seconds = {f"SPEAKER_{i:02d}": s for i, s in enumerate([3, 50, 8, 40, 30, 20, 10])}
    view = SpeakerView(_result(seconds), PALETTE)

    lanes, others = view.lanes()

    assert [s.label for s in lanes] == ["SPEAKER_01", "SPEAKER_03", "SPEAKER_04", "SPEAKER_05", "SPEAKER_06"]
    assert [s.label for s in others] == ["SPEAKER_02", "SPEAKER_00"]
    # In the Others lane every speaker keeps their own colour.
    assert [s.color for s in others] == ["teal", "orange"]


def test_five_speakers_or_fewer_need_no_others_lane():
    view = SpeakerView(_result({f"SPEAKER_{i:02d}": 10 + i for i in range(5)}), PALETTE)

    lanes, others = view.lanes()

    assert len(lanes) == 5
    assert others == []


def test_voice_prints_only_for_speakers_with_ten_seconds_and_an_embedding():
    result = _result({"SPEAKER_00": 9.5, "SPEAKER_01": 12, "SPEAKER_02": 20},
                     embeddings={"SPEAKER_00": [0.1], "SPEAKER_01": [0.2]})
    view = SpeakerView(result, PALETTE)

    assert view.voice_prints("SPEAKER_01") == [[0.2]]
    assert view.enroll_hint("SPEAKER_01") is None
    assert view.voice_prints("SPEAKER_00") == []
    assert "10 s" in view.enroll_hint("SPEAKER_00")
    assert view.voice_prints("SPEAKER_02") == []
    assert "voice print" in view.enroll_hint("SPEAKER_02")


def test_the_ten_seconds_count_for_the_whole_speaker_not_each_diarization_id():
    result = _result({"SPEAKER_00": 6, "SPEAKER_01": 6.5},
                     embeddings={"SPEAKER_00": [0.1], "SPEAKER_01": [0.2]})
    view = SpeakerView(result, PALETTE)
    view.rename("SPEAKER_00", "Anna")
    view.rename("SPEAKER_01", "Anna")

    assert view.voice_prints("Anna") == [[0.2], [0.1]]
    assert view.enroll_hint("Anna") is None


def test_merging_two_short_speakers_by_name_enrolls_both():
    result = _result({"SPEAKER_00": 6, "SPEAKER_01": 6.5},
                     embeddings={"SPEAKER_00": [0.1], "SPEAKER_01": [0.2]})
    view = SpeakerView(result, PALETTE)

    assert view.apply_name("SPEAKER_01", "Anna") == []
    assert view.apply_name("SPEAKER_00", "Anna") == [("Anna", [0.1]), ("Anna", [0.2])]


def _tentative_result():
    """SPEAKER_01 is a Tentative match for Jonas, shown as "Jonas?"."""
    result = _result({"SPEAKER_00": 20, "SPEAKER_01": 30},
                     embeddings={"SPEAKER_00": [0.1], "SPEAKER_01": [0.2]})
    for seg in result["segments"]:
        if seg["speaker"] == "SPEAKER_01":
            seg["speaker"] = "Jonas?"
            for word in seg["words"]:
                word["speaker"] = "Jonas?"
    result["speaker_id_map"]["SPEAKER_01"] = "Jonas?"
    result["tentative_speakers"] = {"SPEAKER_01": "Jonas"}
    return result


def test_a_tentative_match_offers_its_name_for_confirmation():
    view = SpeakerView(_tentative_result(), PALETTE)

    assert view.tentative_name("Jonas?") == "Jonas"
    assert view.tentative_name("SPEAKER_00") is None


def test_confirming_a_tentative_match_drops_the_question_mark_and_enrolls_the_voice():
    result = _tentative_result()
    view = SpeakerView(result, PALETTE)

    enrollments = view.confirm("Jonas?")

    assert enrollments == [("Jonas", [0.2])]
    assert result["speaker_id_map"]["SPEAKER_01"] == "Jonas"
    assert [s["speaker"] for s in result["segments"]] == ["SPEAKER_00", "Jonas"]
    assert result["tentative_speakers"] == {}
    assert view.tentative_name("Jonas") is None


def test_typing_another_name_replaces_a_tentative_match():
    result = _tentative_result()
    view = SpeakerView(result, PALETTE)

    enrollments = view.apply_name("Jonas?", "Anna")

    assert enrollments == [("Anna", [0.2])]
    assert result["speaker_id_map"]["SPEAKER_01"] == "Anna"
    assert result["tentative_speakers"] == {}
    assert view.tentative_name("Anna") is None


def test_confirming_a_short_tentative_speaker_relabels_but_does_not_enroll():
    result = _tentative_result()
    result["segments"][1]["end"] = result["segments"][1]["start"] + 6
    view = SpeakerView(result, PALETTE)

    assert view.confirm("Jonas?") == []
    assert result["speaker_id_map"]["SPEAKER_01"] == "Jonas"


def test_a_profile_is_never_named_with_a_trailing_question_mark():
    view = SpeakerView(_result({"SPEAKER_00": 20}, embeddings={"SPEAKER_00": [0.1]}), PALETTE)

    assert view.apply_name("SPEAKER_00", "Maria?") == [("Maria", [0.1])]


def test_naming_a_speaker_enrolls_only_its_own_voice_prints_on_a_merge():
    result = _result({"SPEAKER_00": 20, "SPEAKER_01": 30},
                     embeddings={"SPEAKER_00": [0.1], "SPEAKER_01": [0.2]})
    view = SpeakerView(result, PALETTE)
    view.apply_name("SPEAKER_01", "Anna")

    assert view.apply_name("SPEAKER_00", "Anna") == [("Anna", [0.1])]


def _labels(result):
    return ([s["speaker"] for s in result["segments"]],
            [w["speaker"] for s in result["segments"] for w in s["words"]])


def test_removing_a_wrongly_recognized_name_makes_an_unnamed_speaker_again():
    # Recognized as Niklas, but Niklas wasn't in the Call.
    result = _result({"SPEAKER_00": 20, "SPEAKER_01": 30})
    view = SpeakerView(result, PALETTE)
    view.rename("SPEAKER_01", "Niklas")

    view.reset("Niklas")

    assert result["speaker_id_map"]["SPEAKER_01"] == "SPEAKER_01"
    assert _labels(result) == (["SPEAKER_00", "SPEAKER_01"], ["SPEAKER_00", "SPEAKER_01"])


def test_removing_a_name_splits_the_speakers_it_merged():
    result = _result({"SPEAKER_00": 20, "SPEAKER_01": 30, "SPEAKER_02": 5})
    view = SpeakerView(result, PALETTE)
    view.rename("SPEAKER_01", "Niklas")
    view.rename("SPEAKER_02", "Niklas")

    view.reset("Niklas")

    assert result["speaker_id_map"] == {
        "SPEAKER_00": "SPEAKER_00", "SPEAKER_01": "SPEAKER_01", "SPEAKER_02": "SPEAKER_02"}
    assert _labels(result)[0] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]
    assert [s.label for s in view.speakers()] == ["SPEAKER_01", "SPEAKER_00", "SPEAKER_02"]


def test_removing_a_tentative_match_leaves_no_name_to_confirm():
    result = _tentative_result()
    view = SpeakerView(result, PALETTE)

    view.reset("Jonas?")

    assert result["speaker_id_map"]["SPEAKER_01"] == "SPEAKER_01"
    assert result["tentative_speakers"] == {}
    assert view.tentative_name("SPEAKER_01") is None


def test_only_named_speakers_can_have_their_name_removed():
    result = _result({"SPEAKER_00": 20, "SPEAKER_01": 30})
    view = SpeakerView(result, PALETTE)
    view.rename("SPEAKER_01", "Niklas")

    assert view.is_named("Niklas")
    assert not view.is_named("SPEAKER_00")
