"""Known speakers in Settings: delete, rename, merge, and merge suggestions
by spelling (voxscribe.speaker_profiles, against a temporary profile file)."""

import pytest

import voxscribe.speaker_profiles as speaker_profiles


@pytest.fixture(autouse=True)
def profile_file(tmp_path, monkeypatch):
    monkeypatch.setattr(speaker_profiles, "PROFILES_DIR", str(tmp_path))
    monkeypatch.setattr(speaker_profiles, "PROFILES_PATH", str(tmp_path / "speaker_profiles.json"))


def _known(profiles):
    speaker_profiles.save_profiles(profiles)


def test_renaming_onto_an_existing_name_merges_weighted_by_recordings():
    _known({"Clemens Linnhof": {"embedding": [1.0, 0.0], "samples": 1},
            "Clemens Linnhoff": {"embedding": [0.0, 1.0], "samples": 3}})

    speaker_profiles.rename_profile("Clemens Linnhof", "Clemens Linnhoff")

    assert speaker_profiles.load_profiles() == {
        "Clemens Linnhoff": {"embedding": [0.25, 0.75], "samples": 4}}


def test_deleting_forgets_only_that_voice():
    _known({"Unbekannt": {"embedding": [1.0, 0.0], "samples": 2},
            "Jonas": {"embedding": [0.0, 1.0], "samples": 7}})

    speaker_profiles.delete_profile("Unbekannt")

    assert list(speaker_profiles.load_profiles()) == ["Jonas"]


def _profiles_named(*names):
    return {name: {"embedding": [1.0, 0.0], "samples": 1} for name in names}


def test_spelling_variants_are_suggested_for_merging():
    # The three typing errors found in a real profile file (2026-12-18).
    suggestions = speaker_profiles.merge_suggestions(_profiles_named(
        "Clemens Linnhof", "Clemens Linnhoff", "Taejong He", "Taejung Her",
        "Sara Elia", "Sara Eliasson"))

    assert sorted(suggestions) == [("Clemens Linnhof", "Clemens Linnhoff"),
                                   ("Sara Elia", "Sara Eliasson"),
                                   ("Taejong He", "Taejung Her")]


def test_different_people_with_the_same_first_name_are_not_suggested():
    suggestions = speaker_profiles.merge_suggestions(_profiles_named(
        "Christian Klinkert", "Christian Mertens", "David Fischer", "David Gosert"))

    assert suggestions == []


def test_a_first_name_alone_is_suggested_with_the_full_name():
    suggestions = speaker_profiles.merge_suggestions(_profiles_named("Niklas", "Niklas Pfahl"))

    assert suggestions == [("Niklas", "Niklas Pfahl")]


def test_correcting_a_typed_name_forgets_the_misspelled_one():
    _known({"Clemens Linnhoff": {"embedding": [0.0, 1.0], "samples": 3}})
    journal = speaker_profiles.EnrollmentJournal()
    journal.enroll([("Clemens Linnhof", [1.0, 0.0])])

    journal.undo("Clemens Linnhof")

    assert list(speaker_profiles.load_profiles()) == ["Clemens Linnhoff"]


def test_removing_a_name_restores_what_was_known_before():
    _known({"Jonas": {"embedding": [0.0, 1.0], "samples": 7}})
    journal = speaker_profiles.EnrollmentJournal()
    journal.enroll([("Jonas", [1.0, 0.0])])

    journal.undo("Jonas")

    assert speaker_profiles.load_profiles() == {"Jonas": {"embedding": [0.0, 1.0], "samples": 7}}


def test_removing_a_name_this_transcript_never_taught_changes_nothing():
    # An automatic match ("Niklas") was never enrolled - his profile stays.
    _known({"Niklas Pfahl": {"embedding": [0.0, 1.0], "samples": 1}})
    journal = speaker_profiles.EnrollmentJournal()

    journal.undo("Niklas Pfahl")

    assert list(speaker_profiles.load_profiles()) == ["Niklas Pfahl"]
