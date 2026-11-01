#!/bin/bash
# The second half of VoxScribe.app's start, run from the repo by the bundle's
# stub (macos/app-stub.sh) after it installed any pending Update - so this
# file is read fresh after the checkout and changes to it arrive with
# Updates. Gets REPO, UV and VOXSCRIBE_APP_BUNDLE from the stub; runs in REPO.
LOG="$HOME/.voxscribe/voxscribe.log"

fail() {
    /usr/bin/osascript -e "display alert \"VoxScribe could not start\" message \"$1\" as critical" >/dev/null 2>&1
    exit 1
}

cd "$REPO" || exit 1

# Sync only when the lock file changed since the last successful sync.
STAMP=".venv/.voxscribe-synced-uv.lock"
if [ ! -x .venv/bin/python ] || ! cmp -s uv.lock "$STAMP" 2>/dev/null; then
    [ -x "$UV" ] || fail "uv was not found."
    "$UV" sync >>"$LOG" 2>&1 || fail "Updating the environment failed - see $LOG."
    cp uv.lock "$STAMP"
fi

# Build the helpers if missing, or rebuild them when their source is newer -
# an Update's checkout changes the source, and the binaries are gitignored.
NEED_BUILD=0
for helper in SpeechAnalyzerTranscribe SystemAudioCapture MicCapture; do
    if [ ! -x "macos/$helper" ] || [ "macos/$helper.swift" -nt "macos/$helper" ]; then
        NEED_BUILD=1
    fi
done
if [ "$NEED_BUILD" = 1 ]; then
    (cd macos && ./build.sh) >>"$LOG" 2>&1 || fail "Building the Swift helpers failed - see $LOG."
fi

# "Install and quit" in the app's Update notice (#55): the app started this
# launcher only to install the Update, so don't start the app again.
[ -n "$VOXSCRIBE_NO_START" ] && exit 0

export VIRTUAL_ENV="$REPO/.venv"
exec .venv/bin/python gui_qt.py >>"$LOG" 2>&1
