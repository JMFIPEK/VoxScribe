# macOS setup

## Requirements

- macOS 26 (Tahoe) or newer - ScreenCaptureKit (system audio) and
  SpeechAnalyzer (optional transcription Backend) are macOS-26+ APIs
- Apple Silicon (M1 or newer)
- Python 3.11+
- Xcode Command Line Tools (`xcode-select --install`) - to build the two
  Swift helpers in `macos/`
- [uv](https://docs.astral.sh/uv/) - recommended
- No NVIDIA GPU/CUDA needed - local transcription runs NVIDIA Canary-1B-v2 on the
  CPU, alignment/diarization use MPS (Apple GPU)

## Install

There's no CUDA on a Mac - `pyproject.toml` already marks
the CUDA torch index as `win32`/`linux`-only, so macOS automatically gets
plain PyPI `torch` with MPS support:

```bash
# 1. Get the code
git clone https://github.com/JMFIPEK/VoxScribe.git voxscribe
# (KIT internal: https://gitlab.kit.edu/kit/ipek/acm/voxscribe.git)
cd voxscribe
# Switch to the newest Release (Git's "detached HEAD" note is expected)
git checkout $(git describe --tags --abbrev=0 --match "v*")

# 2. Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 3. Install Xcode Command Line Tools (if not already installed) -
#    needed to build the two Swift helpers in macos/
xcode-select --install

# 4. Install dependencies (creates .venv automatically, incl. PySide6)
uv sync

# 5. Build the Swift helpers (system-audio recording + SpeechAnalyzer Backend)
cd macos
./build.sh
cd ..
```

Then create the Dock app (next section) and start VoxScribe from Spotlight.
Set up the HuggingFace token and a provider as in the
[README](../README.md#2-huggingface-token-for-speaker-names) (steps 2 and 3).
An AI agent can do the steps above for you: see
[install-with-agent.md](install-with-agent.md).

## Dock icon (VoxScribe.app)

```bash
macos/make-app.sh          # creates ~/Applications/VoxScribe.app
```

This builds a small launcher app with the VoxScribe icon that starts the GUI
from this repo in place (the counterpart of `VoxScribe.bat` on Windows). Open
it from Spotlight or Launchpad, then right-click its Dock icon > Options >
Keep in Dock. It re-syncs the environment when `uv.lock` changes and builds
the Swift helpers if they are missing or their source changed; output goes to
`~/.voxscribe/voxscribe.log`.

- The repo path is baked in - re-run `macos/make-app.sh` if you move the repo.
- **Updates**: on an install that sits on a Release tag, the app offers newer
  Releases (see docs/adr/0002-*). "Install and relaunch" / "Install and quit"
  leave `~/.voxscribe/update-pending.txt`, reopen VoxScribe.app and quit; the
  launcher waits for the old app to exit, runs
  `python -m voxscribe.updates apply-pending` (check out the tag,
  `uv sync --locked`, back to the previous Release if anything fails), then
  starts the app, which shows the result once. Without the app (e.g. started
  with `python gui_qt.py`), the Update is installed the next time you open
  VoxScribe.app. The app itself holds only a small stub
  (`macos/app-stub.sh`): it installs the Update, then runs the repo's
  `macos/launcher.sh` (sync, Swift helpers, start), so changes to the
  launcher arrive with Updates. Re-run `macos/make-app.sh` once if your
  VoxScribe.app predates this (v1.2.0 or older); after that only if the
  stub itself changes, which it is built not to.
- macOS attributes the microphone and "Screen & System Audio Recording"
  permissions to **VoxScribe** (not Terminal) when started this way, so grant
  them once for the app on first use.
- The icon (Logo.png on a dark rounded tile) is rendered by
  `qt_app/app_icon.py`; running `python gui_qt.py` from a terminal shows the
  same icon in the Dock while it runs.

## Important notes

- Without the `macos/build.sh` step, neither system-audio recording nor the
  SpeechAnalyzer Backend work - both call compiled binaries in `macos/` as a
  subprocess (`macos/SystemAudioCapture`, `macos/MicCapture`, `macos/SpeechAnalyzerTranscribe`),
  which aren't shipped in the repo (see `.gitignore`).
- Local transcription runs NVIDIA **Canary-1B-v2** (`canary:1b-v2`, onnx-asr
  on the CPU), also when a Provider fails. The first local transcription
  downloads it (HuggingFace cache). It detects German and English per
  passage, so meetings that switch language come out right.
- **Parakeet v3** (`parakeet:tdt-0.6b-v3`) and Apple's **SpeechAnalyzer**
  (`apple:speechanalyzer`) are still available. In our Mac benchmark (#58)
  Canary got 5.5 % word error rate at ~5x realtime, Parakeet 6.7 % at ~3x,
  SpeechAnalyzer 11.5 % (and 20 % on Calls: it drops whole passages when two
  voices alternate).
- The Transcription tab's Model dropdown offers the local default (Canary),
  Parakeet v3, Apple SpeechAnalyzer and every configured Provider
  (preselected: your last pick, else the default Provider, else the local
  default; #59).
- System-audio recording requires the "Screen & System Audio Recording"
  permission (System Settings → Privacy & Security) for the process running
  VoxScribe (VoxScribe.app, or Terminal when started from there) - macOS
  prompts for this on first use.
- **Call → Loudspeaker** records the microphone with Apple's voice
  processing (`macos/MicCapture`): while Teams runs a call on the MacBook's
  own speakers and mic, a normal recording of the mic comes out almost
  silent. See `macos/README.md`.
- Speaker diarization (pyannote) works unchanged from Windows/Linux, just
  with MPS instead of CUDA - see the main README's HuggingFace token section,
  still needed here.
- Details/background on both Swift helpers: `macos/README.md`.
