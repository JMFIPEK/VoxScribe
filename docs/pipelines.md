# Pipelines

How audio travels through VoxScribe, from recording to transcript, and how
an Update is installed - each split into Windows and macOS. Terms (Recording
mode, Setup, Provider, Stray speaker, ...) are explained in
[GLOSSARY.md](../GLOSSARY.md). Linux has microphone recording only and is
left out.

## 1. Recording

The Recording mode picks the sources. A **Call** records two tracks: besides
the mono `.wav` it saves `<name>.tracks.flac` (Microphone + Playback, and the
Setup), which transcription uses later.

```mermaid
flowchart LR
    subgraph WIN["Windows"]
        direction TB
        W_PB["Playback only"] --> W_LOOP["WASAPI loopback<br/>(PyAudioWPatch)"]
        W_ROOM["In room"] --> W_MIC["Microphone<br/>(PyAudioWPatch)"]
        W_CALL["Call<br/>Headset or Loudspeaker"] --> W_LOOP2["WASAPI loopback"]
        W_CALL --> W_MIC2["Microphone"]
    end

    subgraph MAC["macOS"]
        direction TB
        M_PB["Playback only"] --> M_SCK["SystemAudioCapture<br/>(ScreenCaptureKit helper)"]
        M_ROOM["In room"] --> M_SD["Microphone<br/>(sounddevice)"]
        M_HS["Call - Headset"] --> M_SCK2["SystemAudioCapture"]
        M_HS --> M_SD2["Microphone<br/>(sounddevice)"]
        M_LS["Call - Loudspeaker"] --> M_SCK3["SystemAudioCapture"]
        M_LS --> M_MC["MicCapture helper<br/>(Apple voice processing)"]
    end

    W_LOOP --> WAV
    W_MIC --> WAV
    M_SCK --> WAV
    M_SD --> WAV
    W_LOOP2 --> TA
    W_MIC2 --> TA
    M_SCK2 --> TA
    M_SD2 --> TA
    M_SCK3 --> TA
    M_MC --> TA

    TA["Track assembler<br/>keeps both tracks in sync,<br/>16 kHz, mixes"] --> WAV["recording.wav<br/>(16 kHz mono)"]
    TA --> FLAC["recording.tracks.flac<br/>(Microphone + Playback, Setup)"]
```

## 2. Transcription

Three steps, the same on both platforms; only the choice of **Backend**
(step 1) differs. The default is the configured default **Provider**; if
there is none or it fails, the best local model for the machine takes over.

```mermaid
flowchart TB
    IN["recording.wav<br/>(+ tracks.flac for a Call)"] --> SRC

    SRC["Audio source<br/>Call: Loudspeaker → echo removed from the mic track,<br/>tracks far apart in level → quieter one boosted"]

    SRC --> PICK{"Model picked"}
    PICK -->|"Provider (default)"| PROV["Provider<br/>(OpenAI-compatible server,<br/>audio leaves the machine)"]
    PICK -->|"local / fallback"| LOCAL

    subgraph LOCAL["1. Transcription - local Backends"]
        direction LR
        subgraph LW["Windows"]
            direction TB
            WX["WhisperX large-v3 / medium / base<br/>(NVIDIA CUDA, else CPU)"]
            OV["Whisper medium on Intel Arc<br/>(OpenVINO)"]
            PK_W["Parakeet v3<br/>(CPU, ONNX)"]
        end
        subgraph LM["macOS"]
            direction TB
            CN["Canary-1B-v2 - default<br/>(CPU, ONNX)"]
            PK_M["Parakeet v3<br/>(CPU, ONNX)"]
            SA["Apple SpeechAnalyzer<br/>(Neural Engine, own word timings)"]
        end
    end

    PROV -.->|"fails"| LOCAL
    PROV --> ALIGN
    WX --> ALIGN
    OV --> ALIGN
    PK_W --> ALIGN
    CN --> ALIGN
    PK_M --> ALIGN
    SA -->|"skips alignment"| SPK

    ALIGN["2. Alignment<br/>wav2vec2 word timings, per language<br/>Windows: CUDA / Intel XPU / CPU · macOS: MPS"] --> SPK

    subgraph SPK["3. Speaker identification (needs HuggingFace token)"]
        direction TB
        DIA["Diarization (pyannote)"] --> KIND{"Call with<br/>tracks?"}
        KIND -->|"no"| SVP["Sentence voice prints<br/>overrule pyannote where<br/>they clearly disagree"]
        KIND -->|"yes"| TSPLIT["Track split<br/>local vs. remote speakers"]
        SVP --> STRAY
        TSPLIT --> STRAY["Stray speaker merge<br/>(under 3 s of speech)"]
        STRAY --> MATCH["Voice-print matching<br/>names, Tentative matches 'Name?'"]
    end

    MATCH --> OUT["Transcript<br/>TXT · SRT · JSON"]
```

Notes:

- On Windows the Backends' devices follow the hardware: an NVIDIA GPU runs
  WhisperX on CUDA, an Intel Arc GPU (no NVIDIA) runs the OpenVINO model, and
  alignment/diarization use the same GPU. Without a GPU everything runs on
  the CPU.
- On macOS no Whisper model is installed or run. Alignment and diarization
  use the Mac's GPU (MPS).
- A failure in speaker identification keeps the transcript, just without
  speakers.

## 3. Updates

Updates follow Release tags on the remote an install was cloned from
([ADR 0002](adr/0002-updates-follow-release-tags-from-own-upstream.md),
[Updating](updating.md)). The app only offers and hands over; the launcher
installs, because the running app holds the files the Update replaces.

```mermaid
flowchart TB
    START["App starts"] --> CHECK["Background check:<br/>git ls-remote for Release tags"]
    CHECK -->|"newer Release"| NOTICE["Notice: Install and relaunch / quit<br/>(disabled while recording or transcribing)"]
    NOTICE --> MARK["Leaves update-pending.txt, quits"]

    MARK --> WL
    MARK --> ML

    subgraph WIN["Windows"]
        WL["VoxScribe.bat in its own console<br/>waits for the app to exit"] --> WAPPLY
    end
    subgraph MAC["macOS"]
        ML["VoxScribe.app reopened<br/>its launcher waits for the app to exit"] --> MAPPLY
    end

    WAPPLY["apply-pending"] --> APPLY
    MAPPLY["apply-pending"] --> APPLY

    APPLY["Check out the tag, uv sync --locked<br/>any failure → back to the previous Release"] --> WRUN
    APPLY --> MRUN

    WRUN["Windows: launcher restarts itself afresh<br/>(cmd reads .bat files by byte offset)"] --> RUN
    MRUN["macOS: launcher goes on<br/>(sync, rebuild Swift helpers if changed)"] --> RUN

    RUN["App starts again<br/>shows 'Updated to vX' or the failure once"]
```
