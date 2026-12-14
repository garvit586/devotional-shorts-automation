# Devotional Shorts Automation

**An end-to-end AI content pipeline that writes, voices, illustrates, edits, schedules and uploads Hindi devotional videos to YouTube without manual work.**

It runs four content verticals on one shared core: Bhagavad Gita Shorts, a daily horoscope (Rashifal), bhajan music videos with verse-aligned Shorts, and long-form meditation music. Windows Task Scheduler triggers the jobs, and the YouTube Data API publishes each video at the time slot where that content performs best.

> **Live channel:** [Pure Devotion (@PureDevotionOfficial)](https://www.youtube.com/@PureDevotionOfficial)

<table>
<tr>
<td width="260" align="center">
<a href="docs/demo.mp4"><img src="docs/demo.gif" width="240" alt="Generated Bhagavad Gita Short"></a><br>
<sub>A pipeline-generated Gita Short. <a href="docs/demo.mp4">Full video ▶</a></sub>
</td>
<td>

### Results (Dec 2026)

| | |
|---|---|
| Videos published | **420+** in ~6 months (~2.4 / day) |
| Total views | **44.5k+** |
| Subscribers | **150+** |
| Best-performing Short | **14.4k views** |
| Custom thumbnails | 100% of uploads |

Rashifal (daily horoscope) is the highest-volume performer, with **94 videos and 14k+ views** and several individual episodes above 1k views. Gita Shorts make up most of the volume (~300 videos).

</td>
</tr>
</table>

---

## Highlights

- **Multi-model generation.** LLMs (Gemini 2.5 Flash, GPT) write scripts, scene plans and SEO metadata. GPT-Image creates scene art. Edge-TTS / CosyVoice 2 narrate in Hindi. A HuggingFace Sanskrit TTS model chants the shlokas. ACE-Step generates music locally.
- **Lyric-to-audio alignment.** faster-whisper word timestamps are matched to the known lyrics with dynamic-programming alignment over a phonetic (transliterated) form. Shorts are then cut on complete doha/chaupai boundaries instead of mid-verse.
- **FFmpeg composition engine.** Ken Burns motion, Devanagari text overlays, chant + narration mixing, loudness normalisation to -14 LUFS, warm colour grading to blend AI art with Pexels stock footage, and seamless crossfaded loops for multi-hour meditation audio.
- **Upload scheduling.** Videos are uploaded as private with `publishAt`, so render time is decoupled from release time. Each vertical has its own publish slots, chosen from channel analytics.
- **Duplicate-upload guard.** Before uploading, the pipeline checks the live channel uploads list (including private and scheduled videos) instead of a local ledger, so it stays correct when the pipeline runs on several machines.
- **Human-in-the-loop where it matters.** Bhajan and meditation use a `generate → review → approve` flow. Gita and Rashifal run fully unattended.
- **Cached, resumable steps.** Every stage writes its artefact to disk and is skipped on re-run unless you pass `--force`. You can run any subset of steps with `--steps`.

---

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        A1[Gita verse JSON]
        A2[Rashi data + date]
        A3[Bhajan audio + lyrics]
        A4[Meditation audio + meta]
    end

    subgraph Generation
        B1[LLM<br/>Gemini / GPT<br/>script · scenes · metadata]
        B2[Image gen<br/>GPT-Image / Pexels / Pixabay]
        B3[Voice<br/>Edge-TTS · CosyVoice 2<br/>Sanskrit TTS]
        B4[Music<br/>ACE-Step 1.5]
        B5[Alignment<br/>faster-whisper + DP]
    end

    C[FFmpeg composer<br/>Ken Burns · overlays · mix · LUFS]
    D[Upload<br/>dedupe guard · publishAt · playlists · thumbnails]
    E[(YouTube)]
    S[Scheduler<br/>Windows Task Scheduler] -.triggers.-> Inputs

    A1 & A2 --> B1
    A3 --> B1 & B5
    A4 --> B2
    B1 --> B2 & B3
    B4 -.optional.-> A3
    B2 & B3 & B5 --> C --> D --> E
```

| Vertical | Output | Cadence | Mode |
|---|---|---|---|
| **Gita Shorts** | 60s vertical Short: Sanskrit chant + Hindi narration + AI art | 2× / week | Unattended |
| **Rashifal** | ~90–120s daily horoscope covering all 12 rashis | Daily | Unattended |
| **Bhajan** | 1920×1080 music video + verse-aligned 1080×1920 Shorts + thumbnail | Per bhajan | Review → approve |
| **Meditation** | Long-form looped music video with nature ambience + thumbnail | 2× / week | Review → approve |

---

## Project structure

```
├── main.py                 # Gita Shorts pipeline (per verse / per chapter)
├── compile_chapter.py      # Concatenate verse Shorts into a full chapter video
├── fetch_gita_data.py      # Builds data/chapterN.json from the open gita/gita dataset
├── save_token.py           # One-time YouTube OAuth
│
├── pipeline/               # Shared core
│   ├── llm/                #   Gemini script + metadata generation
│   ├── image/              #   Scene image generation (Azure/OpenAI, Flux-ready)
│   ├── narration/          #   Edge-TTS / CosyVoice 2 (FastAPI server) narration
│   ├── chant/              #   Sanskrit TTS + tanpura mix, ACE-Step client
│   ├── composer/           #   FFmpeg video composition
│   └── upload/             #   YouTube uploader, publish scheduler, duplicate guard
│
├── rashifal/               # Daily horoscope vertical
├── bhajan/                 # Bhajan video + Shorts vertical (align, detect, shorts, thumbnail)
├── meditation/             # Long-form meditation vertical (loop audio, stock visuals)
├── scheduler/              # Task Scheduler entry points + state tracking
├── config/
│   ├── settings.yaml       # All non-secret configuration
│   └── loader.py           # YAML loader with .env overlay for secrets / machine paths
└── data/                   # Bhagavad Gita verses (18 chapters)
```

---

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.11 |
| LLMs | Gemini 2.5 Flash (`google-genai`), OpenAI GPT |
| Images | GPT-Image (OpenAI / Azure OpenAI), Pexels & Pixabay APIs |
| Speech | Edge-TTS, CosyVoice 2 (self-hosted FastAPI), HuggingFace Sanskrit TTS + SNAC codec |
| Music | ACE-Step 1.5 (local), librosa |
| Alignment | faster-whisper (word timestamps) |
| Video | FFmpeg / ffprobe, Pillow (thumbnails) |
| Publishing | YouTube Data API v3, OAuth 2.0 |
| Orchestration | Windows Task Scheduler, Pydantic models, YAML config |

---

## Setup

### 1. Install

```bash
git clone https://github.com/<you>/devotional-shorts-automation.git
cd devotional-shorts-automation
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
# Optional, for the local Sanskrit chant model:
pip install -r requirements_sanskrit_model.txt
```

Install [FFmpeg](https://ffmpeg.org/download.html) and make sure `ffmpeg` and `ffprobe` are on your `PATH`, or set `FFMPEG_PATH` / `FFPROBE_PATH` in `.env`.

### 2. Secrets

```bash
cp .env.example .env    # then fill in your keys
```

### 3. YouTube OAuth

1. In [Google Cloud Console](https://console.cloud.google.com), enable **YouTube Data API v3**.
2. Create **OAuth 2.0 credentials (Desktop app)** and save them as `client_secrets.json` in the project root.
3. Run `python save_token.py`. A browser window opens for consent, and the script writes `youtube_token.json`.
4. Optionally, put your playlist IDs in `config/settings.yaml` (`youtube.playlist_id`, `rashifal.youtube.playlist_id`, …).

### 4. Gita data

```bash
python fetch_gita_data.py        # data/ already ships with all 18 chapters; use this to rebuild
```

---

## Usage

### Gita Shorts

```bash
python main.py --chapter 2 --verse 47                 # one verse, all steps
python main.py --chapter 2                            # whole chapter
python main.py --chapter 2 --verse 47 --steps llm images compose
python main.py --chapter 2 --verse 47 --force         # ignore cache
python compile_chapter.py --chapter 2                 # stitch verses into one long video
```

Steps: `llm` → `chant` → `narration` → `images` → `compose` → `metadata` → `upload`

### Rashifal

```bash
python rashifal/main.py --build-assets                # one-time: zodiac art pool (5 images × 12 rashis)
python rashifal/main.py                               # today's video
python rashifal/main.py --date 2026-12-20
```

Steps: `script` → `rich` → `narration` → `compose` → `metadata` → `upload`

### Bhajan

```bash
# Put audio.mp3 + meta.yaml in bhajan/input/<name>/  (see bhajan/input/example_bhajan/)
python bhajan/main.py --bhajan <name>
python bhajan/main.py --bhajan <name> --steps detect shorts upload-shorts
```

Steps: `llm` → `images` → `thumbnail` → `video` → `detect` (Whisper alignment) → `shorts` → `upload-video` → `upload-shorts`

**Optional: local AI music with ACE-Step**

```bash
python -m bhajan.generate <name>       # renders several takes into bhajan/review/<name>/
python -m bhajan.approve <name> 2      # promote take 2 and run the full pipeline
```

### Meditation

```bash
# Put audio.mp3 + meta.yaml in meditation/input/<name>/  (see meditation/input/example_meditation/)
python -m meditation.generate <name>   # fetch visual, build loop audio, then review
python -m meditation.approve <name>    # compose long-form video + thumbnail, then upload
```

Optional nature ambience: drop files in `meditation/nature_sounds/<birds|river|rain|forest>/`.

### Scheduling (Windows)

Point Task Scheduler at `scheduler/run_task.bat` (Gita, several times a day; it only produces a video on configured days) and `scheduler/rashifal_task.bat` (once each morning). Publish slots live in the `schedule:` section of `config/settings.yaml`.

---

## Configuration

`config/settings.yaml` holds every tunable setting: models, image sizes, FFmpeg encoding, text overlay styling, clip lengths, alignment thresholds, publish slots and a festival calendar. `config/loader.py` overlays secrets and machine-specific paths from `.env`, so the YAML file never contains credentials.

---

## Design notes

- **Why upload private + `publishAt`?** Rendering happens whenever the machine is free, but release time affects reach. Scheduling the publish time on YouTube separates the two.
- **Why check the live channel for duplicates?** An early version tracked uploads in a local state file. When the pipeline ran on two machines, both uploaded the same video. Querying the channel's uploads playlist costs about one quota unit per 50 videos and is always accurate.
- **Why align lyrics instead of detecting energy peaks?** A Short that cuts mid-verse feels broken. Aligning Whisper's transcription with the known lyrics gives exact verse boundaries. The energy-based detector is kept as a fallback when alignment confidence is low.

---

## License

[MIT](LICENSE). The Bhagavad Gita text in `data/` comes from the open [gita/gita](https://github.com/gita/gita) dataset.
