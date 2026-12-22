# AI Notes

Turn a lecture recording into Markdown study notes. [faster-whisper](https://github.com/SYSTRAN/faster-whisper) transcribes the audio on your machine. With the [AI Notes skill](.agents/skills/ai-notes/SKILL.md), your agent reads the transcript and writes the notes itself. The web studio sends the transcript and optional lecture context to Anthropic for note generation. The audio stays local.

## Project layout

| Path | What it does |
| --- | --- |
| [`api.py`](api.py) | Web server (FastAPI): routes, security middleware, background jobs. Start reading here. |
| [`transcription.py`](transcription.py) | Decodes audio with PyAV and transcribes it with faster-whisper. |
| [`notes.py`](notes.py) | Builds the Anthropic prompt and reads the Markdown notes from the response. |
| [`config.py`](config.py) | Every setting and limit, read from the environment or `.env`. |
| [`cli.py`](cli.py) | Non-interactive commands for recording discovery and local transcription. |
| [`.agents/skills/ai-notes/SKILL.md`](.agents/skills/ai-notes/SKILL.md) | Project skill for agents using the CLI. |
| [`frontend/`](frontend) | The browser studio: `index.html`, `studio.js` (upload and progress), `markdown.js` (safe Markdown preview), `studio.css`. |
| [`tests/`](tests) | Offline tests with generated audio and mocked models. |

How a recording flows through the app:

```
browser ──POST /jobs──▶ api.py ──▶ transcription.py (Whisper, local) ──▶ notes.py (Anthropic) ──▶ Markdown
   ▲                       │
   └──GET /jobs/{id}───────┘  progress, live transcript, then GET /jobs/{id}/notes
```

## Setup

Use Python 3.12 or newer. In Windows PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate`.

For the **agent skill and CLI**, install the transcription dependencies. No API key is required.

```powershell
python -m pip install -r requirements-cli.txt
```

For the **web studio**, install the full dependencies (including the CLI) and create `.env` if needed.

```powershell
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

On macOS or Linux, use `cp -n .env.example .env`. Put your Anthropic API key in `.env` for the web studio. The file is ignored by git. Restart the server after changing any setting.

The first transcription downloads the Whisper model. Transcription uses an NVIDIA GPU when one is detected. On Windows, install the CUDA runtime libraries if they are missing:

```powershell
python -m pip install nvidia-cublas-cu12==12.9.2.10 nvidia-cudnn-cu12==9.28.1.4 nvidia-cuda-nvrtc-cu12==12.9.86
```

To force CPU transcription, set `WHISPER_DEVICE=cpu`.

## Run the web studio

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/, choose a recording and a transcription model, and select **Generate notes**. The page shows the transcript as Whisper recognizes speech, then shows the notes with copy and download buttons. You can pause updates, stop the job, or refresh the page. The job id in the URL reconnects to the same job.

Finished jobs stay available for one hour. Restarting the server clears all jobs. Run **one** Uvicorn worker. Jobs and the loaded Whisper model live in that process's memory.

## Security

The server has **no login**. It is built for one person on their own computer.

- Keep `--host 127.0.0.1`. The server only answers requests addressed to `127.0.0.1`, `localhost` or `[::1]`, which blocks DNS-rebinding attacks.
- Browsers cannot submit uploads or stop jobs from another site (cross-site request forgery). The server rejects state-changing requests whose `Origin` is not the server itself.
- Pages get a strict Content Security Policy and cannot be framed. The notes preview builds DOM nodes from text and never inserts generated HTML.
- A job id is a random UUID and works like a password for that job's transcript, notes and stop button until the job expires.
- Uploads are limited in size, duration, number of fields, and concurrency. FFmpeg may only read the uploaded bytes and cannot follow references to other files or URLs.
- Lecture context and transcripts are XML-escaped in the prompt and the model is told to ignore instructions inside them.

Don't expose the server to a network as it is. To share it, put it behind a reverse proxy that adds authentication and HTTPS, and add your hostname to `LOCAL_HOSTS` in `api.py`.

## HTTP API

| Route | Purpose |
| --- | --- |
| `GET /models` | Transcription models the server accepts, and the default. |
| `POST /jobs` | Multipart upload with `file`, optional `context` (up to 4,000 characters), and optional `model`. Returns HTTP 202 with `{"id": ...}`. |
| `GET /jobs/{id}?after=0` | Stage (`queued`, `transcribing`, `generating`, `ready`, `failed`, `stopping`, `stopped`), new transcript segments, and a `cursor`. Pass the cursor as the next `after` to receive only new segments. |
| `POST /jobs/{id}/stop` | Stop a queued or running job. |
| `GET /jobs/{id}/notes` | The finished Markdown, once the stage is `ready`. |
| `POST /notes` | One-shot: upload `file` and optional `context`, and the response is the Markdown. The request stays open until the notes are done. |

Interactive docs are at http://127.0.0.1:8000/docs. A one-shot example:

```powershell
curl.exe --fail -F "file=@input/lecture.m4a" -F "context=Physics, electric dipoles" -o lecture.md http://127.0.0.1:8000/notes
```

Use `curl` instead of `curl.exe` on macOS or Linux.

Audio is identified from its contents. WAV, MP3, AAC, M4A, Ogg/Opus, WebM, and video files with an audio track all work. Up to four recordings are processed at once across both upload routes, and up to 64 jobs are kept. Only one transcription runs at a time, but the next recording can be transcribed while notes for the previous one are being written.

| HTTP status | Meaning |
| --- | --- |
| 403 | The request came from another website. |
| 413 | The upload or the decoded recording exceeds the configured limit. |
| 415 | The file is not multipart form data, or has no decodable audio track. |
| 422 | The file is missing or empty, the model is not offered, or Whisper detected no speech. |
| 429 | The recording queue or the job store is full. Try again later. |
| 502 | Anthropic failed to generate notes. Check the key and model access. |
| 503 | The API key is missing or the transcription backend is unavailable. |
| 504 | Anthropic timed out. |

Notes end with a warning if Anthropic reaches the 15,000-token output limit.

## Configuration

Set these in `.env`. See [`.env.example`](.env.example).

| Variable | Default | Purpose |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | (none) | Required only for the web studio. |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | The web studio's notes model. |
| `WHISPER_MODEL` | `medium` | Default Whisper model size or a local model directory. |
| `WHISPER_DEVICE` | `auto` | `auto` uses CUDA when detected. Set `cpu` or `cuda` to choose. |
| `WHISPER_LANGUAGE` | `en` | Spoken language code, such as `bn` for Bengali. |
| `MAX_UPLOAD_MIB` | `256` | Maximum size of an upload request, in MiB. |
| `MAX_AUDIO_MINUTES` | `240` | Maximum recording length, in minutes. |

Fixed limits, such as concurrency and job retention, are at the bottom of [`config.py`](config.py).

## Agent skill and command line

In this project, try **$ai-notes transcribe input/lecture.m4a and turn it into study notes.** The CLI saves `output/lecture.txt`. The agent reads it and writes `output/lecture.md` itself. If you already have a transcript, give it directly to the agent. No web server is needed.

Run from the project root with the virtual environment active. The CLI takes explicit arguments and never prompts. Use `python cli.py --help` or add `--help` after any command.

```powershell
python cli.py list
python cli.py transcribe "input/Lecture 1.m4a" --language en
```

`list [directory]` returns absolute paths in `recordings`, sorted by name. It defaults to `input/`. Pass a recording anywhere on disk directly to `transcribe` to write `output/Lecture 1.txt`. Use `--model`, `--language` and `--device` to override Whisper settings for one run.

Choose another transcript directory with `--output-dir`. Existing transcripts are protected unless you pass `--force`. The CLI never writes Markdown.

Each command writes one JSON object to stdout. Diagnostics go to stderr. Exit code `0` means success, `1` means processing failed, and `2` means invalid arguments. On failure, check `error.code` and `error.message`. A successful transcription returns the absolute path to the UTF-8 transcript.

```json
{"ok": true, "command": "transcribe", "transcript_path": "/project/output/Lecture 1.txt"}
```

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

The tests run offline with generated audio and stand-ins for Whisper and Anthropic.
