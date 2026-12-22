"""Find and transcribe recordings locally. Each command emits one JSON result."""
import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import NamedTemporaryFile


class CLIError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise CLIError("usage", f"{message}. Run {self.prog} --help for usage.")


def parse_args(argv):
    parser = Parser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="List local files with an audio track.")
    listing.add_argument("directory", nargs="?", type=Path, default=Path("input"))

    command = commands.add_parser("transcribe", help="Save a UTF-8 transcript using Whisper.", allow_abbrev=False)
    command.add_argument("source", type=Path, metavar="RECORDING")
    command.add_argument("--output-dir", type=Path, default=Path("output"), help="Default: output/")
    command.add_argument("--force", action="store_true", help="Replace an existing transcript.")
    command.add_argument("--model", help="Whisper model name or local directory.")
    command.add_argument("--language", help="Spoken language code, e.g. en or bn.")
    command.add_argument("--device", choices=("auto", "cpu", "cuda"))
    return parser.parse_args(argv)


def find_recordings(directory: Path) -> list[Path]:
    """Probe local file contents without loading Whisper."""
    import av
    from transcription import open_recording

    if not directory.is_dir():
        raise CLIError("invalid_directory", f"Expected a directory at {directory}")
    recordings = []
    for path in directory.iterdir():
        if not path.is_file() or path.name.startswith("."):
            continue
        try:
            with open_recording(path) as container:
                if container.streams.audio:
                    recordings.append(path)
        except (OSError, av.FFmpegError):
            continue
    return sorted(recordings, key=lambda path: (path.name.casefold(), path.name))


def output_path(args: argparse.Namespace) -> Path:
    """Check the transcript destination before starting inference."""
    path = args.output_dir.absolute() / f"{args.source.stem}.txt"
    if path.is_symlink() or (path.exists() and (not path.is_file() or path.samefile(args.source))):
        raise CLIError("invalid_output", f"Choose another output directory for {path}")
    if path.exists() and not args.force:
        raise CLIError("output_exists", f"{path} already exists. Choose another --output-dir or use --force.")
    return path


def save(path: Path, content: str, force: bool):
    if not force:
        # Another run could have created the file during inference.
        with path.open("x", encoding="utf-8") as output:
            output.write(content)
        return

    # Keep the previous version intact until the replacement is fully written.
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    staged = Path(temp.name)
    try:
        with temp:
            temp.write(content)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def transcribe(args: argparse.Namespace) -> str:
    import config
    from transcription import AudioTooLongError, InvalidAudioError, Transcriber

    whisper = Transcriber(
        model_size=args.model or config.WHISPER_MODEL,
        language=args.language or config.WHISPER_LANGUAGE,
        device=args.device or config.WHISPER_DEVICE,
    )
    try:
        text = whisper.transcribe(args.source, max_seconds=config.MAX_AUDIO_MINUTES * 60)
    except InvalidAudioError as exc:
        raise CLIError("invalid_audio", str(exc)) from exc
    except AudioTooLongError as exc:
        raise CLIError("audio_too_long", f"Maximum duration is {config.MAX_AUDIO_MINUTES} minutes.") from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise CLIError("transcription_failed", "Check the Whisper model, language and device.") from exc
    if not text.strip():
        raise CLIError("no_speech", "No speech was detected.")
    return text


def run(args: argparse.Namespace) -> dict:
    if args.command == "list":
        return {"recordings": [str(p.absolute()) for p in find_recordings(args.directory)]}

    if not args.source.is_file():
        raise CLIError("invalid_input", f"Expected a file at {args.source}")

    transcript = output_path(args)
    transcript.parent.mkdir(parents=True, exist_ok=True)
    save(transcript, transcribe(args), args.force)
    return {"transcript_path": str(transcript)}


def main(argv=None) -> int:
    result = {}
    try:
        args = parse_args(argv)
        result["command"] = args.command
        with redirect_stdout(sys.stderr):
            result.update(run(args))
    except CLIError as exc:
        error = {"code": exc.code, "message": str(exc)}
    except FileExistsError as exc:
        error = {"code": "output_exists", "message": f"Path already exists: {exc.filename}"}
    except OSError as exc:
        error = {"code": "io_error", "message": str(exc)}
    except ImportError as exc:
        error = {"code": "dependency", "message": f"Check requirements-cli.txt and the virtual environment ({exc.name})."}
    except ValueError as exc:
        error = {"code": "configuration", "message": str(exc)}
    else:
        print(json.dumps({"ok": True, **result}))
        return 0
    print(json.dumps({"ok": False, **result, "error": error}))
    return 2 if error["code"] == "usage" else 1


if __name__ == "__main__":
    sys.exit(main())
