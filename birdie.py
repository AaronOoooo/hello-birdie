"""Hello Birdie v0.0.9: timed local voice question and answer."""

import json
from contextlib import contextmanager
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from vosk import Model, KaldiRecognizer, SetLogLevel

ROOT = Path(__file__).resolve().parent
VOICE = "en_GB-southern_english_female-low"


def timed(label, function, *args, **kwargs):
    started = time.perf_counter()
    result = function(*args, **kwargs)
    elapsed = time.perf_counter() - started
    print(f"[Timer] {label}: {elapsed:.2f} seconds", flush=True)
    return result


def transcribe(model, filename):
    parts = []
    with wave.open(str(filename), "rb") as audio:
        recognizer = KaldiRecognizer(model, audio.getframerate())
        while data := audio.readframes(4000):
            if recognizer.AcceptWaveform(data):
                parts.append(json.loads(recognizer.Result()).get("text", ""))
        parts.append(json.loads(recognizer.FinalResult()).get("text", ""))
    return " ".join(filter(None, parts))



def record_until_quiet(filename):
    """Record until speech is followed by quiet, with bounded waiting."""
    import os
    import select

    rate = 16000
    threshold = 350
    silence_limit = 1.3
    speech_wait_limit = 8.0
    maximum_duration = 20.0

    chunks = []
    speech_started = False
    loud_duration = 0.0
    quiet_duration = 0.0
    pending = b""

    command = [
        "arecord", "-q",
        "-D", "plughw:CARD=Device,DEV=0",
        "-t", "raw", "-f", "S16_LE",
        "-r", str(rate), "-c", "1",
    ]

    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=errors,
        )
        started = time.perf_counter()

        try:
            while True:
                elapsed = time.perf_counter() - started

                if elapsed >= maximum_duration:
                    print("Maximum recording time reached.", flush=True)
                    break

                if not speech_started and elapsed >= speech_wait_limit:
                    print("No clear speech detected before timeout.", flush=True)
                    break

                ready, _, _ = select.select(
                    [process.stdout], [], [], 0.25
                )
                if not ready:
                    if process.poll() is not None:
                        errors.seek(0)
                        detail = errors.read().decode(errors="replace")
                        raise RuntimeError("Microphone recording stopped: " + detail)
                    continue

                data = os.read(process.stdout.fileno(), 3200)
                if not data:
                    errors.seek(0)
                    detail = errors.read().decode(errors="replace")
                    raise RuntimeError("Microphone stream ended: " + detail)

                pending += data
                usable = len(pending) - len(pending) % 2
                if not usable:
                    continue

                data, pending = pending[:usable], pending[usable:]
                chunks.append(data)

                samples = np.frombuffer(data, dtype="<i2").astype(np.float32)
                rms = float(np.sqrt(np.mean(samples * samples)))
                duration = len(samples) / rate

                if rms >= threshold:
                    loud_duration += duration
                    quiet_duration = 0.0
                    if not speech_started and loud_duration >= 0.15:
                        speech_started = True
                        print("Speech detected...", flush=True)
                else:
                    loud_duration = 0.0
                    if speech_started:
                        quiet_duration += duration
                        if quiet_duration >= silence_limit:
                            print("Finished listening.", flush=True)
                            break

        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stdout.close()

    with wave.open(str(filename), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(b"".join(chunks))

    return speech_started


def ask_birdie(question):
    payload = {
        "model": "gemma3:1b",
        "keep_alive": "5m",
        "options": {
            "num_thread": 2,
            "num_ctx": 512,
            "num_predict": 64,
            "temperature": 0,
        },
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are Birdie, Aaron's friendly local voice assistant. "
                    "Answer in two short sentences using plain spoken English. "
                    "Do not use markdown. If unsure, say so."
                ),
            },
            {"role": "user", "content": question},
        ],
    }
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    loading = result.get("load_duration", 0) / 1e9
    print(f"[Timer] Model loading (included in answer time): {loading:.2f} seconds", flush=True)
    if result.get("done_reason") == "length":
        print("Note: the answer reached the output limit.", flush=True)
    return " ".join(result["message"]["content"].split())


def load_voice():
    from piper import PiperVoice
    voice_path = ROOT / "voices" / (VOICE + ".onnx")
    return PiperVoice.load(str(voice_path))


def generate_speech(voice, answer, filename):
    with wave.open(str(filename), "wb") as output:
        voice.synthesize_wav(answer, output)


def speak(answer, folder, voice):
    speech = folder / "speech.wav"
    playback = folder / "playback.wav"

    timed(
        "Speech generation",
        generate_speech,
        voice,
        answer,
        speech,
    )

    with wave.open(str(speech), "rb") as source:
        params = source.getparams()
        if params.sampwidth != 2 or params.nchannels != 1:
            raise RuntimeError("Expected mono, 16-bit Piper audio.")
        audio = source.readframes(source.getnframes())

    rate = params.framerate
    t = np.arange(rate) / rate
    tone = (1000 * np.sin(2 * np.pi * 440 * t)).astype("<i2")
    pause = bytes(round(rate * 0.25) * 2)

    with wave.open(str(playback), "wb") as output:
        output.setparams(params)
        output.writeframes(tone.tobytes() + pause + audio)

    timed(
        "Audio playback (includes tone, pause, and spoken answer)",
        subprocess.run,
        ["paplay", str(playback)],
        check=True,
    )




def _handle_relative_volume(words):
    """Handle system volume commands without using the LLM."""
    import re

    up = {
        "volume up", "turn volume up", "turn the volume up",
        "turn up the volume", "increase volume",
        "increase the volume", "turn it up",
    }
    down = {
        "volume down", "turn volume down", "turn the volume down",
        "turn down the volume", "decrease volume",
        "decrease the volume", "lower the volume", "turn it down",
    }
    report = {
        "what is the volume", "what is the volume level",
        "check volume", "check the volume", "current volume",
    }

    if words not in up | down | report:
        return None

    def audio_command(*arguments):
        result = subprocess.run(
            ["/usr/bin/pactl", *arguments],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return result.stdout.strip()

    try:
        sink = audio_command("get-default-sink")
        if not sink:
            return "I could not find the audio output."

        details = audio_command("get-sink-volume", sink)
        levels = [int(value) for value in re.findall(r"(\d+)%", details)]
        if not levels:
            return "I could not read the volume."

        current = max(levels)

        if words in report:
            muted = audio_command("get-sink-mute", sink)
            if muted.endswith("yes"):
                return f"Volume is {current} percent, and audio is muted."
            return f"Volume is {current} percent."

        adjustment = 5 if words in up else -5
        target = max(0, min(100, current + adjustment))
        audio_command("set-sink-volume", sink, f"{target}%")

        # Turning volume up also restores muted audio.
        if words in up:
            audio_command("set-sink-mute", sink, "0")

        return f"Volume set to {target} percent."

    except (OSError, subprocess.SubprocessError) as error:
        print(f"Volume control error: {error}", flush=True)
        return "I could not change the volume."



def handle_volume(words):
    """Handle exact percentages and keep volume requests out of the LLM."""
    import re

    small = (
        "zero one two three four five six seven eight nine ten eleven "
        "twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
    ).split()
    numbers = {name: value for value, name in enumerate(small)}

    for value, name in enumerate(
        "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2
    ):
        numbers[name] = value * 10
        for unit in range(1, 10):
            numbers[name + " " + small[unit]] = value * 10 + unit

    numbers.update({
        "one hundred": 100,
        "a hundred": 100,
        "hundred": 100,
    })

    match = re.fullmatch(
        r"(?:(?:set|turn|change|raise|lower|increase|decrease) )?"
        r"(?:the )?volume(?: up| down)?(?: to)? (.+?)(?: percent)?",
        words,
    )
    amount = match.group(1) if match else ""
    target = int(amount) if amount.isdigit() else numbers.get(amount)

    if target is not None:
        if not 0 <= target <= 100:
            return "Choose a volume between zero and one hundred percent."

        try:
            def audio(*args):
                return subprocess.run(
                    ["pactl", *args],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=5,
                ).stdout.strip()

            sink = audio("get-default-sink")
            audio("set-sink-volume", sink, f"{target}%")

            if target > 0:
                audio("set-sink-mute", sink, "0")

            levels = re.findall(
                r"(\d+)%",
                audio("get-sink-volume", sink),
            )
            if not levels or any(int(level) != target for level in levels):
                return "The audio system did not confirm the requested volume."

            return f"Volume set to {target} percent."

        except (OSError, subprocess.SubprocessError) as error:
            print(f"Volume control error: {error}", flush=True)
            return "I could not set the volume."

    if words in {"up", "down"}:
        words = "volume " + words

    response = _handle_relative_volume(words)
    if response is not None:
        return response

    if "volume" in words.split():
        return (
            "Try saying set the volume to twenty five percent, "
            "or volume up or down."
        )

    return None


def handle_action(question):
    """Return a response for supported actions, otherwise None."""
    import os
    import re

    words = re.sub(r"[^a-z0-9 ]", " ", question.lower())
    words = " ".join(words.split())
    if words.endswith(" please"):
        words = words[:-7].strip()
    if words.startswith("please "):
        words = words[7:].strip()

    volume_answer = handle_volume(words)
    if volume_answer is not None:
        return volume_answer

    launch_commands = {
        "start pandora",
        "open pandora",
        "launch pandora",
        "start pianobar",
        "open pianobar",
        "launch pianobar",
    }
    if words not in launch_commands:
        return None

    def player_running():
        check = subprocess.run(
            ["pgrep", "-u", str(os.getuid()), "-x", "pianobar"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return check.returncode == 0

    if player_running():
        return "Pandora is already running."

    launcher = Path.home() / ".local" / "bin" / "pandora"
    if not launcher.is_file():
        return "I could not find your Pandora launcher."

    # Import the desktop session connection when Birdie runs over SSH.
    environment = os.environ.copy()
    desktop = subprocess.run(
        ["systemctl", "--user", "show-environment"],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if desktop.returncode != 0:
        return "I could not access your desktop session."

    allowed = {
        "DISPLAY", "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR",
        "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS",
    }
    for line in desktop.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and key in allowed:
            environment[key] = value

    if not environment.get("DISPLAY"):
        return "I could not find the desktop display."

    # Save launcher errors locally without printing account configuration.
    log_dir = Path.home() / ".local" / "state" / "hello-birdie"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "pandora-launch.log"

    try:
        with log_path.open("a") as log:
            subprocess.Popen(
                [
                    "/usr/bin/lxterminal",
                    "--no-remote",
                    "-e", str(launcher),
                ],
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )

        # Confirm the player process appeared, not that playback succeeded.
        for _ in range(15):
            if player_running():
                return "Pandora has started."
            time.sleep(0.2)

        print(f"Pandora did not start. Launcher log: {log_path}", flush=True)
        return "I could not start Pandora. Please check the terminal."

    except OSError as error:
        print(f"Pandora launch error: {error}", flush=True)
        return "I could not open the Pandora terminal."



def wait_for_wake(model):
    """Listen locally until Hello Birdie is recognized."""
    import os
    import re
    import select

    recognizer = KaldiRecognizer(model, 16000)
    pattern = re.compile(r"\bhello (birdie|birdy)\b")

    with tempfile.TemporaryFile() as errors:
        microphone = subprocess.Popen(
            [
                "arecord", "-q",
                "-D", "plughw:CARD=Device,DEV=0",
                "-t", "raw", "-f", "S16_LE",
                "-r", "16000", "-c", "1",
            ],
            stdout=subprocess.PIPE,
            stderr=errors,
        )
        last_audio = time.monotonic()

        try:
            print(
                '\nWaiting for "Hello, Birdie"... '
                '(Ctrl+C to exit)',
                flush=True,
            )

            while True:
                ready, _, _ = select.select(
                    [microphone.stdout], [], [], 0.25
                )

                if not ready:
                    if (
                        microphone.poll() is not None
                        or time.monotonic() - last_audio > 10
                    ):
                        errors.seek(0)
                        detail = errors.read().decode(errors="replace")
                        raise RuntimeError(
                            "Wake microphone stopped delivering audio. " + detail
                        )
                    continue

                data = os.read(microphone.stdout.fileno(), 3200)
                if not data:
                    errors.seek(0)
                    detail = errors.read().decode(errors="replace")
                    raise RuntimeError("Wake microphone stream ended. " + detail)

                last_audio = time.monotonic()

                if recognizer.AcceptWaveform(data):
                    text = json.loads(
                        recognizer.Result()
                    ).get("text", "")
                else:
                    text = json.loads(
                        recognizer.PartialResult()
                    ).get("partial", "")

                if pattern.search(text):
                    print(f"Wake detected: {text}", flush=True)
                    return

        finally:
            if microphone.poll() is None:
                microphone.terminate()
            try:
                microphone.wait(timeout=3)
            except subprocess.TimeoutExpired:
                microphone.kill()
                microphone.wait()
            microphone.stdout.close()



@contextmanager
def quiet_pandora():
    """Temporarily lower existing Pianobar streams, then restore them."""
    def pactl(*args):
        result = subprocess.run(
            ["pactl", *args],
            capture_output=True, text=True,
            check=True, timeout=5,
        )
        return result.stdout

    def streams():
        return json.loads(pactl("--format=json", "list", "sink-inputs"))

    def identity(stream):
        props = stream.get("properties", {})
        return (
            stream["index"],
            props.get("application.process.id"),
            props.get("object.serial"),
            props.get("application.process.binary"),
        )

    saved = []
    errors = (
        OSError, subprocess.SubprocessError,
        ValueError, KeyError, TypeError,
    )

    try:
        try:
            for stream in streams():
                props = stream.get("properties", {})
                if props.get("application.process.binary") != "pianobar":
                    continue
                if stream.get("mute"):
                    continue

                original = [
                    int(v["value"]) for v in stream["volume"].values()
                ]
                if not original:
                    continue

                lowered = [round(v * 0.10) for v in original]

                # Save before changing audio in case Ctrl+C interrupts.
                saved.append((identity(stream), original))
                pactl(
                    "set-sink-input-volume",
                    str(stream["index"]),
                    *map(str, lowered),
                )

            if saved:
                print(
                    "[Audio] Pandora lowered while Birdie listens and answers.",
                    flush=True,
                )
        except errors as error:
            print(f"[Audio] Could not lower all music: {error}", flush=True)

        yield

    finally:
        if saved:
            try:
                current = {identity(s): s for s in streams()}

                for key, original in saved:
                    if key not in current:
                        continue

                    try:
                        pactl(
                            "set-sink-input-volume",
                            str(key[0]),
                            *map(str, original),
                        )
                        print("[Audio] Pandora volume restored.", flush=True)
                    except errors as error:
                        print(
                            f"[Audio] Could not restore Pandora: {error}",
                            flush=True,
                        )
            except errors as error:
                print(
                    f"[Audio] Could not check music for restoration: {error}",
                    flush=True,
                )


def main():
    print("Hello Birdie v0.0.9")
    print("Loading local speech recognition...", flush=True)
    SetLogLevel(-1)
    model = timed(
        "Speech recognition model loading",
        Model,
        str(ROOT / "models" / "vosk-model-small-en-us-0.15"),
    )

    print("Loading Birdie's voice...", flush=True)
    voice = timed("Piper import and voice loading", load_voice)
    print(
        'Ready. Say "Hello, Birdie", wait for "Yes?", '
        "then ask your question.",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="hello-birdie-") as temporary:
        folder = Path(temporary)
        recording = folder / "question.wav"

        while True:
            wait_for_wake(model)

            with quiet_pandora():
                # The wake microphone is closed before Birdie speaks.
                # A fresh recording starts after the acknowledgment.
                speak("Yes?", folder, voice)

                interaction_started = time.perf_counter()
                print(
                    "Speak now. Recording stops after a short quiet pause.",
                    flush=True,
                )
                heard_speech = timed(
                    "Recording", record_until_quiet, recording
                )
                if not heard_speech:
                    print("No clear speech detected. Returning to wake listening.")
                    continue

                print("Recognizing...", flush=True)
                question = timed("Transcription", transcribe, model, recording)
                if not question:
                    print("No words recognized. Returning to wake listening.")
                    continue

                print(f"\nYou said: {question}")
                answer = timed("Action check", handle_action, question)
                if answer is None:
                    print("Birdie is thinking...", flush=True)
                    answer = timed("LLM answer", ask_birdie, question)

                if not answer:
                    print("No answer returned. Returning to wake listening.")
                    continue

                print(f"\nBirdie: {answer}", flush=True)
                print("Preparing speech...", flush=True)
                speak(answer, folder, voice)

                elapsed = time.perf_counter() - interaction_started
                print(
                    f"\n[Timer] Command interaction, excluding wake detection "
                    f"and acknowledgment: {elapsed:.2f} seconds",
                    flush=True,
                )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBirdie stopped.")
    except Exception as error:
        print(f"\nBirdie could not finish: {error}", file=sys.stderr)
        sys.exit(1)
