"""Hello Birdie v0.0.2: timed local voice question and answer."""

import json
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


def ask_birdie(question):
    payload = {
        "model": "qwen2.5:0.5b",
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


def speak(answer, folder):
    speech = folder / "speech.wav"
    playback = folder / "playback.wav"

    timed(
        "Speech generation",
        subprocess.run,
        [
            sys.executable, "-m", "piper",
            "--data-dir", str(ROOT / "voices"),
            "-m", VOICE,
            "-f", str(speech),
        ],
        input=answer,
        text=True,
        check=True,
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
        ["aplay", str(playback)],
        check=True,
    )


def main():
    print("Hello Birdie v0.0.2")
    print("Loading local speech recognition...", flush=True)
    SetLogLevel(-1)
    model = timed(
        "Speech recognition model loading",
        Model,
        str(ROOT / "models" / "vosk-model-small-en-us-0.15"),
    )

    with tempfile.TemporaryDirectory(prefix="hello-birdie-") as temporary:
        folder = Path(temporary)
        recording = folder / "question.wav"

        input("\nPress Enter when ready to ask your question.")
        interaction_started = time.perf_counter()
        print("Speak now. Recording for 8 seconds...", flush=True)

        timed(
            "Recording",
            subprocess.run,
            [
                "arecord", "-D", "plughw:CARD=Device,DEV=0",
                "-f", "S16_LE", "-r", "16000",
                "-c", "1", "-d", "8", str(recording),
            ],
            check=True,
        )

        print("Recognizing...", flush=True)
        question = timed("Transcription", transcribe, model, recording)
        if not question:
            print("No speech detected. Run the script again to retry.")
            return

        print(f"\nYou said: {question}")
        print("Birdie is thinking...", flush=True)
        answer = timed("LLM answer", ask_birdie, question)
        if not answer:
            raise RuntimeError("The language model returned an empty answer.")

        print(f"\nBirdie: {answer}", flush=True)
        print("Preparing speech...", flush=True)
        speak(answer, folder)
        elapsed = time.perf_counter() - interaction_started
        print(
            f"\n[Timer] Full interaction, recording through end of playback: {elapsed:.2f} seconds",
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
