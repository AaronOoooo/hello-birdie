"""Hello Birdie v0.0.1: one local voice question and answer."""

import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from vosk import Model, KaldiRecognizer, SetLogLevel

ROOT = Path(__file__).resolve().parent
VOICE = "en_GB-southern_english_female-low"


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
        "model": "qwen2.5:1.5b",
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
    return " ".join(result["message"]["content"].split())


def speak(answer, folder):
    speech = folder / "speech.wav"
    playback = folder / "playback.wav"

    subprocess.run(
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

    subprocess.run(["aplay", str(playback)], check=True)


def main():
    print("Hello Birdie v0.0.1")
    print("Loading local speech recognition...", flush=True)
    SetLogLevel(-1)
    model = Model(str(ROOT / "models" / "vosk-model-small-en-us-0.15"))

    with tempfile.TemporaryDirectory(prefix="hello-birdie-") as temporary:
        folder = Path(temporary)
        recording = folder / "question.wav"

        input("\nPress Enter when ready to ask your question.")
        print("Speak now. Recording for 8 seconds...", flush=True)

        subprocess.run(
            [
                "arecord", "-D", "plughw:CARD=Device,DEV=0",
                "-f", "S16_LE", "-r", "16000",
                "-c", "1", "-d", "8", str(recording),
            ],
            check=True,
        )

        print("Recognizing...", flush=True)
        question = transcribe(model, recording)
        if not question:
            print("No speech detected. Run the script again to retry.")
            return

        print(f"\nYou said: {question}")
        print("Birdie is thinking...", flush=True)
        answer = ask_birdie(question)
        if not answer:
            raise RuntimeError("The language model returned an empty answer.")

        print(f"\nBirdie: {answer}", flush=True)
        print("Preparing speech...", flush=True)
        speak(answer, folder)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBirdie stopped.")
    except Exception as error:
        print(f"\nBirdie could not finish: {error}", file=sys.stderr)
        sys.exit(1)
