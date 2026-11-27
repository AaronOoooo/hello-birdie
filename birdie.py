"""Hello Birdie v0.0.4: timed local voice question and answer."""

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
        ["aplay", str(playback)],
        check=True,
    )


def main():
    print("Hello Birdie v0.0.4")
    print("Loading local speech recognition...", flush=True)
    SetLogLevel(-1)
    model = timed(
        "Speech recognition model loading",
        Model,
        str(ROOT / "models" / "vosk-model-small-en-us-0.15"),
    )

    print("Loading Birdie's voice...", flush=True)
    voice = timed("Piper import and voice loading", load_voice)
    print("Ready. Models stay loaded while Birdie is running.", flush=True)

    with tempfile.TemporaryDirectory(prefix="hello-birdie-") as temporary:
        folder = Path(temporary)
        recording = folder / "question.wav"

        while True:
            command = input(
                "\nPress Enter to speak, or type q and press Enter to quit: "
            ).strip().lower()

            if command == "q":
                print("Birdie stopped.")
                break

            if command:
                print("Press Enter without typing to begin recording.")
                continue

            interaction_started = time.perf_counter()
            print(
                "Speak now. Recording stops after a short quiet pause.",
                flush=True,
            )
            heard_speech = timed(
                "Recording", record_until_quiet, recording
            )
            if not heard_speech:
                print("No clear speech detected. Try again.")
                continue

            print("Recognizing...", flush=True)
            question = timed("Transcription", transcribe, model, recording)
            if not question:
                print("No words recognized. Try again.")
                continue

            print(f"\nYou said: {question}")
            print("Birdie is thinking...", flush=True)
            answer = timed("LLM answer", ask_birdie, question)
            if not answer:
                print("The language model returned an empty answer. Try again.")
                continue

            print(f"\nBirdie: {answer}", flush=True)
            print("Preparing speech...", flush=True)
            speak(answer, folder, voice)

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
