#!/usr/bin/env python3
"""
Lokaler XTTS-v2-Server für schleumel-schwurbel.html (Engine "XTTS-v2").

XTTS-v2 läuft NICHT im Browser – es braucht PyTorch + ein ~1,8 GB Modell.
Dieser kleine Server stellt die Synthese per HTTP bereit; die HTML-Seite
schickt pro Sprechphase einen POST an /tts und bekommt WAV (24 kHz) zurück.

--------------------------------------------------------------------------
Einrichtung (einmalig):

    python3 -m venv .venv && source .venv/bin/activate
    pip install coqui-tts            # gepflegter Fork von Coqui TTS (Paketname TTS)
    #   ODER:  pip install TTS       # altes, unmaintaintes Paket

Start:

    python3 xtts_server.py           # Port 8020
    python3 xtts_server.py 8030      # anderer Port
    python3 xtts_server.py --list    # nur die Studio-Stimmen ausgeben

Beim ersten Start lädt Coqui das Modell nach ~/.local/share/tts/ und fragt
einmal die Lizenz ab (hier via COQUI_TOS_AGREED=1 vorab bestätigt).

Eigene Stimmen: eine oder mehrere 6–20 s lange, saubere Mono-WAVs in den
Unterordner  ./voices/  legen  (z. B. voices/Schleumel.wav) – der Dateiname
ohne .wav erscheint dann als wählbare Stimme.
--------------------------------------------------------------------------
"""
import io
import json
import os
import sys
import wave
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("COQUI_TOS_AGREED", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
VOICES_DIR = os.path.join(HERE, "voices")
MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
XTTS_LANGS = ["de", "en", "es", "fr", "it", "pt", "pl", "tr", "ru", "nl",
              "cs", "ar", "zh-cn", "hu", "ko", "ja", "hi"]

_lock = threading.Lock()
_model = None
_device = "cpu"


def load_model():
    global _model, _device
    print("Lade XTTS-v2 … (erster Start: ~1,8 GB Download)", flush=True)
    import torch
    from TTS.api import TTS
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    api = TTS(MODEL_NAME).to(_device)
    _model = api.synthesizer.tts_model
    print(f"Modell bereit auf {_device}. {len(studio_speakers())} Studio-Stimmen.", flush=True)


def studio_speakers():
    try:
        return sorted(_model.speaker_manager.name_to_id.keys())
    except Exception:
        try:
            return sorted(_model.speaker_manager.speakers.keys())
        except Exception:
            return []


def custom_voices():
    if not os.path.isdir(VOICES_DIR):
        return []
    return sorted(f[:-4] for f in os.listdir(VOICES_DIR) if f.lower().endswith(".wav"))


def all_speakers():
    return studio_speakers() + custom_voices()


def _latents(speaker):
    customs = custom_voices()
    if speaker in customs:
        return _model.get_conditioning_latents(
            audio_path=[os.path.join(VOICES_DIR, speaker + ".wav")])
    speakers = _model.speaker_manager.speakers
    if speaker not in speakers:
        # Fallback: erste verfügbare Studio-Stimme
        speaker = next(iter(speakers))
    entry = speakers[speaker]
    return entry["gpt_cond_latent"], entry["speaker_embedding"]


def synth_wav(text, speaker, language, speed, temperature):
    if not text:
        raise ValueError("leerer Text")
    if language not in XTTS_LANGS:
        language = "de"
    gpt_cond_latent, speaker_embedding = _latents(speaker)
    kwargs = dict(
        temperature=float(temperature),
        length_penalty=1.0,
        repetition_penalty=5.0,
        top_k=50,
        top_p=0.85,
        speed=float(speed),
        enable_text_splitting=True,
    )
    with _lock:
        try:
            out = _model.inference(text, language, gpt_cond_latent, speaker_embedding, **kwargs)
        except TypeError:
            # ältere TTS-Version ohne speed / enable_text_splitting
            kwargs.pop("speed", None)
            kwargs.pop("enable_text_splitting", None)
            out = _model.inference(text, language, gpt_cond_latent, speaker_embedding, **kwargs)

    import numpy as np
    wav = np.asarray(out["wav"], dtype="float32")
    wav = np.clip(wav, -1.0, 1.0)
    pcm16 = (wav * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(pcm16)
    return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")

    def _send(self, code, body=b"", ctype="application/json"):
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        if self.path.split("?")[0] in ("/", "/health"):
            body = json.dumps({
                "ok": True,
                "model": "xtts_v2",
                "device": _device,
                "speakers": all_speakers(),
                "custom": custom_voices(),
                "languages": XTTS_LANGS,
            }).encode()
            self._send(200, body)
        else:
            self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        if self.path.split("?")[0] != "/tts":
            self._send(404, b'{"error":"not found"}')
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
            speakers = all_speakers()
            speaker = req.get("speaker") or (speakers[0] if speakers else "")
            audio = synth_wav(
                (req.get("text") or "").strip(),
                speaker,
                req.get("language", "de"),
                req.get("speed", 1.0),
                req.get("temperature", 0.75),
            )
            self._send(200, audio, "audio/wav")
        except Exception as e:
            traceback.print_exc()
            self._send(500, json.dumps({"error": str(e)}).encode())

    def log_message(self, *a):
        pass


def main():
    args = [a for a in sys.argv[1:]]
    if "--list" in args:
        load_model()
        print("\n".join(all_speakers()))
        return
    port = int(next((a for a in args if a.isdigit()), 8020))
    load_model()
    srv = ThreadingHTTPServer(("", port), Handler)
    print(f"XTTS-Server läuft:  http://localhost:{port}/health", flush=True)
    print("In der Seite Engine „XTTS-v2“ wählen und „Verbinden“ drücken.  Strg+C beendet.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nGestoppt.")


if __name__ == "__main__":
    main()
