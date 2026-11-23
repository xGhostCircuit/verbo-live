"""Piper / macOS say / Silero / MMS runners. Usage: run_basic.py <engine> [voice...]"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import run  # noqa: E402

PROJECT = Path("/Volumes/Projects/Mac/Verbo Live Translator")
engine, voices = sys.argv[1], sys.argv[2:]

if engine == "piper":
    from piper import PiperVoice, SynthesisConfig
    import numpy as np

    LIC = {"denis": "CC0 data (piper MIT)", "dmitri": "CC0 data (piper MIT)", "irina": "RHVoice data, license unknown",
           "ruslan": "CC BY-NC-SA 4.0 data"}
    for v in voices:
        def load(v=v):
            return PiperVoice.load(str(PROJECT / f"models/piper/ru_RU-{v}-medium.onnx"), espeak_data_dir=PROJECT / "models/piper/espeak-ng-data")

        def synth(pv, text):
            chunks = list(pv.synthesize(text, syn_config=SynthesisConfig()))
            return np.concatenate([c.audio_float_array for c in chunks]), chunks[0].sample_rate

        run(f"piper-{v}", load, synth, {"engine": "Piper 1.8", "license": LIC[v], "device": "CPU"})

elif engine == "say":
    import soundfile as sf

    def synth(_, text):
        with tempfile.TemporaryDirectory() as d:
            aiff, wav = f"{d}/a.aiff", f"{d}/a.wav"
            subprocess.run(["say", "-v", "Milena", "-o", aiff, text], check=True)
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@22050", aiff, wav], check=True)
            a, sr = sf.read(wav, dtype="float32")
            return a, sr

    run("macos-milena", lambda: None, synth, {"engine": "macOS say", "license": "Apple system voice (macOS only)",
                                             "device": "CPU"})

elif engine == "silero":
    os.environ.setdefault("TORCH_HOME", str(PROJECT / "models/torch"))
    import torch

    torch.set_num_threads(4)
    from silero import silero_tts

    for model_name in ["v5_ru"]:
        for v in voices:
            def load(model_name=model_name):
                m, _ = silero_tts(language="ru", speaker=model_name)
                return m

            def synth(m, text, v=v):
                return m.apply_tts(text=text, speaker=v, sample_rate=48000).numpy(), 48000

            run(f"silero-{model_name}-{v}", load, synth, {"engine": f"Silero {model_name}", "license": "CC BY-NC-SA 4.0",
                                                          "device": "CPU"})

elif engine == "mms":
    import torch
    from transformers import AutoTokenizer, VitsModel

    def load():
        return VitsModel.from_pretrained("facebook/mms-tts-rus"), AutoTokenizer.from_pretrained("facebook/mms-tts-rus")

    def synth(st, text):
        model, tok = st
        with torch.no_grad():
            out = model(**tok(text.lower(), return_tensors="pt")).waveform
        return out[0].numpy(), model.config.sampling_rate

    run("mms-rus", load, synth, {"engine": "Meta MMS-TTS (VITS)", "license": "CC BY-NC 4.0", "device": "CPU"})
