"""XTTS-v2 runner (Coqui Public Model License: non-commercial)."""

import os
import sys
from pathlib import Path

os.environ["COQUI_TOS_AGREED"] = "1"
sys.path.insert(0, str(Path(__file__).parent))
from common import run  # noqa: E402

import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from TTS.tts.configs.xtts_config import XttsConfig  # noqa: E402
from TTS.tts.models.xtts import Xtts  # noqa: E402

torch.set_num_threads(8)
d = snapshot_download("coqui/XTTS-v2")
state = {}


def load():
    if not state:
        cfg = XttsConfig()
        cfg.load_json(f"{d}/config.json")
        m = Xtts.init_from_config(cfg)
        m.load_checkpoint(cfg, checkpoint_dir=d, use_deepspeed=False)
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        state["m"], state["dev"] = m.to(dev), dev
    return state


for spk in sys.argv[1:]:
    def synth(st, text, spk=spk):
        m = st["m"]
        lat, emb = m.speaker_manager.speakers[spk].values()
        out = m.inference(text, "ru", lat.to(st["dev"]), emb.to(st["dev"]), temperature=0.65)
        return out["wav"], 24000

    run(f"xtts2-{spk.split()[0].lower()}", load, synth,
        {"engine": "Coqui XTTS-v2 (PyTorch)", "license": "Coqui Public Model License (non-commercial)",
         "device": "GPU (MPS)", "settings": {"speaker": spk}})
