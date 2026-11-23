"""mlx-audio runners. Usage: run_mlx.py <group>"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import run  # noqa: E402

group = sys.argv[1]
import json
REFS = json.load(open("/Volumes/Projects/Mac/Verbo Live Translator/data/voices/references.json"))
REF = str(Path(__file__).parent / "ref_ru.wav")  # synthetic reference voice (made by Qwen VoiceDesign)

MALE = ("Спокойный мужской голос средних лет, тёплый и ясный, говорит размеренно, как церковный переводчик, "
        "чистое русское произношение без акцента.")
FEMALE = ("Спокойный женский голос, тёплый и ясный, говорит размеренно и внятно, как диктор, "
          "чистое русское произношение без акцента.")

CONFIGS = {
    "qwen17": [("mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit", f"qwen3tts-1.7b-{s.lower()}",
                {"voice": s, "lang_code": "russian"}) for s in ["Ryan", "Aiden", "Eric", "Dylan", "Uncle_Fu",
                                                               "Serena", "Vivian", "Ono_Anna", "Sohee"]],
    "qwen06": [("mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit", f"qwen3tts-0.6b-{s.lower()}",
                {"voice": s, "lang_code": "russian"}) for s in ["Ryan", "Serena"]],
    "design": [("mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit", "qwen3tts-design-male",
                {"instruct": MALE, "lang_code": "russian"}),
               ("mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-8bit", "qwen3tts-design-female",
                {"instruct": FEMALE, "lang_code": "russian"})],
    "voxcpm": [("mlx-community/VoxCPM2-8bit", "voxcpm2-design-male", {"instruct": MALE}),
               ("mlx-community/VoxCPM2-8bit", "voxcpm2-design-female", {"instruct": FEMALE})],
    "omni": [("mlx-community/OmniVoice-8bit", "omnivoice-male", {"lang_code": "ru", "instruct": "male, middle-aged"}),
             ("mlx-community/OmniVoice-8bit", "omnivoice-female", {"lang_code": "ru", "instruct": "female"})],
    "clone": [("mlx-community/VoxCPM2-8bit", "voxcpm2-male", {"ref_audio": "/Volumes/Projects/Mac/Verbo Live Translator/data/voices/voxcpm2-male.wav"}),
              ("mlx-community/VoxCPM2-8bit", "voxcpm2-female", {"ref_audio": "/Volumes/Projects/Mac/Verbo Live Translator/data/voices/voxcpm2-female.wav"}),
              ("mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit", "qwen-design-male", {"ref_audio": "/Volumes/Projects/Mac/Verbo Live Translator/data/voices/qwen-design-male.wav",
               "ref_text": REFS["qwen-design-male"], "lang_code": "russian"}),
              ("mlx-community/Qwen3-TTS-12Hz-1.7B-Base-8bit", "qwen-design-female", {"ref_audio": "/Volumes/Projects/Mac/Verbo Live Translator/data/voices/qwen-design-female.wav",
               "ref_text": REFS["qwen-design-female"], "lang_code": "russian"})],
    "chatterbox": [("mlx-community/Chatterbox-TTS-8bit", "chatterbox-ref", {"lang_code": "ru", "ref_audio": REF})],
}
LIC = {"Qwen3-TTS": "Apache-2.0", "VoxCPM2": "Apache-2.0", "OmniVoice": "Apache-2.0", "Chatterbox": "MIT"}

from mlx_audio.tts.utils import load as load_model  # noqa: E402

cache: dict = {}
for repo, vid, kw in [c for c in CONFIGS[group] if len(sys.argv) < 3 or c[1] in sys.argv[2:]]:
    def load(repo=repo):
        if repo not in cache:
            cache.clear()
            cache[repo] = load_model(repo)
        return cache[repo]

    def synth(model, text, kw=kw):
        parts = list(model.generate(text=text, **kw))
        audio = np.concatenate([np.array(p.audio, dtype=np.float32).reshape(-1) for p in parts])
        return audio, parts[0].sample_rate

    name = next(k for k in LIC if k.lower().replace("-", "") in repo.lower().replace("-", ""))
    run(vid, load, synth, {"engine": f"{name} ({repo.split('/')[1]}, MLX)", "license": LIC[name], "device": "GPU",
                           "settings": {k: v for k, v in kw.items() if k != "ref_audio"}})
