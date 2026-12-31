"""Pictures, videos, speech and music: models that make things instead of chatting.

These engines do the work, all running fully offline on the processor (or the graphics card):
- stable-diffusion.cpp (`sd-server`) for pictures and videos,
- llama.cpp's own `llama-server` (Tlav's chat engine) for reading text aloud, writing down
  speech and YuE2 songs,
- acestep.cpp and minimaxmusic.cpp for ACE-Step and MiniMax Music songs (see engines.py).

Each model is a small set of files on Hugging Face. Tlav picks the best one this computer can make
in a reasonable time, reads the real file lists to take the best version of every part that fits
(and the newest release of the model, when one is out), downloads it, starts the engine and opens the browser page made for
that kind of work. Files you give it (a picture to change, a recording to write down) are read in
the browser and sent only to the engine on this computer.
"""

import dataclasses
import json
import os
import shutil
import subprocess
import tarfile
import sys
import time
import re
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from . import config, oldcpu, runtime
from .hardware import Hardware


@dataclass
class Kind:
    key: str
    label: str
    hint: str
    patience: float          # seconds a person will wait for one result before a better model isn't worth it
    unit: str                # what one result is, in words ("a picture")
    patience_cpu: float = 0  # ...without a graphics card, when that differs (slow computers wait less)


KINDS: Dict[str, Kind] = {
    "pictures": Kind("pictures", "Make pictures", "pictures from a description; it can also change your own",
                     150, "a picture"),
    "video": Kind("video", "Make videos", "short clips from a description; slow on most computers",
                  5400, "a 2-second clip", patience_cpu=2400),
    "voice": Kind("voice", "Read aloud", "turns text into natural speech you can save", 40, "a paragraph read aloud"),
    "listen": Kind("listen", "Write down speech", "turns recordings into text", 90, "a minute of speech written down"),
    "music": Kind("music", "Make music", "songs from a style and lyrics; best with a graphics card",
                  1200, "a 30-second song"),
}

# Kinds a person doesn't pick for themselves: what Workflows needs for one of its steps.
HELPERS: Dict[str, Kind] = {"scan": Kind("scan", "Read scans", "turns photos and scans of paper into text", 120, "a page read twice")}


def kind_of(key: str) -> Kind:
    return KINDS.get(key) or HELPERS[key]


@dataclass
class File:
    role: str                # sd: model / diffusion_model / llm / vae / t5xxl ...; llama: model / mmproj
    repo: str
    path: str                # the tested file (used offline, and to estimate before Hugging Face is asked)
    mb: float
    pattern: str = ""        # any file of the repo this matches can take its place (?P<q> = its compression);
                             # the best one that fits the computer is chosen from the real list on Hugging Face


@dataclass
class MediaModel:
    id: str
    kind: str
    name: str
    engine: str              # "sd", "llama", or a music engine: "ace", "mm"
    files: List[File]
    quality: int             # 0-100, how good the results are, compared within a kind
    ref_seconds: float       # one result on the reference PC (4 cores with AVX-512, no graphics card)
    ram_gb: float            # memory it needs while working
    about: str
    defaults: Dict = field(default_factory=dict)   # settings the page starts with
    args: List[str] = field(default_factory=list)  # extra engine arguments
    can_edit: bool = False   # takes a picture to change
    languages: str = ""
    min_ram_gb: float = 0.0  # with the most compressed parts (0: the parts are fixed)
    family: str = ""         # newer releases of the same model: "author/regex with (?P<v>version)"
    one_part_at_a_time: bool = False   # the engine holds one part at a time (the music engines)
    # the music engines can't share a model between the graphics card and RAM: on the card, the
    # biggest part plus its working memory (card_work_gb: the cache for writing the music, sized by
    # max_seq for the longest song the page offers, and the arithmetic) must fit, else it runs on
    # the processor. min_card_gb: the card that holds its most compressed parts.
    card_work_gb: float = 0.0
    min_card_gb: float = 0.0
    max_seq: int = 0
    # llama.cpp models: the type of their projector file (what the engine does with them, see support.py)
    projector: str = ""
    clone: bool = False      # a voice model that copies a voice from a recording you give it
    params_b: float = 0.0
    arch: str = ""
    downloads: int = 0
    estimated: bool = False  # found on Hugging Face: its quality and speed are estimated, not tested
    base: str = ""           # the original model on Hugging Face: any publisher's GGUF of it can serve the
                             # main part (whose pattern then matches their file names too)

    @property
    def download_gb(self) -> float:
        return sum(f.mb for f in self.files) / 1024

    def folder(self) -> Path:
        return config.models_dir() / "media" / self.id

    def local(self, f: File) -> Path:
        return self.folder() / Path(f.path).name

    def present(self) -> bool:
        return all(self.local(f).exists() for f in self.files)


HF_SD_TURBO = "Green-Sky/SD-Turbo-GGUF"
# the main part's compressions, as publishers name them (Q4_K_M, Q4_K, Q8_0, BF16 ...)
QG = r"(?P<q>Q\d_K(?:_[MSL])?|Q\d_\d|BF16|F16)"
# Tiny decoders: the last step of a picture (latents -> pixels) in ~3 s instead of ~25-50 s on a
# processor, with a practically identical result. Used when there's no graphics card.
TAESD = File("tae", "madebyollin/taesd", "diffusion_pytorch_model.safetensors", 9.3)
TAEF1 = File("tae", "madebyollin/taef1", "diffusion_pytorch_model.safetensors", 9.4)
TAEF2 = File("tae", "madebyollin/taef2", "taef2.safetensors", 10.2)
TAEW21 = File("tae", "https://raw.githubusercontent.com/madebyollin/taehv/main/safetensors",
              "taew2_1.safetensors", 21.6)
WAN_VAE = File("vae", "Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/vae/wan_2.1_vae.safetensors", 242)
ACE = "Serveurperso/ACE-Step-1.5-GGUF"
LTX = "unsloth/LTX-2.3-GGUF"
MM3 = "Serveurperso/MiniMax-Music3-GGUF"
UMT5 = File("t5xxl", "city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q4_K_M.gguf", 3486)
WAN22_VAE = File("vae", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "split_files/vae/wan2.2_vae.safetensors", 1344)
TAEW22 = File("tae", "https://raw.githubusercontent.com/madebyollin/taehv/main/safetensors",
              "taew2_2.safetensors", 21.8)
QWEN3_4B = File("llm", "unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", 2381)

CATALOG: List[MediaModel] = [
    # ---- pictures
    MediaModel("sd-turbo", "pictures", "SD-Turbo", "sd",
               [File("model", HF_SD_TURBO, "sd_turbo-f16-q8_0.gguf", 1930), TAESD],
               quality=55, ref_seconds=12, ram_gb=2.6,
               about="quick 512×512 pictures in a single step; simple scenes look best",
               defaults={"width": 512, "height": 512, "steps": 1, "cfg_scale": 1.0, "sampler": "euler"},
               can_edit=True),
    MediaModel("flux2-klein-4b", "pictures", "FLUX.2 klein 4B", "sd",
               [File("diffusion_model", "leejet/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_0.gguf", 2346,
                     r"(?i)flux[-_.]?2[-_.]klein[-_.]4b[-_.]" + QG + r"\.gguf"),
                QWEN3_4B,
                File("vae", "black-forest-labs/FLUX.2-small-decoder", "full_encoder_small_decoder.safetensors", 238),
                TAEF2],
               quality=84, ref_seconds=570, ram_gb=6.5,
               about="detailed, natural pictures that follow long descriptions; can change a picture you give it",
               base="black-forest-labs/FLUX.2-klein-4B",
               defaults={"width": 768, "height": 768, "steps": 4, "cfg_scale": 1.0, "sampler": "euler"},
               can_edit=True),
    MediaModel("z-image-turbo", "pictures", "Z-Image Turbo", "sd",
               [File("diffusion_model", "leejet/Z-Image-Turbo-GGUF", "z_image_turbo-Q4_K.gguf", 3685,
                     r"(?i)z[-_]image[-_]turbo[-_.]" + QG + r"\.gguf"),
                QWEN3_4B,
                File("vae", "Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors", 320), TAEF1],
               quality=88, ref_seconds=3000, ram_gb=8.5,
               about="photo-like pictures and readable text in images; best with a graphics card",
               base="Tongyi-MAI/Z-Image-Turbo",
               defaults={"width": 1024, "height": 1024, "steps": 8, "cfg_scale": 1.0, "sampler": "euler"}),
    # ---- video
    MediaModel("wan21-1.3b", "video", "Wan 2.1 (1.3B)", "sd",
               [File("diffusion_model", "samuelchristlie/Wan2.1-T2V-1.3B-GGUF", "Wan2.1-T2V-1.3B-Q4_K_M.gguf", 937,
                     r"(?i)wan2\.1[-_]t2v[-_]1\.3b[-_.]" + QG + r"\.gguf"),
                UMT5, WAN_VAE, TAEW21],
               quality=60, ref_seconds=1500, ram_gb=7.0,
               about="short low-resolution clips (2 seconds, 480×288) from a description", base="Wan-AI/Wan2.1-T2V-1.3B",
               defaults={"width": 480, "height": 288, "steps": 20, "cfg_scale": 6.0, "frames": 33, "fps": 16,
                         "sampler": "euler", "flow_shift": 3.0}),
    # Wan 2.2's 5B model: sharper, longer, better motion; its own decoder packs 4x more per step, so it
    # costs ~4x the 1.3B's time, not 10x. Recipe: stable-diffusion.cpp docs/dgl/wan/wan2-2-ti2v-5b-txt2video.dgl
    MediaModel("wan22-ti2v-5b", "video", "Wan 2.2 TI2V (5B)", "sd",
               [File("diffusion_model", "QuantStack/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf", 3274,
                     r"(?i)wan2\.2[-_]ti2v[-_]5b[-_.]" + QG + r"\.gguf"),
                UMT5, WAN22_VAE, TAEW22],
               quality=80, ref_seconds=6600, ram_gb=10.0, min_ram_gb=9.2,
               about="sharp clips with natural motion (2 seconds, 832×480)", base="Wan-AI/Wan2.2-TI2V-5B",
               defaults={"width": 832, "height": 480, "steps": 20, "cfg_scale": 5.0, "frames": 49, "fps": 24,
                         "sampler": "euler", "flow_shift": 5.0}),
    # Wan 2.2's best: two 14B experts (one sketches the motion, the other paints the detail), one at a
    # time on the card. For strong computers (32 GB) with a graphics card. Recipe: wan2-2-t2v-a14b.dgl
    MediaModel("wan22-t2v-a14b", "video", "Wan 2.2 T2V (A14B)", "sd",
               [File("diffusion_model", "QuantStack/Wan2.2-T2V-A14B-GGUF", "LowNoise/Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf", 9203,
                     r"LowNoise/Wan2\.2-T2V-A14B-LowNoise-(?P<q>Q8_0|Q6_K|Q5_K_M|Q4_K_M|Q3_K_M)\.gguf"),
                File("high_noise_diffusion_model", "QuantStack/Wan2.2-T2V-A14B-GGUF",
                     "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf", 9203,
                     r"HighNoise/Wan2\.2-T2V-A14B-HighNoise-(?P<q>Q8_0|Q6_K|Q5_K_M|Q4_K_M|Q3_K_M)\.gguf"),
                UMT5, WAN_VAE, TAEW21],
               quality=92, ref_seconds=48000, ram_gb=24.0, min_ram_gb=19.5,
               about="the most capable open video model: film-like clips (2 seconds, 832×480)",
               defaults={"width": 832, "height": 480, "steps": 18, "cfg_scale": 3.5, "frames": 33, "fps": 16,
                         "sampler": "euler", "flow_shift": 3.0}),
    # LTX-2.3 (22B, distilled to 8 steps): film-like clips with their own sound, much quicker than Wan
    # 2.2 A14B. Gemma 3 12B reads the description. Recipe: the engine's ltx23-distilled.json.
    MediaModel("ltx23", "video", "LTX-2.3 (22B, with sound)", "sd",
               [File("diffusion_model", LTX, "distilled-1.1/ltx-2.3-22b-distilled-1.1-Q4_K_M.gguf", 13537,
                     r"distilled-1\.1/ltx-2\.3-22b-distilled-1\.1-(?P<q>Q8_0|Q6_K|Q5_K_M|Q4_K_M|Q3_K_M)\.gguf"),
                File("llm", "unsloth/gemma-3-12b-it-qat-GGUF", "gemma-3-12b-it-qat-Q4_K_M.gguf", 6963,
                     r"gemma-3-12b-it-qat-(?P<q>Q8_0|Q6_K|Q5_K_M|Q4_K_M|Q3_K_M)\.gguf"),
                File("embeddings_connectors", LTX, "text_encoders/ltx-2.3-22b-distilled_embeddings_connectors.safetensors", 2202),
                File("vae", LTX, "vae/ltx-2.3-22b-distilled_video_vae.safetensors", 1382),
                File("audio_vae", LTX, "vae/ltx-2.3-22b-distilled_audio_vae.safetensors", 348)],
               quality=93, ref_seconds=4000, ram_gb=26.0, min_ram_gb=21.0,
               about="the newest open video model: film-like clips with matching sound (2 seconds, 768×512)",
               defaults={"width": 768, "height": 512, "steps": 8, "cfg_scale": 1.0, "frames": 49, "fps": 24,
                         "frame_step": 8, "sampler": "euler"}),
    # ---- reading aloud
    MediaModel("kokoro", "voice", "Kokoro", "llama",
               [File("model", "ggml-org/Kokoro-82M-GGUF", "Kokoro-82M-F32.gguf", 59),
                File("mmproj", "ggml-org/Kokoro-82M-GGUF", "mmproj-Kokoro-82M-F16.gguf", 198)],
               quality=80, ref_seconds=20, ram_gb=0.8,
               about="clear, natural English voices (American and British), very fast",
               defaults={"voice": "af_heart"}, languages="English", projector="kokoro", params_b=0.08),
    MediaModel("qwen3-tts", "voice", "Qwen3-TTS 1.7B", "llama",
               [File("model", "ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF", "Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf", 988),
                File("mmproj", "ggml-org/Qwen3-TTS-12Hz-1.7B-Base-GGUF",
                     "mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf", 425)],
               quality=86, ref_seconds=30, ram_gb=2.6,
               about="many languages; copies a voice from a short recording you give it",
               languages="Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian",
               projector="qwen3tts_gen", clone=True, params_b=1.7),
    # ---- writing down speech
    MediaModel("qwen3-asr-0.6b", "listen", "Qwen3-ASR 0.6B", "llama",
               [File("model", "ggml-org/Qwen3-ASR-0.6B-GGUF", "Qwen3-ASR-0.6B-Q8_0.gguf", 768),
                File("mmproj", "ggml-org/Qwen3-ASR-0.6B-GGUF", "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf", 204)],
               quality=78, ref_seconds=12, ram_gb=1.6,
               about="writes down speech in 30 languages, quickly", languages="30 languages", projector="qwen3a",
               params_b=0.6),
    MediaModel("qwen3-asr-1.7b", "listen", "Qwen3-ASR 1.7B", "llama",
               [File("model", "ggml-org/Qwen3-ASR-1.7B-GGUF", "Qwen3-ASR-1.7B-Q8_0.gguf", 2065),
                File("mmproj", "ggml-org/Qwen3-ASR-1.7B-GGUF", "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf", 340)],
               quality=86, ref_seconds=30, ram_gb=3.2,
               about="more accurate writing down of speech, also with noise and accents", languages="30 languages",
               projector="qwen3a", params_b=1.7),
    # ---- songs
    # MiniMax Music 3: an 8B composer (melody and words, 25 frames a second) and a 2.4B renderer, the
    # best open song model. Strong on a graphics card (faster than real time on big ones), slow on a
    # processor. Its makers: no compression below Q5 for the composer (it breaks).
    MediaModel("minimax-music3", "music", "MiniMax Music 3", "mm",
               [File("lm", MM3, "MiniMax-Music3-language_model-Q8_0.gguf", 8704,
                     r"MiniMax-Music\d+-language_model-(?P<q>BF16|Q8_0|Q6_K|Q5_K_M)\.gguf"),
                File("depth", MM3, "MiniMax-Music3-rvq_depth_decoder-Q8_0.gguf", 655,
                     r"MiniMax-Music\d+-rvq_depth_decoder-(?P<q>BF16|Q8_0)\.gguf"),
                File("dit", MM3, "MiniMax-Music3-transformer-Q8_0.gguf", 2480,
                     r"MiniMax-Music\d+-transformer-(?P<q>Q8_0|Q6_K|Q5_K_M|Q4_K_M)\.gguf"),
                File("cond", MM3, "MiniMax-Music3-condition_encoder-F32.gguf", 96,
                     r"MiniMax-Music\d+-condition_encoder-(?P<q>F32)\.gguf"),
                File("vae", MM3, "MiniMax-Music3-vocoder-F32.gguf", 292,
                     r"MiniMax-Music\d+-vocoder-(?P<q>F32)\.gguf")],
               quality=93, ref_seconds=3800, ram_gb=11.5, min_ram_gb=8.0, one_part_at_a_time=True,
               card_work_gb=2.2, min_card_gb=9.5, max_seq=5120,      # 3 minutes is 4500 steps, + the lyrics
               family=r"Serveurperso/MiniMax-Music(?P<v>\d+)-GGUF",
               about="the best open song model: radio-quality songs with vocals, from a style and lyrics "
                     "(44 kHz stereo, up to 6 minutes)"),
    # ACE-Step 1.5: a composer (4B in XL) and an 8-step renderer; quick, also on a processor.
    MediaModel("ace-step-xl", "music", "ACE-Step 1.5 XL", "ace",
               [File("embedding", ACE, "Qwen3-Embedding-0.6B-Q8_0.gguf", 748,
                     r"Qwen3-Embedding-0\.6B-(?P<q>BF16|Q8_0)\.gguf"),
                File("lm", ACE, "acestep-5Hz-lm-4B-Q8_0.gguf", 4253,
                     r"acestep-5Hz-lm-4B-(?P<q>BF16|Q8_0|Q6_K|Q5_K_M)\.gguf"),
                File("dit", ACE, "acestep-v15-xl-turbo-Q8_0.gguf", 5064,
                     r"acestep-v\d+-xl-turbo-(?P<q>BF16|Q8_0|Q6_K|Q5_K_M|Q4_K_M)\.gguf"),
                File("vae", ACE, "vae-BF16.gguf", 322, r"vae-(?P<q>BF16)\.gguf")],
               quality=88, ref_seconds=520, ram_gb=8.5, min_ram_gb=6.0, one_part_at_a_time=True,
               card_work_gb=1.8, min_card_gb=5.5, max_seq=4096,      # 3 minutes is 900 steps, + lyrics and plan
               family=r"Serveurperso/ACE-Step-(?P<v>[\d.]+)-GGUF",
               about="full songs with vocals in 50+ languages, quick (48 kHz stereo, up to 10 minutes)"),
    MediaModel("ace-step", "music", "ACE-Step 1.5", "ace",
               [File("embedding", ACE, "Qwen3-Embedding-0.6B-Q8_0.gguf", 748,
                     r"Qwen3-Embedding-0\.6B-(?P<q>BF16|Q8_0)\.gguf"),
                File("lm", ACE, "acestep-5Hz-lm-1.7B-Q8_0.gguf", 1888,
                     r"acestep-5Hz-lm-1\.7B-(?P<q>BF16|Q8_0)\.gguf"),
                File("dit", ACE, "acestep-v15-turbo-Q8_0.gguf", 2432,
                     r"acestep-v\d+-turbo-(?P<q>BF16|Q8_0|Q6_K|Q5_K_M|Q4_K_M)\.gguf"),
                File("vae", ACE, "vae-BF16.gguf", 322, r"vae-(?P<q>BF16)\.gguf")],
               quality=82, ref_seconds=230, ram_gb=4.5, min_ram_gb=3.5, one_part_at_a_time=True,
               card_work_gb=1.4, min_card_gb=3.0, max_seq=4096,
               family=r"Serveurperso/ACE-Step-(?P<v>[\d.]+)-GGUF",
               about="songs with vocals in 50+ languages, fast on most computers (48 kHz stereo)"),
    MediaModel("yue2-3b", "music", "YuE2 3B", "llama",
               [File("model", "ggml-org/YuE2-3B-GGUF", "YuE2-3B-Q8_0.gguf", 2202),
                File("mmproj", "ggml-org/YuE2-3B-GGUF", "mmproj-YuE2-3B-BF16.gguf", 2960)],
               quality=75, ref_seconds=580, ram_gb=9.0, args=["-c", "24576"],
               about="songs with vocals and instruments from a style and lyrics (48 kHz stereo)",
               projector="yue2_gen", params_b=3.0),
]


HELPER_MODELS: List[MediaModel] = [
    # The best of four small readers on photographed bills (tilted, blurred, dark): all amounts right, and
    # the quickest and lightest. From its own makers, Apache 2.0.
    MediaModel("minicpm-ocr", "scan", "MiniCPM-OCR", "llama",
               [File("model", "openbmb/MiniCPM-OCR-1.0-gguf", "MiniCPM-OCR-1_0-Q8_0.gguf", 774),
                File("mmproj", "openbmb/MiniCPM-OCR-1.0-gguf", "mmproj-model-f16-4x.gguf", 859)],
               quality=85, ref_seconds=30, ram_gb=2.0, about="reads photos and scans of paper, in most languages",
               projector="minicpm_ocr_1_0", params_b=0.8),
]


def all_models() -> List[MediaModel]:
    """The models Tlav has tested, plus the ones found on Hugging Face that the engine runs."""
    from . import media_find
    known = {m.id for m in CATALOG}
    return CATALOG + HELPER_MODELS + [m for m in media_find.found() if m.id not in known]


def by_id(model_id: str) -> Optional[MediaModel]:
    """The model, with the files chosen for this computer when it was set up."""
    m = next((m for m in all_models() if m.id == model_id), None)
    return chosen(m) if m else None


# ------------------------------------------------------------------ the best files, from Hugging Face

# best first: the less a file is compressed, the closer it is to the original
# (Q8_0 sounds and looks the same as the uncompressed file at about half the size: it comes first)
QUANT_ORDER = ["Q8_0", "BF16", "F16", "F32", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_0", "Q4_K_M", "Q4_K_S", "Q4_0",
               "Q3_K_M", "Q3_K_S", "Q2_K"]


def _rank(q: Optional[str]) -> int:
    q = (q or "").upper()
    return QUANT_ORDER.index(q) if q in QUANT_ORDER else len(QUANT_ORDER)


def quant_of(path: str) -> Optional[str]:
    hit = re.search(r"(Q\d_K(?:_[MSL])?|Q\d_\d|BF16|F16|F32)\.gguf$", path, re.I)
    return hit.group(1).upper() if hit else None


def chosen(m: MediaModel) -> MediaModel:
    """The model as set up on this computer (its parts may be other files than the tested defaults)."""
    pick = (config.load_state().get("media_choice") or {}).get(m.id)
    if not pick:
        return m
    files = [File(r, repo, path, mb) for r, repo, path, mb in pick["files"]]
    return dataclasses.replace(m, files=files, ram_gb=pick.get("ram_gb", m.ram_gb))


def remember_choice(m: MediaModel) -> None:
    allc = dict(config.load_state().get("media_choice") or {})
    allc[m.id] = {"files": [[f.role, f.repo, f.path, f.mb] for f in m.files], "ram_gb": m.ram_gb}
    config.save_state(media_choice=allc)


def _version(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v))


def newer_repos(m: MediaModel, search=None) -> List[str]:
    """Newer releases of this model on Hugging Face, newest first (the same publisher, the same
    naming): ACE-Step-1.6-GGUF after ACE-Step-1.5-GGUF, say. Looked up at most once a week."""
    if not m.family:
        return []
    author, rx = m.family.split("/", 1)
    seen = (config.load_state().get("media_found") or {}).get(m.id) or {}
    if search is None and time.time() - seen.get("at", 0) < 7 * 86400:
        return list(seen.get("repos") or [])
    base = m.files[0].repo
    here = re.fullmatch(rx, base.split("/", 1)[1])
    try:
        names = (search or _search_author)(author, re.sub(r"\(.*", "", rx).strip("-_^"))
    except Exception:  # noqa: BLE001 - offline: the tested release
        return []
    found = []
    for name in names:
        hit = re.fullmatch(rx, name.split("/", 1)[1])
        if hit and here and _version(hit.group("v")) > _version(here.group("v")):
            found.append((hit.group("v"), name))
    repos = [n for _, n in sorted(found, key=lambda x: _version(x[0]), reverse=True)]
    allf = dict(config.load_state().get("media_found") or {})
    allf[m.id] = {"at": time.time(), "repos": repos}
    config.save_state(media_found=allf)
    return repos


def publishers(m: MediaModel, search=None) -> List[str]:
    """Other GGUF releases of the same original model on Hugging Face, most used first: if the tested
    one goes away (or lacks a part), another publisher's files serve. Looked up at most once a week."""
    if not m.base:
        return []
    seen = (config.load_state().get("media_found") or {}).get(m.id + ":pub") or {}
    if search is None and time.time() - seen.get("at", 0) < 7 * 86400:
        return list(seen.get("repos") or [])
    try:
        repos = (search or _search_base)(m.base)
    except Exception:  # noqa: BLE001 - offline: the tested release
        return []
    allf = dict(config.load_state().get("media_found") or {})
    allf[m.id + ":pub"] = {"at": time.time(), "repos": repos[:8]}
    config.save_state(media_found=allf)
    return repos[:8]


def _search_base(base: str) -> List[str]:
    from . import hub
    q = urllib.parse.urlencode({"filter": f"base_model:quantized:{base}", "sort": "downloads", "direction": "-1",
                                "limit": "20"})
    with urllib.request.urlopen(hub._request(f"{hub.HF}/api/models?{q}&filter=gguf"), timeout=30) as r:
        return [x["id"] for x in json.load(r) if not EDITED.search(x["id"])]


EDITED = re.compile(r"abliterat|uncensor|nsfw|merge", re.I)     # someone's changed copy, not the model


def _search_author(author: str, words: str) -> List[str]:
    from . import hub
    url = f"{hub.HF}/api/models?author={urllib.parse.quote(author)}&search={urllib.parse.quote(words)}&limit=100"
    with urllib.request.urlopen(hub._request(url), timeout=30) as r:
        return [x["id"] for x in json.load(r)]


def _files_in(repo: str) -> Dict[str, int]:
    from . import hub
    return hub.list_sizes(repo)


def resolve(m: MediaModel, hw: Hardware, budget_gb: float, lister=None, search=None) -> Optional[MediaModel]:
    """The best version of this model for this computer, from the files really on Hugging Face: the
    newest release (if a newer one is out), each part as little compressed as the memory allows. On
    a graphics card, the largest part should fit its memory too. None: it can't fit here.
    Offline, the tested files."""
    if not any(f.pattern for f in m.files):
        return m
    lister = lister or _files_in
    repos = newer_repos(m, search) + [m.files[0].repo]
    repos += [r for r in publishers(m, search) if r not in repos]
    for repo in repos:
        try:
            got = _resolve_in(m, repo, hw, budget_gb, lister)
        except Exception:  # noqa: BLE001 - Hugging Face unreachable: the tested files
            return m if ram_need(m, hw) <= budget_gb else None
        if got:
            return got
    return None


def _resolve_in(m: MediaModel, repo: str, hw: Hardware, budget_gb: float, lister) -> Optional[MediaModel]:
    home = m.files[0].repo
    listings: Dict[str, Dict[str, int]] = {}
    options = []                     # per part: [(path, gb), ...] best first
    for f in m.files:
        where = repo if f.repo == home else f.repo
        if not f.pattern:
            options.append((f, where, [(f.path, f.mb / 1024)]))
            continue
        if where not in listings:
            listings[where] = lister(where)
        cands = []
        for path, size in listings[where].items():
            hit = re.fullmatch(f.pattern, path)
            if hit:
                cands.append((_rank(hit.groupdict().get("q")), path, size / 1024 ** 3))
        if not cands:
            return None             # this release doesn't have the part (named differently): not for Tlav
        options.append((f, where, [(p, gb) for _, p, gb in sorted(cands)]))
    default_gb = m.download_gb
    pick = [0] * len(options)

    def sizes():
        return [opts[i][1] for (_, _, opts), i in zip(options, pick)]

    def ram():
        return m.ram_gb + (sum(sizes()) - default_gb) * (0.6 if m.one_part_at_a_time else 1.0)

    def card_too_small():
        if not (hw.uses_gpu and hw.gpu in ("cuda", "vulkan") and hw.gpu_vram_gb and m.one_part_at_a_time):
            return False
        if not on_card(m, hw):
            return False             # it runs on the processor here: only RAM counts
        return max(sizes()) + m.card_work_gb > hw.gpu_vram_gb * 0.85

    def smaller(k):                  # the next option of part k that is really smaller
        opts = options[k][2]
        return next((j for j in range(pick[k] + 1, len(opts)) if opts[j][1] < opts[pick[k]][1] - 0.01), None)

    def here():                      # the RAM it needs here: the graphics card holds part of it
        share = card_share(m, hw, sum(sizes()))
        return ram() if not share else max(1.5, ram() - share)

    budget_gb += 0.25                # sizes on the hub differ a little from the catalog's
    while here() > budget_gb or card_too_small():
        # compress a step more: first the parts still least compressed (two halves of a model stay
        # alike), and among those the one that saves the most
        steps = [(pick[k], -(sizes()[k] - options[k][2][smaller(k)][1]), k) for k in range(len(options))
                 if smaller(k) is not None]
        if card_too_small() and here() <= budget_gb:
            big = max(range(len(options)), key=lambda k: sizes()[k])
            steps = [s for s in steps if s[2] == big]
        if not steps:
            if here() > budget_gb:
                return None
            break                    # the card can't hold even the smallest: the engine shares it with RAM
        k = min(steps)[2]
        pick[k] = smaller(k)
    files = [File(f.role, where, opts[i][0], round(opts[i][1] * 1024, 1))
             for (f, where, opts), i in zip(options, pick)]
    return dataclasses.replace(m, files=files, ram_gb=round(ram(), 1))


# ------------------------------------------------------------------ picking

def speed_factor(hw: Hardware, quick: bool = False) -> float:
    """How much longer than the reference PC (4 cores, AVX-512) one result takes here.
    The work is mostly arithmetic, so it follows the cores and their vector units."""
    cores = max(1, hw.physical_cores or 1)
    name = (hw.simd or "").lower()
    # a processor from before AVX (2011), like a Core 2 Duo, has none of the wide vector units this work runs on:
    # a tester's Core 2 Duo T7300 took 13 minutes for one SD-Turbo picture (setup had said "about a minute")
    simd = next((v for k, v in (("avx512", 1.0), ("avx2", 1.3), ("avx", 2.6), ("neon", 1.2)) if name.startswith(k)), 35.0)
    if quick:                      # Tlav's own picture engine (tlav/oldcpu.py), measured per kind of processor
        simd = {2.6: 1.7, 35.0: 12.0}.get(simd, simd)
    f = 4 / cores * simd
    if hw.gpu == "metal":          # Apple chips: the engines use the graphics part of the chip
        f *= 0.3
    elif hw.uses_gpu and hw.gpu in ("cuda", "vulkan"):
        f *= 0.08                  # a mid-range graphics card paints roughly 10x faster than a 4-core processor
    return f


def on_card(m: MediaModel, hw: Hardware) -> bool:
    """Does the model run on the graphics card here? (A music model whose working memory the card
    can't hold runs on the processor: its engine can't share a model between the card and RAM.)"""
    if not (hw.uses_gpu and hw.gpu in ("cuda", "vulkan")):
        return hw.gpu == "metal" and hw.uses_gpu
    return not (m.min_card_gb and hw.gpu_vram_gb and hw.gpu_vram_gb < m.min_card_gb)


def card_share(m: MediaModel, hw: Hardware, weights_gb: Optional[float] = None) -> float:
    """How much of the model's memory the graphics card holds instead of the RAM (GB). The picture engine
    keeps the weights in RAM when they don't fit the card (--offload-to-cpu), so then none."""
    if not (on_card(m, hw) and hw.gpu in ("cuda", "vulkan") and hw.gpu_vram_gb):
        return 0.0
    room = hw.gpu_vram_gb * 0.75
    weights = m.download_gb if weights_gb is None else weights_gb
    if m.engine == "sd" and weights > room:
        return 0.0
    return min(weights, room)


def ram_need(m: MediaModel, hw: Hardware, ram_gb: Optional[float] = None) -> float:
    """The RAM this model needs on this computer: its memory, less what the graphics card holds."""
    total = m.ram_gb if ram_gb is None else ram_gb
    share = card_share(m, hw, m.download_gb * total / m.ram_gb if ram_gb is not None and m.ram_gb else None)
    return total if not share else max(1.5, total - share)


def estimate_seconds(m: MediaModel, hw: Hardware) -> float:
    if hw.uses_gpu and not on_card(m, hw):
        hw = dataclasses.replace(hw, gpu_offload=False)
    return m.ref_seconds * speed_factor(hw, quick=m.engine == "sd" and bool(_tlavs_own(hw)))


SLOW_PICTURE = 120           # seconds: a first picture that would take longer starts one size smaller
SMALLER = {768: 512, 512: 384}


def first_size(m: MediaModel, hw: Hardware) -> tuple:
    """(width, height) the page starts with: one size down where a picture would take long, about twice as quick."""
    w, h = int(m.defaults.get("width") or 0), int(m.defaults.get("height") or 0)
    if m.kind == "pictures" and w == h and w in SMALLER and estimate_seconds(m, hw) > SLOW_PICTURE:
        return SMALLER[w], SMALLER[w]
    return w, h


def first_seconds(m: MediaModel, hw: Hardware) -> float:
    """How long the first one takes, at the size the page starts with."""
    w, usual = first_size(m, hw)[0], int(m.defaults.get("width") or 0)
    return estimate_seconds(m, hw) * ((w / usual) ** 2 if w and w != usual else 1)


def ranked(kind: str, hw: Hardware, budget_gb: float) -> List[MediaModel]:
    """The models of this kind that fit in memory, best first: the best quality that still finishes
    in a time people wait for; when none does, the quickest."""
    k = kind_of(kind)
    # budget_gb is the RAM Tlav may use; with the graphics card in use, the part it holds doesn't need RAM
    fits = [m for m in all_models() if m.kind == kind and ram_need(m, hw, m.min_ram_gb or m.ram_gb) <= budget_gb]
    card = hw.uses_gpu or hw.gpu == "metal"
    wait = k.patience if card or not k.patience_cpu else k.patience_cpu
    quick = sorted([m for m in fits if estimate_seconds(m, hw) <= wait], key=lambda m: -m.quality)
    slow = sorted([m for m in fits if m not in quick], key=lambda m: estimate_seconds(m, hw))
    return quick + slow


def better_than(m: MediaModel, hw: Hardware, budget_gb: float) -> Optional[MediaModel]:
    """A model of the same kind that suits this computer better than the one in use (newer in the
    catalog, or more memory since setup), if there is one."""
    options = ranked(m.kind, hw, budget_gb)
    best = options[0] if options else None
    return best if best and best.id != m.id and best.quality > m.quality and m in options[1:] else None


def too_small(kind: str, hw: Optional[Hardware] = None) -> float:
    """The least RAM any model of this kind needs (on this computer's graphics card too, when given)."""
    return min((ram_need(m, hw, m.min_ram_gb or m.ram_gb) if hw else m.min_ram_gb or m.ram_gb)
               for m in all_models() if m.kind == kind)


def say_time(seconds: float) -> str:
    if seconds < 8:
        return "a few seconds"
    if seconds < 50:
        return f"about {round(seconds / 5) * 5:.0f} seconds"
    if seconds < 90:
        return "about a minute"
    if seconds < 5400:
        return f"about {round(seconds / 60):.0f} minutes"
    return f"about {seconds / 3600:.1f} hours"


# ------------------------------------------------------------------ files

def download(m: MediaModel, progress=None) -> Path:
    """Fetch every file of the model (resuming broken downloads). Returns its folder."""
    from . import hub
    folder = m.folder()
    folder.mkdir(parents=True, exist_ok=True)
    total = sum(f.mb for f in m.files) * 1024 ** 2
    done_before = sum(m.local(f).stat().st_size for f in m.files if m.local(f).exists())
    total = max(total, done_before)
    for f in m.files:
        dest = m.local(f)
        if dest.exists():
            continue
        tmp = folder / ".parts"
        tmp.mkdir(exist_ok=True)
        if progress:
            base = done_before
            hub.PROGRESS = lambda d, t, spd, base=base: progress(base + d, max(total, base + t), spd)
        try:
            if f.repo.startswith("https://"):          # a small file hosted outside Hugging Face
                got = tmp / Path(f.path).name
                runtime._fetch(f"{f.repo}/{f.path}", got, Path(f.path).name)
            else:
                (tmp / f.path).parent.mkdir(parents=True, exist_ok=True)   # files kept in a folder on the hub
                got = hub.download(f.repo, f.path, dest_dir=tmp, quiet=True)
        finally:
            hub.PROGRESS = None
        got.replace(dest)
        hub.moved(got, dest)
        done_before += dest.stat().st_size
    keep = {m.local(f).name for f in m.files}
    for old in folder.glob("*.gguf"):
        if old.name not in keep:
            old.unlink()                  # another compression was chosen (its files are all here now): the
                                          # engine must not see two
    shutil.rmtree(folder / ".parts", ignore_errors=True)
    return folder


def damaged(m: MediaModel) -> List[File]:
    """Files that aren't what arrived from the hub (a download cut short, a disk error): their size differs from
    the one noted then. Without a note (an older Tlav), from the hub's file: a publisher may have replaced it,
    so the note counts first. Offline and without one, only the start of a model file can be checked."""
    from . import hub
    bad, notes = [], hub.checksum_records()
    for f in m.files:
        p = m.local(f)
        if not p.exists():
            continue
        if p.suffix == ".gguf" and not hub._looks_like_gguf(p):
            bad.append(f)
            continue
        want = (notes.get(hub._key(p)) or {}).get("size")
        if not isinstance(want, int):
            want = None if f.repo.startswith("https://") else hub.file_size(f.repo, f.path)
        if want and p.stat().st_size != want:
            bad.append(f)
    return bad


# ------------------------------------------------------------------ the picture/video engine

SD_REPO = "leejet/stable-diffusion.cpp"
SD_TAG = "master-1154-3d0df00"       # pinned like the chat engine: every computer gets the same build
# Tlav's own builds of that version (.github/workflows/picture-engine.yml, -mac.yml and -windows.yml; SD_TAG is in there too). For Linux,
# stable-diffusion.cpp's are made on the newest Ubuntu and don't start on older systems, which is most of them; for Intel Macs
# there are none. Tlav's are also three to four times faster on processors from before 2012 (tlav/oldcpu.py).
SD_RELEASE = "https://github.com/ArhaanDev24/Tlav/releases/download/picture-engine-2"
SD_BUILDS = ("win-cpu-x64", "win-vulkan-x64", "Linux-Ubuntu-26.04-x86_64", "Linux-Ubuntu-26.04-x86_64-vulkan",
             "Darwin-macOS-26.7.2-arm64")          # this version's ready-made files (they change with SD_TAG)
SD_EXE = "sd-server" + runtime.EXE


def sd_dir() -> Path:
    return config.runtime_dir() / "sd"


def find_sd() -> Optional[str]:
    st = config.load_state().get("sd_bin")
    for d in ([Path(st)] if st else []) + [sd_dir() / "bin", sd_dir() / "build" / "bin"]:
        p = d / SD_EXE
        if p.exists() and _runs(p):
            return str(p)
    return None


def _runs(exe: Path) -> bool:
    """A downloaded engine can be built for a newer system than this one: check it starts."""
    try:
        r = subprocess.run([str(exe), "--help"], capture_output=True, timeout=30)
        return r.returncode == 0 or b"usage" in (r.stdout + r.stderr).lower()
    except (OSError, subprocess.TimeoutExpired) as e:
        runtime.check_not_blocked(e, exe)   # Windows policy: say so plainly instead of "not for this PC"
        return False


def _sd_asset(names: List[str], hw: Hardware) -> Optional[str]:
    """The ready-made build for this computer among a release's files (None: build it here)."""
    gpu = hw.uses_gpu and hw.gpu in ("vulkan", "cuda")

    def ok(n: str, *need: str, avoid=("cuda", "rocm", "cudart")) -> bool:
        low = n.lower()
        return all(k in low for k in need) and not any(a in low for a in avoid) and low.endswith(".zip")
    if hw.os_name == "Windows" and hw.arch == "x86_64":
        want = [n for n in names if ok(n, "bin-win-vulkan-x64")] if gpu else []
        return (want or [n for n in names if ok(n, "bin-win-cpu-x64")] or [None])[0]
    if hw.os_name == "Linux" and hw.arch == "x86_64":
        plain = [n for n in names if ok(n, "linux", "x86_64", avoid=("cuda", "rocm", "vulkan"))]
        want = [n for n in names if ok(n, "linux", "x86_64", "vulkan")] if gpu else []
        return (want or plain or [None])[0]
    if hw.os_name == "macOS" and hw.arch == "arm64":
        return next((n for n in names if ok(n, "darwin", "arm64")), None)
    return None


def _tlavs_own(hw: Hardware) -> List[str]:
    """Tlav's own ready-made picture engines for this computer, best first."""
    if hw.arch != "x86_64":
        return []
    if hw.os_name in ("Linux", "Windows"):
        name, end = ("linux", ".tar.gz") if hw.os_name == "Linux" else ("windows", ".zip")
        return ([f"tlav-picture-{name}-x64-vulkan{end}"] if _wants_gpu_build(hw) else []) + [f"tlav-picture-{name}-x64{end}"]
    if hw.os_name == "macOS" and runtime.mac_version() >= runtime.OLD_MAC_MIN:
        return [f"tlav-picture-macos-x64-{runtime.old_mac_level(hw)}.tar.gz"]
    return []


def sd_version(hw: Hardware) -> str:
    """The engine this computer should have: a newer one of Tlav's own is fetched even when SD_TAG stays."""
    return SD_TAG + ("+" + SD_RELEASE.rsplit("/", 1)[-1] if _tlavs_own(hw) else "")


def _sd_candidates(hw: Hardware) -> List[tuple]:
    """(name, url) of the ready-made builds to try, best first. The version is pinned, so their names are known: asking
    GitHub for the list failed for people behind a shared address (60 questions an hour for all of them together), and
    their computer then built the engine itself, for many minutes."""
    base = f"https://github.com/{SD_REPO}/releases/download/{SD_TAG}"
    names = [f"sd-master-{SD_TAG.rsplit('-', 1)[-1]}-bin-{k}.zip" for k in SD_BUILDS]
    first, plain = _sd_asset(names, hw), _sd_asset(names, dataclasses.replace(hw, gpu_offload=False))
    # (then the processor build, if the graphics one won't start)
    theirs = [(n, f"{base}/{n}") for n in dict.fromkeys(x for x in (first, plain) if x)]
    return [(n, f"{SD_RELEASE}/{n}") for n in _tlavs_own(hw)] + theirs


LAST_SD_BUILD: List[str] = []       # the kind of engine the last install got: "gpu" or "cpu"


def _install_sd_prebuilt(hw: Hardware, why: List[str]) -> Optional[Path]:
    """Download and check a ready-made engine. Reasons for anything that didn't work go in `why`; the kind
    of build that worked ("gpu" or "cpu") goes in LAST_SD_BUILD."""
    try:
        candidates = _sd_candidates(hw)
    except Exception as e:  # noqa: BLE001 - GitHub's API unreachable, rate-limited...
        why.append(f"couldn't list the ready-made builds ({_reason(e)})")
        return None
    if not candidates:
        why.append(f"no ready-made build for {hw.os_name} on {hw.arch}")
    for name, url in candidates:
        out = sd_dir() / "bin"
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        archive = sd_dir() / name
        try:
            runtime._say("downloading the ready-made picture engine")
            runtime._fetch(url, archive, "picture engine")
            if name.endswith(".zip"):
                with zipfile.ZipFile(archive) as z:
                    z.extractall(out)
            else:
                with tarfile.open(archive) as t:
                    runtime._untar(t, out)
        except Exception as e:  # noqa: BLE001
            why.append(f"{name}: {_reason(e)}")
            continue
        finally:
            archive.unlink(missing_ok=True)
        exe = next(out.rglob(SD_EXE), None)
        if not exe:
            why.append(f"{name}: no {SD_EXE} inside")
            continue
        if os.name != "nt":
            for p in exe.parent.iterdir():
                if p.is_file():
                    p.chmod(p.stat().st_mode | 0o111)
        if _runs(exe):
            LAST_SD_BUILD[:] = ["gpu" if any(k in name.lower() for k in ("vulkan", "cuda", "rocm")) else "cpu"]
            return exe
        why.append(f"{name}: downloaded, but it doesn't start on this computer")
    return None


def _reason(e: Exception) -> str:
    if isinstance(e, urllib.error.HTTPError):
        return f"GitHub answered {e.code}"
    if isinstance(e, (urllib.error.URLError, OSError)):
        return "no connection to GitHub"
    return str(e)[:80] or type(e).__name__


def _has_compiler() -> bool:
    from . import runtime
    return runtime.has_compiler()          # one answer everywhere (Visual Studio Build Tools count on Windows)


def _build_sd(hw: Hardware) -> Path:
    src = sd_dir() / "src"
    if not (src / ".tlav-tag").exists() or (src / ".tlav-tag").read_text().strip() != SD_TAG:
        shutil.rmtree(src, ignore_errors=True)
        if not shutil.which("git"):
            raise RuntimeError("Building the picture engine needs git. Install git, then run `tlav` again.")
        runtime._say("getting the picture engine's source code")
        try:
            subprocess.check_call(["git", "clone", "--quiet", "--depth", "1", "--branch", SD_TAG,
                                   f"https://github.com/{SD_REPO}", str(src)],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.check_call(["git", "-C", str(src), "submodule", "update", "--init", "--depth", "1", "--quiet",
                                   "ggml", "thirdparty/libwebp", "thirdparty/libwebm"],
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            shutil.rmtree(src, ignore_errors=True)
            raise ConnectionError("Couldn't download the picture engine (no internet?). Check the connection "
                                  "and run the same command again.") from None
        try:
            oldcpu.patch(src)
        except (RuntimeError, OSError):
            pass                          # the engine works without it, only slower on old processors
        (src / ".tlav-tag").write_text(SD_TAG)
    llvm = runtime.modern_llvm() if hw.os_name == "macOS" else None
    if runtime.needs_llvm(hw) and not llvm:
        raise RuntimeError(runtime.old_mac_help("the picture engine"))
    cmake = runtime._ensure_cmake()
    build, log = src / "build", sd_dir() / "build.log"
    log.write_text("")
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DSD_SERVER_BUILD_FRONTEND=OFF", "-DGGML_LLAMAFILE=ON"]
    if llvm and runtime.needs_llvm(hw):
        flags += runtime.llvm_flags(llvm)
    if hw.gpu == "metal":
        flags.append("-DSD_METAL=ON")
    elif hw.uses_gpu and hw.gpu == "vulkan":
        flags.append("-DSD_VULKAN=ON")
    elif hw.uses_gpu and hw.gpu == "cuda":
        flags.append("-DSD_CUDA=ON")
    runtime._say("preparing to build the picture engine for this processor")
    runtime._run_build([cmake, "-S", str(src), "-B", str(build)] + flags, log, "preparing")
    runtime._say("building the picture engine, " + runtime.build_note(hw, "5-20 minutes"))
    try:
        runtime._run_build([cmake, "--build", str(build), "--config", "Release", "-j", str(runtime.build_jobs(hw)),
                            "--target", "sd-server"], log, "building")
    except runtime.BuildFailed:
        raise RuntimeError(runtime.explain_build_failure(log, hw, "the picture engine")) from None
    exe = next(build.rglob(SD_EXE), None)
    if not exe:
        raise RuntimeError(f"The picture engine didn't build. Details: {log}")
    out = sd_dir() / "bin"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for p in exe.parent.iterdir():          # the server and any libraries next to it
        if p.is_file():
            shutil.copy2(p, out / p.name)
    return out / SD_EXE


def _wants_gpu_build(hw: Hardware) -> bool:
    return hw.uses_gpu and hw.gpu in ("vulkan", "cuda")


def sd_ready(hw: Hardware) -> bool:
    """The picture engine is here, at Tlav's version, and can use the graphics card when that was chosen.
    (A processor-only engine installed before the card was turned on was kept: pictures never used the
    card.) A card build that wouldn't start here is tried once per engine version, not every time."""
    st = config.load_state()
    if not find_sd() or st.get("sd_tag") != sd_version(hw):
        return False
    return not (_wants_gpu_build(hw) and st.get("sd_build") != "gpu" and st.get("sd_gpu_tried") != SD_TAG)


def install_sd(hw: Hardware, prefer: str = "auto") -> str:
    """Make sure the picture/video engine is here. Returns its path. When one is here already (a
    processor-only one, being replaced by one for the graphics card), it is put back if that fails."""
    if sd_ready(hw):
        return find_sd()
    have, keep = sd_dir() / "bin", sd_dir() / "bin.keep"
    kept = bool(find_sd()) and have.is_dir()
    if kept:
        shutil.rmtree(keep, ignore_errors=True)
        shutil.copytree(have, keep)
    try:
        return _install_sd(hw, prefer)
    except BaseException:
        if kept:
            shutil.rmtree(have, ignore_errors=True)
            keep.rename(have)
        raise
    finally:
        shutil.rmtree(keep, ignore_errors=True)


def _install_sd(hw: Hardware, prefer: str = "auto") -> str:
    exe, why = None, []
    LAST_SD_BUILD[:] = []
    if prefer != "source":
        exe = _install_sd_prebuilt(hw, why)
    if not exe:
        if not _has_compiler():
            raise RuntimeError(
                "Couldn't get the picture engine: " + ("; ".join(why) or "no ready-made build") + ".\n"
                "  Building it here instead needs a C++ compiler, and this computer has none"
                + (" (Visual Studio Build Tools on Windows)" if os.name == "nt" else
                   " (Xcode command line tools on a Mac: xcode-select --install)" if hw.os_name == "macOS" else
                   " (on Ubuntu/Debian: sudo apt install build-essential)")
                + ".\n  Check the internet connection and run `tlav` again: the ready-made one needs no compiler.")
        if why:
            runtime._say("couldn't get the ready-made picture engine (" + "; ".join(why)[:120] + "); building it here instead")
        try:
            exe = _build_sd(hw)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"Couldn't build the picture engine here: {str(e)[:200]}"
                               + (f"\n  (the ready-made one: {'; '.join(why)})" if why else "")) from None
        LAST_SD_BUILD[:] = ["gpu" if _wants_gpu_build(hw) else "cpu"]
    build = LAST_SD_BUILD[-1] if LAST_SD_BUILD else "cpu"
    config.save_state(sd_bin=str(Path(exe).parent), sd_tag=sd_version(hw), sd_build=build,
                      **({"sd_gpu_tried": SD_TAG} if _wants_gpu_build(hw) else {}))
    return str(exe)


# ------------------------------------------------------------------ running

# How much one request may hold. Left alone, the engine reserves all a model can take: Qwen3-ASR 1.7B then needs 9.3 GB
# instead of 3. The pages send 30 seconds of speech (about 600 tokens) or a few sentences to read aloud at a time.
ROOM = {"listen": 4096, "voice": 8192, "scan": 8192}


def engine_args(m: MediaModel, hw: Hardware, page: Path, host: str, port: int) -> List[str]:
    """The command line for the model's engine, serving Tlav's page for this kind of work."""
    threads = str(max(1, hw.physical_cores or 1))
    if m.engine == "sd":
        args = ["--listen-ip", host, "--listen-port", str(port), "--serve-html-path", str(page),
                "--output-dir", str(m.folder() / "made"), "--model-dir", str(m.folder()), "-t", threads,
                "--completed-ttl-seconds", "120"]     # the page takes each result at once: don't hold old ones
        card = hw.uses_gpu or hw.gpu == "metal"
        both = {"vae", "tae"} <= {f.role for f in m.files}
        for f in m.files:
            if both and f.role == ("tae" if card else "vae"):
                continue                   # one decoder: the full one on a graphics card, the tiny one on a processor
            args += ["--" + f.role.replace("_", "-"), str(m.local(f))]
        weights = sum(f.mb for f in m.files if not both or f.role != ("tae" if card else "vae")) / 1024
        if hw.uses_gpu and hw.gpu_vram_gb and weights > hw.gpu_vram_gb * 0.75:
            args.append("--offload-to-cpu")   # the card's memory is tight: weights wait in RAM until needed
        return args
    if m.engine in ("ace", "mm"):
        # the music engines read every model file in the folder (and serve Tlav's page: engines.PAGE_ENV)
        args = ["--models", str(m.folder()), "--host", host, "--port", str(port)]
        if m.max_seq:
            args += ["--max-seq", str(m.max_seq)]     # the cache for the longest song the page offers
        if m.id in (config.load_state().get("studio_processor") or []) or (hw.uses_gpu and not on_card(m, hw)):
            args += ["--device", "CPU"]
        elif m.engine == "mm" and hw.uses_gpu and hw.gpu in ("vulkan", "cuda"):
            # graphics cards that add up in 16-bit (NVIDIA before the RTX 30s, and others) overflow in
            # MiniMax's layers and the song turns to noise; the engine clamps to that range when asked.
            # On a card that doesn't overflow, nothing reaches the limit, so it changes nothing there.
            args.append("--clamp-fp16")
        return args + list(m.args)
    model = next(f for f in m.files if f.role == "model")
    args = ["-m", str(m.local(model)), "--host", host, "--port", str(port), "--path", str(page.parent),
            "-t", threads, "-np", "1"]
    proj = next((f for f in m.files if f.role == "mmproj"), None)
    if proj:
        args += ["--mmproj", str(m.local(proj))]
    if m.kind in ROOM and "-c" not in m.args:
        args += ["-c", str(ROOM[m.kind])]
    if m.defaults.get("voice"):
        args += ["--tts-voice", m.defaults["voice"]]
    if m.id in (config.load_state().get("studio_processor") or []):
        args += ["--device", "none"]     # it didn't start on this graphics card: the processor does it all
    elif proj and hw.uses_gpu and hw.gpu != "metal" and hw.gpu_vram_gb \
            and m.download_gb + 1.5 > hw.gpu_vram_gb * 0.8:
        args.append("--no-mmproj-offload")   # both parts won't fit the card's memory: the second stays in RAM
    return args + list(m.args)


def page_info(m: MediaModel, hw: Hardware) -> Dict:
    """What the browser page needs to know about the model."""
    from . import support
    defaults = dict(m.defaults)
    if m.kind == "pictures" and first_size(m, hw)[0] != defaults.get("width"):
        defaults["usual"] = defaults["width"]                  # (the page says why it starts smaller)
        defaults["width"], defaults["height"] = first_size(m, hw)
    if m.kind == "voice":
        defaults["speed"] = support.speed(m.projector)   # the engine refuses a speed for the others
        defaults["clone"] = m.clone                       # it has a voice encoder: give it a recording to copy
    return {"kind": m.kind, "engine": m.engine, "model": m.name, "id": m.id, "about": m.about,
            "defaults": defaults, "can_edit": m.can_edit, "languages": m.languages,
            "estimate": say_time(first_seconds(m, hw)), "unit": KINDS[m.kind].unit}


def ready_path(m: MediaModel) -> str:
    return "/sdcpp/v1/models/status" if m.engine == "sd" else "/health"


def is_ready(url: str, m: MediaModel) -> bool:
    try:
        with config.local_open(url + ready_path(m), timeout=3) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def say(text: str) -> None:
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def wait_ready(proc, url: str, m: MediaModel, log: Path, timeout: int = 900) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            tail = log.read_text(errors="ignore")[-3000:] if log.exists() else ""
            raise RuntimeError("The engine stopped while starting." + (f"\n  Last lines of {log}:\n" + tail[-800:]
                                                                      if tail else ""))
        if is_ready(url, m):
            return
        time.sleep(1)
    raise RuntimeError(f"The engine didn't become ready in time. Details: {log}")
