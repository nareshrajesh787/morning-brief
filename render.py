"""Turn brief.txt into brief.mp3 with the Chatterbox-Turbo voice model (runs on CPU)."""
import re, subprocess
import numpy as np
import soundfile as sf
from huggingface_hub import snapshot_download
from chatterbox.tts_turbo import ChatterboxTurboTTS

path = snapshot_download("ResembleAI/chatterbox-turbo", token=False,
                         allow_patterns=["*.safetensors", "*.json", "*.txt", "*.pt", "*.model"])
model = ChatterboxTurboTTS.from_local(path, "cpu")

def chunks(paragraph, limit=240):
    """Group whole sentences into pieces the model can read well."""
    buf = ""
    for s in re.split(r"(?<=[.!?])\s+", paragraph.strip()):
        if buf and len(buf) + len(s) + 1 > limit:
            yield buf
            buf = s
        else:
            buf = f"{buf} {s}".strip()
    if buf:
        yield buf

text = open("brief.txt", encoding="utf-8").read().replace("S&P", "S and P")
paragraphs = [p for p in text.split("\n\n") if p.strip()]
out, sr = [], model.sr
for i, p in enumerate(paragraphs, 1):
    for piece in chunks(p):
        out.append(model.generate(piece).squeeze(0).cpu().numpy())
        out.append(np.zeros(int(sr * 0.15), dtype=np.float32))
    out.append(np.zeros(int(sr * 0.45), dtype=np.float32))
    print(f"paragraph {i}/{len(paragraphs)} done", flush=True)

sf.write("brief.wav", np.concatenate(out), sr)
subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", "brief.wav",
                "-af", "loudnorm=I=-16:TP=-1.5", "-ar", "44100", "-ac", "1",
                "-b:a", "96k", "brief.mp3"], check=True)
