"""Load unmodified ImageNet weights, then replace the last linear layer."""
from pathlib import Path
import hashlib, json
from urllib.request import urlretrieve
import timm
import torch
import torchvision
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8-sig"))

def build(key):
    name, url, expected = CFG["models"][key]
    path = ROOT / "weights" / url.split("/")[-1]
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".part")
        urlretrieve(url, tmp)
        if not hashlib.sha256(tmp.read_bytes()).hexdigest().startswith(expected):
            raise ValueError(f"Bad download: {url}")
        tmp.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if not digest.startswith(expected):
        raise ValueError(f"Invalid digest: {path}")
    if key == "v4":
        model = timm.create_model(name, pretrained=False)
        model.load_state_dict(load_file(str(path)), strict=True)
        model.reset_classifier(2)
    else:
        model = torchvision.models.get_model(name, weights=None)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, 2)
    return model, digest
