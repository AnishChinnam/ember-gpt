"""Export plain little-endian float32 tensors for the browser worker."""

from infer import load
from pathlib import Path
import json


def export():
    layout = {}
    with Path("public/ember.bin").open("wb") as f:
        for name, w in load("chat").state_dict().items():
            layout[name] = [f.tell() // 4, w.numel()]
            f.write(w.numpy().astype("<f4").tobytes())
    Path("public/layout.json").write_text(json.dumps(layout))


if __name__ == "__main__":
    export()
