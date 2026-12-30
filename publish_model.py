"""Build a dedicated model folder. Remote publication requires an explicit destination."""

from pathlib import Path
from infer import load
from safetensors.torch import save_file
import argparse, shutil, tempfile

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--publish", metavar="USER/REPO")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("base", "chat"):
            save_file(load(name).state_dict(), root / (name + ".safetensors"))
        for file in ["model.py", "results.json", "ablation.json"]:
            shutil.copy(file, root)
        shutil.copy("MODEL_CARD.md", root / "README.md")
        if args.publish:
            from huggingface_hub import HfApi

            api = HfApi()
            api.create_repo(
                repo_id=args.publish, repo_type="model", private=False, exist_ok=False
            )
            print(api.upload_folder(repo_id=args.publish, folder_path=tmp))
        else:
            shutil.make_archive("ember-weights", "zip", tmp)
