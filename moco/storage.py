"""Where checkpoints live, so a Colab session can die without losing work.

Colab VMs are wiped when the session ends. Two ways to keep files:
  * Browser Colab: Google Drive is mounted at /content/drive -> used automatically.
  * VS Code + Colab extension: drive.mount() does not work there, so files are
    also uploaded to a *private* Hugging Face Hub repo (give hf_repo + token).
"""
import json
import os
from pathlib import Path

import torch


def default_root():
    if Path("/content/drive/MyDrive").exists():
        return Path("/content/drive/MyDrive/moco_stl10_runs")
    if Path("/content").exists():
        return Path("/content/moco_runs")
    return Path("./runs")


class RunStorage:
    def __init__(self, run_name, root=None, hf_repo=None, hf_token=None):
        self.run_name = run_name
        self.root = Path(root) if root else default_root()
        self.dir = self.root / run_name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hf_repo, self.api = hf_repo, None
        if hf_repo:
            from huggingface_hub import HfApi
            self.api = HfApi(token=hf_token or os.environ.get("HF_TOKEN"))
            self.api.create_repo(hf_repo, private=True, exist_ok=True)
        where = f"{self.dir}" + (f"  +  hf://{hf_repo}/{run_name}" if hf_repo else "")
        print(f"[storage] {where}")

    def path(self, name):
        return self.dir / name

    # ------------------------------------------------------------------ write
    def _upload(self, name):
        if self.api is not None:
            self.api.upload_file(path_or_fileobj=str(self.path(name)), repo_id=self.hf_repo,
                                 path_in_repo=f"{self.run_name}/{name}")

    def save(self, obj, name, upload=True):
        p = self.path(name)
        tmp = p.with_suffix(p.suffix + ".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, p)  # atomic: a crash never leaves a half-written checkpoint
        if upload:
            self._upload(name)

    def save_json(self, obj, name, upload=True):
        self.path(name).write_text(json.dumps(obj, indent=1))
        if upload:
            self._upload(name)

    def save_file(self, local_path, name, upload=True):
        """Copy any file (e.g. a figure) into the run folder."""
        data = Path(local_path).read_bytes()
        self.path(name).write_bytes(data)
        if upload:
            self._upload(name)

    # ------------------------------------------------------------------- read
    def exists(self, name):
        if self.path(name).exists():
            return True
        if self.api is not None:
            return self.api.file_exists(self.hf_repo, f"{self.run_name}/{name}")
        return False

    def fetch(self, name):
        """Make sure `name` is on local disk (download from HF if needed); return its path or None."""
        p = self.path(name)
        if p.exists():
            return p
        if self.api is not None and self.exists(name):
            from huggingface_hub import hf_hub_download
            hf_hub_download(self.hf_repo, f"{self.run_name}/{name}", local_dir=str(self.root),
                            token=self.api.token)
            return p
        return None

    def load(self, name, map_location="cpu"):
        p = self.fetch(name)
        return None if p is None else torch.load(p, map_location=map_location, weights_only=False)

    def pull_all(self, pattern="*"):
        """Download every file of this run (e.g. on your laptop, for the demo)."""
        if self.api is not None:
            from huggingface_hub import snapshot_download
            snapshot_download(self.hf_repo, allow_patterns=[f"{self.run_name}/{pattern}"],
                              local_dir=str(self.root), token=self.api.token)
        return sorted(self.dir.glob(pattern))
