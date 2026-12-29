import hashlib
import json
import os
from pathlib import Path
import subprocess as sp

import zipfile

HOME = Path(os.getenv("SC_HOME", "/marimo/smallcap"))
DATA = HOME / "data/coco/v1"
REMOTE = "kltnbackup:KLTNRUNS/smallcap/"
BANK = REMOTE + "data/coco/v1"
SHA = sp.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=Path(__file__).parent).strip()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def rc(*args):
    sp.run(["rclone", *map(str, args)], check=True)


def upload(local, remote, *filters):
    rc("copy", local, remote, "--checksum", *filters)
    rc("check", local, remote, "--one-way", *filters)


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path("tools/inputs.json").read_bytes())
    print("Fetching and checking COCO inputs and models from Drive")
    rc("copy", BANK, DATA, "--exclude", "/patches/**", "--checksum", "--stats", "20s", "--stats-one-line", "--stats-log-level", "NOTICE")
    for name, expected in manifest.items():
        path = DATA / name
        if not path.is_file() and name.endswith("model.safetensors"):
            url = "https://huggingface.co/openai-community/gpt2-large/resolve/32b71b12589c2f8d625668d2335a01cac3249519/model.safetensors"
            sp.run(["curl","-fL","--retry","4","-o",str(path),url], check=True)
            if digest(path) == expected:
                upload(DATA, BANK, "--include", "/"+name)
        if not path.is_file() or digest(path) != expected:
            raise RuntimeError("Missing or corrupt input: "+name)
    with zipfile.ZipFile(DATA/"evaluation.zip") as archive:
        archive.extractall(DATA)
    print("Verified GPT-2 Large, CLIP, COCO annotations, retrieval and evaluation toolkit")


class Run:
    def __init__(self, name):
        self.path = HOME/"runs/coco"/name
        self.remote = REMOTE+"runs/coco/"+name
        self.path.mkdir(parents=True, exist_ok=True)
        rc("mkdir", self.remote)
        rc("copy", self.remote, self.path, "--exclude", "*.pt", "--checksum")
        for filename in ("config.json", "COMPLETE.json"):
            path = self.path/filename
            if path.exists() and json.loads(path.read_bytes())["sha"] != SHA:
                raise RuntimeError("Run ID already used with another commit")
        self.completed = (self.path/"COMPLETE.json").exists()
        self.state = {}
        commits = sorted(self.path.glob("epoch-??.json"))
        if commits and not self.completed:
            self.state = json.loads(commits[-1].read_bytes())
            if self.state["sha"] != SHA:
                raise RuntimeError("Resume using original SHA")
            for key in ("latest", "best"):
                filename, sha = self.state[key]
                path = self.path/filename
                if not path.exists() or digest(path) != sha:
                    rc("copyto", self.remote+"/"+filename, path, "--checksum")
                if digest(path) != sha:
                    raise RuntimeError("Checkpoint failed integrity check: "+filename)
            print("Verified resume epoch", self.state["epoch"])

    def metadata(self):
        upload(self.path, self.remote, "--exclude", "*.pt", "--exclude", "*.partial")

    def backup(self, state, previous):
        # A commit record is published only after all corresponding files pass verification.
        latest, best = state["latest"][0], state["best"][0]
        for name in (latest, best):
            if digest(self.path/name) != state["latest" if name==latest else "best"][1]:
                raise RuntimeError("Checkpoint changed during backup")
        upload(self.path, self.remote, "--include", latest, "--include", best)
        self.metadata()
        record = "epoch-%02d.json" % state["epoch"]
        write(self.path/record, state)
        upload(self.path, self.remote, "--include", record)
        for key in ("latest", "best"):
            if previous and previous[key][0] not in (latest, best):
                old = previous[key][0]
                if old not in ("resume-%02d.pt"%previous["epoch"], "best-%02d.pt"%previous["best_epoch"]):
                    raise ValueError("Unexpected checkpoint name")
                rc("deletefile", self.remote+"/"+old)
                (self.path/old).unlink(missing_ok=True)
        print("Drive checkpoint verified", state["epoch"])
