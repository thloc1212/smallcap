"""Extract unpooled OpenAI CLIP ViT-B/32 patch tokens directly from COCO ZIPs."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import shutil
import time
import subprocess as sp
import zipfile
import numpy as np
from PIL import Image, ImageFile
import torch
from storage import BANK, DATA, digest, rc, upload, write

ImageFile.LOAD_TRUNCATED_IMAGES = True
CACHE = DATA / "patches"
REMOTE = BANK + "/patches"
SIZES = {"val2017": 5000, "train2017": 118287}
CHUNK = 5000


@torch.no_grad()
def patches(model, pixels):
    # Equivalent to CLIPVisionModel.last_hidden_state (before pooling and ln_post).
    x = model.conv1(pixels.to(model.conv1.weight))
    x = x.flatten(2).transpose(1, 2)
    cls = model.class_embedding.to(x).expand(len(x), 1, -1)
    x = torch.cat([cls, x], dim=1) + model.positional_embedding.to(x)
    x = model.ln_pre(x)
    return model.transformer(x.transpose(0, 1)).transpose(0, 1)


def fetch_archive(split):
    file = CACHE / (split+".zip")
    if not file.exists():
        stored = sum(p.stat().st_size for p in CACHE.glob(split+"*.npz"))
        partial = file.with_suffix(".part")
        if partial.exists():
            stored += partial.stat().st_size
        if shutil.disk_usage(CACHE).free + stored < (29 if split=="train2017" else 2)*10**9:
            raise RuntimeError("Need up to 30 GB free scratch for COCO ZIP and cache")
        print("Downloading official COCO", split, "archive")
        worker = sp.Popen(["curl", "-fLsS", "--retry", "5", "-C", "-", "-o", str(partial),
                "https://s3.amazonaws.com/images.cocodataset.org/zips/"+file.name])
        while worker.poll() is None:
            if partial.exists():
                print(f"{split}: {partial.stat().st_size / 1e9:.2f} GB downloaded")
            time.sleep(10)
        if worker.returncode:
            raise RuntimeError(f"COCO download failed with curl {worker.returncode}")
        if not zipfile.is_zipfile(partial):
            partial.unlink()
            raise ValueError("Invalid COCO zip")
        partial.replace(file)
    return file


def extract(archive, names, encoder, transform, path):
    def process(name):
        with Image.open(io.BytesIO(archive.read(name))) as im:
            return transform(im.convert("RGB"))
    arrays = []
    with ThreadPoolExecutor(4) as workers:
        for start in range(0, len(names), 128):
            pixels = torch.stack(list(workers.map(process,names[start:start+128])))
            arrays.append(patches(encoder, pixels).half().cpu().numpy())
    ids = [int(Path(name).stem) for name in names]
    np.savez(path, ids=np.array(ids), features=np.concatenate(arrays))
    return digest(path)


def load_visual(index, device):
    CACHE.mkdir(parents=True, exist_ok=True)
    rc("mkdir", REMOTE)
    rc("copy", REMOTE, CACHE, "--include", "verified.json", "--checksum")
    marker = CACHE/"verified.json"
    local = json.loads(marker.read_bytes()) if marker.exists() else {}
    done = sp.check_output(["rclone","lsf",REMOTE,"--files-only"],text=True).splitlines()
    if 'verified.json' not in done:
        local = {}
    if any(n not in done for n in local):
        raise RuntimeError("Verified feature missing from Drive")
    if local:
        print("Restoring", len(local), "verified feature shards")
        rc("copy", REMOTE, CACHE, "--include", "*.npz", "--checksum")
    table = torch.empty(len(index), 50, 768, device=device, dtype=torch.float16)
    seen = set()
    encoder = None
    for split,count in SIZES.items():
        archive = None
        try:
            for i in range(0,count,CHUNK):
                name = f"{split}-{i:06}.npz"
                path = CACHE/name
                if name not in local:
                    if encoder is None:
                        import clip
                        net, transform = clip.load(str(DATA/"ViT-B-32.pt"), device=device, jit=False)
                        encoder = net.visual.eval()
                        del net
                    if archive is None:
                        archive = zipfile.ZipFile(fetch_archive(split))
                        names = [n for n in archive.namelist() if n.endswith(".jpg")]
                        if len(names)!=count:
                            raise ValueError("Incomplete COCO archive")
                    print("Extracting",name)
                    sha = extract(archive,names[i:i+CHUNK],encoder,transform,path)
                    upload(CACHE,REMOTE,"--include",name)
                    local[name] = sha
                    write(marker,local)
                    upload(CACHE,REMOTE,"--include",marker.name)
                if digest(path)!=local[name]:
                    raise ValueError("Invalid shard "+name)
                with np.load(path) as chunk:
                    ids = chunk["ids"].tolist()
                    x = chunk["features"]
                    if x.shape!=(min(CHUNK,count-i),50,768) or not np.isfinite(x).all():
                        raise ValueError("Incorrect patch features")
                    table[[index[id_] for id_ in ids]] = torch.from_numpy(x).to(device)
                    seen.update(ids)
                print("COCO patch features ready",len(seen),"/",len(index))
        finally:
            if archive:
                archive.close()
        (CACHE/(split+".zip")).unlink(missing_ok=True)
    if seen!=set(index):
        raise ValueError("Karpathy split and COCO image IDs disagree")
    return table
