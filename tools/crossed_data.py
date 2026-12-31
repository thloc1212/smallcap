"""COCO training-only lexical counterfactuals for SmallCap."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations


@dataclass(frozen=True)
class Pair:
    # a and b are positions in SmallCap's feature bank, not COCO image IDs.
    a: int
    b: int
    prefix: tuple[int, ...]
    targets: tuple[int, int]
    frame: str


def words(text):
    return tuple(re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower()))


def train_refs(path):
    rows = json.loads(path.read_bytes())["images"]
    return {
        row["cocoid"]: [tuple(s["tokens"]) for s in row["sentences"]]
        for row in rows
        if row["split"] in ("train", "restval")
    }


def candidates(refs):
    """Two distinct images have a caption identical except for exactly one word."""
    votes = {i: Counter(w for c in caps for w in set(c)) for i, caps in refs.items()}
    df = Counter(w for row in votes.values() for w in row)
    # Most frames occur once. Keep just one tuple for these.
    first, repeated = {}, defaultdict(set)
    for i, caps in refs.items():
        for cap in caps:
            if len(cap) < 5:
                continue
            for j, w in enumerate(cap):
                if j < 2 or votes[i][w] < 2 or df[w] > 0.1 * len(refs):
                    continue
                key = cap[:j] + (None,) + cap[j + 1 :]
                item = (w, i)
                other = first.setdefault(key, item)
                if other != item:
                    repeated[key].update((other, item))
    del first
    for frame, items in repeated.items():
        for (w, i), (v, j) in combinations(sorted(items), 2):
            if i == j or w == v or w in votes[j] or v in votes[i]:
                continue
            yield frame, i, j, w, v, min(votes[i][w], votes[j][v])


def mine(refs, retrieval, index, tok):
    """Retain mutually exclusive retrieval evidence and exact next-BPE targets."""

    @lru_cache(None)
    def prompts(i):
        texts = retrieval[str(i)][:4]
        if len(texts) != 4:
            raise ValueError("Expected four retrieval captions")
        return tuple(map(words, texts))

    @lru_cache(None)
    def encode(text):
        return tuple(tok.encode(text, add_special_tokens=False))

    @lru_cache(None)
    def answer(left, w):
        prefix = encode(left)
        result = encode(left + " " + w)
        if len(prefix) >= 25 or result[:-1] != prefix or result[-1:] != encode(" " + w):
            return None
        return result[-1]

    seen = set()
    filters, frames, competitions = Counter(), Counter(), Counter()
    selected, examples, images, vocab = [], [], set(), set()
    signature = hashlib.sha256()
    strong = 0
    for frame, i, j, w, v, support in candidates(refs):
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        k = frame.index(None)
        left = " ".join(frame[:k])
        full = [words(" ".join(frame[:k] + (t,) + frame[k + 1 :])) for t in (w, v)]
        ra, rb = prompts(i), prompts(j)
        if any(seq in ra or seq in rb for seq in full):
            filters["exact_caption_in_retrieval"] += 1
            continue
        if any(w in s for s in rb) or any(v in s for s in ra):
            filters["rival_also_retrieved"] += 1
            continue
        if not any(w in s for s in ra) or not any(v in s for s in rb):
            filters["missing_own_word"] += 1
            continue
        tw, tv = answer(left, w), answer(left, v)
        if tw is None or tv is None or tw == tv:
            filters["not_one_distinct_next_token"] += 1
            continue
        template = " ".join(t if t is not None else "_" for t in frame)
        pair = Pair(index[i], index[j], encode(left), (tw, tv), template)
        selected.append(pair)
        signature.update(f"{i} {j} {pair!r}\n".encode())
        images.update((i, j))
        vocab.update((w, v))
        frames[template] += 1
        competitions[(w, v)] += 1
        strong += int(support >= 3)
        if support >= 3 and len(examples) < 16 and competitions[(w, v)] == 1:
            examples.append(
                {
                    "a": i,
                    "b": j,
                    "frame": template,
                    "targets": [w, v],
                    "min_votes": support,
                }
            )
    if not selected or len(seen) != sum(filters.values()) + len(selected):
        raise ValueError("Invalid counterfactual pool")
    report = {
        "train_images": len(refs),
        "captions": sum(map(len, refs.values())),
        "candidate_pairs": len(seen),
        "rejected": dict(filters),
        "pairs": len(selected),
        "min_three_votes": strong,
        "images": len(images),
        "frames": len(frames),
        "words": len(vocab),
        "frequent_frames": frames.most_common(5),
        "frequent_targets": competitions.most_common(5),
        "pairs_sha256": signature.hexdigest(),
        "examples": examples,
    }
    return selected, report
