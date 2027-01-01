"""Make training-only reference prompts with one complete sentence withheld."""

import random
from array import array
from collections import Counter
from pathlib import Path

from ema_probe import prompt_text


def leave_out(key, captions):
    # Deduplicate before withholding so duplicate references never leak through.
    unique = list(dict.fromkeys(captions))
    random.Random(42000 + key).shuffle(unique)
    for text in captions:
        refs = [c for c in unique if c != text][:4]
        yield refs if len(refs) == 4 else None


def build_views(images, index, ids, tok, chunk=4096):
    """Return row-indexed prompts. No answer tokens are concatenated to these."""
    template = Path("src/template.txt").read_text().strip() + " "
    prompts = [None] * len(ids)
    pending = []
    count = 0
    sizes = Counter()

    def flush():
        if not pending:
            return
        seqs = tok([v for _, v in pending], add_special_tokens=False)["input_ids"]
        for (row, _), seq in zip(pending, seqs, strict=True):
            prompts[row] = array("H", seq)
        pending.clear()

    for r in images:
        if r["split"] not in ("train", "restval"):
            continue
        key = r["cocoid"]
        group = [" ".join(s["tokens"]) for s in r["sentences"]]
        sizes[len(set(group))] += 1
        for refs in leave_out(key, group):
            if ids[count] != index[key]:
                raise ValueError("Reference order differs from student data")
            if refs is not None:
                pending.append((count, prompt_text(template, refs)))
            count += 1
            if len(pending) >= chunk:
                flush()
    flush()
    if count != len(ids):
        raise ValueError("Incorrect caption count")
    with_teacher = sum(p is not None for p in prompts)
    return prompts, {
        "captions": count,
        "with_teacher": with_teacher,
        "only_ce": count - with_teacher,
        "images_by_unique_captions": {str(k): v for k, v in sorted(sizes.items())},
    }
