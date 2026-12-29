import json
from pathlib import Path
from collections import defaultdict
from transformers import GPT2TokenizerFast
import torch
from storage import DATA


def corpus(directory=DATA):
    tok = GPT2TokenizerFast.from_pretrained(directory/"gpt2-large", local_files_only=True)
    tok.eos_token, tok.pad_token = ".", "!"
    template = Path("src/template.txt").read_text().strip()+" "
    retrieval = json.loads((directory/"retrieval.json").read_bytes())
    images = json.loads((directory/"dataset_coco.json").read_bytes())["images"]
    index, texts, prompts, ids = {}, [], [], []
    subsets = {"val": [], "test": []}
    for row in images:
        key = row["cocoid"]
        idx = len(index)
        index[key] = idx
        caps = retrieval[str(key)]
        if len(caps)!=7:
            raise ValueError("Incomplete retrieval")
        prompts.append(template.replace("||","\n\n".join(caps[:4])+"."))
        if row["split"] in subsets:
            subsets[row["split"]].append(key)
        elif row["split"] in ("train","restval"):
            for sentence in row["sentences"]:
                ids.append(idx)
                texts.append(" ".join(sentence["tokens"]))
    del images, retrieval
    if len(index)!=123287 or len(set(ids))!=113287:
        raise ValueError("Unexpected COCO split")
    def encode(texts):
        result = []
        for i in range(0,len(texts),4096):
            result.extend(tok(texts[i:i+4096], add_special_tokens=False)["input_ids"])
        return result
    prompts = encode(prompts)
    tokens = encode(texts)
    refs = {}
    for split, keys in subsets.items():
        data = json.loads(Path(f"coco-caption/annotations/captions_{split}Karpathy.json").read_bytes())
        gt = defaultdict(list)
        for ann in data["annotations"]:
            gt[int(ann["image_id"])].append(ann["caption"])
        if set(gt)!=set(keys) or len(gt)!=5000:
            raise ValueError("Incorrect COCO "+split+" reference IDs")
        refs[split] = gt
    print("COCO",len(ids),"training captions, val/test 5000 each, retrieval k=4")
    return tok,index,prompts,ids,tokens,refs


def batch(rows, tok, prompts, ids, tokens, visual):
    indexes = [ids[i] for i in rows]
    pairs = [(prompts[j], tokens[i][:25]) for i,j in zip(rows,indexes)]
    size = max(len(p)+len(t) for p,t in pairs)
    x,y = [],[]
    for p,t in pairs:
        pad = size-len(p)-len(t)
        x.append(p+t+[tok.pad_token_id]*pad)
        y.append([-100]*(len(p)-1)+t+[tok.eos_token_id]+[-100]*pad)
    return torch.tensor(x,device=visual.device),torch.tensor(y,device=visual.device),visual[indexes]


@torch.inference_mode()
def predict(model,tok,index,prompts,refs,visual):
    model.eval()
    keys = sorted(refs,key=lambda key:len(prompts[index[key]]))
    rows = []
    for start in range(0,len(keys),32):
        group = keys[start:start+32]
        indexes = [index[key] for key in group]
        lengths = [len(prompts[i]) for i in indexes]
        size = max(lengths)
        x = torch.tensor([[tok.pad_token_id]*(size-len(prompts[i]))+prompts[i] for i in indexes],
                         device=visual.device)
        mask = torch.arange(size,device=x.device)[None,:] >= size-torch.tensor(lengths,device=x.device)[:,None]
        with torch.autocast("cuda",dtype=torch.float16,enabled=visual.is_cuda):
            output = model.caption(x,mask.long(),visual[indexes],tok.eos_token_id,tok.pad_token_id)
        for key,pred in zip(group,tok.batch_decode(output.cpu())):
            pred = pred.replace(tok.pad_token,"").removesuffix(tok.eos_token)
            rows.append({"image_name":str(key),"prediction":pred,"captions":refs[key]})
        if start%800==0:
            print("Beam=3 decoded",len(rows),"/",len(keys))
    return rows
