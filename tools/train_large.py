"""Single-stage COCO reproduction, only 36 cross-attention modules learn."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

from storage import DATA, HOME, SHA, Run, digest, prepare, write

EPOCHS, BS, LR = 10, 64, 1e-4


def snapshot(path, state):
    tmp = path.with_suffix('.partial')
    torch.save(state,tmp)
    tmp.replace(path)
    return path.name, digest(path)


def restore(model, weights):
    params = model.trainable()
    if weights.keys()!=params.keys():
        raise ValueError("Unexpected trained layers")
    model.load_state_dict(weights,strict=False)


def train(run):
    from captions import corpus, batch, predict
    from model import Captioner
    from patches import load_visual
    from transformers import get_linear_schedule_with_warmup
    from jdk4py import JAVA_HOME
    os.environ['PATH'] = str(Path(JAVA_HOME)/"bin")+os.pathsep+os.environ['PATH']
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    root = run.path
    tok,index,prompts,ids,tokens,refs = corpus()
    model = Captioner.from_pretrained(DATA/"gpt2-large",local_files_only=True,
                                      attn_implementation="sdpa").attach().to(device)
    params = model.trainable()
    count = sum(p.numel() for p in params.values())
    if count!=47_266_560:
        raise ValueError(f"Expected 47M cross attention, found {count}")
    print(torch.cuda.get_device_name(), "trainable",count)
    config = dict(sha=SHA, epochs=EPOCHS, batch=BS, lr=LR, steps=math.ceil(len(ids)/BS),
                  seed=42, trainable=count, k=4, d=16, beams=3, vision="ViT-B/32",
                  retrieval="RN50x64", decoder="gpt2-large", precision="AMP FP16",
                  optimizer="AdamW linear decay", input_sha256=digest(Path("tools/inputs.json")))
    if (root/"config.json").exists() and json.loads((root/"config.json").read_bytes())!=config:
        raise ValueError("Incompatible run config")
    write(root/"config.json",config)
    (root/"dependencies.txt").write_bytes(sp.check_output([sys.executable,"-m","pip","freeze"]))
    run.metadata()
    visual = load_visual(index, device)
    opt = torch.optim.AdamW(params.values(),lr=LR,weight_decay=0.,fused=True)
    scheduler = get_linear_schedule_with_warmup(opt,0,config["steps"]*EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    state = run.state

    def evaluate(label, split):
        path = root/(label+"-predictions.json")
        result = root/(label+"-metrics.json")
        write(path,predict(model,tok,index,prompts,refs[split],visual))
        sp.run([sys.executable,"tools/score.py",str(path),str(result)]
               + (["--full"] if split=="test" else []),check=True)
        return json.loads(result.read_bytes())["scores_x100"]

    def loss(rows):
        with torch.autocast("cuda",dtype=torch.float16):
            return model.loss(*batch(rows,tok,prompts,ids,tokens,visual))

    model.train()
    rng = torch.cuda.get_rng_state()
    test = loss(range(BS))
    test.backward()
    if not torch.isfinite(test) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in params.values()):
        raise RuntimeError("Nonfinite smoke batch or disconnected weights")
    opt.zero_grad(set_to_none=True)
    torch.cuda.set_rng_state(rng)
    print("GPU forward + backward smoke passed, loss",test.item())
    if state:
        saved = torch.load(root/state["latest"][0],map_location="cpu",weights_only=True)
        restore(model,saved["weights"])
        opt.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["schedule"])
        scaler.load_state_dict(saved["scaler"])
        torch.cuda.set_rng_state(saved["cuda"])
        del saved
    future = None
    with ThreadPoolExecutor(1) as pool:
        for epoch in range(state.get("epoch",0)+1, EPOCHS+1):
            order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(42+epoch)).tolist()
            model.train()
            total = 0.
            start = time.monotonic()
            for step, pos in enumerate(range(0,len(order),BS),1):
                if future and future.done():
                    future.result()
                    future = None
                opt.zero_grad(set_to_none=True)
                value = loss(order[pos:pos+BS])
                scaler.scale(value).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params.values(),1.)
                scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale()>=scale:
                    scheduler.step()
                v = value.item()
                if not math.isfinite(v):
                    raise RuntimeError("Nonfinite loss")
                total += v
                if step==1 or step%100==0 or step==config["steps"]:
                    print(f"epoch {epoch}/10 step {step}/{config['steps']} loss {total/step:.4f} "
                          f"lr {scheduler.get_last_lr()[0]:.3g} elapsed {time.monotonic()-start:.0f}s")
            if future:
                future.result()
            metrics = evaluate(f"val-{epoch:02}","val")
            previous = state
            state = dict(previous,sha=SHA,epoch=epoch,loss=total/step,validation=metrics)
            weights = {n:p.detach().cpu() for n,p in params.items()}
            if metrics["CIDEr"] > previous.get("best_cider",-1):
                state.update(best=snapshot(root/f"best-{epoch:02}.pt",weights),
                             best_cider=metrics["CIDEr"],best_epoch=epoch)
            state["latest"] = snapshot(root/f"resume-{epoch:02}.pt",dict(
                weights=weights,optimizer=opt.state_dict(),schedule=scheduler.state_dict(),
                scaler=scaler.state_dict(),cuda=torch.cuda.get_rng_state()))
            print("Best validation CIDEr",state["best_cider"],"epoch",state["best_epoch"])
            save_log(run)
            future = pool.submit(run.backup,state,previous)
        if future:
            future.result()
    restore(model,torch.load(root/state["best"][0],map_location="cpu",weights_only=True))
    scores = evaluate("test","test")
    paper = {"BLEU-4":37.2,"METEOR":28.3,"CIDEr":121.8,"SPICE":21.5}
    summary = dict(sha=SHA,best_epoch=state["best_epoch"],best_cider=state["best_cider"],
                   test=scores,paper=paper,delta={k:round(scores[k]-v,4) for k,v in paper.items()})
    write(root/"comparison.json",summary)
    print(json.dumps(summary,indent=2))
    save_log(run)
    run.metadata()
    write(root/"COMPLETE.json",summary)
    run.metadata()
    print("Verified results", run.remote)


def save_log(run):
    shutil.copyfile(HOME/"logs/coco"/(run.path.name+".log"),run.path/"train.log")


if __name__=="__main__":
    run = Run(sys.argv[1])
    if run.completed:
        run.metadata()
        print("Already complete",run.remote,(run.path/"COMPLETE.json").read_text())
    else:
        import torch
        prepare()
        train(run)
