# SmallCap 7M with visual token decomposition

Run `bash tools/molab.sh all coco decompose-ft-7m-01` at the root of the pinned checkout.
The launcher detaches the worker and follows the log. Ctrl+C closes the viewer.
Repeat the same command to attach, resume from a verified epoch or read a completed run.
Use `bash tools/molab.sh tail coco decompose-ft-7m-01` for a strictly read-only viewer.
The older `decompose-7m-01` identifier still selects the four-epoch frozen-bridge control.
The joint fine-tuning run starts directly from the published checkpoint and needs no
output from that control.

## Question

Can learned group structure improve captioning while retaining local patch detail
that would be lost by pooling? Check both natural captions and cases where retrieval
disagrees with the image.

## Model

Start with Yova/SmallCap7M. Keep CLIP, GPT-2 and the cross-attention layer norms
frozen. Fine-tune all 12 existing cross-attention bridges with the new decomposer.
Only the bridge and decomposer switch to training mode during optimization.
The worker verifies the existing 25 COCO patch shards and reuses the original
top four RN50x64 captions. No prior experimental checkpoint is needed.
The decomposer runs once before the decoder. It adds 777,025 parameters to
7,094,016 trainable bridge parameters for a total of 7,871,041.

1. Project the 49 contextual CLIP ViT-B/32 patches to 192 dimensions. Preserve CLS separately.
2. Let A be the per-patch softmax over eight groups. Use normalized patch weights
   to compute group means S. For projected patches P, the residual D = P − A S
   preserves information lost by pooling in the projected space.
3. Apply four-head self-attention between group means. Map them back to patches
   with A, and transform local residuals in a separate path.
4. Match these features against distinct GPT-2 BPE embeddings from the four
   retrieved captions. Pool the matches with log-mean-exp over patches to estimate
   each BPE's reference mention rate. Use this estimate to weight local text
   feedback, with a null option for each patch.
5. Map region, detail and text features into a bounded residual on the 49 original
   patches. A zero-initialized output projection restores the exact image memory
   at step zero. The prompt, full vocabulary and beam search remain unchanged.

Slots have no predefined object labels. Their attention maps can reflect context
or position as well as object boundaries. The text feedback branch discards repeated
BPEs and word order. The original decoder still sees the full ordered prompt.

## Training and selection

Train on the 113,287 COCO Karpathy train and restval images with 566,747 captions.
Count each BPE once per training reference. Use the fraction of references
containing that BPE as soft supervision for retrieved BPEs. Weight binary
cross-entropy by log((1 + number of training images) / (1 + image document frequency)).
Low consensus may reflect omissions. It does not establish absence from the image.
No evaluation references, masks or object lexicons enter training.

The objective is full-vocabulary caption cross-entropy plus 0.15 times the
mention loss and 0.01 times the partition penalty. The penalty is one minus
the normalized mutual information between a patch index and its slot assignment
within each image. It discourages uniform or collapsed assignments.
Train both groups from the first step in one stage with AdamW, warmup 5%,
cosine decay, BF16, batch 192, six epochs and seed 42. Peak learning rates are
0.00001 for the pretrained bridge and 0.0001 for the new decomposer. The smoke
batch verifies a gradient for each group and preserves the dropout RNG state.

Select by validation CIDEr, then score the best checkpoint once on COCO test
with BLEU 1–4, METEOR, ROUGE-L, CIDEr and SPICE. Each best checkpoint contains
both `bridge.*` and `decomposer.*` weights. The latest resume state also includes
both optimizer groups, scheduler and RNG states. The next epoch may train while
the previous one uploads.

## Reading the outputs

- `comparison.json` contains new metrics and deltas against available archived
  scores from contrast-7m-01. Paired intervals resample test images only.
- `validation-partition.json` compares learned groups with a uniform assignment
  on the same best weights and one teacher-forced caption per validation image.
  Lower NLL is better. This is an inference intervention, not a separately trained baseline.
- `validation-slots.json` stores example 7 by 7 group maps, masses and BPE estimates.
- `validation-swaps.csv` and `validation-swaps.json` cover 1,040 matched image pairs.
  The order is AA, AB, BA, BB, with image first and retrieval source second.
  1100 tracks the image, 1010 tracks retrieval. These are lexical proxies.
  The JSON also reports mention rates by reference consensus and retrieval support.
- `COMPLETE.json` signals completion after results backup.

## Offline checks

Run `PYTHONPATH=tools python -m unittest test_decompose` in the project environment.
On Linux, run `python3 -m unittest discover -s tools -p test_local.py` for the
detached launcher and local rclone restore tests.
