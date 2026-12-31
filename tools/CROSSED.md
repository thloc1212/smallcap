# SmallCap 7M with crossed retrieval prompts

Run `bash tools/molab.sh all coco crossed-7m-01` from the pinned checkout on a
96 GB BF16 GPU. Upload the private env file to /marimo first. Ctrl+C closes
the viewer. Paste the same command to reconnect or restore the last verified
epoch. For a viewer only use `bash tools/molab.sh tail coco crossed-7m-01`.
Closing the entire compute session stops the worker.

## Question

Can the model keep choosing the visually supported word when the retrieved
captions favor a competing word? The published SmallCap 7M and the saved
contrast model both followed retrieval on 135 of 1,040 selected validation
pairs. Their failures overlapped on 105 pairs. These counts use an object
mention proxy and do not estimate the failure rate over all COCO images.

## Training set

The worker verifies the existing 25 CLIP shards, released [SmallCap
7M](https://huggingface.co/Yova/SmallCap7M/tree/fd635f4025a5ccb638ed1e1b540c3671557b9a16),
Karpathy annotations, tokenizer and retrieval files. It mines only train
and restval. The regular caption objective uses all 566,747 training
captions for 113,287 images.

1. Match two captions of at least five words that differ at exactly one
   position after at least two shared words. Each target occurs in at least
   two references for its own image, in none for the other image and in at
   most 10% of training images. Keep the first eligible frame per unordered
   image pair. This gives 38,404 candidates.
2. Drop 117 pairs where a retrieved caption matches either entire sentence,
   3,034 where a rival word is retrieved, and 12,075 lacking support for
   either side's own word. Only the first four retrieved captions are used.
3. Require distinct single GPT-2 tokens at the same prefix within the first
   25 BPE positions. This excludes another 13,245 pairs. The resulting 9,933
   pairs cover 5,807 images and 1,790 frames. The hash and examples are in
   mining.json. These are weak labels. Synonyms and unmentioned visible
   objects can still create ambiguous pairs.

## One stage

Start from the released 12 cross-attention layers and train all 7,094,016
of their parameters. Keep GPT-2 and the cached CLIP features frozen.
The two captions supply the labels directly. There is no EMA teacher,
pseudo-caption decoder, shortlist or additional inference component.

For a prefix such as “a dog that is laying down on a”, image A has the
target “bed” and image B has “couch”. The reference continuation is withheld.
Run the same prefix through the same model four times in one batch.

| Image | Retrieval | Desired word |
| --- | --- | --- |
| A | A | bed |
| A | B | bed |
| B | A | couch |
| B | B | couch |

For each row, m is the logit of the desired word minus the rival logit.
For each image, compute log(mean(exp(softplus(-m)))) across its two retrieval
prompts. Average over images. The worse prompt receives a larger gradient.
Dropout is disabled for these four passes while gradients stay enabled.
Ordinary caption loss retains bridge dropout and covers the full vocabulary.

Each update uses caption CE + 0.03 times the crossed loss. Use 192 captions
and two pairs per step for 2,952 steps per epoch, four epochs, AdamW with
peak LR 1e-5, 5% warmup and cosine decay. Sample 5,904 distinct pairs per
epoch with weight 1/sqrt(max(frame count, word pair count)). The seed depends
on epoch. The training log shows binary preference rates for natural and
swapped prompts, plus the fractions of pairs consistently following the image
or the prompt. These training rates differ from the free-generation probe.

## Evaluation and recovery

The worker runs a gradient check for each loss and saves best and latest
weights separately. AdamW, schedule and RNG states are restored for resume.
Checkpoint verification runs in the background during the next epoch.
The best trained epoch by validation CIDEr is used for the full test
evaluation on 5,000 images with original beam-3 generation.

Read comparison.json for BLEU 1–4, METEOR, ROUGE-L, CIDEr and SPICE, plus
deltas and paired CIDEr intervals when the stored contrast-7m-01 files are
available. Old runs are read only. Validation uses the same 1,040 image pairs
as before. A bit indicates whether the target was mentioned in AA, AB, BA,
BB order. Track 1010 (retrieval), 1100 (image), 0000 (no mention), and
transitions. The previous.both_follow_prompt entry isolates the overlap of
the two prior models. Report natural caption quality alongside changes on
this selected diagnostic subset. A matched CE-only fine-tuning control would
be required to isolate the causal effect of the added loss.
