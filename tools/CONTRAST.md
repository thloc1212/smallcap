# SmallCap 7M with visual evidence for competing tokens

From the pinned repository use `bash tools/molab.sh all coco contrast-7m-01`.
Use `bash tools/molab.sh tail coco contrast-7m-01` for viewing only.
The worker is detached. Ctrl+C closes the viewer. A new session resumes after
the last verified epoch and rebuilds the local proposal cache if needed.

## One-stage experiment

- The [published 7M model](https://huggingface.co/Yova/SmallCap7M/tree/fd635f4025a5ccb638ed1e1b540c3671557b9a16)
  stays frozen, including GPT-2, CLIP and the original cross-attention.
  The single new head has five bias-free 768 by 96 projections, 368,640 weights.
- Input is the existing Karpathy COCO split, 113,287 training images,
  566,747 captions, the original four retrieved captions and 49 CLIP patches
  plus CLS. The worker verifies the 25 existing Drive shards. Use a 96 GB CUDA
  device with native BF16 and roughly 15 GB or more of scratch space.
- For each train prefix the frozen model proposes eight next GPT-2 BPE tokens.
  Each hypothesis combines its token embedding with a summary of up to two
  following BPE tokens at matching positions in the retrieved text.
  No span crosses a caption boundary. No reference continuation is used
  to form a candidate. Only the ground-truth prefix is visible in training.
- The difference between each alternative and the current leader is modulated
  by the last decoder state. Both signs of the query attend over 49 patches.
  The average of the two attention distributions pools evidence. Its signed
  dot product with the query gives a correction bounded to ±2 logit units.
  Identical hypotheses produce zero. Swapping hypotheses reverses the score.
- If the reference next token is in the shortlist, learn conditional
  cross-entropy plus a squared correction penalty. Otherwise skip this position.
  For the additional pair loss, at least two captions for this image must
  contain the reference token, and none may contain the rival token. The rival
  is the highest ranked incorrect proposal. Compare its margin with the
  margin under a different image, keeping the proposals, prefix and retrieval
  fixed. A caption contributes at most one vote per BPE type. This is weak
  supervision and can include grammatical tokens and EOS. A rolled negative
  is ignored when its image ID equals the positive image ID.
- All patches, proposals and embeddings come from frozen components.
  Mining is a forward pass with no optimizer steps. Its CUDA cache is temporary.
  Training uses AdamW, batch 256, four epochs, peak LR 0.0003, cosine decay and
  5% warmup. The controlled CPU pilot uses smaller batches and fewer images.
- During free generation the head adjusts each live beam before pruning,
  conserving the probability mass of the top eight tokens. All other logits
  are unchanged. The decoder can produce a caption outside the original three
  final beams. It cannot directly promote a token outside the current eight.

## Evaluation

The untouched released model and the best trained head use the same cached
features, four neighbors and beam settings. Checkpoint selection uses only
validation CIDEr. Each epoch saves captions, quick scores and a resume record.
Only the latest recovery checkpoint and best trained weights are retained.
The best trained head may underperform the unmodified baseline.

- `comparison.json` reports fixed baseline and trained head scores on COCO
  test with BLEU 1–4, METEOR, ROUGE-L, CIDEr and SPICE.
- `mining.json` counts covered, uncovered and consensus positions.
- `val-token-control.json` uses one held-out caption per validation image to
  compare fixed-prefix token accuracy and conditional NLL with true versus
  shuffled patches supplied only to the new head. `val-changes.json` contains
  example token changes and attention maps. These statistics do not measure
  free generation.
- `validation-swaps.csv` and `validation-swaps.json` use the matched retrieval
  pairs described in [PROBE.md](PROBE.md). No evaluator labels enter the head.
  In AB the target image receives distractor retrieval. In BA the distractor
  receives target retrieval. High AB and low BA indicate robustness.
- `COMPLETE.json` is published after Drive verification. Incomplete evaluation
  can reuse its predictions on resume. Validation results are bound to a
  digest of the trained weights.
