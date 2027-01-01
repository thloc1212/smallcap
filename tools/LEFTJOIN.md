# SmallCap Visual Left Join on COCO

Run `bash tools/molab.sh all coco leftjoin-7m-01` from the pinned checkout on a BF16 CUDA GPU. The target machine is a 96 GB RTX PRO 6000. The launcher expects the private environment file in /marimo. It detaches the worker and tails its log. Ctrl+C closes the viewer. Paste the same launcher from the same commit to reattach or resume. For a read-only viewer use `bash tools/molab.sh tail coco leftjoin-7m-01`.

## One optimization stage

Start from the released Yova/SmallCap7M captioner and verified `contrast-7m-01/best-03.pt` weights. Initialize the new modules randomly. A single AdamW step updates every group together for 4 epochs over the 566,747 Karpathy train and restval captions. Batch size is 192, with 5% warmup and cosine decay. The 25 cached COCO feature shards provide the image inputs. Keep CLIP, GPT-2 language layers and the embedding table frozen.

| Trainable group | Weights | Peak LR |
| --- | ---: | ---: |
| 12 shared visual cross-attention layers | 7,094,016 | 3e-6 |
| Contrast | 368,640 | 1e-5 |
| Visual proposals | 294,912 | 1e-4 |
| Source matching and transfer | 295,299 | 1e-4 |

## Where the evidence comes from

* Resolve each retrieved sentence to a train image by its normalized Karpathy text. Ambiguous texts retain their normal language context but contribute no patch correspondence. Use only other captions of the source image, excluding every sentence in the top seven, for a per-BPE support feature. The audited cache contains 486,550 unique links and 6,598 ambiguous positions.
* For each retrieved BPE, encode the following zero to two tokens within the same caption. Attend to its source patches. Compute soft matches between 49 source patches and 49 query patches with a learned null score in both directions. The transfer head sees reciprocal match mass, null mass, word-to-patch similarities and auxiliary source support. Average matching occurrences for each proposed token.
* Run a second causal pass through the shared bridges using the image, a fixed prompt and the caption prefix. This branch sees no retrieved text. Its local attention adapter proposes four tokens independently of the original top eight. Mix the two normalized predictions per token on their deduplicated union, retain the remaining retrieval logits and renormalize the vocabulary. Unmatched tokens use the learned query-only gate. Recompute the short query prefix in current beam order before each pruning step.
* The null score and the gate are soft. A zero mention count in human references does not establish visual absence. The model can still borrow incorrect words.

## Fixed teacher measurements

Before the first update, use the frozen released SmallCap model to measure word utility once. The model has no optimizer at this point. Cache the detached measurements in `teacher.json` and verify the pair signature on restore. Reuse the released weights for the student after measurement. There is no separate teacher training schedule or EMA update.

The original crossed mining algorithm gives 9,933 train pairs with exact common prefixes and distinct target words. Select a direction per pair and keep full single-BPE cues with resolvable sources, excluding either query as a donor. This gives 9,225 trials with the audited inputs. For the same retrieval and prefix on each of two images, measure the log probability of its correct next token with and without access to the retrieval cue as an attention key. Keep token positions fixed. The resulting two effects are decoder utility proxies.

One loss combines caption CE, 0.15 times query-only CE and 0.08 times the paired transfer loss. The last term ranks the matched evidence by the teacher effect difference and fits the signed utility of the combined evidence and query compatibility. Each epoch shuffles and distributes all trials over its regular caption batches. Teacher inputs and labels are absent from generation.

## Results and recovery

Check the four gradient norms and the beam smoke test before epoch 1. The progress line reports non-EOS top-eight and union coverage. Validation uses fast scores on all 5,000 images. Keep the best validation CIDEr weights and latest full optimizer checkpoint. Drive backups run in a separate thread with verification. A lost session can resume at the last backed-up epoch.

The selected checkpoint produces all eight standard test scores once, 1,040 validation retrieval swaps, and a fixed-prefix control on 5,000 validation images rotating only the source patches while preserving text and votes. Read `comparison.json`, `validation-control.json`, `validation-swaps.csv` and `teacher.json` under `KLTNRUNS/smallcap/runs/coco/leftjoin-7m-01`. The comparison uses saved baseline and Contrast scores. The shuffle control measures sensitivity to source identity. Use the natural test scores to assess caption quality.

Offline checks use `PYTHONPATH=tools python3 -m unittest discover -s tools -p 'test_*.py'` with the project dependencies, PyTorch and rclone on Linux.
