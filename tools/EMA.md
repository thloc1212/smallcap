# SmallCap 7M with a leave-one-caption-out EMA teacher

Run `bash tools/molab.sh all coco ema-7m-01` from the pinned checkout on a BF16 GPU. Supply the private environment file at `/marimo/KLTN_DRIVE_PRIVATE.env`. The launcher starts one detached worker and tails its output. Ctrl+C closes the viewer. Repeat the same block to reconnect or restore the last verified epoch. Only use one live session for this run.

## Why these two views?

A student will have its own image, the generated prefix and four retrieved captions at inference. The training data also contains other human descriptions of the same image. This experiment asks whether they help predict a separate caption at the token level and whether that advantage transfers to the student in free generation.

- Initialize both models from the released Yova/SmallCap7M. The student trains all 12 cross-attention bridges (7,094,016 parameters). CLIP patches and GPT-2 stay frozen. Initialize a separate, gradient-free teacher in eval mode. After each student AdamW step, update only teacher bridges with EMA momentum 0.999.
- On each train or restval caption, the student uses the standard top four retrieved captions. For the teacher, remove every exact copy of the target after COCO token normalization and sample four distinct remaining references deterministically. Both models receive the same image and causal prefix. An earlier occurrence of a word in another caption is allowed. No teacher prompt contains the complete target as a reference.
- 565,357 of 566,747 training captions have enough distinct descriptions. Keep all captions for ordinary CE. Use only CE when the four references are unavailable and at the EOS position.
- Use one forward per model and one backward on the student. The loss is CE plus 0.25 times KL(teacher || student) over the full vocabulary at selected positions. Apply KL only where the teacher assigns higher probability to the ground-truth training token, excluding positions where the student is correct at top one but the teacher is wrong. Normalize by all eligible positions. The gate uses the label **only for the training loss**. The validation audit reports every scored token before gating.
- The single fit uses four epochs of 2,952 steps at batch 192, 5% warmup and cosine decay from a peak 1e-5. A disposable gradient check verifies each objective before training. Restore weights, EMA, optimizer, LR schedule and RNG state on resume. The latest checkpoint includes EMA. The best checkpoint contains only student bridges.
- Select the student by normal generation CIDEr on all 5,000 Karpathy validation images. Run standard beam-3 test generation and all eight metrics on 5,000 images. Test predictions use the normal retrieval input only. Read prior saved SmallCap and contrast results if present. The separate validation intervention uses the same 1,040 pairs as the previous run.

## What to inspect

In `KLTNRUNS/smallcap/runs/coco/ema-7m-01/`, each `teacher-val-XX.json` evaluates one withheld caption per eligible validation image (4,993), at most 25 BPE tokens per caption, excluding EOS. Both models use eval mode. The ordinary student is the reference unless indicated. Positive top-one changes and negative NLL changes are favorable. Intervals use 3,000 paired image-level bootstrap samples.

| Entry | Comparison |
| --- | --- |
| other_references | EMA with four other descriptions vs ordinary student |
| ema_same_retrieval | EMA vs student using identical normal retrieval |
| student_other_references | Student with four other descriptions vs ordinary student |
| ema_vs_student_same_references | EMA vs student using identical extra descriptions |

The last row isolates the effect of weight averaging given identical privileged inputs. These are teacher-forced measurements. They cannot establish a gain in generation. Check `comparison.json` for the selected student's test metrics and paired CIDEr differences. `COMPLETE.json` marks completion. A separate matched CE-only run would be needed to isolate the causal effect of distillation from the effect of extra fine-tuning.

## Optional local audit

Run these from the checkout with the verified model directory, Karpathy annotations, retrieval, tokenizer and CLIP shard. The latter must have the original verified.json beside it. No training data is uploaded by either command.

```bash
python tools/ema_probe.py "$MODEL_DIR" "$COCO/dataset_coco.json" "$COCO/retrieval.json" "$COCO/gpt2" "$COCO/patches/val2017-000000.npz" audit.json
python tools/ema_check.py "$MODEL_DIR" "$COCO/dataset_coco.json" "$COCO/retrieval.json" "$COCO/gpt2" "$COCO/patches/val2017-000000.npz" check.json
```

The first compares the same released weights on real retrieval, other captions and wrong-image captions. The second uses eight small CPU updates on training images with a constant LR and compares the four views on a validation subset. It checks mechanics and discards its weights. Neither pilot enters the Molab run.
