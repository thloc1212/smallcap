# SmallCap Base • COCO Karpathy

For [one-stage fine-tuning with an EMA teacher](EMA.md), use
`bash tools/molab.sh all coco ema-7m-01`. Only the teacher receives
four other references during training. Inference uses the student alone.

For [one-stage fine-tuning with crossed retrieval prompts](CROSSED.md), use
`bash tools/molab.sh all coco crossed-7m-01`. The released bridge learns
from caption CE and paired word choices under swapped retrieval prompts.

For joint training from fresh bridge and contrast weights, run
`bash tools/molab.sh all coco joint-7m-01`. Use the same command to reattach
or resume the last verified epoch. A viewer alone can be started with
`bash tools/molab.sh tail coco joint-7m-01`.

The joint worker keeps pretrained GPT-2 Base and the cached CLIP features
fixed. It updates the 7,094,016 cross-attention parameters and 368,640
contrast parameters together for 10 epochs with batch 128. The peak learning
rates are 0.0001 and 0.0003 respectively. Each batch uses the current decoder
to propose eight alternatives and a full-vocabulary loss. The target still
trains the bridge if it falls outside those eight. The worker selects the
best joint weights by validation CIDEr and evaluates them on COCO test.

For this run, the validation swaps compare the joint bridge with its contrast
head disabled and enabled. The test comparisons use stored metrics and
per-image CIDEr from contrast-7m-01. The worker reads those results after
testing. It never initializes from the earlier run or the released bridge.

For [training only the contrast head on frozen SmallCap](CONTRAST.md), use
`bash tools/molab.sh all coco contrast-7m-01`.

For the [validation-only 7M diagnostics](PROBE.md), use `bash tools/molab.sh all coco probe-7m-01`.
This separate worker loads the released weights and does no training.

Run from the pinned source root with a CUDA PyTorch environment, a private
Drive config in /marimo/KLTN_DRIVE_PRIVATE.env and about 40 GB free scratch
for the first run. Use bash tools/molab.sh all coco base-7m-01 for launch,
reattachment or recovery. Use bash tools/molab.sh tail coco base-7m-01 for
viewing only. Ctrl+C exits the viewer. Ending a GPU session ends the worker.

## Reproduction details

- [Paper, Table 1](https://arxiv.org/pdf/2209.15323) and upstream commit
  19cc4f4e5972c70fde16c8857b14c96e5492cb30. Target B4 37.0, METEOR 27.9,
  CIDEr 119.7 and SPICE 21.3. Scores below or above those are possible.
- The stock attention_size argument uses Base widths. Here each of 12 GPT-2
  Base blocks has 12 cross-attention heads of width 16, Q from 768 and
  K/V directly from CLIP width 768. Only those projections and their biases
  train (7,094,016). The fixed new LayerNorm matches upstream freezing.
- Pretrained openai-community/gpt2 pinned by SHA-256 in tools/inputs.json,
  OpenAI CLIP ViT-B/32. AMP FP16, batch 64 on one GPU, AdamW 1e-4, linear
  decay, gradient clipping 1, seed 42, ten epochs.
- Karpathy dataset_coco.json (train + restval) with 566747 captions. COCO
  2017 train and val archives from the COCO S3 bucket cover all 123287 IDs.
  Cached half precision [50,768] tokens before pooling, stored in verified shards.
  RN50x64 retrieval top 7 from [RobustCap](https://github.com/lyan62/RobustCap)
  file 1Eb5T5vHat1FeWKJ9FNCN8seSp0MHH913, first four in the original template.
  Checked all IDs and that each neighbor text has a source in another train image.
  No retrieval encoder inference required. Inputs pinned in inputs.json.
- Same GPT-2 prompt/target boundary and aligned labels as src/utils.py,
  dynamic padding, 25 generated tokens max, 3 beams and length penalty 0.
  Validation uses 5000 images each epoch. The best validation CIDEr determines
  the checkpoint for full test scoring on 5000 images. Uses repository reference
  files and the COCO scoring toolkit from the verified evaluation archive.
- The Drive folder KLTNRUNS/smallcap/runs/coco/base-7m-01 contains adapter
  weights for best validation, latest optimizer, schedule, scaler, CUDA RNG
  and adapter weights for recovery, predictions, log and comparison.json.
  Restore the same frozen GPT-2 Base before loading an adapter. Only verified
  epochs are committed. A partial epoch may need repeating.
- Local Linux checks with rclone available run via python3 tools/test_local.py.
  The launcher and evaluation helpers are adapted from the IFCap Molab workflow.
