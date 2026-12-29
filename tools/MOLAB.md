# SmallCap Large • COCO Karpathy

Run from the pinned source root with a CUDA PyTorch environment, a private
Drive config in /marimo/KLTN_DRIVE_PRIVATE.env and about 40 GB free scratch
for the first run. Use bash tools/molab.sh all coco large-47m-01 for launch,
reattachment or recovery. Use bash tools/molab.sh tail coco large-47m-01 for
viewing only. Ctrl+C exits the viewer. Ending a GPU session ends the worker.

## Reproduction details

- [Paper, Table 1 and E.1](https://arxiv.org/pdf/2209.15323) and upstream commit
  19cc4f4e5972c70fde16c8857b14c96e5492cb30. Target B4 37.2, METEOR 28.3,
  CIDEr 121.8 and SPICE 21.5. Scores below or above those are possible.
- The stock attention_size argument uses Base widths. Here each of 36 GPT-2
  Large blocks has 20 cross-attention heads of width 16, Q from 1280 and
  K/V directly from CLIP width 768. Only those projections and their biases
  train (47,266,560). The fixed new LayerNorm matches upstream freezing.
- Pretrained openai-community/gpt2-large revision 32b71b12589c2f8d625668d2335a01cac3249519,
  OpenAI CLIP ViT-B/32. AMP FP16, batch 64 on one GPU, AdamW 1e-4, linear
  decay, gradient clipping 1, seed 42, ten epochs. The paper uses accumulation
  for Large. Here the full effective batch fits in one step on the 96 GB target.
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
- The Drive folder KLTNRUNS/smallcap/runs/coco/large-47m-01 contains adapter
  weights for best validation, latest optimizer, schedule, scaler, CUDA RNG
  and adapter weights for recovery, predictions, log and comparison.json.
  Restore the same frozen GPT-2 Large before loading an adapter. Only verified
  epochs are committed. A partial epoch may need repeating.
- Local Linux checks with rclone available run via python3 tools/test_local.py.
  The launcher and evaluation helpers are adapted from the IFCap Molab workflow.
