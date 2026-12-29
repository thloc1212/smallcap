# SmallCap 7M validation diagnostics

From the pinned molab branch, place the private env in /marimo as usual, select CUDA and run
`bash tools/molab.sh all coco probe-7m-01`. For a viewer only, run
`bash tools/molab.sh tail coco probe-7m-01`. Ctrl+C exits the viewer. A new session can
restore complete verified chunks under the same commit and run ID. A partial chunk may repeat.
The worker is inference-only. No personal training checkpoint is read, created or changed.

## Inputs

- [Released 7M weights](https://huggingface.co/Yova/SmallCap7M/tree/fd635f4025a5ccb638ed1e1b540c3671557b9a16)
  from the [upstream README](https://github.com/RitaRamo/smallcap#pretrained-model).
  Strict state loading remaps Conv1D matrices. Frozen CLIP ViT-B/32, GPT-2 Base,
  7,094,016 cross-attention parameters. The release can differ from a locally trained run.
- COCO Karpathy validation only. The 5,000 IDs and references come from the included
  captions_valKarpathy.json. Four original RN50x64 neighbors use the retrieval file
  described in [MOLAB.md](MOLAB.md). Prompt construction matches src/utils.py.
- Shared Drive inputs under smallcap/data/probe7/v1 are pinned by probe_inputs.json.
  The tokenizer and evaluator come from smallcap/data/coco/v1 and inputs.json.
  Only the selected files are copied. No full training feature download is needed.
- To rebuild the pack offline with Pillow, NumPy and pycocotools, run
  `python tools/probe_data.py out annotations_trainval2017.zip synonyms.txt retrieval.json train2017 val2017`
  from the repo root. Use [COCO 2017 instance masks and images](https://cocodataset.org/#download)
  and [the CHAIR synonyms](https://github.com/LisaAnne/Hallucination/blob/master/data/synonyms.txt).
  The encoder sees the bicubic resize to 224 on the short side followed by a 224 × 224
  center crop. Nearest-neighbor mask resizing uses identical crop offsets.
  Pixel counts for multiple instances are summed per patch and capped at 1,024.
  The local report includes reference text and thumbnail copies. Keep it in private storage.

## Reading the report

A target is an image and COCO category with a visible mask and at least three reference
captions naming it. The lexical proxy uses COCO categories, CHAIR synonyms and simple
plural forms. It can miss paraphrases or confuse senses. It is not the official CHAIR
metric. Missing annotations do not prove absence. Reference captions and masks are
only used for selecting cases and analyzing predictions.

1. **Beam selection**. Generate three sequences with upstream decoding settings.
   beams.csv records top-1 and the other two candidates, reference captions and retrieval.
   CIDEr uses the same full validation document frequencies for each candidate rank.
   The oracle chooses the highest per-image CIDEr using references. The gap is an upper
   bound among those three candidates and cannot be used as deployment performance.
   The natural_retrieval groups count how many of the four prompts mention each target.
   This association may also reflect object salience.
2. **Patch interventions**. For each target with a possible control, mask the 32 × 32
   cell containing the most target pixels, or a non-target cell matched first by radius,
   then by other-object coverage. Replace normalized pixels with zero before recomputing
   CLIP, including CLS. A second test takes the largest-overlap cells until they cover
   at least 60% of the category pixels and matches the number of distinct control cells.
   Skip cases with insufficient controls. Control cells may contain other objects.
   patches.csv and regions.csv include the generated captions. excess_drop is the extra
   percentage of original mentions removed by the target mask vs control. Small denotes
   largest original instance area below 5% of the source frame. Peak overlap counts
   any target pixel in the highest attention cell. Uniform means a random cell in the grid.
3. **Retrieval conflicts**. Each matched pair shares a salient anchor with retrieval
   support. A has a target mentioned in at least two retrieved captions. B lacks a target
   label, reference or retrieval mention. Each image is used at most once. conflicts.csv
   records AA, AB, BA, BB with the image first and the retrieval source second.
   The image contrast averages AA minus BA and AB minus BB. The retrieval contrast
   averages AA minus AB and BA minus BB. Each outcome is a binary mention. Replacing the
   entire prompt is a stress test and cannot isolate a single word or estimate the
   frequency of natural errors. Seed 42, 2,000 paired bootstrap draws by image or pair.
4. **Attention**. The HTML viewer embeds a subset of validation examples. Select a token
   for its mean cross-attention over 12 heads and 12 layers at the preceding prediction
   position. CLS is separate. Ten preselected examples include independently regenerated
   captions after masking each of the 49 cells. Differences can reflect context, occlusion
   artifacts or a beam change. Attention alone does not establish causality.
   The compressed beam files retain token maps for every validation image.

The run directory contains summary.json, CSV files, attention.html, compressed chunks,
config.json and a log. COMPLETE.json is published after the final Drive check.
