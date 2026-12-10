# knnfd-flux2

kNN-FD: post-train **FLUX.2 [klein] 4B** into a one-step text-to-image generator with a
*local* Fréchet loss. Instead of one FD over the whole feature distribution (FD-loss),
FD is computed between small k-nearest-neighbour clusters of student and reference
features around shared anchors, plus a density ("mass") term.

**Status: research prototype.** The loss code is unit-tested on CPU and the training loop
is smoke-tested with fake models. The FLUX path has **not been run on a GPU yet** — expect
to fix small things on first launch.

## Layout

```
configs/klein4b_bs64.yaml   every knob; batch 64 = 16 prompts x 4 samples
knnfd/losses.py             knn_fd, mass term, prompt-level term, GlobalFD (FD-loss)
knnfd/encoders.py           frozen encoders (SigLIP2, MAE, DINOv2) + registry
knnfd/flux.py               one-step student forward, teacher sampling, LoRA
scripts/build_reference.py  teacher samples -> cached features (no images stored)
scripts/train.py            training loop (gradient caching over micro-batches)
scripts/eval_diversity.py   intra-prompt diversity, student vs teacher (DINOv2)
tests/                      CPU tests: python tests/test_losses.py; python tests/smoke_train.py
```

## Run

```bash
pip install -r requirements.txt
# data/prompts.txt: one prompt per line
python scripts/build_reference.py configs/klein4b_bs64.yaml
python scripts/train.py configs/klein4b_bs64.yaml
python scripts/eval_diversity.py configs/klein4b_bs64.yaml runs/klein4b_knnfd/student_003000.pt
```

Any config key can be overridden on the command line: `key.sub=value`.

## Method in one screen

Per step (`scripts/train.py`):

1. Sample 16 prompts x 4 noises, generate with one Euler step (`x0 = noise - v(noise, t=1)`), decode, encode.
2. Search space `z = [normalize(SigLIP image) ; lambda * normalize(SigLIP text)]`.
3. Anchors = live student samples + random reference samples. For each anchor take its
   k nearest neighbours in the student population (queue + live batch) and in the reference.
4. Loss =
   - `knn`: FD between the two clusters, in every encoder (optionally PCA-projected);
   - `mass` (off by default): soft count of student vs reference points inside the reference k-NN ball.
     In conditional T2I the prompt, not the generator, fixes how much mass each region gets, so this
     term mostly measures sampling noise; it mattered only in unconditional toy runs;
   - `prompt_level`: per-prompt mean + total variance against the teacher's samples of the same prompt;
   - `global_fd` (off by default): the FD-loss baseline term.
5. Gradient caching: the loss is computed on features of the full batch without graph,
   then its feature-gradients are pushed through the generator in micro-batches.

## Ablations

| What | Override |
|---|---|
| FD-loss baseline | `loss.knn=false loss.mass=false loss.prompt_level=false loss.global_fd=true` |
| add the mass term | `loss.mass=true` |
| no prompt-level term | `loss.prompt_level=false` |
| W1 instead of FD in clusters | `loss.metric=w1` |
| student / reference anchors only | `loss.ref_anchors=false` / `loss.student_anchors=false` |
| ignore prompts in the search | `text_weight=0` |
| PCA-project features before the local FD | `loss.proj_dim=32` |

## Handoff: what to adapt

The config in `configs/klein4b_bs64.yaml` is a **starting point, not a tuned setting**.
None of its values has been validated on FLUX; whoever picks this up is expected to adjust it.

Things most likely to need changing, in order:

| What | Where | Why it may change |
|---|---|---|
| batch layout, `micro_batch`, `queue_size` | config | depends on GPU memory; keep `queue_size` near 50-100 steps of samples |
| `loss.k`, `loss.n_anchor`, `loss.proj_dim` | config | tied to queue size and feature dimension (`k` <= ~1% of the queue) |
| `lr`, `steps`, `lora_rank` | config | untuned; FD-loss style post-training usually wants 1e-6 to 1e-5 |
| `text_weight` | config | trades prompt-locality against sample count in each cluster |
| reference set (`ref.*`, `data/prompts.txt`) | config + your data | prompts are not shipped; teacher steps / real images are your choice |
| encoders | `knnfd/encoders.py` (`ENCODERS` registry) | add or swap encoders in ~10 lines; `search_encoder` needs a `.text()` method |
| student forward | `knnfd/flux.py::one_step` | only place that assumes FLUX.2 klein; swap for another model here |
| loss terms | `knnfd/losses.py` | pure functions on feature tensors, no model code |

Rules that keep it easy to change:

- every experiment setting is a config key; override with `key.sub=value`, do not edit scripts for sweeps;
- after touching `knnfd/losses.py` or `scripts/train.py`, run `python tests/test_losses.py` and
  `python tests/smoke_train.py` (CPU, under a minute, no model download);
- the run directory stores the resolved `config.json` next to checkpoints.

## Known limits

- With batch 64 and a 4k queue only a few live samples fall in each cluster, so the
  gradient is sparse; in small-scale tests a drifting loss beat kNN-FD for this reason.
- Encoders see 224px inputs; fine detail at 512px+ is not supervised.
- The reference is the 4-step teacher (no CFG), so the student inherits its distribution.
