# Panobench

Generating coherent visual environments from language is a fundamental challenge in spatial intelligence. In a 360° panorama, the viewer chooses where to look. Each view must be convincing on its own, and all views must fit together as a single scene that is faithful to the description.

**Panobench** provides a common framework for measuring progress in text-to-panorama generation. We evaluate models under a shared protocol and use [controlled experiments](https://arxiv.org/pdf/2612.26631#page=23) to assess the reliability of the metrics themselves.

## Evaluation protocol

An equirectangular projection (ERP) preserves the entire scene but stretches regions near the poles. Its left and right edges meet on the sphere. We use the full ERP for global image–text alignment, fine-grained visual question answering, and seam continuity. For local visual assessment, we extract perspective views using the same camera directions and fields of view across models.

| Dimension | Metric | Input | Prompt set |
| --- | --- | --- | --- |
| Global image–text alignment | Qwen-T-ERP ↑ | Full ERP | General Scene, Style |
| Fine-grained visual QA | VQA ↑ | Full ERP | Fine-grained QA |
| Target-style adherence | Style Control ↑, compliance rate ↑ | Horizon4 | Style |
| Visual quality | Q-ReAlign-Lite ↑, Q-Align ↑ | Random20 | Dedicated Quality and Aesthetics |
| Aesthetics | HPSv3++ ↑ | Horizon8 | Dedicated Quality and Aesthetics |
| Seam continuity | G1 Cyclic-DS ↓, G2 RGB-L1 ↓ | ERP seam | General Scene, Style |
| Cross-seed diversity | DINOv2 distance ↑, Panorama IS ↑ | Random20 | Short |
| Real-world distribution | Horizon8-FID ↓ | Horizon8 | Real-world Reference |

↑ and ↓ indicate whether higher or lower values are preferred. For diversity, ↑ indicates greater variation across seeds. Q-Align and RGB-L1 are auxiliary measures.

## Installation

Run the commands from the Panova repository root with Python 3.10 or newer.

```bash
python -m pip install ./panobench
```

The base package uses NumPy and Pillow. It can prepare jobs, check images, measure seam continuity, grade QA answers and generate reports on CPU. For metrics that require model weights, follow the [model setup guide](RUNTIMES.md). From a checkout, you can also use `python -m panobench` in place of `panobench`.

## Evaluating a model

### Prepare the generation jobs

Use the same [prompts](prompts/) and random seeds for every model. Export one job per prompt and seed, then reuse the generated panoramas across metrics.

```bash
panobench jobs --out outputs/jobs.jsonl
```

Each job contains `prompt_id`, `prompt` and `seed`. For example, `general_scene_0001` identifies the first line of [general_scene.jsonl](prompts/general_scene.jsonl). Most sets use seeds 42, 123, 2024 and 3407. Real-world Reference and Fine-grained QA use only seed 42. Style Control reuses the seed 42 image from Style.

To run a single task, use `--task` when exporting jobs and checking images. For example, `--task style` selects the 311 images needed for Style Control, while `--split style` selects all 1,244 Style images.

### Generate panoramas

For the [Panova experiment](../README.md#4k-inference-recommended), use the Panova inference environment with native 4096 × 2048 output, 50 Euler steps and CFG 4.0.

```bash
bash scripts/infer_panova.sh --jobs outputs/jobs.jsonl --out outputs/panova --resolution 4k
```

For another model, pass each job's prompt and seed to your generator. Save one upright 2:1 RGB panorama per job at the model's native resolution, preferably as a lossless PNG. Use one resolution per run. The default directory layout matches Panova inference.

```text
images/
  general_scene_0001/
    seed_42.png
    seed_123.png
    seed_2024.png
    seed_3407.png
  style_0001/
    seed_42.png
    ...
```

<details>
<summary>Use an existing image collection with a different directory layout</summary>

Pass `--manifest generations.jsonl` in place of `--images`. Each line maps a prompt and seed to an image path relative to the manifest. You can pass multiple manifests after `--manifest` for a sharded run.

```json
{"prompt_id":"general_scene_0001","seed":42,"image_path":"samples/first.png"}
```

An optional `prompt` must match the original caption exactly. A legacy ID can be resolved by that caption. Duplicate prompt–seed pairs, unknown prompts and mixed model IDs are rejected.

Quality and aesthetics use the original panorama. Each 90° viewport is projected at one quarter of the panorama width per side, then resized to 576 × 576 for scoring. If `image_path` points to a resized copy, set `native_image_path` to the original file.

</details>

### Score the panoramas

Use a separate results directory for each model and generation configuration. Keep the same paths when switching environments.

```bash
images=outputs/panova
run=outputs/results/panova
panobench check --images "$images"
```

Run each task in its [metric environment](RUNTIMES.md). Each `score` command updates `report.md` and `summary.json` in the results directory.

```bash
panobench score alignment --images "$images" --out "$run"              # Qwen-T-ERP
panobench score style     --images "$images" --out "$run"              # Style Control
panobench score realign   --images "$images" --out "$run"              # Q-ReAlign-Lite
panobench score qalign    --images "$images" --out "$run"              # Q-Align
panobench score hps       --images "$images" --out "$run"              # HPSv3++
panobench score seam      --images "$images" --out "$run" --workers 4  # Cyclic-DS and RGB-L1
panobench score dino      --images "$images" --out "$run"              # DINOv2 distance
panobench score is        --images "$images" --out "$run"              # Panorama IS
```

Horizon8-FID requires [reference panoramas](#matterport3d-references). VQA requires [reviewed answers](#fine-grained-qa).

```bash
panobench score fid --images "$images" --references "$M3D_DIR" --out "$run"
panobench score qa  --images "$images" --answers outputs/qa/reviewed.jsonl --out "$run"
```

<details>
<summary>Optional check on a small sample</summary>

Use `--limit N` to select the first N prompts from each requested set. This example checks the image layout and seam scorer with one General Scene prompt and one Style prompt, each with four seeds. Keep the sample in a separate directory.

```bash
panobench jobs --task seam --limit 1 --out outputs/smoke.jsonl
bash scripts/infer_panova.sh --jobs outputs/smoke.jsonl --out outputs/smoke --resolution 4k
panobench check --task seam --limit 1 --images outputs/smoke
panobench score seam --limit 1 --images outputs/smoke --out outputs/smoke-report
```

Inspect `outputs/smoke-report/seam/results.jsonl` for the individual scores. The overall seam score remains empty until all 784 prompts have been evaluated.

</details>

### Matterport3D references

Use your own authorized copy of the Matterport3D test panoramas. [matterport3d.txt](data/matterport3d.txt) lists all 1,092 original filenames in prompt order. Set `M3D_DIR` to the directory holding those full ERP files. Each row corresponds to the same row of [real_world_reference.jsonl](prompts/real_world_reference.jsonl). Crops and masked images change the reference distribution.

### Fine-grained QA

The [question bank](data/questions.jsonl) contains 200 scene and object questions (A2), 215 attribute and count questions (A3) and 128 relation questions (A4). The included answer key is for local grading. Only the numbered questions, options, answering instructions and a 2048 × 1024 panorama go to the judge.

1. **Plan** the requests. This reads local files and reports the number of uncached batches.
2. **Collect** responses through a compatible Chat Completions endpoint if desired. Set `PANOBENCH_QA_URL` to the full endpoint and `PANOBENCH_QA_KEY` in the environment. The second command sends images to that service and may incur charges. A fresh full run uses 461 requests. The budget is checked before any request.
3. **Review** a copy of the answers. Keep the original responses for auditing and record any corrections. Grade the reviewed file with `score qa` above.

```bash
panobench judge --images "$images" --model "$JUDGE_MODEL" --out outputs/qa
panobench judge --images "$images" --model "$JUDGE_MODEL" --out outputs/qa --max-calls 461
cp outputs/qa/answers.jsonl outputs/qa/reviewed.jsonl
```

You can also supply answers from an offline judge. Each JSONL record needs `question_id`, `choice`, a nonempty visual `reason`, `model` and `image_sha256` (the native generated file). The reported experiments used `gpt-6.1-sol` with human review. Record the judge and review procedure when comparing results.

## Reading results

| File under the run directory | Contents |
| --- | --- |
| `report.md` | Metric table, prompt coverage, style groups and QA breakdown |
| `summary.json` | Estimates, 95% intervals, coverage and optional paired differences |
| `<task>/results.jsonl` | Prompt-level records with seed scores, view scores or question outcomes |
| `<task>/run.json` | Input scope, evaluator settings, package versions and digests |
| `<task>/cache/` | Cached scores and features for resuming a run |

To resume an interrupted run, repeat the same `score` command. The report lists missing inputs and invalid scores separately. Scores remain `null` for incomplete sets. Fully evaluated sets still appear in the report.

Rebuild a report from saved scores or compare two runs on the same prompts.

```bash
panobench report --out outputs/results/panova
panobench report --out outputs/results/panova --against outputs/results/baseline
```

## Development

[protocol.py](protocol.py) defines tasks and seeds. [projection.py](projection.py) and [the CUDA sampler](_cuda.py) implement the shared cameras. [metrics/](metrics/) contains model adapters and numerical reductions. [evaluate.py](evaluate.py) owns execution and resume logic. [report.py](report.py) reads saved evidence without loading model weights.

```bash
python -m pip install './panobench[test]'
python -m pytest panobench/tests -q
```

See the [Panova citation](../README.md#-citation) when reporting Panobench results. Third-party models, code and reference data remain subject to their respective licenses.
