# Model setup

Run commands from the Panova repository root. Use the same image paths and report directory across environments. The [base installation](README.md#installation) supports all commands except learned image scoring.

## Choose an environment

The reference setup uses Linux, Python 3.10, PyTorch 2.5.1 and torchvision 0.20.1 with CUDA 12.1. Install each row in a separate environment. Model implementations depend on different versions of Transformers. The Panova generator can stay in its own environment.

| Tasks | Installation | Transformers | Additional code |
| --- | --- | --- | --- |
| `dino`, `is`, `fid` | `python -m pip install './panobench[features]'` | 4.46.3 | pytorch-fid 0.3.0 included |
| `alignment` | `python -m pip install './panobench[alignment]'` | 4.57.6 | Official Qwen embedding wrapper from the snapshot |
| `realign` | `python -m pip install './panobench[realign]'` | 5.3.0 | fla-core 0.4.1 included |
| `qalign` | `python -m pip install './panobench[qalign]'` | 4.46.3 | [PyIQA](#q-align) |
| `hps` | `python -m pip install './panobench[hps]'` | 4.57.0 | [HPSv3++](#hpsv3) |
| `style` | `python -m pip install ./panobench` | 5.8.1 | [Qwen-Image-Bench](#style-control) |

For example, create an environment for the three feature-based tasks.

```bash
python3.10 -m venv .venv/features
source .venv/features/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install './panobench[features]'
CUDA_VISIBLE_DEVICES=0 panobench score dino --images outputs/panova --out outputs/results/panova
```

Select one visible GPU per process with `CUDA_VISIBLE_DEVICES`. The default device is `cuda:0`. The three feature-based tasks also accept `--device cpu`, which uses the NumPy projection path and is much slower. CUDA projection uses Triton and retains the fixed camera maps in GPU memory. The reference alignment batches contain eight panoramas. Style Control uses a 27B BF16 judge and needs a large GPU.

## Additional code

### Q-Align

Install the PyIQA implementation at the evaluated revision after installing the `qalign` extra. Its general-purpose dependency list requests a newer Transformers version for other metrics. The extra provides the dependencies used by this adapter.

```bash
python -m pip install --no-deps 'git+https://github.com/chaofengc/IQA-PyTorch.git@09796cfe80b0f963a1f857f8d02d65eb9811b55a'
panobench score qalign --images outputs/panova --out outputs/results/panova
```

### HPSv3++

The `hps` extra pins the reference environment. Some package indexes flag the pinned Transformers 4.57.0 release as yanked. The evaluator reads the Stage 2 configuration from the upstream checkout.

```bash
git clone https://github.com/PlantPotatoOnMoon/HPSv3-PlusPlus.git .venv/HPSv3-PlusPlus
git -C .venv/HPSv3-PlusPlus checkout 9fb1034ecbbe12978ea6feac5aab82d5d00748f2
PYTHONPATH="$PWD/.venv/HPSv3-PlusPlus" panobench score hps \
  --images outputs/panova --out outputs/results/panova
```

### Style Control

Use the official prompt template, checklist, output parser and ms-swift backend. Install PyTorch and torchvision first, as in the feature environment example.

```bash
git clone https://github.com/QwenLM/Qwen-Image-Bench.git .venv/Qwen-Image-Bench
git -C .venv/Qwen-Image-Bench checkout 8ab1fb47df2fba7b0cb046770a87f6323b98ecfc
python -m pip install -r .venv/Qwen-Image-Bench/requirements.txt
PYTHONPATH="$PWD/.venv/Qwen-Image-Bench" panobench score style \
  --images outputs/panova --out outputs/results/panova
```

## Model files

The first invocation downloads the selected model to the Hugging Face or PyTorch cache. [models.json](data/models.json) records the model revisions and file checksums. For offline evaluation, populate the caches first and set `HF_HUB_OFFLINE=1`. Each override below points to an unpacked snapshot directory.

| Variable | Snapshot |
| --- | --- |
| `PANOBENCH_DINO` | [facebook/dinov2-base](https://huggingface.co/facebook/dinov2-base) |
| `PANOBENCH_ALIGNMENT` | [Qwen/Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B), including `scripts/qwen3_vl_embedding.py` |
| `PANOBENCH_STYLE` | [Qwen/Qwen-Image-Bench](https://huggingface.co/Qwen/Qwen-Image-Bench) |
| `PANOBENCH_REALIGN` | [q-future/Q-ReAlign-Lite-4B](https://huggingface.co/q-future/Q-ReAlign-Lite-4B) |
| `PANOBENCH_QALIGN` | [q-future/one-align](https://huggingface.co/q-future/one-align) |
| `PANOBENCH_HPS_BASE` | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| `PANOBENCH_HPS` | [Junjun2333/HPSv3-PlusPlus](https://huggingface.co/Junjun2333/HPSv3-PlusPlus), containing `hpsv3++.pth` |

Panorama IS uses `inception_v3_google-0cc3c7bd.pth` and Horizon8-FID uses `pt_inception-2015-12-05-6726825d.pth`. Both live under `$TORCH_HOME/hub/checkpoints/` or the default PyTorch cache. Checkpoint verification reads large files at startup. Report the hardware and software versions alongside scores, as reduced-precision model outputs can vary across runtimes.
