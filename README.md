# TrustMimic

Capped world-model policy gradients for humanoid motion tracking, on the Unitree G1 (29 and 23 dof).

Paper: [arXiv:2611.27648](https://arxiv.org/abs/2611.27648)

TrustMimic builds on [SuperMimic](https://github.com/XZDang13/supermimic), which trains a tracker by backpropagating
imagined returns through a learned world model. A few imagined rollouts carry most of that gradient. Neither a second
rollout from the same state nor the simulator backs them: the part of a rollout's gradient that holds up levels off at
a few times the batch median of the gradient norm. TrustMimic changes three things in SuperMimic's training loop:

1. **A cap on each rollout's gradient.** The norm of each rollout's action gradient is capped at 10 times the batch
   median. With the cap, the horizon is 64 steps on 1,024 rollouts, and the policy learning rate is doubled.
2. **Starts drawn by gradient norm.** Imagination starts are drawn in proportion to a table of the gradient norm by the
   critic's value, and each rollout is weighted by the inverse. The expected gradient stays the same, and the cap
   removes less.
3. **Resets ranked by the models.** Every 2,000 iterations, every bin of the motion library is ranked by its imagined
   return, and 40% of the resets go to the lowest 5%.

An average of the policy's weights is kept for evaluation only.

## Results

BONES-SEED retargeted to the 29-dof G1 was split by motion. The test set has 11,828 clips of 353 motions that no actor
performed in training. Three seeds per method, 25,000 iterations, on an RTX 6000 Ada.

| | SuperMimic | TrustMimic |
|---|---|---|
| Normalized test return | 0.948 | **0.960** |
| Lowest 1% of test clips | 0.64 | **0.75** |
| Clips failing throughout | 14–19 | **3–7** |
| Hours to SuperMimic's final return | 2.5–2.6 | **1.2–1.3** |

On LAFAN1 (Unitree's 29-dof retarget, trained and evaluated on the same 40 clips), TrustMimic reaches 0.872 against
SuperMimic's 0.840.

These are the runs made with `TAG=v2` (see [Reproducing the experiments](#reproducing-the-experiments)), whose network
inputs and velocity reward follow the authors' released SuperMimic code.

The 15,000-iteration ablation (`python runs/full/compare.py --iterations 15000`), three seeds per arm:

- The cap gives most of the mean.
- The model-ranked resets give the tail.
- The start draw adds little at this scale; what it adds is mostly early in training.
- Doubling SuperMimic's learning rate alone gives about a seventh of the gain and leaves its failing clips about where
  they were.

## Setup

TrustMimic runs on a patched copy of SuperMimic at commit `ed8f2d4`, which has to come first on the Python path.

```bash
git clone https://github.com/XZDang13/supermimic ../supermimic
git clone https://github.com/XZDang13/RLAlg ../RLAlg
pip install -r requirements.txt
pip install -e ../RLAlg --no-deps && pip install -e ../supermimic --no-deps && pip install -e . --no-deps
git -C ../supermimic archive ed8f2d4 | tar -x -C runs/sampler/code
patch -d runs/sampler/code -p1 < runs/sampler/supermimic.patch
ln -s ../../../../supermimic/data runs/sampler/code/data
export PYTHONPATH=runs/sampler/code
pytest tests
```

`requirements.txt` pins the versions the results were made with (Python 3.12, CUDA 13). The full 29-dof library
needs a GPU with 32 GB; the method alone peaks at 23 GB.

## Data

The motion libraries are not distributed here. BONES-SEED and LAFAN1 come under their own licenses.

- **BONES-SEED.** Retarget it to the G1 with [retargeter](https://github.com/XZDang13/retargeter), without the clips on
  stairs, ladders or chairs. Then split it by motion into training and test libraries with `scripts/split_library.py`.
- **LAFAN1.** Unitree's retarget (`lvhaidong/LAFAN1_Retargeting_Dataset` on Hugging Face, revision `ce15729`) is
  resampled to 50 Hz by `scripts/pack_lafan.py`.

Both scripts write into `data/motions/`.

## Training and evaluation

Train the method on a robot's training library, then benchmark a checkpoint on every clip of its test library:

```bash
python scripts/train.py --robot g1_29dof --motions data/motions/bones_seed_train_29dof.npz --num-envs 4096 \
    --horizon 64 --imagine-batch 1024 --rollout-grad clip --rollout-clip 10 --start-pool 8 --policy-lr-scale 2 \
    --sampler-min-frames-left 50 --hard-refresh 2000 --hard-fraction 0.05 --hard-batch 32768 \
    --policy-ema 1000 --policy-ema-start 5000 --iterations 25000 --log-dir runs/qs
python scripts/benchmark.py runs/qs/model_25000_ema1000.pt --motions data/motions/bones_seed_test_29dof.npz \
    --out runs/qs/test_25000.pt
```

`--resume <checkpoint>` continues a run. Checkpoints are in SuperMimic's policy format, so its evaluation and viewer
scripts load them.

## Reproducing the experiments

Every arm of the comparisons is a set of letters, defined in `runs/arms.sh`:

| arm | what it is |
|---|---|
| `base` | SuperMimic |
| `qs` | TrustMimic |
| `xs` | without the start draw |
| `q` | without the model-ranked resets |
| `s` | the resets alone |
| `d` | SuperMimic at twice the learning rate |
| `hs` | TrustMimic's horizon, batch and learning rate without the cap |

The paper's results are the runs made with `TAG=v2`, which puts them in `runs/full/<dof>[_<set>]_v2`. The tag only
names the directory: the patch in `runs/sampler/` now always gives the inputs of the released SuperMimic code, and
`TAG=v2` keeps these runs apart from earlier ones, in which the policy also saw the reference root's position
relative to the robot and the critic the previous action.

```bash
TAG=v2 ./runs/full/run.sh qs 0                                      # train and benchmark one run -> runs/full/29dof_v2/qs
TAG=v2 ITERATIONS=15000 ./runs/full/run.sh xs 1                     # an ablation run
TAG=v2 ROBOT=g1_23dof ./runs/full/run.sh qs                         # the 23-dof robot
TAG=v2 SET=lafan ITERATIONS=15000 ./runs/full/run.sh qs             # LAFAN1
python runs/full/compare.py --tag v2                                # tables, paired differences with intervals, speed
python runs/full/compare.py --tag v2 --iterations 15000             # the ablation
python runs/full/compare.py --tag v2 --robot 23dof                  # the 23-dof robot
python runs/full/compare.py --tag v2 --set lafan --iterations 15000 # LAFAN1
```

A queue item can set these variables for itself, before a slash: `./runs/full/queue.sh TAG=v2/qs:1 SET=lafan,TAG=v2/base:0:15000`.

To train on rented GPUs and benchmark at home, use the scripts in `runs/full/`:

- `pack.sh` bundles the code and data.
- `launch.sh` queues runs.
- `follow.sh` fetches checkpoints and benchmarks them.
- `stop_when_fetched.sh` and `watchdog.sh` manage RunPod pods.

The earlier experiments on a 15% subset of the 23-dof library are in `runs/combo/`.

## Layout

| path | contents |
|---|---|
| `trustmimic/trainer.py` | `TrustMimicCfg`, `TrustMimicTrainer`: SuperMimic's trainer with the cap, the start draw and its table |
| `scripts/` | training (`train.py`), the benchmark (`benchmark.py`) and data preparation (`split_library.py`, `pack_lafan.py`, `train_subset.py`, `eval_subset.py`) |
| `runs/arms.sh`, `runs/full/`, `runs/combo/` | the experiments: arms, run and queue scripts, comparisons |
| `runs/sampler/supermimic.patch` | the reset sampler, the policy averages, and the network inputs and velocity reward of the authors' SuperMimic code, as a patch to SuperMimic `ed8f2d4` |
| `tests/` | unit tests of the cap and the start draw |

## License

The code is released under the [MIT License](LICENSE). The motion data the experiments use (BONES-SEED, LAFAN1)
is not distributed here and keeps its own licenses.
