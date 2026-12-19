# Grouped RMSNorm review

The latest CPU run covers `grouped_rmsnorm` at `255c68a` with the local Hugging Face export fix, against EleutherAI main at `f75b29d`. Earlier GPU runs cover training, resume and both exporters. All logit differences below are maximum absolute differences in FP32. [Tested revisions](runs/unit-nlEf5Ess/revisions.txt) · [Tested patch](runs/unit-nlEf5Ess/working-tree.patch)

## Remaining errors (NOT TO BE FIXED - IDK WHY CODEX IS SO DUMB AT TIMES)

1. **Grouped RMSNorm raises on an empty batch or sequence.** Calling `RMSNorm(12, num_groups=3)` directly with shape `(0, 3, 12)` or `(2, 0, 12)` raises `RuntimeError`. The grouped reshape asks PyTorch to infer the group width with `-1` from zero elements. The one-group controls preserved both shapes and completed backward. The training run used nonempty batches and completed normally. [Grouped reshape](https://github.com/aflah02/gpt-neox/blob/51c768a4372cebb65a51155602d441523260d9f4/megatron/model/norms.py#L128) · [Regression cases](test_numerics.py) · [Tracebacks](runs/unit-nlEf5Ess/console.log)

2. **Rolling back to upstream main breaks resume even for a one-group checkpoint.** This branch saves `rmsnorm_num_groups` for every new checkpoint. The reader at `f75b29d` looks up each saved argument on its own `NeoXArgs` and raises `AttributeError` on the new field. In the other direction, this branch loaded older checkpoints with their original configuration and reproduced their logits exactly. [Rollback error](runs/native-1V5Bhp8B/upstream.json) · [Matching and legacy resumes](runs/native-1V5Bhp8B/native.json)

No other unexpected errors were observed in the CPU tests or the recorded training, resume and export runs.

## Export fixes

1. **Fixed — Mamba export now rejects a grouped final norm.** The original exporter accepted a four-group checkpoint and changed logits by up to **0.116772** over 12 tokens. The updated exporter checks the configuration and saved group count before constructing the target model. For sequential and one-stage pipeline checkpoints, it rejected the original four-group YAML, a YAML omitting the field, and an explicit one-group override. All six rejections occurred before the destination was created. Ordinary one-group and legacy checkpoints exported and reloaded in both layouts. Across 6,144 logits per export, the largest difference between the native and reloaded output stages on identical hidden states was **8.95e-8**. All 17 grouped RMSNorm unit tests passed. [Exporter](https://github.com/aflah02/gpt-neox/blob/51c768a4372cebb65a51155602d441523260d9f4/tools/ckpts/convert_neox_to_mamba_ssm.py#L127) · [Original discrepancy](runs/mamba-mWvvUnQB/mamba.json) · [H100 results](runs/mamba-ipcI9aWW/mamba.json) · [JUnit](runs/mamba-unit-JRqMFvWh/pytest.xml)

2. **Fixed — Hugging Face export checks the group count saved in the checkpoint.** The original Llama and Mistral exports changed logits by up to **0.173050** when the YAML omitted the four-group setting. The updated converter rejected all eight combinations of a four-group checkpoint, a sequential or pipeline layout, a Llama or Mistral target, and a missing or explicitly one-group YAML setting. Each error identified the saved count and target before the output directory was created. Eight one-group and legacy exports reloaded with a maximum absolute difference of **1.50e-7** across 6,144 logits each. All 29 focused CPU tests passed. [Checkpoint guard](https://github.com/aflah02/gpt-neox/blob/51c768a4372cebb65a51155602d441523260d9f4/tools/ckpts/convert_neox_to_hf.py#L615) · [Original discrepancy](runs/native-1V5Bhp8B/native.json) · [H100 results](runs/hf-RvfEc2CG/hf.json) · [JUnit](runs/hf-unit-tRgIrzAz/pytest.xml)

## Test results

| Test | Result |
| --- | --- |
| Repository CPU tests | All 111 passed, covering grouped RMSNorm, Q/K and V normalization, checkpoint metadata and export. [JUnit](runs/unit-nlEf5Ess/pytest.xml) |
| Independent numerical tests | All six FP32/BF16 forward and gradient comparisons passed against the FP64 reference on noncontiguous inputs with an all-zero token. Both one-group empty-shape controls passed. The two three-group empty-shape cases failed. Across both CPU suites, **119 passed and 2 failed**. [Test code](test_numerics.py) · [Output](runs/unit-nlEf5Ess/console.log) |
| Two-H100 native training | The public trainer ran three BF16 WikiText-2 steps with four groups, two-way tensor parallelism, sequence parallelism, FlashAttention, GQA, Q/K/V normalization and activation checkpointing. Losses were **10.86703**, **10.82304** and **10.33349**. Resuming from step two reproduced the logged third-step loss and every saved grouped norm scale exactly. All five scales changed on both ranks, and replicas matched. [Training data](runs/training-2kJfkkj9/training.json) · [Config](runs/training-2kJfkkj9/train.yml) · [Trainer log](runs/training-2kJfkkj9/train.log) · [Resume log](runs/training-2kJfkkj9/resume.log) |
| Native checkpoints | A four-group checkpoint rejected a one-group resume and restored identical logits with the matching config in both sequential and one-stage pipeline layouts. Removing the saved field to simulate a legacy checkpoint also restored identical logits with the original config. [Results](runs/native-1V5Bhp8B/native.json) |

## Reproduce

Clone this repository into `logs/grouped_rmsnorm_testing` inside the NeoX checkout, then run the commands below from the checkout root. Each invocation writes its base and feature revisions, local tracked patch, image identity, console output and exit status to a fresh directory under `runs/`. The container works on a temporary copy of the recorded source. The `unit` command returns a failing status for the two empty-shape cases. The Hugging Face and Mamba probes record their export checks and logit comparisons in JSON. [Runner](run.sh) · [Container commands](inside.sh) · [Image digest](runs/unit-nlEf5Ess/image.txt)

```bash
bash logs/grouped_rmsnorm_testing/run.sh unit
bash logs/grouped_rmsnorm_testing/run.sh training
bash logs/grouped_rmsnorm_testing/run.sh mamba-unit
bash logs/grouped_rmsnorm_testing/run.sh hf-unit
bash logs/grouped_rmsnorm_testing/run.sh hf
```

The recorded image was `eleutherai/gpt-neox:main-te` with PyTorch `2.3.0a0+ebedce2`, CUDA 12.3, DeepSpeed `0.16.5+0c91f204` and Transformers 4.51.3. Training uses the existing WikiText-2 files in `logs/inter_document_attention_1b_smoke/data` and the optional packages in `logs/weight_decay_exclude_testing/moe_packages`. Set `GPU_PAIR` or `GPU_ONE` to select other visible GPUs. [Training harness](training.py) · [Native and HF harness](native.py)

The Mamba profile uses the matching Python 3.10 release wheels. The commands below supply them to the offline container. The probe saves a real NeoX checkpoint, runs a native forward pass, converts the checkpoint, and compares the native and converted output stages on the same hidden states. [Mamba probe](mamba.py) · [Recorded wheel hashes](runs/mamba-mWvvUnQB/wheels.sha256)

```bash
export MAMBA_WHEEL=/tmp/grouped-rmsnorm-mamba-1.2.2.whl
export CAUSAL_WHEEL=/tmp/grouped-rmsnorm-causal-conv1d-1.2.2.whl
curl -fL 'https://github.com/state-spaces/mamba/releases/download/v1.2.2/mamba_ssm-1.2.2+cu122torch2.3cxx11abiTRUE-cp310-cp310-linux_x86_64.whl' -o "$MAMBA_WHEEL"
curl -fL 'https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.2.2.post1/causal_conv1d-1.2.2.post1%2Bcu122torch2.3cxx11abiTRUE-cp310-cp310-linux_x86_64.whl' -o "$CAUSAL_WHEEL"
bash logs/grouped_rmsnorm_testing/run.sh mamba
```
