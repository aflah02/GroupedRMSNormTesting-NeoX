"""Two-rank BF16 training and optimizer resume through deepy.py on WikiText-2."""
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import torch
import yaml


OUT = Path("/results")
CONFIG = dict(
    num_gpus=2, global_num_gpus=2, model_parallel_size=2, pipe_parallel_size=1,
    sequence_parallel=True, num_layers=2, hidden_size=128, num_attention_heads=4,
    num_kv_heads=2, seq_length=64, max_position_embeddings=64, pos_emb="rotary",
    rotary_pct=1.0, norm="rmsnorm", rmsnorm_num_groups=4, rmsnorm_fusion=False,
    use_qk_norm=True, qk_norm_separate=True, use_v_norm=True,
    attention_config=[[["flash"], "all"]], hidden_dropout=0.0, attention_dropout=0.0,
    precision="bfloat16", bf16={"enabled": True}, data_types={"grad_accum_dtype": "fp32"},
    fp32_allreduce=True, checkpoint_activations=True, checkpoint_num_layers=1,
    partition_activations=False, train_micro_batch_size_per_gpu=2,
    gradient_accumulation_steps=2, gradient_clipping=1.0,
    optimizer={"type": "Adam", "params": {"lr": 0.007}}, weight_decay=0.1,
    lr_decay_style="constant", warmup=0.0, train_iters=3, lr_decay_iters=3,
    eval_iters=0, log_interval=1, use_wandb=False, seed=1234, extra_save_iters=[0, 2, 3],
    tokenizer_type="GPT2BPETokenizer", vocab_file="data/gpt2-vocab.json",
    merge_file="data/gpt2-merges.txt", data_path="data/wiki", split="90,5,5",
    data_impl="mmap", dataset_impl="gpt2", num_workers=0,
)
STEP = re.compile(r"iteration\s+(\d+)/\s*\d+\s*\|.*?lm_loss:\s*(\S+).*?"
                  r"number of skipped iterations:\s*(\d+).*?number of nan iterations:\s*(\d+)")


def launch(name, config, steps):
    path = OUT / f"{name}.yml"
    path.write_text(yaml.safe_dump(config))
    log = OUT / f"{name}.log"
    print(f"Starting {name}", flush=True)
    with log.open("w") as stream:
        result = subprocess.run([sys.executable, "deepy.py", "train.py", str(path)],
                                stdout=stream, stderr=subprocess.STDOUT, timeout=600)
    output = log.read_text()
    assert result.returncode == 0, output[-6000:]
    rows = STEP.findall(output)
    assert [int(row[0]) for row in rows] == steps, rows
    assert all(math.isfinite(float(loss)) and int(skip) == int(nan) == 0
               for _, loss, skip, nan in rows), rows
    return [float(row[1]) for row in rows]


def read_scales(root, step):
    folder = Path(root) / f"global_step{step}"
    clients = sorted(folder.glob("mp_rank_*_model_states.pt"))
    assert clients
    for shard in clients:
        assert torch.load(shard, map_location="cpu")["args"]["rmsnorm_num_groups"] == 4
    scales = {}
    for shard in sorted(folder.glob("layer_*-model_*-model_states.pt")):
        for key, tensor in torch.load(shard, map_location="cpu").items():
            if key.endswith(("input_layernorm.scale", "post_attention_layernorm.scale", "norm.scale")):
                if key.split(".")[-2] in {"input_layernorm", "post_attention_layernorm", "norm"}:
                    assert tensor.shape == (CONFIG["hidden_size"],) and tensor.isfinite().all()
                    scales[shard.name, key] = tensor.float()
    assert len(scales) == (2 * CONFIG["num_layers"] + 1) * 2, scales.keys()
    for (file, key), tensor in scales.items():
        if "-model_00-" in file:
            torch.testing.assert_close(tensor, scales[file.replace("-model_00-", "-model_01-"), key],
                                       rtol=0, atol=0)
    return scales


if __name__ == "__main__":
    config = CONFIG | {"save": "checkpoints/full"}
    losses = launch("train", config, [1, 2, 3])
    initial = read_scales(config["save"], 0)
    direct = read_scales(config["save"], 3)
    updates = {"/".join(k): (value - initial[k]).abs().max().item() for k, value in direct.items()}
    assert all(value > 0 for value in updates.values()), updates
    resumed = config | {"load": config["save"], "iteration": 2, "save": "checkpoints/resumed"}
    resumed_loss, = launch("resume", resumed, [3])
    restored = read_scales(resumed["save"], 3)
    assert restored.keys() == direct.keys()
    delta = max((tensor - restored[k]).abs().max().item() for k, tensor in direct.items())
    result = dict(losses=losses, resumed_loss=resumed_loss, max_resume_scale_delta=delta,
                  max_updates=updates)
    (OUT / "training.json").write_text(json.dumps(result, indent=2) + "\n")
    assert resumed_loss == losses[-1] and delta == 0, result
    print(result, flush=True)
