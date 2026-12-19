"""Isolate the conversion of a real Mamba checkpoint's final normalization."""
import json
import os
from pathlib import Path
import sys

import torch
import yaml

# Load release wheels on the image's PyTorch nightly; NeoX uses its unfused
# convolution and reference scan in this test.
flags = sys.getdlopenflags()
try:
    sys.setdlopenflags(os.RTLD_LAZY | os.RTLD_LOCAL)
    import mamba_ssm
    import causal_conv1d
finally:
    sys.setdlopenflags(flags)

import deepspeed
from deepspeed.runtime.activation_checkpointing import checkpointing
from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
from megatron import mpu
from megatron.checkpointing import save_ds_checkpoint
from megatron.model import GPT2ModelPipe
from megatron.model.norms import RMSNorm
from megatron.neox_arguments import NeoXArgs
from tools.ckpts import convert_neox_to_mamba_ssm as converter
from native import CONFIG, batch, max_delta


def export(source, config, target):
    config_file = target.with_suffix(".yml")
    config_file.write_text(yaml.safe_dump(config))
    converter.main(["--input_dir", str(source), "--config_file", str(config_file),
                    "--output_dir", str(target), "--precision", "fp32"])


@torch.no_grad()
def exercise(topology, group_count, pipeline):
    config = CONFIG | dict(num_layers=1, pipe_parallel_size=int(pipeline), hidden_size=32,
                           activation="silu", rms_norm_epsilon=1e-5, rmsnorm_num_groups=group_count,
                           attention_config=[[["mamba"], 1]])
    args = NeoXArgs(**config)
    args.save = f"mamba-source-{group_count}-{pipeline}"
    args.build_tokenizer()
    module = GPT2ModelPipe(args, topology=topology)
    if not pipeline:
        module = module.to_sequential()
    module = module.cuda().train()
    source_norms = {name: norm for name, norm in module.named_modules() if isinstance(norm, RMSNorm)}
    groups = {name: norm.num_groups for name, norm in source_norms.items()}
    assert list(groups.values()) == [1, group_count], groups
    final_norm = list(source_norms.values())[-1]
    captured = []
    def capture(module, inputs):
        captured.append(inputs[0].detach().clone())
    hook = final_norm.register_forward_pre_hook(capture)
    try:
        native_logits = module(batch())
    finally:
        hook.remove()
    hidden, = captured
    engine = deepspeed.initialize(model=module, optimizer=torch.optim.AdamW(module.parameters()),
                                  dist_init_required=False, config={"train_batch_size": 1})[0]
    save_ds_checkpoint(1, engine, args)
    source = Path(args.save) / "global_step1"
    rankfile = source / "mp_rank_00_model_states.pt"
    payload = torch.load(rankfile, map_location="cpu")
    assert payload["args"]["rmsnorm_num_groups"] == group_count
    omitted = config.copy()
    del omitted["rmsnorm_num_groups"]
    results = {}
    if group_count > 1:
        for case, settings in [("original", config), ("omitted", omitted),
                               ("explicit_one", omitted | {"rmsnorm_num_groups": 1})]:
            dest = Path(f"{args.save}-{case}-export")
            try:
                export(source, settings, dest)
            except ValueError as exc:
                assert f"rmsnorm_num_groups={group_count}" in str(exc) and not dest.exists()
                results[case] = str(exc)
            else:
                raise AssertionError(f"{case} exported a grouped checkpoint")
        return results

    for case, settings in [("one_group", config), ("legacy", omitted)]:
        if case == "legacy":
            if pipeline:
                rankfile.rename(source / "unused-rank-file")
            else:
                del payload["args"]["rmsnorm_num_groups"]
                torch.save(payload, rankfile)
        dest = Path(f"{args.save}-{case}-export")
        export(source, settings, dest)
        target = MambaLMHeadModel.from_pretrained(str(dest), device="cuda", dtype=torch.float32).eval()
        logits = target.lm_head(target.backbone.norm_f(hidden))
        torch.testing.assert_close(logits, native_logits, rtol=2e-5, atol=2e-6)
        results[case] = {"logits_compared": logits.numel(),
                         "max_abs_logit_delta": max_delta(logits, native_logits)}
    return results


if __name__ == "__main__":
    torch.cuda.set_device(0)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
    mpu.initialize_model_parallel(1, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(17)
    try:
        result = {layout: {str(n): exercise(topology, n, pipe) for n in (4, 1)}
                  for layout, pipe in [("sequential", False), ("pipeline", True)]}
        print(result, flush=True)
        Path("/results/mamba.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        mpu.destroy_model_parallel()
        torch.distributed.destroy_process_group()
