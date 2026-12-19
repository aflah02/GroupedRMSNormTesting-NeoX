"""Local NeoX and Transformers checkpoint round trips on fixed tokens."""
import json
import sys
from pathlib import Path

import deepspeed
import torch
import torch.distributed as dist
import yaml
from deepspeed.runtime.activation_checkpointing import checkpointing
from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
from transformers import AutoModelForCausalLM

from megatron import mpu
from megatron.checkpointing import load_checkpoint, save_ds_checkpoint
from megatron.model import GPT2ModelPipe
from megatron.neox_arguments import NeoXArgs
from tools.ckpts import convert_neox_to_hf


OUT = Path("/results")
CONFIG = dict(
    global_num_gpus=1, model_parallel_size=1, train_micro_batch_size_per_gpu=1,
    use_cpu_initialization=True, precision="fp32", tokenizer_type="CharLevelTokenizer",
    num_layers=2, hidden_size=64, num_attention_heads=4, seq_length=12,
    max_position_embeddings=12, pos_emb="rotary", rotary_pct=1.0,
    norm="rmsnorm", rms_norm_epsilon=1e-6, use_bias_in_mlp=False, bias_gelu_fusion=False,
    use_bias_in_attn_linear="none", activation="swiglu", no_weight_tying=True,
    init_method="normal", output_layer_init_method="normal", attention_dropout=0.0,
    hidden_dropout=0.0, no_save_rng=True, no_load_rng=True, no_load_optim=True,
)


def build(topology, pipe, groups=None):
    config = CONFIG | {"pipe_parallel_size": pipe}
    if groups is not None:
        config["rmsnorm_num_groups"] = groups
    args = NeoXArgs(**config)
    args.build_tokenizer()
    model = GPT2ModelPipe(args, topology=topology)
    if not pipe:
        model = model.to_sequential()
    model = model.cuda()
    engine = deepspeed.initialize(model=model, optimizer=torch.optim.AdamW(model.parameters()),
                                  dist_init_required=False, config={"train_batch_size": 1})[0]
    engine.eval()
    return args, engine


def batch():
    ids = torch.tensor([[11, 45, 38, 97, 55, 8, 24, 12, 19, 72, 35, 90]], device="cuda")
    return ids, torch.arange(12, device="cuda")[None], torch.ones(
        1, 1, 12, 12, dtype=torch.bool, device="cuda").triu(1)


def hf_convert(source, dest, config, target):
    yaml_path = OUT / (dest.name + ".yml")
    yaml_path.write_text(yaml.safe_dump(config))
    convert_neox_to_hf.main(["--input_dir", str(source), "--output_dir", str(dest),
                             "--config_file", str(yaml_path), "--no_save_tokenizer",
                             "--architecture", target, "--precision", "fp32"])


def max_delta(a, b):
    return (a - b).abs().max().item()


@torch.no_grad()
def review(topology, pipe):
    args, engine = build(topology, pipe, 4)
    args.save = f"grouped-{pipe}"
    expected = engine.module(batch())
    save_ds_checkpoint(1, engine, args)
    source = Path(args.save) / "global_step1"
    rankfile = source / "mp_rank_00_model_states.pt"
    payload = torch.load(rankfile, map_location="cpu")
    assert payload["args"]["rmsnorm_num_groups"] == 4
    config = CONFIG | {"pipe_parallel_size": pipe}
    result = {"saved_groups": 4}

    same, restored = build(topology, pipe, 4)
    same.load = args.save
    assert load_checkpoint(same, restored, None, None) == 1
    torch.testing.assert_close(restored.module(batch()), expected, rtol=0, atol=0)
    result["matching_resume_max_logit_delta"] = 0

    ordinary, other = build(topology, pipe)
    ordinary.load = args.save
    try:
        load_checkpoint(ordinary, other, None, None)
    except AssertionError as exc:
        assert "rmsnorm_num_groups" in str(exc), str(exc)
        result["mismatch_error"] = str(exc)
    else:
        raise RuntimeError("ordinary Python accepted the mismatched native checkpoint")

    other.module.load_state_dict(engine.module.state_dict())
    control = other.module(batch())
    assert max_delta(expected, control) > 1e-3
    if not pipe:
        ordinary.save = "ordinary"
        save_ds_checkpoint(1, other, ordinary)
        torch.save((expected.cpu(), control.cpu()), "reference.pt")

    for target in ("llama", "mistral"):
        dest = Path(f"explicit-{target}-{pipe}")
        try:
            hf_convert(source, dest, config | {"rmsnorm_num_groups": 4}, target)
        except ValueError as exc:
            assert "rmsnorm_num_groups=4" in str(exc) and not dest.exists()
        else:
            raise RuntimeError(f"{target} accepted explicitly grouped configuration")
        dest = Path(f"omitted-{target}-{pipe}")
        try:
            hf_convert(source, dest, config, target)
        except (ValueError, NotImplementedError) as exc:
            if "rmsnorm_num_groups" not in str(exc):
                raise
            result[target] = {"omitted_field_error": str(exc)}
            continue
        hf_logits = AutoModelForCausalLM.from_pretrained(dest).cuda().eval()(batch()[0]).logits
        torch.testing.assert_close(hf_logits, control, rtol=2e-5, atol=2e-6)
        result[target] = {"delta_to_grouped": max_delta(hf_logits, expected),
                          "delta_to_ungrouped": max_delta(hf_logits, control)}

    del payload["args"]["rmsnorm_num_groups"]
    torch.save(payload, rankfile)
    try:
        assert load_checkpoint(same, restored, None, None) == 1
        torch.testing.assert_close(restored.module(batch()), expected, rtol=0, atol=0)
        result["legacy_resume_max_logit_delta"] = 0
    finally:
        payload["args"]["rmsnorm_num_groups"] = 4
        torch.save(payload, rankfile)
    return result


@torch.no_grad()
def review_hf(topology, pipe, groups):
    args, engine = build(topology, pipe, groups)
    args.save = f"hf-source-{pipe}-{groups}"
    expected = engine.module(batch())
    save_ds_checkpoint(1, engine, args)
    source = Path(args.save) / "global_step1"
    rankfile = source / "mp_rank_00_model_states.pt"
    payload = torch.load(rankfile, map_location="cpu")
    assert payload["args"]["rmsnorm_num_groups"] == groups
    yaml_config = CONFIG | {"pipe_parallel_size": pipe}
    results = {}
    if groups > 1:
        cases = [("omitted", {}), ("explicit_one", {"rmsnorm_num_groups": 1})]
    else:
        cases = [("omitted", {}), ("legacy", {})]
    for case, extra in cases:
        if case == "legacy":
            if pipe:
                rankfile.rename(source / "unused-rank-file")
            else:
                del payload["args"]["rmsnorm_num_groups"]
                torch.save(payload, rankfile)
        for target in ("llama", "mistral"):
            dest = Path(f"hf-{pipe}-{groups}-{case}-{target}")
            try:
                hf_convert(source, dest, yaml_config | extra, target)
            except ValueError as exc:
                if groups == 1 or f"checkpoint specifies rmsnorm_num_groups={groups}" not in str(exc):
                    raise
                assert not dest.exists()
                results[f"{case}_{target}"] = {"error": str(exc)}
            else:
                assert groups == 1, f"{target} exported a grouped checkpoint with {case} YAML"
                model = AutoModelForCausalLM.from_pretrained(dest).cuda().eval()
                logits = model(batch()[0]).logits
                torch.testing.assert_close(logits, expected, rtol=2e-5, atol=2e-6)
                results[f"{case}_{target}"] = {"logits_compared": logits.numel(),
                                               "max_abs_logit_delta": max_delta(logits, expected)}
    return results


@torch.no_grad()
def optimized_resume(topology):
    if __debug__:
        raise RuntimeError("run the optimized probe using python -O")
    args, engine = build(topology, 0)
    args.load = "grouped-0"
    try:
        iteration = load_checkpoint(args, engine, None, None)
    except (ValueError, AssertionError) as exc:
        return {"error": str(exc)}
    expected, control = torch.load("reference.pt")
    actual = engine.module(batch()).cpu()
    torch.testing.assert_close(actual, control, atol=0, rtol=0)
    return {"iteration": iteration, "delta_to_grouped": max_delta(actual, expected),
            "delta_to_ungrouped": max_delta(actual, control)}


@torch.no_grad()
def upstream_resume(topology):
    args, engine = build(topology, 0)
    args.load = "ordinary"
    try:
        iteration = load_checkpoint(args, engine, None, None)
    except AttributeError as exc:
        if "rmsnorm_num_groups" not in str(exc):
            raise
        return {"default_checkpoint_error": str(exc)}
    return {"iteration": iteration}


if __name__ == "__main__":
    mode = sys.argv[1]
    torch.cuda.set_device(0)
    torch.manual_seed(417)
    torch.backends.cuda.matmul.allow_tf32 = False
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
    mpu.initialize_model_parallel(1, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(417)
    try:
        if mode == "native":
            result = {}
            for name, pipe in (("sequential", 0), ("pipeline", 1)):
                result[name] = review(topology, pipe)
                (OUT / "native.json").write_text(json.dumps(result, indent=2) + "\n")
        elif mode == "hf":
            result = {name: {str(groups): review_hf(topology, pipe, groups) for groups in (4, 1)}
                      for name, pipe in (("sequential", 0), ("pipeline", 1))}
        elif mode == "optimized":
            result = optimized_resume(topology)
        elif mode == "upstream":
            result = upstream_resume(topology)
        else:
            raise ValueError(mode)
        (OUT / f"{mode}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(mode, result, flush=True)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
