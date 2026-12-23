"""PAIL pretraining runs: the OLMoE3 ladder's 275M rung (280M active / 3.58B total) trained from scratch on one data arm.

    python src/scripts/train/pail/pail_pretrain.py launch pail-275m-<arm>[-<tag>] ai2/jupiter [overrides...]

Arms (the run name picks one):
    cc26rand    a random sample of CC-MAIN-2026-47 pages (every language, AI and non-AI pages as crawled)
    cc26human   the pages of the same sample the PAIL cascade did not mark AI, topped up from further random files
    fineweb     FineWeb (sample-100BT)
    smoke       OLMo-core's default tokenized mix on weka, for launch checks only

Model, optimizer and schedule follow allenai/scaling-ladders `ladders/olmoe3` (arch.py is vendored next to this file).
Differences from the ladder: H100s on ai2/jupiter instead of B300s (so the full-attention backend is not flash_4), a fixed
token budget (PAIL_TOKENS, default 100B) instead of a Chinchilla multiple, in-loop evaluation on, wandb to PAIL's project.

Environment (also copied into the Beaker job, where this file is imported again to rebuild the config):
    PAIL_ATTN_BACKEND   full-attention backend: flash_2 | flash_3 | te | torch (default flash_2)
    PAIL_TOKENS         training tokens (default 100e9)
    PAIL_GPUS           GPUs per node (default 8)
    PAIL_NODES          nodes (default 1). The global batch stays 64 sequences, so GPUs x nodes must divide 64 and each
                        rank takes 64 / (GPUs x nodes) sequences a step, at most 8 per microbatch
    PAIL_LR             peak learning rate (default 1.3e-3, the ladder's Cx8 value for this rung)
    PAIL_EVAL_STEPS     downstream eval interval in steps (default 19073, 10B tokens)
    PAIL_LM_EVAL_STEPS  held-out perplexity interval in steps (default 4768, 2.5B tokens)
    PAIL_SAVE_TOKENS    tokens between permanent checkpoints (default 20e9)
"""

from __future__ import annotations

import dataclasses
import os
import sys
from datetime import datetime
from functools import partial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PAIL_ATTN_BACKEND", "flash_2")

from arch import build_model_config  # noqa: E402

from olmo_core.config import DType  # noqa: E402
from olmo_core.data import (  # noqa: E402
    InstanceFilterConfig,
    NumpyDataLoaderConfig,
    NumpyFSLDatasetConfig,
    NumpyPaddedFSLDatasetConfig,
)
from olmo_core.distributed.parallel import DataParallelType  # noqa: E402
from olmo_core.eval.task_groups import FULL_TASKS_SMALL_COMPUTE  # noqa: E402
from olmo_core.internal.experiment import (  # noqa: E402
    CommonComponents,
    DataComponents,
    build_common_components,
    build_config,
    build_default_data_components,
    main,
)
from olmo_core.launch.beaker import BeakerEnvSecret, BeakerEnvVar  # noqa: E402
from olmo_core.launch.beaker_presets import get_preset  # noqa: E402
from olmo_core.optim import (  # noqa: E402
    CompletedPOptimConfig,
    OLMoDDPOptimizerConfig,
    OptimGroupOverride,
    SchedulerUnits,
)
from olmo_core.optim.scheduler import (  # noqa: E402
    ComposableScheduler,
    ComposableSchedulerStage,
    ComposableSchedulerStageType,
)
from olmo_core.train import Duration, LoadStrategy, TrainerConfig  # noqa: E402
from olmo_core.train.callbacks import (  # noqa: E402
    CheckpointerCallback,
    CheckpointRemovalStrategy,
    DownstreamEvaluatorCallbackConfig,
    LMEvaluatorCallbackConfig,
    SpeedMonitorCallback,
    WandBCallback,
)
from olmo_core.train.checkpoint import CheckpointerConfig  # noqa: E402
from olmo_core.train.train_module import (  # noqa: E402
    OLMoDDPTrainModuleConfig,
    TransformerDataParallelConfig,
)

MODEL_SIZE = "275m"
SEQUENCE_LENGTH = 8192
GLOBAL_BATCH_SIZE = 64 * SEQUENCE_LENGTH  # the ladder's fixed 275M batch (524,288 tokens)
# The ladder uses 8 on B200s (180 GB); an H100 (80 GB) runs out of memory at 8.
RANK_MICROBATCH_SEQUENCES = int(os.environ.get("PAIL_MICROBATCH", "2"))
SEED = 928_543_231  # the ladder's loader seed

TOKENS = int(float(os.environ.get("PAIL_TOKENS", "100e9")))
GPUS = int(os.environ.get("PAIL_GPUS", "8"))
NODES = int(os.environ.get("PAIL_NODES", "1"))
if (GLOBAL_BATCH_SIZE // SEQUENCE_LENGTH) % (GPUS * NODES):
    raise SystemExit(f"{GPUS} GPUs x {NODES} nodes does not divide the 64-sequence batch")
RANK_MICROBATCH_SEQUENCES = min(RANK_MICROBATCH_SEQUENCES, GLOBAL_BATCH_SIZE // SEQUENCE_LENGTH // (GPUS * NODES))
LEARNING_RATE = float(os.environ.get("PAIL_LR", "1.3e-3"))
# Measured on H100s: one downstream round takes about 17 minutes, one held-out perplexity round about 80 seconds.
EVAL_STEPS = int(os.environ.get("PAIL_EVAL_STEPS", "19073"))  # downstream tasks, every 10B tokens
LM_EVAL_STEPS = int(os.environ.get("PAIL_LM_EVAL_STEPS", "4768"))  # held-out perplexity, every 2.5B tokens
SAVE_TOKENS = int(float(os.environ.get("PAIL_SAVE_TOKENS", "20e9")))
PASS_ENV = ("PAIL_ATTN_BACKEND", "PAIL_TOKENS", "PAIL_GPUS", "PAIL_NODES", "PAIL_LR", "PAIL_EVAL_STEPS", "PAIL_SAVE_TOKENS", "PAIL_MICROBATCH", "PAIL_LM_EVAL_STEPS")

WORKSPACE = "ai2/flex2"
CODE_REPO = "ryanyxw/OLMo-core"
WEKA_HOME = "/weka/oe-training-default/ryanwang/PAIL/pretrain"
DATA_ROOT = f"{WEKA_HOME}/data/v1"
WANDB_ENTITY, WANDB_PROJECT = "ryanyxw", "pail-pretrain"

# Training globs per arm, under DATA_ROOT (written by PAIL's scripts/pretrain/ data jobs).
ARMS: dict[str, list[str] | None] = {
    "cc26rand": ["cc26/rand/**/*.npy"],
    "cc26human": ["cc26/rand/**/human_*.npy", "cc26/extra/**/human_*.npy"],
    "fineweb": ["fineweb/*.npy"],
    "smoke": None,
}
# Held-out validation sets, scored by every run: label -> paths under DATA_ROOT. The crawl files are positions 2500..2503
# of PAIL's shuffled file order (scripts/pretrain/cc_tokenize.py --set val), about 1M tokens per file and bucket;
# en / xx = English / every other language, human / ai = not marked / marked AI by the PAIL cascade.
VAL_WARCS = [
    "CC-MAIN-20261114044513-20261114074513-00860",
    "CC-MAIN-20261117064820-20261117094820-00715",
    "CC-MAIN-20261111180824-20261111210824-00045",
    "CC-MAIN-20261111150350-20261111180350-00072",
]
VAL_SETS: dict[str, list[str]] = {
    "fineweb": ["val/fineweb/350BT_000_00000.npy"],
    **{f"cc26_{b}": [f"cc26/val/{w}/{b}.npy" for w in VAL_WARCS] for b in ("human_en", "human_xx", "ai_en", "ai_xx")},
}


def parse_arm(run_name: str) -> str:
    for arm in sorted(ARMS, key=len, reverse=True):
        if f"-{arm}" in run_name:
            return arm
    raise ValueError(f"Run name {run_name!r} must contain one of: {list(ARMS)}")


def common_components(cli_context, **kwargs) -> CommonComponents:
    common = build_common_components(cli_context, **kwargs)
    common.save_folder = f"{WEKA_HOME}/checkpoints/{cli_context.run_name}"
    common.work_dir = f"{WEKA_HOME}/dataset-cache"
    if (launch := common.launch) is not None:
        preset = get_preset("olmo-ddp")
        launch.workspace = WORKSPACE
        launch.priority = "urgent"
        launch.preemptible = False
        launch.num_gpus = GPUS
        launch.beaker_image = preset.beaker_image
        # wandb 0.29+ dropped Run.get_url and finish(quiet=...), which OLMo-core still calls (scaling-ladders pins <0.29).
        launch.post_setup = "pip install -q 'wandb<0.29' && " + preset.post_setup
        launch.follow = False
        launch.step_soft_timeout = None  # only valid with follow=True
        # gantry reads the repo from the default remote (allenai); the branch lives on the fork.
        launch.git = dataclasses.replace(launch.git, repo=CODE_REPO, repo_url=f"https://github.com/{CODE_REPO}")
        launch.aws_config_secret = None
        launch.aws_credentials_secret = None
        launch.google_credentials_secret = None
        # Beaker secrets in ai2/flex2 use the lower-case account name.
        for secret in launch.env_secrets:
            if secret.secret.startswith("RYANWANG_"):
                secret.secret = "ryanwang_" + secret.secret[len("RYANWANG_") :]
        launch.env_secrets = [s for s in launch.env_secrets if s.required] + [
            BeakerEnvSecret(name="GITHUB_TOKEN", secret="RYAN_GITHUB_TOKEN"),
            BeakerEnvSecret(name="HF_TOKEN", secret="ryanwang_HF_TOKEN"),
        ]
        env = dict(preset.env_vars)
        env["PYTHONPATH"] = "src"
        env.update({k: os.environ[k] for k in PASS_ENV if k in os.environ})
        launch.env_vars = [e for e in launch.env_vars if e.name not in env] + [
            BeakerEnvVar(name=k, value=v) for k, v in env.items()
        ]
    return common


def data_components(common: CommonComponents) -> DataComponents:
    arm = parse_arm(common.run_name)
    if ARMS[arm] is None:
        data = build_default_data_components(common, include_instance_filter=True)
    else:
        data = DataComponents(
            dataset=NumpyFSLDatasetConfig(
                tokenizer=common.tokenizer,
                paths=[f"{DATA_ROOT}/{g}" for g in ARMS[arm]],
                expand_glob=True,
                work_dir=common.work_dir,
                sequence_length=common.max_sequence_length,
                max_target_sequence_length=common.max_sequence_length,
                generate_doc_lengths=False,
                instance_filter_config=InstanceFilterConfig(
                    repetition_max_period=13, repetition_min_period=1, repetition_max_count=32
                ),
            ),
            data_loader=NumpyDataLoaderConfig(global_batch_size=common.global_batch_size, seed=SEED),
        )
    data.data_loader = NumpyDataLoaderConfig(
        global_batch_size=common.global_batch_size, seed=SEED, num_workers=8, prefetch_factor=8, num_threads=4
    )
    return data


def model_config(common: CommonComponents):
    return build_model_config(
        MODEL_SIZE,
        eos_token_id=common.tokenizer.eos_token_id,
        use_emo=True,
        vocab_size=common.tokenizer.padded_vocab_size(),
    )


def scheduler() -> ComposableScheduler:
    """The ladder's pretraining schedule: linear warmup over 10% of the tokens, then cosine to 10% of the peak."""
    warmup = int((TOKENS * 0.1 // GLOBAL_BATCH_SIZE) * GLOBAL_BATCH_SIZE)
    return ComposableScheduler(
        units=SchedulerUnits.tokens,
        stages=[
            ComposableSchedulerStage(
                duration=warmup, shape=ComposableSchedulerStageType.linear, start_lr_fraction=0.0, end_lr_fraction=1.0
            ),
            ComposableSchedulerStage(
                duration=TOKENS - warmup, shape=ComposableSchedulerStageType.cosine, end_lr_fraction=0.1
            ),
        ],
    )


def train_module_config(common: CommonComponents) -> OLMoDDPTrainModuleConfig:
    """As scaling-ladders `ladders/olmoe3/workloads/common.py:build_train_module_config`, EP 1."""
    return OLMoDDPTrainModuleConfig(
        rank_microbatch_size=RANK_MICROBATCH_SEQUENCES * common.max_sequence_length,
        max_sequence_length=common.max_sequence_length,
        optim=OLMoDDPOptimizerConfig(
            lr=LEARNING_RATE,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            group_overrides=[
                OptimGroupOverride(params=["*embeddings.weight"], opts={"weight_decay": 0.0}),
                OptimGroupOverride(params=["*routed_experts.w_up_gate", "*routed_experts.w_down"], opts={}),
            ],
            compile=True,
            dtype=DType.float32,
            sigma_factor=6,
            max_grad_norm=1.0,
            use_distributed=True,
            completedp=CompletedPOptimConfig(),
        ),
        scheduler=scheduler(),
        compile_model=True,
        dp_config=TransformerDataParallelConfig(
            name=DataParallelType.ddp, reduce_grads_in_fp32=True, accumulate_grads_in_fp32=True
        ),
        ep_config=None,
        pp_config=None,
        tp_config=None,
        cp_config=None,
        ac_config=None,
        float8_config=None,
        z_loss_multiplier=1e-5,
        max_grad_norm=1.0,
    )


def trainer_config(common: CommonComponents, cluster: str) -> TrainerConfig:
    arm = parse_arm(common.run_name)
    run_name = f"{common.run_name}-{datetime.now().astimezone().strftime('%Y%m%dT%H%M%S%z')}"
    save_steps = max(1, round(SAVE_TOKENS / GLOBAL_BATCH_SIZE))
    trainer = TrainerConfig(
        load_strategy=LoadStrategy.if_available,
        save_folder=common.save_folder,
        work_dir=common.work_dir,
        save_overwrite=False,
        checkpointer=CheckpointerConfig(save_thread_count=3, load_thread_count=8, throttle_uploads=True),
        metrics_collect_interval=10,
        cancel_check_interval=1000,
        async_bookkeeping=False,
        max_duration=Duration.tokens(TOKENS),
    )
    trainer = (
        trainer.with_callback(
            "checkpointer",
            CheckpointerCallback(
                save_interval=save_steps,
                ephemeral_save_interval=1000,
                save_async=False,
                pre_train_checkpoint=False,
                remove=CheckpointRemovalStrategy.ephemeral_only,
            ),
        )
        .with_callback("speed_monitor", SpeedMonitorCallback())
        .with_callback(
            "wandb",
            WandBCallback(
                name=run_name,
                group=common.run_name,
                project=WANDB_PROJECT,
                entity=WANDB_ENTITY,
                cancel_check_interval=1000,
                enabled=True,
                tags=["pretraining", MODEL_SIZE, arm, cluster.rsplit("/", 1)[-1]],
            ),
        )
        .with_callback(
            "downstream_evaluator",
            DownstreamEvaluatorCallbackConfig(
                tasks=sorted(FULL_TASKS_SMALL_COMPUTE),
                tokenizer=common.tokenizer,
                eval_interval=EVAL_STEPS,
                eval_on_finish=True,
            ),
        )
    )
    if arm != "smoke":
        trainer = trainer.with_callback(
            "lm_evaluator",
            LMEvaluatorCallbackConfig(
                eval_dataset=NumpyPaddedFSLDatasetConfig(
                    tokenizer=common.tokenizer,
                    paths=[f"{DATA_ROOT}/{p}" for paths in VAL_SETS.values() for p in paths],
                    metadata=[{"label": label} for label, paths in VAL_SETS.items() for _ in paths],
                    work_dir=common.work_dir,
                    sequence_length=common.max_sequence_length,
                ),
                eval_interval=LM_EVAL_STEPS,
                eval_on_finish=True,
            ),
        )
    return trainer


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(f"Usage: {sys.argv[0]} <subcmd> pail-275m-<arm>[-tag] <cluster> [overrides...]")
    parse_arm(sys.argv[2])
    main(
        config_builder=partial(
            build_config,
            global_batch_size=GLOBAL_BATCH_SIZE,
            max_sequence_length=SEQUENCE_LENGTH,
            num_nodes=NODES,
            common_config_builder=common_components,
            data_config_builder=data_components,
            model_config_builder=model_config,
            train_module_config_builder=train_module_config,
            trainer_config_builder=partial(trainer_config, cluster=sys.argv[3]),
            include_default_evals=False,
            beaker_workspace=WORKSPACE,
            num_execution_units=1,
        )
    )
