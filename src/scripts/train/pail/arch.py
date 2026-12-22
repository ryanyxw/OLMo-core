"""Canonical OLMoE3 ladder architecture.

Vendored from allenai/scaling-ladders (ladders/olmoe3/workloads/arch.py at 0f6b11f) for the PAIL pretraining runs.
Only change: the full-attention backend is read from PAIL_ATTN_BACKEND (default flash_4, the ladder's), because
FlashAttention-4 only runs on Blackwell GPUs and these runs use H100s.

Every rung follows the olmo-core OLMo 3.5 hero recipe: a dense KDA layer 0, then a
7:1 KDA:full-attention cadence, top-16-of-512 LatentMoE L=2 experts whose
hidden width equals ``d_model``, and GQA with half as many KV heads. Rung
shapes are re-derived under those rules to keep each rung's active parameter
count close to its name.
"""

from __future__ import annotations

import json
import math
import os
import re
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from olmo_core.config import DType
from olmo_core.nn.attention import (
    AttentionBackendName,
    AttentionConfig,
    AttentionType,
    GateConfig,
    GateGranularity,
    KimiDeltaAttentionConfig,
)
from olmo_core.nn.ddp import OLMoDDPTransformerBlockConfig
from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType
from olmo_core.nn.lm_head import LMHeadConfig
from olmo_core.nn.moe import (
    EmoRouterConfig,
    LatentMoEConfig,
    MoELoadBalancingLossGranularity,
    MoERouterGatingFunction,
)
from olmo_core.nn.moe.v2.ep_config import ExpertParallelConfig, ExpertParallelPath
from olmo_core.nn.moe.v2.fp8 import MoERowwiseFP8Config
from olmo_core.nn.moe.v2.routed_experts import RoutedExpertsConfig
from olmo_core.nn.moe.v2.router import MoERouterConfigV2
from olmo_core.nn.moe.v2.shared_experts import SharedExpertsConfig
from olmo_core.nn.transformer import (
    CompletedPConfig,
    OLMoDDPModelConfig,
    TransformerBlockType,
    TransformerType,
)

CANONICAL_FAMILY = "olmo3p5-hero-kda-nope-gated-latent-moe-l2"
MODEL_SIZES = ("275m", "450m", "810m", "1p4b", "3p5b")

VOCAB_SIZE = 100_352
HEAD_DIM = 128
TOP_K = 16
LATENT_COMPRESSION = 2
INIT_SEED = 12536
INIT_STD = 0.02
KDA_EXPAND_V = 2.0
# EMO document expert pools, matching the olmo-core OLMo 3.5 hero recipe.
EMO_MIN_DOCUMENT_EXPERT_POOL = 16


@dataclass(frozen=True)
class Geometry:
    """One size in the canonical OLMo 3.5 hero-recipe MoE family."""

    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    num_routed_experts: int
    expected_active_params: int
    expected_active_non_embedding_params: int
    expected_total_params: int

    @property
    def latent_dim(self) -> int:
        return self.d_model // LATENT_COMPRESSION

    @property
    def expert_hidden_size(self) -> int:
        return self.d_model

    @property
    def dense_hidden_size(self) -> int:
        return 8 * self.d_model

    @property
    def full_attention_layers(self) -> tuple[int, ...]:
        # Layer 0 is dense+KDA. The remaining blocks follow the 7:1 KDA:FA cadence.
        return tuple(range(7, self.n_layers, 8))

    @property
    def kda_layers(self) -> tuple[int, ...]:
        return tuple(
            layer_idx
            for layer_idx in range(self.n_layers)
            if layer_idx not in self.full_attention_layers
        )


# Exact counts use the production Dolma2 tokenizer vocabulary. Shapes keep the
# hero rules (n_layers a multiple of 8, n_heads the power of two at or above
# d_model / 128, d_model a multiple of 32) and stay within 3% of the previous
# ladder's active parameter counts. The 810M rung is exactly hero ``small``.
GEOMETRIES: dict[str, Geometry] = {
    "275m": Geometry(
        d_model=544,
        n_layers=16,
        n_heads=4,
        n_kv_heads=2,
        num_routed_experts=512,
        expected_active_params=279_993_216,
        expected_active_non_embedding_params=225_401_728,
        expected_total_params=3_582_638_976,
    ),
    "450m": Geometry(
        d_model=704,
        n_layers=16,
        n_heads=8,
        n_kv_heads=4,
        num_routed_experts=512,
        expected_active_params=449_539_072,
        expected_active_non_embedding_params=378_891_264,
        expected_total_params=5_980_613_632,
    ),
    "810m": Geometry(
        d_model=1024,
        n_layers=16,
        n_heads=8,
        n_kv_heads=4,
        num_routed_experts=512,
        expected_active_params=794_233_472,
        expected_active_non_embedding_params=691_473_024,
        expected_total_params=12_496_341_632,
    ),
    "1p4b": Geometry(
        d_model=1024,
        n_layers=32,
        n_heads=8,
        n_kv_heads=4,
        num_routed_experts=512,
        expected_active_params=1_387_662_592,
        expected_active_non_embedding_params=1_284_902_144,
        expected_total_params=25_572_019_456,
    ),
    "3p5b": Geometry(
        d_model=1664,
        n_layers=32,
        n_heads=16,
        n_kv_heads=8,
        num_routed_experts=512,
        expected_active_params=3_527_252_736,
        expected_active_non_embedding_params=3_360_267_008,
        expected_total_params=67_389_070_080,
    ),
}

# CompletedP (Complete(d)P) is on for every model this ladder builds. The rung
# below is the base model: init stds, residual multipliers and per-parameter
# lr / eps / weight decay are rescaled relative to its d_model, n_layers and the
# fan-in of each of its weight matrices, so the base rung itself gets exactly
# the base hyperparameters.
# Each stage's optimizer follows its model config (see common.py). Disable for a
# run with --model.completedp=null --train_module.optim.completedp=null.
COMPLETEDP_BASE_SIZE = "275m"
COMPLETEDP_ALPHA = 1.0


def completedp_block_fan_ins(geometry: Geometry) -> list[dict[str, int]]:
    """The fan-in of every weight matrix in each distinct block of ``geometry``.

    One mapping each for the dense KDA block, the KDA MoE blocks and the
    full-attention MoE blocks, by the matrix's name inside its block, as
    ``CompletedPConfig.from_base_model()`` records them. They are derived from the
    shapes rather than by building the model because KDA layers can't be
    constructed (even on the meta device) without FLA and Triton.
    """

    d_model = geometry.d_model
    head_v_dim = int(HEAD_DIM * KDA_EXPAND_V)
    kda = {
        **{
            f"attention.{name}.weight": d_model
            for name in ("w_q", "w_k", "w_v", "w_b", "f_proj_1", "g_proj_1")
        },
        # The second gate projections read the head_v_dim-wide gate bottlenecks.
        "attention.f_proj_2.weight": head_v_dim,
        "attention.g_proj_2.weight": head_v_dim,
        "attention.w_out.weight": geometry.n_heads * head_v_dim,
    }
    full_attention = {
        **{f"attention.{name}.weight": d_model for name in ("w_q", "w_k", "w_v", "w_g")},
        "attention.w_out.weight": geometry.n_heads * HEAD_DIM,
    }
    moe = {
        "latent_down_proj.weight": d_model,
        "latent_up_proj.weight": geometry.latent_dim,
        "routed_experts_router.weight": d_model,
        "routed_experts.w_up_gate": geometry.latent_dim,
        "routed_experts.w_down": geometry.expert_hidden_size,
        "shared_experts.w_up_gate": d_model,
        "shared_experts.w_down": geometry.expert_hidden_size,
    }
    dense = {
        **kda,
        "shared_experts.w_up_gate": d_model,
        "shared_experts.w_down": geometry.dense_hidden_size,
    }
    return [dense, {**kda, **moe}, {**full_attention, **moe}]


def build_completedp_config() -> CompletedPConfig:
    base = GEOMETRIES[COMPLETEDP_BASE_SIZE]
    return CompletedPConfig(
        base_width=base.d_model,
        base_depth=base.n_layers,
        alpha=COMPLETEDP_ALPHA,
        base_block_fan_ins=completedp_block_fan_ins(base),
    )


# Chinchilla budgets for MoE models are based on active, non-embedding
# parameters rather than total stored parameters.
ACTIVE_NON_EMBEDDING_PARAMS = {
    size: geometry.expected_active_non_embedding_params
    for size, geometry in GEOMETRIES.items()
}


def _geometry(model_size: str) -> Geometry:
    try:
        return GEOMETRIES[model_size.lower()]
    except KeyError as exc:
        raise ValueError(
            f"Unknown model size {model_size!r}; choose one of {MODEL_SIZES}"
        ) from exc


def _layer_norm() -> LayerNormConfig:
    return LayerNormConfig(
        name=LayerNormType.rms,
        eps=1e-6,
        bias=False,
        dtype=DType.float32,
    )


def _kda(geometry: Geometry) -> KimiDeltaAttentionConfig:
    return KimiDeltaAttentionConfig(
        n_heads=geometry.n_heads,
        n_v_heads=geometry.n_heads,
        head_dim=HEAD_DIM,
        expand_v=KDA_EXPAND_V,
        allow_neg_eigval=True,
        conv_size=4,
        conv_bias=False,
        norm_eps=1e-5,
        use_experimental_kernels=True,
        dtype=DType.float32,
    )


def _full_attention(
    geometry: Geometry,
    layer_norm: LayerNormConfig,
) -> AttentionConfig:
    return AttentionConfig(
        name=AttentionType.default,
        n_heads=geometry.n_heads,
        n_kv_heads=geometry.n_kv_heads,
        head_dim=HEAD_DIM,
        bias=False,
        gate=GateConfig(
            granularity=GateGranularity.elementwise,
            full_precision=True,
        ),
        # NoPE: leaving rope unset is intentional. Holmes is the ladder's
        # production cluster, so use its native FA4 backend rather than TE.
        rope=None,
        qk_norm=deepcopy(layer_norm),
        backend=AttentionBackendName(os.environ.get("PAIL_ATTN_BACKEND", "flash_4")),
        scalable_softmax=True,
        dtype=DType.float32,
        use_head_qk_norm=True,
        qk_norm_per_head_gains=True,
    )


def _shared_expert(
    geometry: Geometry,
    *,
    hidden_size: int | None = None,
) -> SharedExpertsConfig:
    return SharedExpertsConfig(
        d_model=geometry.d_model,
        hidden_size=hidden_size or geometry.expert_hidden_size,
        num_experts=1,
        bias=False,
        dtype=DType.float32,
    )


def _disabled_rowwise_fp8() -> MoERowwiseFP8Config:
    return MoERowwiseFP8Config(enabled=False, fused_autograd_recompute_swiglu=False)


def _routed_experts(geometry: Geometry) -> RoutedExpertsConfig:
    return RoutedExpertsConfig(
        d_model=geometry.latent_dim,
        hidden_size=geometry.expert_hidden_size,
        num_experts=geometry.num_routed_experts,
        bias=False,
        dtype=DType.float32,
        rowwise_fp8=_disabled_rowwise_fp8(),
    )


def _emo(geometry: Geometry, eos_token_id: int) -> EmoRouterConfig:
    emo = EmoRouterConfig(
        eos_token_id=eos_token_id,
        min_document_expert_pool=EMO_MIN_DOCUMENT_EXPERT_POOL,
        max_document_expert_pool=geometry.num_routed_experts,
        eval_document_expert_pool=geometry.num_routed_experts,
    )
    emo.validate_for_router(num_experts=geometry.num_routed_experts, top_k=TOP_K)
    return emo


def _router(geometry: Geometry, emo: EmoRouterConfig | None) -> MoERouterConfigV2:
    # Routing sees the full-width token; only the routed payload is projected.
    return MoERouterConfigV2(
        d_model=geometry.d_model,
        num_experts=geometry.num_routed_experts,
        top_k=TOP_K,
        bias=False,
        normalize_expert_weights=1.0,
        gating_function=MoERouterGatingFunction.softmax,
        dtype=DType.float32,
        lb_loss_weight=0.01,
        lb_loss_granularity=MoELoadBalancingLossGranularity.local_batch,
        z_loss_weight=1e-5,
        restore_weight_scale=True,
        use_recompute_fp32_cast=False,
        global_load_balancing=True,
        emo=deepcopy(emo),
    )


def _moe_block(
    geometry: Geometry,
    layer_norm: LayerNormConfig,
    *,
    sequence_mixer: KimiDeltaAttentionConfig | AttentionConfig,
    emo: EmoRouterConfig | None,
) -> OLMoDDPTransformerBlockConfig:
    return OLMoDDPTransformerBlockConfig(
        name=TransformerBlockType.moe_fused_v2,
        sequence_mixer=sequence_mixer,
        layer_norm=deepcopy(layer_norm),
        shared_experts=_shared_expert(geometry),
        routed_experts=_routed_experts(geometry),
        routed_experts_router=_router(geometry, emo),
        latent_moe=LatentMoEConfig(
            latent_dim=geometry.latent_dim,
            up_proj_input_norm_enabled=False,
        ),
        use_peri_norm=True,
        use_pre_norm=False,
        checkpoint_attn=False,
        checkpoint_permute_moe_unpermute=False,
        checkpoint_second_unpermute=False,
        # The train-module EP degree decides whether EP is active. Keeping the
        # codebase-default rowwise configuration here preserves the currently
        # tested multi-rank path without legacy block-count overrides.
        ep=ExpertParallelConfig(path=ExpertParallelPath.rowwise_nvshmem),
        rowwise_fp8=_disabled_rowwise_fp8(),
    )


def _dense_first_block(
    geometry: Geometry,
    layer_norm: LayerNormConfig,
) -> OLMoDDPTransformerBlockConfig:
    # Match the dense mainline ladder's 8*d_model SwiGLU FFN exactly. LatentMoE
    # doubles top-k from 8 to 16 only after halving the routed input width; that
    # does not change the deliberately dense first layer.
    return OLMoDDPTransformerBlockConfig(
        name=TransformerBlockType.moe_fused_v2,
        sequence_mixer=_kda(geometry),
        layer_norm=deepcopy(layer_norm),
        shared_experts=_shared_expert(
            geometry,
            hidden_size=geometry.dense_hidden_size,
        ),
        use_peri_norm=True,
        use_pre_norm=False,
        checkpoint_attn=False,
        checkpoint_permute_moe_unpermute=False,
        checkpoint_second_unpermute=False,
    )


def build_model_config(
    model_size: str,
    *,
    eos_token_id: int,
    use_emo: bool,
    vocab_size: int = VOCAB_SIZE,
) -> OLMoDDPModelConfig:
    """Build the OLMo 3.5 hero-recipe KDA + LatentMoE L=2 model at ``model_size``.

    EMO is explicit, as in the olmo-core OLMo 3.5 hero recipe: on for
    pretraining, off for downstream stages. It adds no parameters, so a
    pretraining checkpoint loads into either setting.
    """

    geometry = _geometry(model_size)
    if geometry.d_model % LATENT_COMPRESSION:
        raise ValueError(
            f"{model_size} d_model={geometry.d_model} is not divisible by "
            f"L={LATENT_COMPRESSION}"
        )
    layer_norm = _layer_norm()
    emo = _emo(geometry, eos_token_id) if use_emo else None
    default_block = _moe_block(
        geometry,
        layer_norm,
        sequence_mixer=_kda(geometry),
        emo=emo,
    )
    full_attention = _moe_block(
        geometry,
        layer_norm,
        sequence_mixer=_full_attention(geometry, layer_norm),
        emo=emo,
    )

    model = OLMoDDPModelConfig(
        name=TransformerType.moe_fused_v2,
        d_model=geometry.d_model,
        vocab_size=vocab_size,
        n_layers=geometry.n_layers,
        block=default_block,
        block_overrides={
            0: _dense_first_block(geometry, layer_norm),
            **{
                layer_idx: deepcopy(full_attention)
                for layer_idx in geometry.full_attention_layers
            },
        },
        lm_head=LMHeadConfig(
            layer_norm=deepcopy(layer_norm),
            bias=False,
            dtype=DType.float32,
        ),
        embedding_norm=deepcopy(layer_norm),
        dtype=DType.float32,
        init_method="normal",
        init_seed=INIT_SEED,
        init_std=INIT_STD,
        embed_scale=math.sqrt(geometry.d_model),
        tie_word_embeddings=False,
        two_batch_overlap=False,
        recompute_all_blocks_by_chunk=False,
        recompute_each_block=False,
        completedp=build_completedp_config(),
    )
    model.validate()

    resolved = model.resolved_block_configs
    actual_kda_layers = tuple(
        layer_idx
        for layer_idx, block in enumerate(resolved)
        if isinstance(block.sequence_mixer, KimiDeltaAttentionConfig)
    )
    actual_attention_layers = tuple(
        layer_idx
        for layer_idx, block in enumerate(resolved)
        if isinstance(block.sequence_mixer, AttentionConfig)
    )
    if actual_kda_layers != geometry.kda_layers:
        raise ValueError(
            f"{model_size} KDA layers changed: expected {geometry.kda_layers}, "
            f"found {actual_kda_layers}"
        )
    if actual_attention_layers != geometry.full_attention_layers:
        raise ValueError(
            f"{model_size} attention layers changed: expected "
            f"{geometry.full_attention_layers}, found {actual_attention_layers}"
        )
    if resolved[0].routed_experts is not None or resolved[0].latent_moe is not None:
        raise ValueError(f"{model_size} layer 0 must remain dense")
    for layer_idx, block in enumerate(resolved[1:], start=1):
        if (
            block.latent_moe is None
            or block.latent_moe.latent_dim != geometry.latent_dim
            or block.routed_experts is None
            or block.routed_experts.d_model != geometry.latent_dim
            or block.routed_experts.num_experts != geometry.num_routed_experts
            or block.routed_experts_router is None
            or block.routed_experts_router.d_model != geometry.d_model
            or block.routed_experts_router.top_k != TOP_K
        ):
            raise ValueError(
                f"{model_size} layer {layer_idx} is not canonical LatentMoE L=2"
            )

    # Exact guards apply to the production tokenizer vocabulary. Tests can use
    # another vocabulary to exercise construction without claiming parity.
    if vocab_size == VOCAB_SIZE:
        actual_counts = (
            model.num_active_params,
            model.num_active_non_embedding_params,
            model.num_params,
        )
        expected_counts = (
            geometry.expected_active_params,
            geometry.expected_active_non_embedding_params,
            geometry.expected_total_params,
        )
        if actual_counts != expected_counts:
            raise ValueError(
                f"Unexpected {model_size} parameter counts: expected "
                f"{expected_counts}, found {actual_counts}"
            )
    return model


def build_model_config_from_common(
    common,
    model_size: str,
    *,
    use_emo: bool,
) -> OLMoDDPModelConfig:
    """Adapter for :func:`olmo_core.internal.experiment.build_config`."""

    source_config = os.environ.get("OLMOE3_SOURCE_MODEL_CONFIG")
    if source_config:
        model = load_source_model_config(
            source_config,
            expected_vocab_size=common.tokenizer.padded_vocab_size(),
        )
        # Keep the source architecture, but the stage decides routing.
        apply_stage_routing(model, use_emo=use_emo)
        return model
    return build_model_config(
        model_size,
        eos_token_id=common.tokenizer.eos_token_id,
        use_emo=use_emo,
        vocab_size=common.tokenizer.padded_vocab_size(),
    )


def load_source_model_config(
    path: str | Path,
    *,
    expected_vocab_size: int,
) -> OLMoDDPModelConfig:
    """Load the exact architecture stored with a source-stage checkpoint.

    Continuation experiments may target a research architecture that is not the
    ladder's canonical family. Loading only the serialized ``model`` section
    preserves that architecture exactly while the stage workload independently
    supplies the new optimizer, data, scheduler, trainer, and callbacks.
    """

    path = Path(path)
    with path.open() as f:
        serialized = json.load(f)
    try:
        model_data = serialized["model"]
    except KeyError as exc:
        raise ValueError(f"{path} does not contain a top-level 'model' config") from exc
    _normalize_legacy_latent_moe_config(model_data)
    model = OLMoDDPModelConfig.from_dict(model_data)
    model.validate()
    if model.vocab_size != expected_vocab_size:
        raise ValueError(
            f"Source model vocab size {model.vocab_size:,} does not match the "
            f"stage tokenizer's padded vocab size {expected_vocab_size:,}"
        )
    return model


def apply_stage_routing(model: OLMoDDPModelConfig, *, use_emo: bool) -> None:
    """Apply a stage's EMO setting to every routed block of a loaded model config.

    Downstream stages run with EMO off; only EMO changes, so global load balancing
    and every other router setting stay as the source checkpoint trained them.
    """

    blocks = [model.block, *(model.block_overrides or {}).values()]
    routers = [
        router
        for block in blocks
        if (router := getattr(block, "routed_experts_router", None)) is not None
    ]
    if not routers:
        raise ValueError("Source model config has no routed MoE blocks")
    for router in routers:
        if use_emo:
            if router.emo is None:
                raise ValueError(
                    "This stage runs with EMO, but the source model config has an "
                    "EMO-free router; EMO pool settings can't be inferred"
                )
        else:
            router.emo = None


def _normalize_legacy_latent_moe_config(value: Any) -> None:
    """Normalize the pre-PR-799 LatentMoE field in saved model configs."""

    if isinstance(value, dict):
        latent_moe = value.get("latent_moe")
        if isinstance(latent_moe, dict) and "routed_expert_dim" in latent_moe:
            if "latent_dim" in latent_moe:
                raise ValueError(
                    "LatentMoE config contains both 'routed_expert_dim' and "
                    "'latent_dim'"
                )
            latent_moe["latent_dim"] = latent_moe.pop("routed_expert_dim")
        for child in value.values():
            _normalize_legacy_latent_moe_config(child)
    elif isinstance(value, list):
        for child in value:
            _normalize_legacy_latent_moe_config(child)


def parse_model_size(run_name: str) -> str:
    normalized = (
        run_name.lower()
        .replace("1.4b", "1p4b")
        .replace("3.5b", "3p5b")
    )
    for size in sorted(MODEL_SIZES, key=len, reverse=True):
        if re.search(rf"(?:^|[-_]){re.escape(size)}(?:$|[-_])", normalized):
            return size
    raise ValueError(f"Run name {run_name!r} must contain one of: {list(MODEL_SIZES)}")


def parse_chinchilla_multiplier(run_name: str) -> int:
    match = re.search(r"(?:^|[-_])cx(1|2|4|8)(?:$|[-_])", run_name.lower())
    if match is None:
        raise ValueError(f"Run name {run_name!r} must contain Cx1, Cx2, Cx4, or Cx8")
    return int(match.group(1))
