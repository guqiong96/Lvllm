# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from collections.abc import Callable, Iterable
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import torch

from vllm.distributed.eplb.eplb_state import EplbState
from vllm.logger import init_logger
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
)
from vllm.model_executor.layers.fused_moe.expert_map_manager import (
    ExpertMapManager,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsSink,
)
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    resolve_quant_method,
)
from vllm.model_executor.utils import copy_weight_, kernel_parameters
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts


logger = init_logger(__name__)

from vllm.utils.platform_utils import is_pin_memory_available
from vllm.envs import is_lk_moe_feature_enabled, is_lk_moe_cpu_layer, is_lk_moe_gpu_resident_layer, is_lk_moe_gpu_prefill_layer, get_gpu_prefill_min_batch_size, is_lk_moe_use_gpu_prefill, is_in_profile_run
from vllm.utils.lk_moe_env import (
    fill_lk_moe_config,
    get_forward_token_width,
    get_model_type_from_layer_name,
    get_gpu_prefill_engine,
    get_lk_moe_config,
    get_verify_resident,
    is_gpu_prefill_check,
    is_lk_moe_gpu_resident_layer,
    is_lk_pool_decode_enabled,
    is_lk_pool_det_split_enabled,
    is_lk_pool_enabled,
    is_lk_pool_explicit_sum_enabled,
    is_lk_pool_lane_join_enabled,
    is_lk_pool_layer,
    is_lk_pool_publish_age_enabled,
    is_lk_pool_row_contract_enabled,
    is_lk_pool_step_log_enabled,
    is_lk_prefill_debug,
    is_sync_stages,
    lk_pool_id,
    lk_pool_split_probe_enabled,
    regist_lk_pool_member,
    resolve_gpu_prefill_quant_for_layer,
)

# One [prefill] quant line per (requested, weights, resolved) triple.
_PREFILL_QUANT_LOGGED: set[tuple] = set()
# lk_moe GPU-prefill diagnostics (same switch SGLang uses), read through the
# central registry so no LK_* name is parsed twice.
_LK_PP_DEBUG = is_lk_prefill_debug()
# Read once, like _LK_PP_DEBUG above: a diagnostic switch is set before boot.
_GPU_PREFILL_CHECK = is_gpu_prefill_check()
# Boundary-check lines, keyed by (layer, shapes) so a long run says it once.
_GPU_PREFILL_CHECK_LOGGED: set[tuple] = set()

# Feeds cfg.group_max_len, which is the CPU group loop's chunk width
# (lk_moe moe_v2_impl.hpp: fwd_len = min(group_max_len, remaining)).
GROUP_CHUNK_MARGIN_ROWS = 128


def gpu_prefill_arg_problems(hidden_states, topk_weights, topk_ids, topk):
    """Check what the GPU-prefill tier is handed, before handing it over.

    The engine sizes every device read it issues from the ROW COUNT -- its first
    step is a device-to-host copy of ``rows * topk`` ints -- so a forward that
    hands over M rows of activations and M-1 rows of routing is a fault waiting
    on the allocator rather than a wrong number.  Whether it faults depends on
    what sits after the buffer, which is why the same request can run fine once
    and fault later; that is also why this belongs here and not in lk_moe: the
    row count is the caller's, and CUDA reports an asynchronous fault at whatever
    API call happens to be next, so the record worth keeping is the shape that
    was handed in.

    Returns ``(problems, detail)``.  ``detail`` always carries the slack the
    storage leaves past the view, since that is the number which decides whether
    an over-long read faults or merely reads a neighbour.
    """
    rows = hidden_states.size(0)
    problems = []
    detail = []
    for name, tensor in (("topk_ids", topk_ids), ("topk_weights", topk_weights)):
        if topk:
            want = rows * int(topk)
            if tensor.numel() != want:
                problems.append(
                    f"{name}: {tensor.numel()} elements for {rows} rows"
                    f" x topk {topk} = {want}"
                )
    for name, tensor in (
        ("hidden_states", hidden_states),
        ("topk_ids", topk_ids),
        ("topk_weights", topk_weights),
    ):
        if not tensor.is_contiguous():
            # Legal, but the tier's own marshalling copies it, and the copy is
            # what its kernels then read.
            problems.append(f"{name}: not contiguous (the tier copies it)")
        storage = tensor.untyped_storage()
        end = tensor.data_ptr() + tensor.numel() * tensor.element_size()
        slack = storage.data_ptr() + storage.nbytes() - end
        detail.append(
            f"{name}[{tuple(tensor.shape)}+{tensor.dtype}]@0x{tensor.data_ptr():x}"
            f" slack={slack}B"
        )
    # The epilogue clamps the expert output but not the routing weight it is
    # scaled by, so a NaN in either one silently drops every summand of the row.
    for name, tensor in (
        ("hidden_states", hidden_states),
        ("topk_weights", topk_weights),
    ):
        flat = ~torch.isfinite(tensor).reshape(-1)
        n_bad = int(flat.sum())
        if n_bad:
            stride = max(1, tensor.numel() // max(1, rows))
            problems.append(
                f"{name}: {n_bad} non-finite element(s), "
                f"first in row {int(flat.nonzero()[0]) // stride}"
            )
    return problems, " ".join(detail)


if is_lk_moe_feature_enabled():
    import  lk_moe  
    import triton
    from lk_moe._hybrid_gemv_kernel import (
        gather_rows, slot_table_fill, moe_gateup, reduce_gate, moe_down,
        reduce_down, join_split)
    from lk_moe._hybrid_gemv_16b import moe_down_16, moe_gateup_16
    logger.info("lk_moe module is available, lk::MOE implementation will be used")
else:
    logger.error("Failed to import lk_moe module or LK_MOE_HYBRID_ENABLED is not set to 1, lk::MOE implementation will not be available")


def lk_activation_type(activation, has_gate_proj: bool) -> int:
    """lk_moe's activation id for one MoE layer (the list in moe_v2_base.h).

    Anything unnamed answers silu, so a new MoEActivation is a wrong number
    here until it is added.
    """
    from vllm.model_executor.layers.fused_moe.config import MoEActivation

    if activation in (MoEActivation.SWIGLUOAI, MoEActivation.SWIGLUOAI_UNINTERLEAVE):
        return 1  # swigluoai
    if activation is MoEActivation.SITU:
        return 3  # softcap on the gate, soft clip on the up half
    if activation in (MoEActivation.GELU, MoEActivation.GELU_TANH) and has_gate_proj:
        return 4  # GeGLU; reads neither alpha nor limit
    if not has_gate_proj:
        return 2  # relu2
    return 0  # silu


def _lk_join_rows(lane_host, lane_dev, rows: int, hidden: int) -> None:
    """join_split over the first `rows` of both halves, into the host output."""
    join_split[(triton.cdiv(rows * hidden, 1024),)](
        RoutedExperts.output_gpu[:rows], lane_host[:rows],
        RoutedExperts.pool_gout[:rows], lane_dev[:rows],
        RoutedExperts.output_gpu[:rows],
        ROWS=rows, HIDDEN=hidden, BLOCK=1024,
        LANE_A=True, LANE_B=True)


def lk_lane_build_support() -> tuple[bool, bool]:
    """(the kernel takes LANE, the binding takes a lane pointer) for this build.

    The wheel is probed, not version-matched: an older _lk_moe_C has neither
    end, and a TypeError in the middle of a decode step is not how that should
    surface. pybind gives its methods no signature and lists the names in
    __doc__, so both readings are tried.
    """
    import inspect

    import lk_moe
    from lk_moe._hybrid_gemv_kernel import reduce_down

    has_lane_kw = "LANE" in inspect.signature(reduce_down.fn).parameters
    has_lane_arg = False
    for name in ("MOE_NVFP4", "MOE_BF16", "MOE_FP8", "MOE_WNA16", "MOE_MXFP4",
                 "MOE_FP16"):
        cls = getattr(lk_moe, name, None)
        cand = getattr(cls, "cpu_decode", None) if cls is not None else None
        if cand is None:
            continue
        try:
            has_lane_arg = "output_lane_gpu" in str(inspect.signature(cand))
        except (TypeError, ValueError):
            has_lane_arg = "output_lane_gpu" in str(getattr(cand, "__doc__", ""))
        break
    return has_lane_kw, has_lane_arg


def lk_lane_join() -> bool:
    """Whether a decode row is joined in fp64 and rounded once.

    It needs the row contract: that is what makes each half keep a residual
    worth joining. Asking for it on a build that cannot do it stops here rather
    than running the double-rounded configuration.
    """
    if not (_LK_POOL_LANE_JOIN and _LK_POOL_ROW_CONTRACT):
        return False
    ok = RoutedExperts._lane_join_ok
    if ok is None:
        has_lane_kw, has_lane_arg = lk_lane_build_support()
        ok = has_lane_kw and has_lane_arg
        if not ok:
            raise RuntimeError(
                "LK_POOL_LANE_JOIN was requested and the installed lk_moe "
                f"cannot do it (reduce_down LANE={has_lane_kw}, cpu_decode "
                "output_lane_gpu="
                f"{has_lane_arg}); the row contract alone still rounds each "
                "half on its own")
        RoutedExperts._lane_join_ok = ok
    return ok


def lk_row_contract(ngk: int, ks: int) -> tuple[int, int]:
    """What to publish so the host half stages a row in these same chunks.

    Off, the pair is (0, 0) and the host keeps its own order: what a run that
    did not ask for the contract used before it existed.
    """
    return (ngk, ks) if _LK_POOL_ROW_CONTRACT else (0, 0)


def lk_decode_rows_per_req(vllm_config, model_type: str) -> int:
    """Rows one decode step carries per request, for THIS layer's role.

    A dspark/dflash draft step runs its QUERIES as rows (num_query_tokens),
    not the target's 1+n verify width; the verify width never divides the
    draft's bs, so every draft batch looked like bs real tokens and the pool
    refused a step lk_moe's own qlen == real * rpt rule would have covered.
    """
    spec = vllm_config.speculative_config
    if spec is None or int(spec.num_speculative_tokens or 0) <= 0:
        return 1
    if model_type == "dspark":
        return int(spec.speculator_config.num_query_tokens)
    return 1 + int(spec.num_speculative_tokens)


# Pool-decode determinism: publish the claimed batch, and the GPU half
# stream-waits on that batch's copy fence before reading slots.
_LK_POOL_DET_SPLIT = bool(
    is_lk_moe_feature_enabled() and is_lk_pool_det_split_enabled()
)
_LK_POOL_PUBLISH_AGE = bool(
    is_lk_moe_feature_enabled() and is_lk_pool_publish_age_enabled()
)
_LK_POOL_SPLIT_PROBE = bool(
    is_lk_moe_feature_enabled() and lk_pool_split_probe_enabled()
)
_LK_POOL_ROW_CONTRACT = bool(
    is_lk_moe_feature_enabled() and is_lk_pool_row_contract_enabled()
)
_LK_POOL_EXPLICIT_SUM = bool(
    is_lk_moe_feature_enabled() and is_lk_pool_explicit_sum_enabled()
)
_LK_POOL_LANE_JOIN = bool(
    is_lk_moe_feature_enabled() and is_lk_pool_lane_join_enabled()
)
_LK_POOL_STEP_LOG = bool(
    is_lk_moe_feature_enabled() and is_lk_pool_step_log_enabled()
)
_LK_POOL_PROBE_N = 0
_LK_POOL_STEP_SEQ = 0
_LK_POOL_ROWS_PREV = (0, 0)
if is_lk_moe_feature_enabled():
    try:
        lk_moe.pool_set_det_split(_LK_POOL_DET_SPLIT)
    except Exception:
        pass
if is_lk_moe_feature_enabled() and is_lk_pool_publish_age_enabled():
    # A build that did not take the flag would leave python waiting on fences
    # nothing claims, so the read-back decides whether this run may continue.
    lk_moe.pool_set_publish_age(True)
    if not lk_moe.pool_publish_age():
        raise RuntimeError(
            "LK_POOL_PUBLISH_AGE was requested and the installed lk_moe did "
            "not take it")


def _uses_global_input_scale(
    quant_method: FusedMoEMethodBase, weight_name: str
) -> bool:
    return (
        getattr(quant_method, "use_global_sf", False) and "input_scale" in weight_name
    )


def _uses_reciprocal_nvfp4_global_scale(quant_method: FusedMoEMethodBase) -> bool:
    """compressed-tensors checkpoints store 1/global_scale where modelopt stores
    the scale itself, so the same kernel argument comes from the reciprocal."""
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
        CompressedTensorsW4A4Nvfp4MoEMethod,
    )

    return isinstance(quant_method, CompressedTensorsW4A4Nvfp4MoEMethod)


def _index_expert_mapping(
    mapping: list[tuple[str, str, int, str]],
) -> dict[str, list[tuple[str, str, int, str]]]:
    """Index by logical checkpoint ID, preserving entry order and EPLB replicas.

    An empty index keeps the full scan for unsupported mapping names.
    """
    mapping_by_expert: dict[str, list[tuple[str, str, int, str]]] = {}
    for entry in mapping:
        prefix, _, suffix = entry[1].partition(".")
        expert_key, sep, _ = suffix.partition(".")
        if (
            prefix != "experts"
            or not expert_key
            or (expert_key.isdecimal() and not sep)
        ):
            return {}
        if expert_key.isdecimal():
            mapping_by_expert.setdefault(expert_key, []).append(entry)
    return mapping_by_expert


class FusedMoeWeightScaleSupported(Enum):
    TENSOR = "tensor"
    CHANNEL = "channel"
    GROUP = "group"
    BLOCK = "block"


@PluggableLayer.register("routed_experts")
class RoutedExperts(PluggableLayer):
    """Container for routed expert weights and execution logic.

    This module owns the expert weight parameters (w13_weight, w2_weight, scales, etc.)
    and handles:
    - Loading checkpoint weights into parameters
    - Executing routed experts via quant_method.apply()
    """

    # Hash-routing table, owned by the gate.
    hash_indices_table: torch.Tensor | None = None
    # Pool-decode scratch sizing (set by _init_pool_decode; 1 = real rows only).
    _pool_verify_rows_mult = 1
    _lane_join_ok: bool | None = None

    def __init__(
        self,
        layer_name: str,
        params_dtype: torch.dtype,
        moe_config: FusedMoEConfig,
        quant_config: QuantizationConfig | None,
        expert_map_manager: ExpertMapManager,
        ckpt_gate_proj_name: str = "gate_proj",
        ckpt_down_proj_name: str = "down_proj",
        ckpt_up_proj_name: str | None = "up_proj",
        is_fused_checkpoint_transposed: bool = False,
        #
        # Extra params that are needed by quant_methods, pass along for now
        # Prefer getting these from other sources, e.g. moe_config or
        # router object
        #
        renormalize: bool = True,
        use_grouped_topk: bool = False,
        num_expert_group: int | None = None,
        topk_group: int | None = None,
        custom_routing_function: Callable | None = None,
        scoring_func: str = "softmax",
        routed_scaling_factor: float = 1.0,
        swiglu_limit: float | None = None,
        swiglu_alpha: float | None = None,
        swiglu_beta: float | None = None,
        e_score_correction_bias: torch.Tensor | None = None,
        apply_router_weight_on_input: bool = False,
        hash_indices_table: torch.Tensor | None = None,
    ):
        super().__init__()
        self.layer_name = layer_name
        self.moe_config = moe_config
        self.quant_config = quant_config
        self.ckpt_gate_proj_name = ckpt_gate_proj_name
        self.ckpt_down_proj_name = ckpt_down_proj_name
        self.ckpt_up_proj_name = ckpt_up_proj_name
        if moe_config.is_act_and_mul == (ckpt_up_proj_name is None):
            raise ValueError(
                f"{layer_name}: ckpt_up_proj_name={ckpt_up_proj_name!r} is "
                f"inconsistent with activation {moe_config.activation.value!r}. "
                "Gated MoE needs an up projection name; non-gated MoE must "
                "pass None."
            )
        self.is_fused_checkpoint_transposed = is_fused_checkpoint_transposed
        self.expert_map_manager = expert_map_manager
        self.hidden_size = moe_config.hidden_dim
        self.global_num_experts = moe_config.num_experts
        self.local_num_experts = moe_config.num_local_experts
        self.params_dtype = params_dtype

        # Register buffers for state_dict compatibility
        self.update_expert_map_info()

        self.rocm_aiter_fmoe_enabled = moe_config.rocm_aiter_fmoe_enabled

        # It would be good to eventually codify these in FusedMoEConfig
        # or some other config.
        self.top_k = self.moe_config.experts_per_token
        self.activation = self.moe_config.activation
        self.renormalize = renormalize
        self.use_grouped_topk = use_grouped_topk
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.custom_routing_function = custom_routing_function
        self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scaling_factor
        self.swiglu_limit = swiglu_limit
        self.swiglu_alpha = swiglu_alpha
        self.swiglu_beta = swiglu_beta
        self.e_score_correction_bias = e_score_correction_bias
        # Set by bind_routed_experts_capturer for monolithic kernels.
        self.routing_sink: RoutedExpertsSink | None = None
        self.apply_router_weight_on_input = apply_router_weight_on_input
        # The gate owns this Parameter: keep it out of this module's parameters.
        object.__setattr__(self, "hash_indices_table", hash_indices_table)
        # End random parameters
        self._loaded_expert_biases: set[str] = set()
        
        from vllm.config import get_current_vllm_config
        vllm_config = get_current_vllm_config()
        if vllm_config.model_config is not None:
            self.check_nan_in_output = (vllm_config.model_config.architecture in ["MiniMaxM3SparseForConditionalGeneration", "MiniMaxM2ForCausalLM", "Step3p5ForCausalLM"])
        else:
            self.check_nan_in_output = False
        
        self.has_gate_proj = self.moe_config.is_act_and_mul
        self.tp_size = self.moe_config.moe_parallel_config.tp_size
        self.tp_rank = self.moe_config.tp_rank
        # EP geometry comes from the MoE parallel config, the same source the EP
        # group is built from; asking the group here would need it to exist.
        self.ep_size = self.moe_config.moe_parallel_config.ep_size
        self.ep_rank = self.moe_config.moe_parallel_config.ep_rank
        
        self.max_num_seqs = self._get_max_num_seqs(vllm_config)
        
        self.is_gpu_resident_layer = is_lk_moe_gpu_resident_layer(self.layer_name) 
        self.is_gpu_prefill_layer = is_lk_moe_gpu_prefill_layer(self.layer_name)
        self.is_cpu_layer = is_lk_moe_cpu_layer(self.layer_name)
        if get_gpu_prefill_min_batch_size() > vllm_config.scheduler_config.max_num_batched_tokens:
            logger.error(
                f"gpu_prefill_min_batch_size ({get_gpu_prefill_min_batch_size()}) "
                f"must be less than or equal to max_num_batched_tokens "
                f"({vllm_config.scheduler_config.max_num_batched_tokens})"
            )
        # lk_moe's cfg.max_batch_size gets the CAP (max_num_batched_tokens),
        # not the inner chunk, or the driver leaves the single-pass arena path.
        self.moe_batch_size = vllm_config.scheduler_config.max_num_batched_tokens
        self.max_num_batched_tokens = get_forward_token_width(
            vllm_config.scheduler_config.max_num_batched_tokens
        )
        self.max_num_group_batch_size = self.get_max_num_group_batch_size()
        self.use_gpu_prefill = is_lk_moe_use_gpu_prefill()
        self._gpu_prefill_driver = None
        # Resolve the role HERE, while a head's build tag is live: a resident
        # draft registers nothing later, but is still asked its role later.
        self.model_type = get_model_type_from_layer_name(self.layer_name)
        # Pool membership: claim the census cell before anything asks whether this
        # layer is a member, and before fill_lk_moe_config reads lk_pool_id() back.
        if is_lk_pool_enabled() and not self.is_gpu_resident_layer:
            regist_lk_pool_member(self.layer_name, self.model_type)
        # Expert-pool decode GPU half: a draft is a member like a main layer,
        # told apart by cfg.is_draft, not by exclusion.
        self.is_pool_layer = is_lk_pool_layer(self.layer_name)
        self.pool_decode = is_lk_pool_decode_enabled() and self.is_pool_layer
        self._pool_layer_info = None
        self.max_running_requests = max(
            1, vllm_config.scheduler_config.max_num_seqs
        )
        self.speculative_num_draft_tokens = lk_decode_rows_per_req(
            vllm_config, self.model_type
        )
         
        moe_activation = self.moe_config.activation
        self.activation_type = lk_activation_type(moe_activation, self.has_gate_proj)

        self.quant_method = self._get_quant_method(
            self.layer_name,
            self.quant_config,
            self.moe_config,
        )

        # Only set when FSE go through online quantization, with pre-quantized routed.
        self.shared_expert_online_loader = None
        online_config = getattr(self.quant_config, "online_quantization_config", None)
        if (
            online_config is not None
            and self.expert_map_manager.num_fused_shared_experts > 0
        ):
            from vllm.model_executor.layers.quantization.online.shared_expert import (
                OnlineSharedExpertLoader,
            )

            self.shared_expert_online_loader = OnlineSharedExpertLoader(
                self.quant_config,
                online_config,
                self.quant_method,
                self.moe_config.shared_expert_prefix,
                self.moe_config.num_logical_experts,
                self.expert_map_manager.num_fused_shared_experts,
            )

        # Round up hidden size and update moe_config.
        # TODO: move roundup to _get_quant_method?
        self.hidden_size, self.intermediate_size_per_partition = (
            self.quant_method.maybe_roundup_sizes(
                self.hidden_size,
                self.moe_config.intermediate_size_per_partition,
                self.moe_config.in_dtype,
                self.moe_config.moe_parallel_config,
            )
        )
        self.moe_config.hidden_dim = self.hidden_size
        self.moe_config.intermediate_size_per_partition = (
            self.intermediate_size_per_partition
        )

        if (
            self.moe_config.moe_parallel_config.enable_eplb
            and not self.quant_method.supports_eplb
        ):
            # TODO: Add support for additional quantization methods.
            # The implementation for other quantization methods does not
            # contain essential differences, but the current quant API
            # design causes duplicated work when extending to new
            # quantization methods, so I'm leaving it for now.
            # If you plan to add support for more quantization methods,
            # please refer to the implementation in `Fp8MoEMethod`.
            raise NotImplementedError(
                f"EPLB is not supported {self.quant_method.__class__.__name__}."
            )

        moe_quant_params: dict[str, Any] = {
            "num_experts": moe_config.num_local_experts,
            "hidden_size": self.hidden_size,
            "unpadded_hidden_size": self.moe_config.hidden_dim_unpadded,
            "intermediate_size_per_partition": (
                self.moe_config.intermediate_size_per_partition
            ),
            "params_dtype": params_dtype,
            "weight_loader": self.weight_loader,
            "global_num_experts": moe_config.num_experts,
        }

        self.quant_method.create_weights(layer=self, **moe_quant_params)

        loader = self.shared_expert_online_loader
        if loader is not None and loader.stages_shared_experts:
            loader.create_staging(self, params_dtype, weight_loader=self.weight_loader)

        self._flag_padding_for_reload()

    def _flag_padding_for_reload(self) -> None:
        """Flag the params a direct reload zero-fills whole at begin; decided
        from the sizes at construction, before post-load processing."""
        c = self.moe_config
        inter = c.intermediate_size_per_partition
        if not (
            c.hidden_dim > (c.hidden_dim_unpadded or c.hidden_dim)
            or inter > (c.intermediate_size_per_partition_unpadded or inter)
            # The loader refills this padding too, but a load plan skips loader fills.
            or c.tp_shard_with_padding
        ):
            return
        # Per-expert scalars ((E,), (E, <=2)) aren't padded.
        for p in self._parameters.values():
            if p is not None and p.ndim > 1 and p.numel() > 2 * p.shape[0]:
                p.fill_on_reload = True

    # TODO(bnell): Temporary hack. Get rid of this.
    def _replace_quant_method(self, quant_method: FusedMoEMethodBase):
        self.quant_method = quant_method

    # TODO(bnell): Hack for elastic_ep. Get rid of this
    def _set_moe_config(self, new_moe_config: FusedMoEConfig):
        self.moe_config = new_moe_config
        self.global_num_experts = new_moe_config.num_experts
        # local experts?

    def _get_quant_method(
        self,
        prefix: str,
        quant_config: QuantizationConfig | None,
        moe_config: FusedMoEConfig,
    ) -> FusedMoEMethodBase:
        """Helper method to ensure quant_method is never None and
        of the proper type.
        """
        quant_method = None
        if quant_config is not None:
            quant_method = resolve_quant_method(quant_config, self, prefix)
        if quant_method is None:
            quant_method = UnquantizedFusedMoEMethod(moe_config)
        assert isinstance(quant_method, FusedMoEMethodBase)
        return quant_method

    def _ensure_moe_quant_config_init(self):
        if self.quant_method.moe_quant_config is None:
            # Note: the moe_quant_config can't be constructed until after
            # weight loading post processing.
            self.quant_method.moe_quant_config = (
                self.quant_method.get_fused_moe_quant_config(self)
            )

    @property
    def use_ep(self) -> bool:
        return self.moe_config.moe_parallel_config.use_ep

    @property
    def expert_map(self) -> torch.Tensor | None:
        # AITER fused-MoE kernels consume the 0/1 expert_mask; every other
        # backend consumes the canonical -1/local-slot map. Ask the active
        # experts kernel which it wants (only AITER sets consumes_expert_mask)
        # rather than keying on the global VLLM_ROCM_USE_AITER switch, which
        # does not reflect the per-layer kernel actually selected.
        moe_kernel = getattr(self.quant_method, "moe_kernel", None)
        if moe_kernel is not None and moe_kernel.fused_experts.consumes_expert_mask:
            return self.expert_mask
        return self._expert_map

    def update_expert_map_info(self):
        # Update local attributes from ExpertMapManager
        self.local_num_experts = self.expert_map_manager.local_num_experts
        self.expert_placement_strategy = self.expert_map_manager.placement_strategy
        self.register_buffer(
            "_expert_map", self.expert_map_manager.expert_map, persistent=False
        )
        self.register_buffer(
            "expert_mask", self.expert_map_manager.expert_mask, persistent=False
        )

        # Get routing tables from ExpertMapManager
        routing_tables = self.expert_map_manager.routing_tables
        if routing_tables is not None:
            # Register routing tables as buffers for this layer
            global_to_physical, physical_to_global, local_global = routing_tables
            self.register_buffer(
                "expert_global_to_physical", global_to_physical, persistent=False
            )
            self.register_buffer(
                "expert_physical_to_global", physical_to_global, persistent=False
            )
            self.register_buffer(
                "expert_local_to_global", local_global, persistent=False
            )

    def _expert_routing_tables(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        # Return cached routing tables if already registered as buffers
        if hasattr(self, "expert_global_to_physical"):
            return cast(
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
                (
                    self.expert_global_to_physical,
                    self.expert_physical_to_global,
                    self.expert_local_to_global,
                ),
            )
        return None

    def update_expert_map(self):
        # Update ExpertMapManager with new EP configuration
        # The moe_parallel_config (including ep_size and ep_rank)
        # should already be updated.
        # Note: ExpertMapManager.update() recalculates expert maps and
        # reinitializes routing tables internally.
        self.expert_map_manager.update(
            self.moe_config.moe_parallel_config,
            global_num_experts=self.global_num_experts,
        )

        # Update local attributes from ExpertMapManager
        self.update_expert_map_info()

    def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:
        """Map global expert ID to local expert ID."""
        return self.expert_map_manager.map_global_to_local(expert_id)

    #
    # Weight Loading Methods
    #

    @staticmethod
    def _to_scalar(loaded_weight: torch.Tensor) -> torch.Tensor:
        # Per-tensor scales arrive 0-D or as shape-(1,) (llm-compressor NVFP4);
        # reduce to a 0-D scalar. numel > 1 raises instead of broadcasting.
        return loaded_weight.reshape(())

    def _load_per_tensor_weight_scale(
        self,
        shard_id: str,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        expert_id: int,
    ):
        param_data = param.data
        # for per tensor weight quantization
        if shard_id in ("w1", "w3"):
            # We have to keep the weight scales of w1 and w3 because
            # we need to re-quantize w1/w3 weights after weight loading.
            idx = 0 if shard_id == "w1" else 1
            param_data[expert_id][idx] = self._to_scalar(loaded_weight)
        # If we are in the row parallel case (down_proj)
        elif shard_id == "w2":
            param_data[expert_id] = self._to_scalar(loaded_weight)

    def _load_combined_w13_weight_scale(
        self,
        shard_dim: int,
        loaded_weight: torch.Tensor,
        param: torch.Tensor,
        tp_rank: int,
    ):
        """Load w13 weight scales assuming that w1 weight scales and w3 weight
        scales are stored in the same loaded_weight tensor.
        """
        shard_size = param.shape[shard_dim]
        loaded_weight = loaded_weight.narrow(
            shard_dim, shard_size * tp_rank, shard_size
        )
        copy_weight_(param, loaded_weight)

    def _load_model_weight_or_group_weight_scale(
        self,
        shard_dim: int,
        expert_data: torch.Tensor,
        shard_id: str,
        loaded_weight: torch.Tensor,
        tp_rank: int,
        is_scale: bool = False,
    ):
        """Load grouped weight scales for group quantization or model weights

        Args:
            shard_dim: dimension to shard
            expert_data: parameter for a particular expert
            shard_id: either w1, w2, or w3
            loaded_weight: checkpoint weight to load into the param
            tp_rank: tensor parallel rank
            is_scale: whether padding should use unit scales instead of zero weights.

        """
        padded_tp = self.moe_config.tp_shard_with_padding
        if padded_tp:
            destination = expert_data
            if shard_id in ("w1", "w3") and self.moe_config.is_act_and_mul:
                half = destination.shape[shard_dim] // 2
                destination = destination.narrow(
                    shard_dim, 0 if shard_id == "w1" else half, half
                )
            shard_size = destination.shape[shard_dim]
            expected_size = (
                self.moe_config.intermediate_size
                * shard_size
                // self.moe_config.intermediate_size_per_partition
            )
            if loaded_weight.shape[shard_dim] != expected_size:
                raise ValueError(
                    "Block-aligned TP loading expects an unsharded checkpoint "
                    f"projection of size {expected_size}, got "
                    f"{loaded_weight.shape[shard_dim]}."
                )
            start = min(tp_rank * shard_size, expected_size)
            size = min(shard_size, expected_size - start)
            loaded_weight = loaded_weight.narrow(shard_dim, start, size)
            destination.fill_(1 if is_scale else 0)

        if shard_id == "w2":
            self._load_w2(
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                tp_rank=tp_rank,
                load_full=padded_tp,
            )
        elif shard_id in ("w1", "w3"):
            self._load_w13(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                tp_rank=tp_rank,
                load_full=padded_tp,
            )

    def _load_per_channel_weight_scale(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
        tp_rank: int,
    ):
        # for per channel weight quantization
        if shard_id == "w2":
            hidden_dim = self._get_hidden_dim(shard_dim, expert_data.ndim)
            expert_data = self._narrow_expert_data_for_padding(
                expert_data,
                loaded_weight,
                hidden_dim=hidden_dim,
                shard_dim=shard_dim,
            )
            copy_weight_(expert_data, loaded_weight)
        elif shard_id in ("w1", "w3"):
            self._load_w13(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                tp_rank=tp_rank,
            )

    @staticmethod
    def _get_hidden_dim(shard_dim: int, ndim: int) -> int:
        """Compute the hidden dimension index from the shard (intermediate)
        dimension and tensor rank.

        For 2D weight tensors the two data dims are (0, 1). For 3D tensors
        with an expert dimension at dim 0, they are (1, 2). `shard_dim`
        occupies one of these; the hidden dimension is the other.
        For 1D tensors (e.g. per-channel scales) returns 0.
        """
        if ndim < 2:
            return 0
        dim_a = ndim - 2
        dim_b = ndim - 1
        if shard_dim == dim_a:
            return dim_b
        if shard_dim == dim_b:
            return dim_a
        raise ValueError(
            f"shard_dim={shard_dim} is not a valid data dimension "
            f"for a {ndim}D tensor (expected {dim_a} or {dim_b})"
        )

    @staticmethod
    def _orient_fused_weight(
        fused_weight: torch.Tensor,
        is_fused_checkpoint_transposed: bool,
    ) -> torch.Tensor:
        """Normalise a fused expert tensor to the vLLM weight layout."""
        if is_fused_checkpoint_transposed:
            return fused_weight.transpose(-1, -2)
        return fused_weight

    @staticmethod
    def _narrow_expert_data_for_padding(
        expert_data: torch.Tensor,
        loaded_weight: torch.Tensor,
        hidden_dim: int,
        shard_dim: int | None = None,
    ) -> torch.Tensor:
        """Narrow expert_data to match loaded_weight for padded dimensions.

        When backends (e.g., DeepEP) round up hidden_size, weight parameters
        are larger than checkpoint weights. Narrow the padded hidden dimension
        before copying. Similarly, when padding occurs on the shard
        (intermediate) dimension (e.g. for MXFP4 GEMM), narrow that dimension
        as well.

        Args:
            expert_data: The (possibly padded) parameter tensor to narrow.
            loaded_weight: The checkpoint weight tensor with original size.
            hidden_dim: The dimension index corresponding to hidden_size.
                Must be non-negative.
            shard_dim: The dimension index corresponding to the shard
                (intermediate) dimension. Defaults to `None`.

        """
        dims = (hidden_dim,) if shard_dim is None else (hidden_dim, shard_dim)
        if loaded_weight.ndim > 0:
            for dim in dims:
                if (
                    0 <= dim < expert_data.ndim
                    and dim < loaded_weight.ndim
                    and expert_data.shape[dim] > loaded_weight.shape[dim]
                ):
                    expert_data = expert_data.narrow(dim, 0, loaded_weight.shape[dim])
        return expert_data

    def _load_w13(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
        tp_rank: int,
        load_full: bool = False,
    ):
        # Index the loaded weight for tp sharding.
        # gate_up_proj: "MergedColumnParallel", so tp sharding on output_dim
        if self.moe_config.is_act_and_mul:
            shard_size = expert_data.shape[shard_dim] // 2
        else:
            shard_size = expert_data.shape[shard_dim]
        # Only narrow if the loaded_weight is not a scalar (0-dim tensor)
        # and we're not loading the full weight
        if not load_full and loaded_weight.ndim > 0:
            # When the parameter has been padded (e.g. MXFP4 rounding up
            # intermediate_size_per_partition), shard_size is the padded
            # size.  Compute the offset into the checkpoint weight using
            # the *unpadded* per-rank size so that every TP rank lands at
            # the correct slice.
            tp_size = self.moe_config.moe_parallel_config.tp_size
            loaded_per_rank = loaded_weight.shape[shard_dim] // tp_size
            start_offset = loaded_per_rank * tp_rank
            available = loaded_weight.shape[shard_dim] - start_offset
            if available <= 0:
                # If there is no available weight to load for this TP rank
                # (can happen on last TP rank with padding), we can skip
                # loading and return early
                return
            narrow_size = min(loaded_per_rank, available)
            loaded_weight = loaded_weight.narrow(shard_dim, start_offset, narrow_size)
        # Narrow parameter and load.
        # w1, gate_proj: Load into first logical weight of w13.
        if shard_id == "w1":
            expert_data = expert_data.narrow(shard_dim, 0, shard_size)
        # w3, up_proj: Load into second logical weight of w13.
        else:
            assert shard_id == "w3"
            expert_data = expert_data.narrow(shard_dim, shard_size, shard_size)
        hidden_dim = self._get_hidden_dim(shard_dim, expert_data.ndim)
        expert_data = self._narrow_expert_data_for_padding(
            expert_data,
            loaded_weight,
            hidden_dim=hidden_dim,
            shard_dim=shard_dim,
        )
        copy_weight_(expert_data, loaded_weight)

    def _load_w2(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        loaded_weight: torch.Tensor,
        tp_rank: int,
        load_full: bool = False,
    ):
        # Index the loaded weight for tp sharding.
        # down_proj: "RowParallel" so tp sharding on input_dim
        # Padded TP weights have already been sliced by the grouped loader.
        if not load_full and loaded_weight.ndim > 0:
            # Same padding fix as _load_w13: use unpadded per-rank size.
            tp_size = self.moe_config.moe_parallel_config.tp_size
            loaded_per_rank = loaded_weight.shape[shard_dim] // tp_size
            start_offset = loaded_per_rank * tp_rank
            available = loaded_weight.shape[shard_dim] - start_offset
            if available <= 0:
                # If there is no available weight to load for this TP rank
                # (can happen on last TP rank with padding), we can skip
                # loading and return early
                return
            narrow_size = min(loaded_per_rank, available)
            loaded_weight = loaded_weight.narrow(shard_dim, start_offset, narrow_size)
        # w2, down_proj: Load into only logical weight of w2.
        hidden_dim = self._get_hidden_dim(shard_dim, expert_data.ndim)
        expert_data = self._narrow_expert_data_for_padding(
            expert_data,
            loaded_weight,
            hidden_dim=hidden_dim,
            shard_dim=shard_dim,
        )
        if (
            loaded_weight.device.type == "cpu"
            and expert_data.device.type == "cuda"
            and not expert_data.is_contiguous()
            and expert_data.ndim == 2
        ):
            # A strided CPU-to-CUDA copy can allocate a full-shard CUDA
            # temporary. Make the TP slice contiguous on CPU and copy rows
            # in chunks to limit the temporary used for the padded view.
            loaded_weight = loaded_weight.contiguous()
            num_chunks = max(cdiv(loaded_weight.nbytes, 1 << 20), 1)
            for dst, src in zip(
                expert_data.chunk(num_chunks, dim=0),
                loaded_weight.chunk(num_chunks, dim=0),
            ):
                copy_weight_(dst, src)
            return
        copy_weight_(expert_data, loaded_weight)

    def _load_single_value(
        self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, expert_id: int
    ):
        param_data = param.data

        # Used for both scalar input_scale and the size-2 `weight_shape`
        # param (compressed-tensors). Assign directly so both shapes load;
        # _to_scalar's reshape(()) would reject the size-2 weight_shape.
        param_data[expert_id] = loaded_weight

    @overload
    def weight_loader(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: Literal[False],
    ) -> None: ...

    @overload
    def weight_loader(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: Literal[True],
    ) -> bool: ...

    def weight_loader(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ) -> bool | None:
        quant_config_name = self.quant_config and self.quant_config.get_name()
        if quant_config_name == "gpt_oss_mxfp4":
            # (FIXME) for gpt-oss all experts are combined
            if "bias" in weight_name:
                dim1 = loaded_weight.shape[1]
                copy_weight_(param.data[:, :dim1], loaded_weight)
            else:
                dim1 = loaded_weight.shape[1]
                dim2 = loaded_weight.shape[2]
                copy_weight_(param.data[:, :dim1, :dim2], loaded_weight)
            return True if return_success else None

        from vllm.model_executor.layers.quantization.online.moe_base import (
            OnlineMoEMethodBase,
        )

        base_quant_method = self.quant_method

        # In case online MOE re-quantization is used, loading is handled
        # by the original quant method.
        if (
            isinstance(base_quant_method, OnlineMoEMethodBase)
            and base_quant_method.requantization_source is not None
        ):
            assert isinstance(
                base_quant_method.requantization_source, FusedMoEMethodBase
            )
            base_quant_method = base_quant_method.requantization_source

        quant_method_name = base_quant_method.__class__.__name__
        global_expert_id = expert_id
        num_global_experts = (
            self.moe_config.num_experts
            + self.expert_map_manager.num_fused_shared_experts
        )
        # `num_experts` counts logical and redundant experts; fused shared
        # slots are appended after them.
        # Expert substitution checkpoints name retained experts by their
        # logical ID, which is not bounded by the number of allocated slots.
        expert_substitution = getattr(self, "expert_substitution", None)
        if expert_substitution is not None:
            num_global_experts = (
                expert_substitution.num_logical_experts
                + self.expert_map_manager.num_fused_shared_experts
            )
        assert global_expert_id < num_global_experts, (
            f"Expert id {global_expert_id} is out of range for "
            f"{self.layer_name}; expected < {num_global_experts}"
        )
        expert_id = self._map_global_expert_id_to_local_expert_id(global_expert_id)

        use_global_sf = _uses_global_input_scale(base_quant_method, weight_name)

        if expert_id == -1 and not use_global_sf:
            # Failed to load this param since it's not local to this rank
            return False if return_success else None
        # Hereafter, `expert_id` is local physical id

        if self.shared_expert_online_loader is not None:
            param, expert_id, loaded = self.shared_expert_online_loader.load(
                self,
                param,
                loaded_weight,
                weight_name,
                shard_id,
                global_expert_id,
                expert_id,
            )
            if loaded is not None:
                return loaded if return_success else None

        # is_transposed: if the dim to shard the weight
        # should be flipped. Required by GPTQ/AWQ (K-first format).
        # should be whatever dimension intermediate_size_per_partition is
        is_transposed = getattr(param, "is_transposed", False)

        # compressed-tensors checkpoints with packed weights are stored flipped
        # TODO (mgoin): check self.quant_method.quant_config.quant_format
        # against known CompressionFormat enum values that have this quality
        if (
            quant_method_name
            in (
                "CompressedTensorsWNA16MoEMethod",
                "CompressedTensorsW4A16FlydslMoEMethod",
            )
            and is_transposed
        ):
            # Transpose on the parameter's device: a CPU transpose of the
            # mmap view reads the file column-wise, which is very slow on
            # NFS. The contiguous .to() reads it sequentially.
            loaded_weight = loaded_weight.to(param.device).t().contiguous()

        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"shard_id must be ['w1','w2','w3'] but got {shard_id}.")

        # Fetch the dim to shard the parameter/loaded weight
        # based on the shard id. This will be whatever
        # dimension intermediate_size_per_partition is used.
        SHARD_ID_TO_SHARDED_DIM = {"w1": 0, "w2": 1, "w3": 0}
        shard_dim = SHARD_ID_TO_SHARDED_DIM[shard_id]
        if is_transposed:
            shard_dim = int(not shard_dim)

        full_load = len(loaded_weight.shape) == 3
        if full_load:
            shard_dim += 1

        expert_data = param.data if full_load else param.data[expert_id]

        if "bias" in weight_name:
            self._loaded_expert_biases.add(weight_name.rsplit(".", 1)[-1])
            if shard_id == "w2":
                expert_data = self._narrow_expert_data_for_padding(
                    expert_data,
                    loaded_weight,
                    hidden_dim=0,
                )
                # w2 is row-parallel: its bias is added before the TP
                # all-reduce, so only one rank may hold it.
                if self.moe_config.tp_rank != 0:
                    loaded_weight = torch.zeros_like(loaded_weight)
                copy_weight_(expert_data, loaded_weight)
            else:
                self._load_w13(
                    shard_id=shard_id,
                    shard_dim=0,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    tp_rank=self.moe_config.tp_rank,
                )
            return True if return_success else None

        # Case input scale: input_scale loading is only supported for fp8
        if "input_scale" in weight_name:
            # this is needed for compressed-tensors only
            loaded_weight = loaded_weight.to(param.data.device)

            # ModelOpt and Quark NVFP4 store w13 input scales as two logical
            # shards. The generic assignment below would broadcast w1/w3 into
            # the whole expert row, so the second shard would overwrite the
            # first, and the layerwise loader would count each scalar twice.
            if (
                (
                    "ModelOpt" in quant_method_name
                    or quant_method_name == "QuarkNvfp4MoEMethod"
                )
                and param.data.ndim == 2
                and shard_id in ("w1", "w3")
            ):
                scale_expert_id = global_expert_id if use_global_sf else expert_id
                scale_shard_id = 0 if shard_id == "w1" else 1
                param.data[scale_expert_id][scale_shard_id] = self._to_scalar(
                    loaded_weight
                )
                return True if return_success else None

            if (
                "compressed" in quant_method_name.lower()
                and param.data[expert_id] != 1
                and (param.data[expert_id] - loaded_weight).abs() > 1e-5
            ):
                raise ValueError(
                    "input_scales of w1 and w3 of a layer "
                    f"must be equal. But got {param.data[expert_id]} "
                    f"vs. {loaded_weight}"
                )

            self._load_single_value(
                param=param,
                loaded_weight=loaded_weight,
                expert_id=global_expert_id if use_global_sf else expert_id,
            )
            return True if return_success else None

        # TODO @dsikka: ModelOpt should follow the proper MoE loading pattern
        if "ModelOpt" in quant_method_name:
            # Determine per-tensor weight scale patterns based on variant
            # Use the dedicated method instead of brittle string matching
            uses_weight_scale_2 = base_quant_method.uses_weight_scale_2_pattern()
            quant_method = getattr(param, "quant_method", None)

            # Call _load_per_tensor_weight_scale() to load per-tensor (scalar)
            # weights scales.
            # Input scales are always per-tensor.
            # Weight scales: FP4 uses "weight_scale_2" and FP8 uses
            # "weight_scale" for per-tensor scales.
            # NOTE: ModelOpt MXFP8 MoE uses block scales in weight_scale
            # tensors (quant_method=BLOCK), so those must not be treated
            # as per-tensor scalars here.
            is_block_weight_scale = (
                "weight_scale" in weight_name
                and quant_method == FusedMoeWeightScaleSupported.BLOCK.value
            )
            is_per_tensor = (
                "weight_scale_2" in weight_name
                if uses_weight_scale_2
                else "weight_scale" in weight_name
            ) or "input_scale" in weight_name
            is_per_tensor = is_per_tensor and not is_block_weight_scale
            if is_per_tensor:
                self._load_per_tensor_weight_scale(
                    shard_id=shard_id,
                    param=param,
                    loaded_weight=loaded_weight,
                    expert_id=expert_id,
                )
                return True if return_success else None

            # If the weight is w13_weight_scale and w13_weight_scales are
            # combined into single loaded_weight, call
            # _load_combined_w13_weight_scale() to load it.
            # This is checked by comparing the hidden_out dims of the
            # loaded_weight and the param.
            if "w13_weight_scale" in weight_name:
                loaded_weight_hidden_out = loaded_weight.shape[-2]
                param_hidden_out = param.data.shape[-2] * self.moe_config.tp_size
                if loaded_weight_hidden_out == param_hidden_out:
                    self._load_combined_w13_weight_scale(
                        shard_dim=shard_dim,
                        loaded_weight=loaded_weight,
                        param=expert_data,
                        tp_rank=self.moe_config.tp_rank,
                    )
                    return True if return_success else None

            # For other weights, call _load_model_weight_or_group_weight_scale()
            # to load it.
            if "weight" in weight_name:
                self._load_model_weight_or_group_weight_scale(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    tp_rank=self.moe_config.tp_rank,
                )
            return True if return_success else None

        # Case weight scales, zero_points and offset, weight/input global scales
        if "scale" in weight_name or "zero" in weight_name or "offset" in weight_name:
            # load the weight scales and zp based on the quantization scheme
            # supported weight scales/zp can be found in
            # FusedMoeWeightScaleSupported
            # TODO @dsikka: once hardened, refactor to use vLLM Parameters
            # specific to each case
            quant_method = getattr(param, "quant_method", None)
            if quant_method == FusedMoeWeightScaleSupported.CHANNEL.value:
                self._load_per_channel_weight_scale(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    tp_rank=self.moe_config.tp_rank,
                )
            elif quant_method in [
                FusedMoeWeightScaleSupported.GROUP.value,
                FusedMoeWeightScaleSupported.BLOCK.value,
            ]:
                scale_refine = getattr(base_quant_method, "weight_scale_refine", None)
                if (
                    quant_method == FusedMoeWeightScaleSupported.BLOCK.value
                    and scale_refine is not None
                ):
                    # FP8 block scales are stored per (block_n, block_k) tile
                    # of the unsharded weight, while the TP-sharded parameters
                    # use a refined block grid (see Fp8MoEMethod). Upsample the
                    # scales to the refined grid (lossless: the refined block
                    # divides the checkpoint block) so per-rank slicing stays
                    # exact. Dim -2 is the weight's N dim, dim -1 is K.
                    loaded_weight = loaded_weight.repeat_interleave(
                        scale_refine[0], dim=-2
                    ).repeat_interleave(scale_refine[1], dim=-1)
                self._load_model_weight_or_group_weight_scale(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    tp_rank=self.moe_config.tp_rank,
                    is_scale=True,
                )
            elif quant_method == FusedMoeWeightScaleSupported.TENSOR.value:
                self._load_per_tensor_weight_scale(
                    shard_id=shard_id,
                    param=param,
                    loaded_weight=loaded_weight,
                    expert_id=expert_id,
                )
            else:
                WEIGHT_SCALE_SUPPORTED = [e.value for e in FusedMoeWeightScaleSupported]
                raise ValueError(
                    f"quant method must be one of {WEIGHT_SCALE_SUPPORTED}"
                )
            return True if return_success else None

        # Case weight_shape
        if "weight_shape" in weight_name:
            # only required by compressed-tensors
            self._load_single_value(
                param=param, loaded_weight=loaded_weight, expert_id=expert_id
            )
            return True if return_success else None

        # Case model weights
        if "weight" in weight_name:
            self._load_model_weight_or_group_weight_scale(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                tp_rank=self.moe_config.tp_rank,
            )
            return True if return_success else None

        return False if return_success else None

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        expert_mapping = self.get_expert_mapping(include_fused=True)
        mapping_by_expert = _index_expert_mapping(expert_mapping)
        quant_method = getattr(self, "quant_method", None)
        source_method = getattr(quant_method, "requantization_source", None)

        for expert_name, loaded_weight in weights:
            # checkpoint names do not depend on LoRA wrapping; accept PEFT's too
            qual_name = f"{self.layer_name}.{expert_name.replace('.base_layer.', '.')}"
            has_single_experts_component = qual_name.count("experts.") == 1
            expert_key = qual_name.partition("experts.")[2].partition(".")[0]
            named_expert = (
                mapping_by_expert.get(expert_key)
                if has_single_experts_component
                else None
            )
            # Checkpoint tensors may stack every expert under the module
            # name without a per-expert index (``experts.gate_up_proj...``);
            # they carry all experts in one tensor whatever their rank.
            is_module_fused = has_single_experts_component and not (
                expert_key.isdecimal()
            )
            # Encoded per-expert [N, K / block_size, bytes_per_block] weights
            # have the same rank as fused [E, N, K] weights. An explicit expert
            # name identifies the per-expert layout without treating N as E.
            is_fused = named_expert is None and (
                loaded_weight.dim() == 3 or is_module_fused
            )
            # Fused tensors and ambiguous names keep the full mapping.
            candidates = expert_mapping
            if not is_fused and has_single_experts_component:
                candidates = named_expert or expert_mapping

            matched = False
            for param_name, weight_name, expert_id, shard_id in candidates:
                if weight_name not in qual_name:
                    if matched and is_fused:
                        # Fused tensors use the first contiguous run of matches.
                        break
                    continue
                matched = True
                is_per_expert_fused_w13 = (
                    not is_fused
                    and shard_id in {"w1", "w3"}
                    and any(
                        f".{fused_name}." in qual_name
                        for fused_name in ("gate_up_proj", "w13")
                    )
                )
                weight_name = qual_name.replace(weight_name, param_name)
                if (
                    named_expert is not None
                    and source_method is not None
                    and self._map_global_expert_id_to_local_expert_id(expert_id) == -1
                    and not _uses_global_input_scale(source_method, weight_name)
                ):
                    continue
                # Stacked MoNE checkpoints use gate_up_proj.weight_packed.
                # Mapping gate_up_proj to w13_weight leaves an extra "weight.":
                # w13_weight.weight_packed must become w13_weight_packed.
                # Fused biases still require the model's weight mapper.
                if not weight_name.endswith(".bias"):
                    weight_name = weight_name.replace(".w13_weight.", ".w13_").replace(
                        ".w2_weight.", ".w2_"
                    )
                param_name = weight_name.removeprefix(f"{self.layer_name}.")
                if self.shared_expert_online_loader is not None:
                    param_name = self.shared_expert_online_loader.redirect_param_name(
                        param_name, shard_id, expert_id
                    )
                param = getattr(self, param_name, None)
                if param is None:
                    if param_name.endswith(("w13_bias", "w2_bias")):
                        continue
                    raise AttributeError(
                        f"Layer {self.layer_name} has no parameter {param_name!r} "
                        f"for checkpoint weight {qual_name!r}"
                    )
                if is_fused:
                    quant_method = getattr(param, "quant_method", None)
                    # Block scales share the weight's two-dimensional layout.
                    # Other quantization metadata can use independent layouts.
                    uses_weight_layout = (
                        "scale" not in weight_name
                        or quant_method == FusedMoeWeightScaleSupported.BLOCK.value
                    )
                    # w1 and w3 share one fused tensor; use a local copy so the
                    # transpose below doesn't mutate loaded_weight across
                    # iterations (else w3 is transposed twice and wrongly chunked)
                    fused_weight = self._orient_fused_weight(
                        loaded_weight,
                        self.is_fused_checkpoint_transposed and uses_weight_layout,
                    )
                    if shard_id in {"w1", "w3"} and self.moe_config.is_act_and_mul:
                        # Repurpose expert_id for deconcatenating w1 and w3
                        experts_shard = fused_weight.chunk(2, dim=1)[expert_id]
                    else:
                        experts_shard = fused_weight
                    start = 0
                elif is_per_expert_fused_w13:
                    shard_index = 0 if shard_id == "w1" else 1
                    experts_shard = loaded_weight.chunk(2, dim=0)[
                        shard_index
                    ].unsqueeze(0)
                    start = expert_id
                else:
                    # loaded_weight is a single expert weight, so we add a dummy expert
                    # dimension to unify the loading logic with the fused case
                    experts_shard = loaded_weight.unsqueeze(0)
                    start = expert_id

                # Unified loading logic for fused and non-fused experts
                loaded_experts = experts_shard.unbind()
                if is_fused:
                    # Redundant physical experts replicate their logical one.
                    physical_to_logical = (
                        EplbState.build_initial_global_physical_to_logical_map(
                            len(loaded_experts),
                            self.moe_config.num_experts
                            - self.moe_config.num_logical_experts,
                        )
                    )
                    loaded_experts = [loaded_experts[i] for i in physical_to_logical]
                for expert_id, loaded_expert in enumerate(loaded_experts, start=start):
                    success = param.weight_loader(
                        param=param,
                        loaded_weight=loaded_expert,
                        weight_name=weight_name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                        return_success=True,
                    )
                    if success:
                        logger.debug(
                            "Loaded expert %d of shard %s into %s for layer %s",
                            expert_id,
                            shard_id,
                            param_name,
                            self.layer_name,
                        )
                        yield param_name

    def get_expert_mapping(
        self,
        ckpt_gate_proj_name: str | None = None,
        ckpt_down_proj_name: str | None = None,
        ckpt_up_proj_name: str | None = None,
        include_fused: bool = False,
    ) -> list[tuple[str, str, int, str]]:
        moe_config = self.moe_config
        num_fused_shared_experts = self.expert_map_manager.num_fused_shared_experts
        num_redundant_experts = moe_config.num_experts - moe_config.num_logical_experts
        return self.build_expert_params_mapping(
            ckpt_gate_proj_name or self.ckpt_gate_proj_name,
            ckpt_down_proj_name or self.ckpt_down_proj_name,
            ckpt_up_proj_name or self.ckpt_up_proj_name,
            num_experts=moe_config.num_logical_experts + num_fused_shared_experts,
            num_redundant_experts=num_redundant_experts,
            routed_experts_prefix="",
            include_fused=include_fused,
            is_gated=moe_config.is_act_and_mul,
        )

    @staticmethod
    def make_expert_params_mapping(
        model: torch.nn.Module,
        ckpt_gate_proj_name: str,
        ckpt_down_proj_name: str,
        ckpt_up_proj_name: str | None,
        num_experts: int,
        num_redundant_experts: int = 0,
        routed_experts_prefix: str = "routed_experts",
    ) -> list[tuple[str, str, int, str]]:
        """Build the expert mapping, detecting the LoRA `base_layer.` prefix by
        scanning `model`'s parameters.

        Legacy entry point for models that still hand-roll `load_weights`; the
        `RoutedExperts` weight loader uses `get_expert_mapping` instead, which
        matches plain checkpoint names whatever the LoRA wrapping.
        See `build_expert_params_mapping` for the returned tuple format.
        """
        has_base_layer = any(".base_layer." in n for n, _ in model.named_parameters())
        prefix = "base_layer." if has_base_layer else ""
        # These loaders index ``params_dict[full_name]``, so both sides get it.
        mapping = RoutedExperts.build_expert_params_mapping(
            ckpt_gate_proj_name,
            ckpt_down_proj_name,
            ckpt_up_proj_name,
            num_experts,
            num_redundant_experts,
            routed_experts_prefix,
            lora_base_layer_prefix=prefix,
            lora_base_layer_prefix_on_param_name=prefix,
        )

        # All MoE layers of a model share the same FSE and quantization setup.
        routed_experts = next(
            (m for m in model.modules() if isinstance(m, RoutedExperts)), None
        )
        if routed_experts is None or routed_experts.shared_expert_online_loader is None:
            return mapping
        return routed_experts.shared_expert_online_loader.redirect_mapping(mapping)

    @staticmethod
    def build_expert_params_mapping(
        ckpt_gate_proj_name: str,
        ckpt_down_proj_name: str,
        ckpt_up_proj_name: str | None,
        num_experts: int,
        num_redundant_experts: int = 0,
        routed_experts_prefix: str = "routed_experts",
        lora_base_layer_prefix: str = "",
        lora_base_layer_prefix_on_param_name: str = "",
        include_fused: bool = False,
        is_gated: bool = True,
    ) -> list[tuple[str, str, int, str]]:
        """Create expert parameter mapping for weight loading with redundant experts.

        This mapping handles the physical-to-logical expert ID conversion needed
        when loading weights with EPLB redundant experts.

        Args:
            ckpt_gate_proj_name: Name of gate projection in checkpoint
            ckpt_down_proj_name: Name of down projection in checkpoint
            ckpt_up_proj_name: Name of up projection in checkpoint
            num_experts: Number of logical (non-redundant) experts
            num_redundant_experts: Number of redundant experts
            lora_base_layer_prefix: LoRA `base_layer.` prefix for the
                `weight_name` (checkpoint) side
            lora_base_layer_prefix_on_param_name: same, for the `param_name`
                side (`make_expert_params_mapping` indexes live names)
            include_fused: Prepend the fused pre-fused-checkpoint entries
            is_gated: Whether w13 holds gate and up (gated activation) or a
                single up projection. Selects the fused checkpoint layout.
            routed_experts_prefix: Prefix of the routed experts submodule

        Returns:
            List of tuples (param_name, weight_name, expert_id, shard_id)
            where:
            - param_name: Parameter name in the layer
            - weight_name: Weight name in checkpoint
            - expert_id: Physical expert ID
            - shard_id: Shard identifier (w1, w2, w3)

        """
        num_physical_experts = num_experts + num_redundant_experts

        # In the returned mapping:
        # - `expert_id` is the physical expert id
        # - `weight_name` contains the weight name of the logical expert
        # So that we should map the expert id to logical in `weight_name`
        physical_to_logical_map = (
            EplbState.build_initial_global_physical_to_logical_map(
                num_experts, num_redundant_experts
            )
        )

        if routed_experts_prefix != "":
            routed_experts_prefix = f"{routed_experts_prefix}."

        w13 = (
            f"experts.{lora_base_layer_prefix_on_param_name}{routed_experts_prefix}w13_"
        )
        w2 = f"experts.{lora_base_layer_prefix_on_param_name}{routed_experts_prefix}w2_"

        fused_mapping = []
        if include_fused:
            gate_up = None
            w13_shards: tuple[str, ...] = ("w1", "w3")
            if not is_gated:
                # Non-gated: the stacked checkpoint tensor is the up projection
                # itself, nothing to split into gate and up.
                gate_up = ckpt_gate_proj_name
                w13_shards = ("w1",)
            elif ckpt_gate_proj_name == "gate_proj" and ckpt_up_proj_name == "up_proj":
                gate_up = "gate_up_proj"
            elif ckpt_gate_proj_name == "w1" and ckpt_up_proj_name == "w3":
                gate_up = "w13"
            else:
                logger.warning(
                    "Unexpected gate/up projection names: %s, %s. "
                    "Fused gate/up mapping will be skipped.",
                    ckpt_gate_proj_name,
                    ckpt_up_proj_name,
                )
            if gate_up is not None:
                fused_mapping = [
                    # (param_name, weight_name, expert_id, shard_id)
                    # expert_id doubles as the chunk index when splitting w13.
                    *(
                        (f"{w13}weight", f"experts.{gate_up}", chunk, shard_id)
                        for chunk, shard_id in enumerate(w13_shards)
                    ),
                    (f"{w2}weight", f"experts.{ckpt_down_proj_name}", 0, "w2"),
                ]
            if gate_up is not None and is_gated:
                # Per-expert gate_up_proj tensors; the non-gated equivalent is
                # already covered by the per-expert mapping below.
                fused_mapping.extend(
                    (
                        w13,
                        (
                            f"experts.{physical_to_logical_map[expert_id]}."
                            f"{gate_up}.{lora_base_layer_prefix}"
                        ),
                        expert_id,
                        shard_id,
                    )
                    for expert_id in range(num_physical_experts)
                    for shard_id in ("w1", "w3")
                )

        per_expert_mapping = [
            # (param_name, weight_name, expert_id, shard_id)
            (
                w13 if weight_name in [ckpt_gate_proj_name, ckpt_up_proj_name] else w2,
                f"experts.{physical_to_logical_map[expert_id]}.{weight_name}.{lora_base_layer_prefix}",
                expert_id,
                shard_id,
            )
            for expert_id in range(num_physical_experts)
            for shard_id, weight_name in [
                ("w1", ckpt_gate_proj_name),
                ("w2", ckpt_down_proj_name),
                ("w3", ckpt_up_proj_name),
            ]
            if weight_name is not None
        ]

        return fused_mapping + per_expert_mapping

    def get_expert_weights(self) -> Iterable[torch.Tensor]:
        def _maybe_make_contiguous(
            name: str, p: torch.nn.Parameter
        ) -> torch.nn.Parameter:
            """In some cases, the last 2 dimensions (the non-expert dimensions)
            of the weight scale tensor are transposed. This function
            transforms the tensor (view update) so the tensor is contiguous().
            Example: A non-contiguous scale tensor,
              `x` of shape (E, 32, 16) and stride (512, 1, 32) is transformed to
              `x_` of shape (E, 16, 32) and stride (512, 32, 1).
              Note that we specifically use torch.transpose() so `x_` refers
              to the same underlying memory. The tensors `x` and `x_`, pointing
              to the same underlying memory make this transformation safe in the
              context of EPLB. i.e. It is the same memory and just the view
              is different.
            Note: This function handles the "weight_scale" tensors specifically.
            This could however be generalized to handle similar tensors.
            """
            if p.ndim != 3:
                return p
            if p.is_contiguous():
                # Already contiguous. do nothing.
                return p
            # p is non-contiguous. We only handle the case where the last 2
            # dimensions of the scales tensor is transposed. We can handle
            # other cases when they become relevant.
            is_transposed_12 = p.stride(1) == 1 and p.stride(2) != 1
            if "weight_scale" not in name or not is_transposed_12:
                # do nothing.
                return p

            # Do not update the layer parameter as the layer's MoE operations would
            # expect the parameter's tensor to the same shape / stride. Instead,
            # make a new torch.nn.Parameter that is used just in the context of
            # EPLB.
            return torch.nn.Parameter(
                torch.transpose(p.data, 1, 2), requires_grad=False
            )

        # Kernel views of the params: live ones only, under their runtime names
        # (an aliased checkpoint name such as `w13_weight_packed` is reported as
        # `w13_weight`, which the name filters below expect).
        weights = [
            (f"{prefix}.{name}" if prefix else name, p)
            for prefix, module in self.named_modules()
            for name, p in kernel_parameters(module).items()
        ]

        # EPLB must use shards when original weight storage has been released.
        # Use explicit metadata: some tensor subclasses lack untyped_storage().
        localized_freed = getattr(self, "localized_freed_full_weight_names", ())
        if localized_freed:
            weights = [(name, p) for name, p in weights if name not in localized_freed]

        weights = [(name, _maybe_make_contiguous(name, p)) for name, p in weights]

        # `w13_input_scale` and `w2_input_scale` are global per-tensor
        # activation scales shared across all experts (e.g. NVFP4).
        # They are broadcast views (stride 0) from .expand() and are
        # not actual expert weights, so exclude them from EPLB.
        NON_EXPERT_WEIGHTS = {
            "e_score_correction_bias",
            "w13_input_scale",
            "w2_input_scale",
            "hash_indices_table",
        }

        # Parameters of non-expert submodules that live inside runner (RoutedExperts).
        # These must be excluded from EPLB weight rearrangement.
        NON_EXPERT_PREFIXES = ()

        assert all(
            weight.is_contiguous()
            for name, weight in weights
            if not name.startswith(NON_EXPERT_PREFIXES)
            and name not in NON_EXPERT_WEIGHTS
        )

        return [
            weight.view(self.local_num_experts, -1)
            for name, weight in weights
            if name not in NON_EXPERT_WEIGHTS
            and weight.shape != torch.Size([])
            and not name.startswith(NON_EXPERT_PREFIXES)
        ]

    #
    # Execution
    #

    def forward_modular(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: "SharedExperts | None" = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        """Execute routed experts using the quantization method's apply function.

        This is called by the runner after router selection (for modular kernels)
        quant_method.apply() which accesses the weights on this RoutedExperts
        instance.

        Args:
            x: Input tensor after any transforms
            topk_weights: Routing weights from router (for modular kernels)
            topk_ids: Selected expert IDs from router (for modular kernels)
            shared_experts: The shared experts (if any)
            shared_experts_input: Input for shared experts (if any)

        Returns:
            Finalized routed states or a deferred-finalize output.

        """
        assert not self.quant_method.is_monolithic

        # Modular kernels use pre-computed routing
        return self.quant_method.apply(
            layer=self,
            x=x,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )

    def forward_monolithic(
        self,
        x: torch.Tensor,
        router_logits: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        x_scale: torch.Tensor | None = None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        """Execute routed experts using the quantization method's apply function.

        This is called by the runner after router selection (for modular kernels)
        or with router logits (for monolithic kernels). It delegates to
        quant_method.apply() which accesses the weights on this RoutedExperts
        instance.

        Args:
            x: Input tensor after any transforms
            router_logits: Router logits (for monolithic kernels)
            input_ids: input ids for DeepSeek V4
            x_scale: Scales of `x` when the caller already quantized it (needs
                `quant_method.accepts_quantized_input`)

        Returns:
            Finalized routed states or a deferred-finalize output.

        """
        assert self.quant_method.is_monolithic
        extra = {} if x_scale is None else {"x_scale": x_scale}

        # Monolithic kernels handle routing internally
        return self.quant_method.apply_monolithic(
            layer=self,
            x=x,
            router_logits=router_logits,
            input_ids=input_ids,
            **extra,
        )

    @property
    def supports_precomputed_routing(self) -> bool:
        """Whether a monolithic kernel can take vLLM's routing instead."""
        moe_kernel = getattr(self.quant_method, "moe_kernel", None)
        return moe_kernel is not None and moe_kernel.supports_precomputed_routing()

    def forward_monolithic_routed(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        """Run a monolithic kernel on vLLM's routing, where padding rows are -1
        and activate no expert, which the kernel's own routing cannot do."""
        moe_kernel = self.quant_method.moe_kernel
        assert moe_kernel is not None and moe_kernel.supports_precomputed_routing()
        return moe_kernel.apply_monolithic_routed(
            x,
            self.w13_weight,
            self.w2_weight,
            topk_weights,
            topk_ids,
            activation=self.activation,
            global_num_experts=self.global_num_experts,
            routing_sink=self.routing_sink,
        )

    def forward(
        self,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        raise AssertionError("Call forward_modular or forward_monolithic instead.")

    def get_max_num_group_batch_size(self) -> int: 
        
        if is_lk_moe_use_gpu_prefill():
            group_batch_size = min(self.max_num_batched_tokens, get_gpu_prefill_min_batch_size()) + GROUP_CHUNK_MARGIN_ROWS
        else:
            group_batch_size = min(4096, self.max_num_batched_tokens) + GROUP_CHUNK_MARGIN_ROWS
         
        return group_batch_size
    
    def global_to_local_expert_ids(self, topk_ids): 
        expert_map = self._expert_map.to(topk_ids.device)
        max_idx = len(self._expert_map) - 1
         
        clamped = torch.clamp(topk_ids, 0, max_idx)
        result = expert_map[clamped]
         
        mask = topk_ids < 0
        result[mask] = -1
        
        return result
    
    def should_use_gpu_prefill(self, hidden_states: torch.Tensor) -> bool:
        from vllm.forward_context import get_forward_context
        from vllm.config import CUDAGraphMode
        if get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE:
            return False
        if torch.cuda.is_current_stream_capturing():
            return False
        return self.is_gpu_prefill_layer and hidden_states.size(0) >= get_gpu_prefill_min_batch_size()     
    
    def _zero_tensor(self, tensor: torch.Tensor):
        if tensor is not None:
            tensor.data = torch.empty(0, dtype=tensor.dtype, device=tensor.device)
            
    def _do_process_weights_after_loading(self) -> bool:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_wna16 import CompressedTensorsWNA16MoEMethod 
        from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import CompressedTensorsW8A8Fp8MoEMethod
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import CompressedTensorsW4A4Nvfp4MoEMethod
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_mxfp4 import CompressedTensorsW4A4Mxfp4MoEMethod
        from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE
        from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8FusedMoE
        from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
        if ( isinstance(self.quant_method, CompressedTensorsWNA16MoEMethod)):
    
            self._process_wna16(self.quant_method.strategy)
            return True 
            
        if isinstance(self.quant_method, Fp8MoEMethod) or isinstance(self.quant_method, ModelOptMxFp8FusedMoE):
            self._process_fp8(self.quant_method.block_quant)
            return True
            
        if isinstance(self.quant_method, CompressedTensorsW8A8Fp8MoEMethod):
            self._process_fp8(False)
            return True
            
        if isinstance(self.quant_method, UnquantizedFusedMoEMethod): 
            self._process_bf6_fp16()
            return True

        if isinstance(self.quant_method, (CompressedTensorsW4A4Nvfp4MoEMethod, ModelOptNvFp4FusedMoE)):
            self._process_nvfp4(_uses_reciprocal_nvfp4_global_scale(self.quant_method))
            return True
            
        if isinstance(self.quant_method, CompressedTensorsW4A4Mxfp4MoEMethod) or isinstance(self.quant_method, Mxfp4MoEMethod):
            self._process_mxfp4()
            return True
        
    
    def process_weights_after_loading(self):
        # Idempotent: the loader and the first forward both reach here, and a
        # rebuild would read expert tensors freed by the first pass.
        if getattr(self, "lk_moe", None) is not None:
            return
        if self.is_gpu_resident_layer:
            logger.info(f"Initialized lk_moe with {self.local_num_experts} experts for layer {self.layer_name} [" + 
            ("CPU" if not self.is_gpu_resident_layer else "GPU") + "]")
            return

        torch.cuda.synchronize()
        try:
            with torch.no_grad(): 
                if not self._do_process_weights_after_loading(): 
                    logger.error("weight not found in layer, quant_method: %s", self.quant_method) 
                    return
                
                self._initialize_cuda_graph_buffers()
                if self.is_gpu_prefill_layer:
                    self._init_gpu_prefill_driver()
                if self.is_pool_layer or self.is_gpu_prefill_layer:
                    self.lk_moe.set_gpu_decode_live(False)
                if self.pool_decode:
                    self._init_pool_decode()
                logger.info(f"Initialized lk_moe with {self.local_num_experts} experts for layer {self.layer_name} [" + 
                ("CPU" if not self.is_gpu_resident_layer else "GPU") + "]")
        except Exception as e:
            import traceback
            logger.error(
                "Failed to initialize lk_moe: %s (obj=%s layer=%s quant_method=%s)\n%s",
                e,
                id(self),
                self.layer_name,
                type(self.quant_method).__name__,
                traceback.format_exc(),
            )
            self.lk_moe = None
            self.lk_moe_config = None
            
    def clean_weights_after_loading(self): 
        if self.is_gpu_resident_layer:
            return
        self._ensure_moe_quant_config_init()
        weights = ["w13_weight", "w2_weight", 
                "w13_weight_packed", "w2_weight_packed", 
                "w13_weight_scale", "w2_weight_scale", 
                "w13_weight_scale_inv", "w2_weight_scale_inv",
                "w13_weight_global_scale", "w2_weight_global_scale",
                "w13_weight_global_scale_2", "w2_weight_global_scale_2"]
        for weight in weights:
            if hasattr(self, weight):
                delattr(self, weight)
                 
    
    def _get_processes_info(self) -> tuple[int, int, int]: 
        if self.use_ep:
            return self.ep_size, self.ep_rank, torch.cuda.current_device()
        return self.tp_size, self.tp_rank, torch.cuda.current_device()
    
    def _get_quant_params(self, w13_weight, w13_weight_scale, w2_weight, w2_weight_scale, pack_ratio):
        unpack_factor = 1 if pack_ratio == 1 else 2  # FP8=1, 4bit=2
        
        groupN_w13 = w13_weight.shape[1] // w13_weight_scale.shape[1]
        groupK_w13 = (w13_weight.shape[2] * unpack_factor) // w13_weight_scale.shape[2]
        
        groupN_w2 = w2_weight.shape[1] // w2_weight_scale.shape[1]
        groupK_w2 = (w2_weight.shape[2] * unpack_factor) // w2_weight_scale.shape[2]
        
         
        groupN = max(groupN_w13, groupN_w2)
        groupK = max(groupK_w13, groupK_w2)
        
        return groupN, groupK
                   
     
    def _fill_lk_activation(self, cfg) -> None:
        """The activation this layer was trained with, in the form lk_moe reads.

        Situ names its two softcaps on the moe config, not on the swiglu scalars.
        """
        cfg.activation_type = self.activation_type
        if self.activation_type == 3:
            beta = self.moe_config.activation_situ_beta
            linear_beta = self.moe_config.activation_situ_linear_beta
            if beta is None or linear_beta is None:
                raise ValueError(
                    f"{self.layer_name}: situ experts need the checkpoint's "
                    f"activation_situ_beta and activation_situ_linear_beta, got "
                    f"{beta!r} and {linear_beta!r}")
            cfg.swiglu_alpha = beta
            cfg.swiglu_limit = linear_beta
            return
        if self.activation_type == 4:
            return  # gelu_tanh reads no scalar
        if self.swiglu_alpha is not None:
            cfg.swiglu_alpha = self.swiglu_alpha
        if self.swiglu_limit is not None:
            cfg.swiglu_limit = self.swiglu_limit

    def _process_wna16(self, strategy: str): 
        from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import WNA16MoEBackend
        is_transposed = False if (hasattr(self.quant_method, "wna16_backend") and self.quant_method.wna16_backend  == WNA16MoEBackend.FLASHINFER_TRTLLM) else True
         
        if(is_transposed):
            w13_weight = self.w13_weight_packed.cpu().transpose(1, 2).contiguous().view(torch.uint8) 
            w2_weight = self.w2_weight_packed.cpu().transpose(1, 2).contiguous().view(torch.uint8) 
            w13_scale = self.w13_weight_scale.cpu().transpose(1, 2).contiguous()
            w2_scale = self.w2_weight_scale.cpu().transpose(1, 2).contiguous() 
        else:
            w13_weight = self.w13_weight_packed.cpu().contiguous().view(torch.uint8) 
            w2_weight = self.w2_weight_packed.cpu().contiguous().view(torch.uint8) 
            w13_scale = self.w13_weight_scale.cpu().contiguous()
            w2_scale = self.w2_weight_scale.cpu().contiguous() 
    
        
        group_size = self.quant_method.group_size        # 32
        num_bits = self.quant_method.num_bits            # 4
        packed_factor = self.quant_method.packed_factor  # 8 （bit)
         
 
        weights_per_container = packed_factor // num_bits  # 2 
        
        groupN, groupK = self._get_quant_params(w13_weight, w13_scale, w2_weight, w2_scale, weights_per_container)
        
        w13_weight_ptr = w13_weight.data_ptr()
        w2_weight_ptr = w2_weight.data_ptr()
       
        w13_weight_scale_ptr = w13_scale.data_ptr()
        w2_weight_scale_ptr = w2_scale.data_ptr()
        
        num_processes, process_id, gpu_id = self._get_processes_info()
        
        # V2: MOEConfigV2 + MOE_WNA16
        self.lk_moe_config = lk_moe.MOEConfigV2()
        self.lk_moe_config.num_processes = num_processes
        self.lk_moe_config.process_id = process_id
        self.lk_moe_config.gpu_id = gpu_id
        self.lk_moe_config.has_gate_proj = self.has_gate_proj
        self.lk_moe_config.expert_num = self.local_num_experts
        self.lk_moe_config.top_k = self.top_k
        self.lk_moe_config.hidden_size = self.hidden_size
        self.lk_moe_config.intermediate_size = self.intermediate_size_per_partition
        self.lk_moe_config.max_batch_size = self.max_num_batched_tokens
        self.lk_moe_config.max_num_seqs = self.max_num_seqs
        self.lk_moe_config.stride = 32
        self.lk_moe_config.group_min_len = 10
        self.lk_moe_config.group_max_len = self.max_num_group_batch_size
        self.lk_moe_config.groupN = groupN
        self.lk_moe_config.groupK = groupK
        self._fill_lk_activation(self.lk_moe_config)
        if self.swiglu_limit is not None:
            self._lk_weight_format = "bf16"
        fill_lk_moe_config(
            self.lk_moe_config,
            self.layer_name,
            weight_format=self._lk_weight_format,
        )

        # no global scale
        if self.params_dtype == torch.bfloat16:
            self.lk_moe = lk_moe.MOE_WNA16(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                0,
                0,
            )
        else:
            self.lk_moe = lk_moe.MOE_WNA16_FP16(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                0,
                0,
            )
            
         
            
    
    
    def _process_awq(self): 
        
        w13_qweight = self.w13_qweight
        w2_qweight = self.w2_qweight
        w13_scales = self.w13_scales
        w2_scales = self.w2_scales
        w13_qzeros = self.w13_qzeros
        w2_qzeros = self.w2_qzeros
        raise ValueError("AWQ Weights are not supported for lk moe ...") 
         
 
    def _process_fp8(self, block_quant: bool):
        w13_weight = self.w13_weight
        w2_weight = self.w2_weight

       
        if block_quant:
            w13_weight_scale = self.w13_weight_scale_inv
            w2_weight_scale = self.w2_weight_scale_inv
        else: 
            w13_weight_scale = self.w13_weight_scale
            w2_weight_scale = self.w2_weight_scale
        
        
        groupN, groupK = self._get_quant_params(w13_weight, w13_weight_scale, w2_weight, w2_weight_scale, 1)

        w13_weight_ptr = w13_weight.contiguous().data_ptr()
        w2_weight_ptr = w2_weight.contiguous().data_ptr()
        w13_weight_scale_ptr = w13_weight_scale.contiguous().data_ptr()
        w2_weight_scale_ptr = w2_weight_scale.contiguous().data_ptr()

        num_processes, process_id, gpu_id = self._get_processes_info()

        # V2: MOEConfigV2 + MOE_FP8
        self.lk_moe_config = lk_moe.MOEConfigV2()
        self.lk_moe_config.num_processes = num_processes
        self.lk_moe_config.process_id = process_id
        self.lk_moe_config.gpu_id = gpu_id
        self.lk_moe_config.has_gate_proj = self.has_gate_proj
        self.lk_moe_config.expert_num = self.local_num_experts
        self.lk_moe_config.top_k = self.top_k
        self.lk_moe_config.hidden_size = self.hidden_size
        self.lk_moe_config.intermediate_size = self.intermediate_size_per_partition
        self.lk_moe_config.max_batch_size = self.max_num_batched_tokens
        self.lk_moe_config.max_num_seqs = self.max_num_seqs
        self.lk_moe_config.stride = 32
        self.lk_moe_config.group_min_len = 10
        self.lk_moe_config.group_max_len = self.max_num_group_batch_size
        self.lk_moe_config.groupN = groupN
        self.lk_moe_config.groupK = groupK
        self._fill_lk_activation(self.lk_moe_config)
        self._lk_weight_format = "fp8"
        fill_lk_moe_config(
            self.lk_moe_config,
            self.layer_name,
            weight_format=self._lk_weight_format,
        )

        # no global scale
        if self.params_dtype == torch.bfloat16:
            self.lk_moe = lk_moe.MOE_FP8(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                0,
                0,
            )
        else:
            self.lk_moe = lk_moe.MOE_FP8_FP16(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                0,
                0,
            )
            
    def _process_bf6_fp16(self):
        w13_weight = self.w13_weight
        w2_weight = self.w2_weight
         
        w13_ptr = w13_weight.contiguous().data_ptr()
        w2_ptr = w2_weight.contiguous().data_ptr()
        
        num_processes, process_id, gpu_id = self._get_processes_info()
        
        self.lk_moe_config = lk_moe.MOEConfigV2()
        self.lk_moe_config.num_processes = num_processes
        self.lk_moe_config.process_id = process_id
        self.lk_moe_config.gpu_id = gpu_id
        self.lk_moe_config.has_gate_proj = self.has_gate_proj
        self.lk_moe_config.expert_num = self.local_num_experts
        self.lk_moe_config.top_k = self.top_k
        self.lk_moe_config.hidden_size = self.hidden_size
        self.lk_moe_config.intermediate_size = self.intermediate_size_per_partition
        self.lk_moe_config.max_batch_size = self.max_num_batched_tokens
        self.lk_moe_config.max_num_seqs = self.max_num_seqs
        self.lk_moe_config.stride = 32
        self.lk_moe_config.group_min_len = 10
        self.lk_moe_config.group_max_len = self.max_num_group_batch_size
        self._fill_lk_activation(self.lk_moe_config)
        self._lk_weight_format = "bf16"
        fill_lk_moe_config(
            self.lk_moe_config,
            self.layer_name,
            weight_format=self._lk_weight_format,
        )
        
        # no scale
        if self.params_dtype == torch.bfloat16:
            self.lk_moe = lk_moe.MOE_BF16(
                self.lk_moe_config,
                w13_ptr,
                w2_ptr,
                0,
                0,
                0,
                0,
            )
        else:
            self.lk_moe = lk_moe.MOE_FP16(
                self.lk_moe_config,
                w13_ptr,
                w2_ptr,
                0,
                0,
                0,
                0,
            )
        
        
        
    
    def _process_nvfp4(self, need_reciprocal_global_scale=False):  
        
        w13_weight = self.w13_weight_packed if hasattr(self, "w13_weight_packed") else self.w13_weight
        w2_weight = self.w2_weight_packed if hasattr(self, "w2_weight_packed") else self.w2_weight
         
        w13_weight_scale = self.w13_weight_scale
        w2_weight_scale = self.w2_weight_scale
        w13_weight_global_scale = self.w13_weight_global_scale if hasattr(self, "w13_weight_global_scale") else self.w13_weight_scale_2
        w2_weight_global_scale = self.w2_weight_global_scale if hasattr(self, "w2_weight_global_scale") else self.w2_weight_scale_2
         
         
        groupN, groupK = self._get_quant_params(w13_weight, w13_weight_scale, w2_weight, w2_weight_scale, 2)
        
        if need_reciprocal_global_scale:
            w13_weight_global_scale = 1.0 / w13_weight_global_scale
            w2_weight_global_scale = 1.0 / w2_weight_global_scale
         
        w13_weight_ptr = w13_weight.contiguous().data_ptr()
        w2_weight_ptr = w2_weight.contiguous().data_ptr()
        w13_weight_scale_ptr = w13_weight_scale.contiguous().data_ptr()
        w2_weight_scale_ptr = w2_weight_scale.contiguous().data_ptr()
        w13_weight_global_scale_ptr = w13_weight_global_scale.contiguous().data_ptr()
        w2_weight_global_scale_ptr = w2_weight_global_scale.contiguous().data_ptr()
        
        num_processes, process_id, gpu_id = self._get_processes_info()
         
        self.lk_moe_config = lk_moe.MOEConfigV2()
        self.lk_moe_config.num_processes = num_processes
        self.lk_moe_config.process_id = process_id
        self.lk_moe_config.gpu_id = gpu_id
        self.lk_moe_config.has_gate_proj = self.has_gate_proj
        self.lk_moe_config.expert_num = self.local_num_experts
        self.lk_moe_config.top_k = self.top_k
        self.lk_moe_config.hidden_size = self.hidden_size
        self.lk_moe_config.intermediate_size = self.intermediate_size_per_partition
        self.lk_moe_config.max_batch_size = self.max_num_batched_tokens
        self.lk_moe_config.max_num_seqs = self.max_num_seqs
        self.lk_moe_config.stride = 32
        self.lk_moe_config.group_min_len = 10
        self.lk_moe_config.group_max_len = self.max_num_group_batch_size
        self.lk_moe_config.groupN = groupN
        self.lk_moe_config.groupK = groupK
        self._fill_lk_activation(self.lk_moe_config)
        self._lk_weight_format = "nvfp4"
        fill_lk_moe_config(
            self.lk_moe_config,
            self.layer_name,
            weight_format=self._lk_weight_format,
        )
        
         
        if self.params_dtype == torch.bfloat16:
            self.lk_moe = lk_moe.MOE_NVFP4(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                w13_weight_global_scale_ptr,
                w2_weight_global_scale_ptr,
            )
        else:
            self.lk_moe = lk_moe.MOE_NVFP4_FP16(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                w13_weight_global_scale_ptr,
                w2_weight_global_scale_ptr,
            )
        
 
    
    def _process_mxfp4(self):
        w13_weight = (
            self.w13_weight_packed
            if hasattr(self, "w13_weight_packed")
            else self.w13_weight
        )
        w2_weight = (
            self.w2_weight_packed
            if hasattr(self, "w2_weight_packed")
            else self.w2_weight
        )
        w13_weight_scale = self.w13_weight_scale
        w2_weight_scale = self.w2_weight_scale 
         
        groupN, groupK = self._get_quant_params(w13_weight, w13_weight_scale, w2_weight, w2_weight_scale, 2)

        w13_weight_ptr = w13_weight.contiguous().data_ptr()
        w2_weight_ptr = w2_weight.contiguous().data_ptr()
        w13_weight_scale_ptr = w13_weight_scale.contiguous().data_ptr()
        w2_weight_scale_ptr = w2_weight_scale.contiguous().data_ptr()

        num_processes, process_id, gpu_id = self._get_processes_info()

        # V2: MOEConfigV2 + MOE_MXFP4
        self.lk_moe_config = lk_moe.MOEConfigV2()
        self.lk_moe_config.num_processes = num_processes
        self.lk_moe_config.process_id = process_id
        self.lk_moe_config.gpu_id = gpu_id
        self.lk_moe_config.has_gate_proj = self.has_gate_proj
        self.lk_moe_config.expert_num = self.local_num_experts
        self.lk_moe_config.top_k = self.top_k
        self.lk_moe_config.hidden_size = self.hidden_size
        self.lk_moe_config.intermediate_size = self.intermediate_size_per_partition
        self.lk_moe_config.max_batch_size = self.max_num_batched_tokens
        self.lk_moe_config.max_num_seqs = self.max_num_seqs
        self.lk_moe_config.stride = 32
        self.lk_moe_config.group_min_len = 10
        self.lk_moe_config.group_max_len = self.max_num_group_batch_size
        self.lk_moe_config.groupN = groupN
        self.lk_moe_config.groupK = groupK
        self._fill_lk_activation(self.lk_moe_config)
        self._lk_weight_format = "mxfp4"
        fill_lk_moe_config(
            self.lk_moe_config,
            self.layer_name,
            weight_format=self._lk_weight_format,
        )

        # no global scale
        if self.params_dtype == torch.bfloat16:
            self.lk_moe = lk_moe.MOE_MXFP4(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                0,
                0,
            )
        else:
            self.lk_moe = lk_moe.MOE_MXFP4_FP16(
                self.lk_moe_config,
                w13_weight_ptr,
                w2_weight_ptr,
                w13_weight_scale_ptr,
                w2_weight_scale_ptr,
                0,
                0,
            )
         
         
    def _get_max_num_seqs(self, vllm_config) -> int:
        if vllm_config.speculative_config is not None and vllm_config.speculative_config.num_speculative_tokens > 0:
            batch_size = vllm_config.scheduler_config.max_num_seqs * (
                1 + vllm_config.speculative_config.num_speculative_tokens
            )
        else:
            batch_size = vllm_config.scheduler_config.max_num_seqs
        
        return batch_size
         
    def _initialize_cuda_graph_buffers(self): 
        if not hasattr(RoutedExperts, 'cuda_graphs'):
            max_batch_size = self.max_num_seqs
            RoutedExperts.cuda_graphs = [1, 2, 4] + list(range(8, max_batch_size + 1, 8))
            
            current_device = torch.cuda.current_device()
             
            RoutedExperts.output_gpu = torch.zeros(
                (max_batch_size, self.hidden_size),
                device=current_device,
                dtype=torch.float32,
                requires_grad=False
            ).contiguous()
            if lk_lane_join():
                # The host half's exact residual, one fp64 per output element.
                RoutedExperts.output_gpu_lane = torch.zeros(
                    (max_batch_size, self.hidden_size),
                    device=current_device,
                    dtype=torch.float64,
                    requires_grad=False
                ).contiguous()
                 
    @staticmethod
    def _pool_shared_grow(name, shape, dev, fill=0.0, dtype=torch.float32):
        """Grow (never shrink) one shared buffer: every pooled layer reads it
        back with ITS OWN geometry, so every dimension is checked and only
        raised."""
        cur = getattr(RoutedExperts, name, None)
        if cur is not None and all(c >= n for c, n in zip(cur.shape, shape)):
            return
        new = torch.zeros(shape, dtype=dtype, device=dev)
        if fill:
            new.fill_(fill)
        setattr(RoutedExperts, name, new)

    def _init_pool_decode(self):
        info = self.lk_moe.pool_layer_info()
        gds = self.lk_moe.pool_gds()
        if not gds.get("pool_decode_on", 0):
            logger.warning(
                "pool_decode on but lk_moe declined for layer %s "
                "(master/membership/format/view)", self.layer_name)
            return
        caps = (info or {}).get("kernel_caps")
        if not caps:
            logger.warning(
                "pool_decode on but no kernel_caps for layer %s format",
                self.layer_name)
            return
        if int(info.get("rowmajor_swizzled") or 0):
            raise ValueError(
                f"{self.layer_name}: the pool hands a row-major+swizzled slot "
                "panel and this launch addresses weight and scale bytes for the "
                "native one")
        cfg = self.lk_moe.cfg
        H, I, k = cfg.hidden_size, cfg.intermediate_size, cfg.top_k
        # The N granularity the cached scales were filled with. groupK goes to
        # lk_moe from this same cfg, so both axes are addressed from one object.
        scale_group_n = int(cfg.groupN)
        SG = caps["scale_group"]
        SB = caps["stride_n"]
        PK = caps["packed_k_per_iter"]
        ITERS = 16
        NB_GATEUP, NB_DOWN = I // SB, H // SB
        total_iters = (H // PK) // ITERS
        NGK = next(cand for cand in (16, 8, 4, 2, 1)
                   if total_iters % cand == 0
                   and k * NB_GATEUP * cand <= 2048)
        KS = total_iters // NGK
        # The host half stages a row in these chunks only if it is told them.
        lk_moe.set_row_contract(*lk_row_contract(NGK, KS))
        # Sized from the concurrency limit, and shared by every pooled layer:
        # a later layer may raise any dimension, nobody may lower one.
        cap = max(1, self.max_running_requests)
        rpt0 = self.speculative_num_draft_tokens
        mult = rpt0 if (get_verify_resident() and rpt0 > 1) else 1
        RoutedExperts._pool_verify_rows_mult = max(
            RoutedExperts._pool_verify_rows_mult, mult)
        rows = cap * k * RoutedExperts._pool_verify_rows_mult
        gout_rows = cap * RoutedExperts._pool_verify_rows_mult
        dev = torch.cuda.current_device()
        if not hasattr(RoutedExperts, "pool_stream"):
            RoutedExperts._pool_k = k
            RoutedExperts._pool_decode_cap = cap
            RoutedExperts.pool_stream = torch.cuda.Stream()
        RoutedExperts._pool_shared_grow("pool_hbuf", (rows, 2 * I), dev)
        RoutedExperts._pool_shared_grow("pool_gout", (gout_rows, H), dev)
        if lk_lane_join():
            RoutedExperts._pool_shared_grow("pool_gout_lane", (gout_rows, H),
                                            dev, dtype=torch.float64)
        RoutedExperts._pool_shared_grow("pool_hpart", (NGK, rows, 2 * I), dev)
        RoutedExperts._pool_shared_grow("pool_gout_part", (rows, H), dev)
        RoutedExperts._pool_shared_grow("pool_slot_tab", (rows,), dev,
                                        fill=-1, dtype=torch.int32)
        RoutedExperts._pool_shared_grow("pool_gathered_ids", (rows,), dev,
                                        dtype=torch.int32)
        RoutedExperts._pool_shared_grow("pool_gathered_weights", (rows,), dev)
        self._pool_layer_info = dict(
            layer=info["layer"],
            snapshot_addr=info["snapshot_addr"],
            weight_addr=info["weight_addr"], scale_addr=info["scale_addr"],
            slot_bytes=info["slot_weight_bytes"],
            slot_scale_bytes=info["slot_scale_bytes"],
            gateup_gds=gds["gateup_global_scale_addr"],
            down_gds=gds["down_global_scale_addr"],
            H=H, I=I, k=k, NB_GATEUP=NB_GATEUP, NB_DOWN=NB_DOWN,
            NGK=NGK, KS=KS, ITERS=ITERS, scale_group_n=scale_group_n, **caps,
        )
        self.lk_moe.set_gpu_decode_live(True)
        logger.info(
            "lk_moe pool decode: layer %s H=%d I=%d k=%d cap=%d format=%s "
            "scale_group=%d stride_n=%d rows=%d",
            self.layer_name, H, I, k, cap, caps.get("format"), SG, SB, rows)

    def _pool_decode_launch(self, hidden_states, topk_ids, topk_weights,
                            real_tokens=None, rows_per_token=1):
        global _LK_POOL_PROBE_N
        geo = self._pool_layer_info
        # The pair is process-global and a draft layer's is not the main
        # layers': publish it from the dict these launches then read.
        lk_moe.set_row_contract(*lk_row_contract(geo["NGK"], geo["KS"]))
        if (_LK_POOL_SPLIT_PROBE
                and not torch.cuda.is_current_stream_capturing()
                and topk_ids.numel() <= 32):
            try:
                ids = topk_ids.flatten().tolist()
                layer = geo["layer"]
                claim = [lk_moe.pool_slot(layer, e) for e in ids]
                ready = [lk_moe.pool_ready_slot(layer, e) for e in ids]
                snap = [lk_moe.pool_snapshot_slot(layer, e) for e in ids]
                _LK_POOL_PROBE_N += 1
                logger.warning(
                    "[splitprobe] seq=%d L=%d n=%d claim=%d ready=%d snap=%d "
                    "ids=%s snapslots=%s",
                    _LK_POOL_PROBE_N, layer, len(ids),
                    sum(s >= 0 for s in claim), sum(s >= 0 for s in ready),
                    sum(s >= 0 for s in snap), ids, snap,
                )
            except Exception as e:
                logger.warning("[splitprobe] error %r", e)
        H, I, k = geo["H"], geo["I"], geo["k"]
        SG, PK = geo["scale_group"], geo["packed_k_per_iter"]
        SSZ = int(geo.get("scale_size", 1))
        # How one grouped scale covers the N axis; the cached scales were filled
        # with the same cfg.groupN that supplied the K group to lk_moe.
        SGN = geo["scale_group_n"]
        real_tokens = hidden_states.size(0) if real_tokens is None else real_tokens
        n_slots = real_tokens * k
        hpart, hbuf, gout = (
            RoutedExperts.pool_hpart, RoutedExperts.pool_hbuf,
            RoutedExperts.pool_gout)
        gout_part = RoutedExperts.pool_gout_part
        slot_tab = RoutedExperts.pool_slot_tab
        side_stream = RoutedExperts.pool_stream
        all_rows = (rows_per_token > 1
                    and RoutedExperts._pool_verify_rows_mult > 1)
        if rows_per_token > 1 and not all_rows:
            gathered_ids = RoutedExperts.pool_gathered_ids[:n_slots]
            gathered_weights = RoutedExperts.pool_gathered_weights[:n_slots]
        elif all_rows:
            # row-major slot space: every batch row (real AND draft) gets its
            # own k slots; kernels see rows_per_token == 1 addressing.
            n_slots = real_tokens * rows_per_token * k
            gathered_ids, gathered_weights = topk_ids, topk_weights
            real_tokens = real_tokens * rows_per_token   # reduce works per row
            rows_per_token = 1
        else:
            gathered_ids, gathered_weights = topk_ids, topk_weights
        if side_stream is not torch.cuda.current_stream():
            side_stream.wait_stream(torch.cuda.current_stream())
        if (_LK_POOL_DET_SPLIT or _LK_POOL_PUBLISH_AGE) and not (
            torch.cuda.is_current_stream_capturing()
        ):
            # A fence skipped silently voids the determinism the knob exists for, so
            # a failing wait kills the step; capture alone skips it (invalidates it).
            lk_moe.pool_wait_fence(geo["layer"], side_stream.cuda_stream)
        with torch.cuda.stream(side_stream):
            if rows_per_token > 1:
                gather_rows[(triton.cdiv(n_slots, 128),)](
                    topk_ids, topk_weights, gathered_ids, gathered_weights,
                    k, rows_per_token, n_slots,
                    BLOCK=triton.next_power_of_2(n_slots))
            # ONE volatile gather of the mapped snapshot into a device table:
            # per-program host reads were the whole speed regression.
            slot_table_fill[(1,)](
                gathered_ids, geo["snapshot_addr"], slot_tab, n_slots,
                BLOCK=triton.next_power_of_2(n_slots))
            gout_part.zero_()
            if geo["format"] in ("bf16", "fp16"):
                # 16-bit experts have no scales, so they have their own kernels;
                # those write hpart plane 0 only, so the reduce sums NGK=1.
                BN16, BK16 = 32, 128
                moe_gateup_16[(n_slots, triton.cdiv(I, BN16))](
                    gathered_ids, slot_tab,
                    geo["weight_addr"][0], geo["weight_addr"][1],
                    hpart, hidden_states, n_slots, k, rows_per_token,
                    N=I, HIDDEN=H, SLOT_BYTES=geo["slot_bytes"][0],
                    STRIDE=geo["stride_n"],
                    BLOCK_N=BN16, BLOCK_K=BK16, HAS_GATE=geo["has_gate"])
                reduce_gate[(triton.cdiv(n_slots * 2 * I, 1024),)](
                    hpart, hbuf, n_slots * 2 * I, NGK=1, BLOCK=1024)
                moe_down_16[(n_slots, triton.cdiv(H, BN16))](
                    gathered_ids, slot_tab, gathered_weights,
                    geo["weight_addr"][2],
                    hbuf, gout_part, n_slots,
                    HIDDEN=H, NPARTIAL=I, SLOT_BYTES=geo["slot_bytes"][2],
                    STRIDE=geo["stride_n"],
                    BLOCK_N=BN16, BLOCK_K=BK16,
                    ACTIVATION=geo["activation"],
                    ALPHA=geo["swiglu_alpha"], LIMIT=geo["swiglu_limit"],
                    HAS_GATE=geo["has_gate"])
            else:
                moe_gateup[(n_slots, geo["NB_GATEUP"], geo["NGK"])](
                    gathered_ids, slot_tab,
                    geo["weight_addr"][0], geo["scale_addr"][0],
                    geo["weight_addr"][1], geo["scale_addr"][1], geo["gateup_gds"],
                    hpart, hidden_states, n_slots, k, rows_per_token,
                    GDS_COLS=2 if geo["has_gate"] else 1,
                    NCOL=I, K_PER_BLOCK=H // PK, SCALE_GROUPS_BLK=H // SG,
                    SLOT_BYTES=geo["slot_bytes"][0],
                    SLOT_SCALE_BYTES=geo["slot_scale_bytes"][0],
                    HIDDEN=H, ITERS=geo["ITERS"], SCALE_GROUP=SG,
                    FORMAT=geo["format"], FORMAT_PACKED_K=PK, SCALE_SIZE=SSZ,
                    HAS_GATE=geo["has_gate"], ACTIVATION=geo["activation"],
                    ALPHA=geo["swiglu_alpha"], LIMIT=geo["swiglu_limit"],
                    KS=geo["KS"], NGK=geo["NGK"], LAYOUT="native", RB_UP=0,
                    EXPLICIT_SUM=_LK_POOL_EXPLICIT_SUM, SCALE_GROUP_N=SGN)
                reduce_gate[(triton.cdiv(n_slots * 2 * I, 1024),)](
                    hpart, hbuf, n_slots * 2 * I, NGK=geo["NGK"], BLOCK=1024,
                    # The activation belongs here: moe_down folds the whole hbuf
                    # row per program, so there it repeats I elements NB_DOWN times.
                    PRE_ACT=True, NCOL=I, HAS_GATE=geo["has_gate"],
                    ACTIVATION=geo["activation"], ALPHA=geo["swiglu_alpha"],
                    LIMIT=geo["swiglu_limit"],
                    EXPLICIT_SUM=_LK_POOL_EXPLICIT_SUM)
                moe_down[(n_slots, geo["NB_DOWN"])](
                    gathered_ids, slot_tab, gathered_weights,
                    geo["weight_addr"][2], geo["scale_addr"][2], geo["down_gds"],
                    hbuf, gout_part, n_slots,
                    NCOL=H, N_PARTIAL=I, K_PER_BLOCK=I // PK,
                    SCALE_GROUPS_BLK=I // SG,
                    SLOT_BYTES=geo["slot_bytes"][2],
                    SLOT_SCALE_BYTES=geo["slot_scale_bytes"][2],
                    ITERS=geo["ITERS"], SCALE_GROUP=SG,
                    FORMAT=geo["format"], FORMAT_PACKED_K=PK, SCALE_SIZE=SSZ,
                    HAS_GATE=geo["has_gate"], ACTIVATION=geo["activation"],
                    ALPHA=geo["swiglu_alpha"], LIMIT=geo["swiglu_limit"],
                    PRE_ACT=True, LAYOUT="native", EXPLICIT_SUM=_LK_POOL_EXPLICIT_SUM,
                    SCALE_GROUP_N=SGN)
            use_lane = lk_lane_join()
            lane_dev = RoutedExperts.pool_gout_lane if use_lane else 0
            reduce_down[(triton.cdiv(H, 1024),)](
                gout_part, gout[:real_tokens], slot_tab, HIDDEN=H,
                SLOTS_PER_TOKEN=k, BATCH=real_tokens, BLOCK=1024,
                RESIDENT_ONLY=1, EXPLICIT_SUM=_LK_POOL_EXPLICIT_SUM,
                gout_lane_ptr=(lane_dev[:real_tokens] if use_lane else 0),
                LANE=use_lane)
            if _LK_POOL_STEP_LOG:
                global _LK_POOL_STEP_SEQ, _LK_POOL_ROWS_PREV
                stats = lk_moe.pool_stats()
                rows = (stats["rows_cpu"], stats["rows_gpu"])
                if rows != _LK_POOL_ROWS_PREV:
                    _LK_POOL_STEP_SEQ += 1
                    logger.warning(
                        "[step] seq=%d layer=%s cpu_rows=%d gpu_rows=%d "
                        "resident=%d lag=%d stale=%d", _LK_POOL_STEP_SEQ,
                        geo["layer"], rows[0] - _LK_POOL_ROWS_PREV[0],
                        rows[1] - _LK_POOL_ROWS_PREV[1], stats["resident"],
                        stats["publish_lag"], stats["stale_slot"])
                    _LK_POOL_ROWS_PREV = rows
        # fence for worker copies: record the pool stream's progress so no
        # inbound H2D lands before these gemvs finish reading their slots.
        self.lk_moe.pool_record_aux(RoutedExperts.pool_stream.cuda_stream)

    def _cpu_decode(self, hidden_states, topk_weights, topk_ids):
        bs = hidden_states.size(0)
        draft_tokens = self.speculative_num_draft_tokens
        rows_per_token = (draft_tokens
                          if (draft_tokens > 1 and bs % draft_tokens == 0)
                          else 1)
        real_tokens = bs // rows_per_token

        covered = (self._pool_layer_info is not None
                   and real_tokens <= RoutedExperts._pool_decode_cap)

        if covered:
            self.lk_moe.set_gpu_decode_live(True)
            self._pool_decode_launch(hidden_states, topk_ids, topk_weights,
                                     real_tokens=real_tokens,
                                     rows_per_token=rows_per_token)
        else:
            self.lk_moe.set_gpu_decode_live(False)

        stream_ptr = torch.cuda.current_stream().cuda_stream
        self.lk_moe.cpu_decode(
            stream_ptr,
            bs,
            self.top_k,
            hidden_states.data_ptr(),
            topk_ids.data_ptr(),
            topk_weights.data_ptr(),
            RoutedExperts.output_gpu.data_ptr(),
            real_tokens=real_tokens,
            rows_per_token=rows_per_token,
            output_lane_gpu=(
                RoutedExperts.output_gpu_lane.data_ptr()
                if lk_lane_join() else 0),
        )

        if covered:
            torch.cuda.current_stream().wait_stream(RoutedExperts.pool_stream)
            if lk_lane_join():
                # One rounding, in fp64, over both halves: the add_ this replaces
                # rounded each half, so the answer moved with the split.
                lane_host = RoutedExperts.output_gpu_lane
                lane_dev = RoutedExperts.pool_gout_lane
                if rows_per_token == 1:
                    _lk_join_rows(lane_host, lane_dev, real_tokens,
                                  self.hidden_size)
                elif RoutedExperts._pool_verify_rows_mult > 1:
                    _lk_join_rows(lane_host, lane_dev,
                                  real_tokens * rows_per_token,
                                  self.hidden_size)
                else:
                    # gout row tok belongs to output row tok * rows_per_token.
                    for tok in range(real_tokens):
                        join_split[(triton.cdiv(self.hidden_size, 1024),)](
                            RoutedExperts.output_gpu[tok * rows_per_token:
                                                     tok * rows_per_token + 1],
                            lane_host[tok * rows_per_token:
                                      tok * rows_per_token + 1],
                            RoutedExperts.pool_gout[tok:tok + 1],
                            lane_dev[tok:tok + 1],
                            RoutedExperts.output_gpu[tok * rows_per_token:
                                                     tok * rows_per_token + 1],
                            LANE_A=True, LANE_B=True,
                            ROWS=1, HIDDEN=self.hidden_size, BLOCK=1024)
            elif rows_per_token == 1:
                RoutedExperts.output_gpu[:real_tokens].add_(
                    RoutedExperts.pool_gout[:real_tokens])
            elif RoutedExperts._pool_verify_rows_mult > 1:
                n_rows = real_tokens * rows_per_token
                RoutedExperts.output_gpu[:n_rows].add_(
                    RoutedExperts.pool_gout[:n_rows])
            else:
                for tok in range(real_tokens):
                    real_row = tok * rows_per_token
                    RoutedExperts.output_gpu[real_row:real_row + 1].add_(
                        RoutedExperts.pool_gout[tok:tok + 1])

        output = RoutedExperts.output_gpu[:bs]
        if self.check_nan_in_output:
            torch.nan_to_num(output, nan=0.0, out=output)
        return output.to(hidden_states.dtype)
 

    def _cpu_prefill(self, hidden_states, topk_weights, topk_ids): 
         
        expert_ids_cpu = topk_ids.to(dtype=torch.int32, device='cpu', non_blocking=True)
        weights_cpu = topk_weights.to(dtype=torch.float32, device='cpu', non_blocking=True)
        hidden_states_cpu = hidden_states.to(device='cpu', non_blocking=True)
        output_cpu = torch.empty_like(hidden_states, dtype=torch.float32, device='cpu') 
        
        current_stream = torch.cuda.current_stream()
        current_stream.synchronize()
        
        self.lk_moe.cpu_prefill(
            hidden_states.size(0),
            expert_ids_cpu.size(1),
            expert_ids_cpu.data_ptr(),
            weights_cpu.data_ptr(),
            hidden_states_cpu.data_ptr(),
            output_cpu.data_ptr(),
        )
             
        output_gpu = output_cpu.to(torch.cuda.current_device(), dtype=hidden_states.dtype, non_blocking=True) 
        
        if self.check_nan_in_output:
            torch.nan_to_num(output_gpu, nan=0.0, out=output_gpu)
        
        return output_gpu

    def _gpu_prefill(self, hidden_states, topk_weights, topk_ids):
        # The GPU-prefill tier is a per-layer driver (CutlassPrefill /
        # TritonPrefill), not a method on the lk_moe MOE object.
        drv = self._gpu_prefill_driver
        if drv is None:
            raise RuntimeError(
                f"GPU-prefill requested for {self.layer_name} but no driver "
                f"is armed (LK_GPU_PREFILL_ENGINE={get_gpu_prefill_engine()!r})"
            )
        if _GPU_PREFILL_CHECK:
            problems, detail = gpu_prefill_arg_problems(
                hidden_states, topk_weights, topk_ids, getattr(drv, "topk", 0))
            # Keyed by shape, not the whole line: addresses change every call.
            # A problem is always reported, however often it recurs.
            key = (self.layer_name, int(hidden_states.size(0)),
                   tuple(topk_ids.shape), str(topk_ids.dtype))
            if problems or key not in _GPU_PREFILL_CHECK_LOGGED:
                _GPU_PREFILL_CHECK_LOGGED.add(key)
                # Checked before the call, not after: the fault CUDA reports comes
                # from whatever API call happens to follow the one that queued it.
                (logger.error if problems else logger.info)(
                    "[gpu-prefill check] %s rows=%d topk=%s %s%s",
                    self.layer_name, hidden_states.size(0),
                    getattr(drv, "topk", "?"), detail,
                    " PROBLEMS: " + "; ".join(problems) if problems else "")
        if _LK_PP_DEBUG:
            logger.info(
                "[lk_moe] gpu-prefill call %s: hidden=%s ids=%s w=%s "
                "ids_dtype=%s w_dtype=%s hidden_contig=%s drv_topk=%s",
                self.layer_name,
                tuple(hidden_states.shape),
                tuple(topk_ids.shape),
                tuple(topk_weights.shape),
                topk_ids.dtype,
                topk_weights.dtype,
                hidden_states.is_contiguous(),
                getattr(drv, "topk", "?"),
            )
        if is_sync_stages():
            # Stage marker: everything queued before the MoE prefill must have
            # finished; the last ok line names the stage a fault came after.
            _seen = getattr(self, "_sync_seen", None)
            if _seen is None:
                _seen = set()
                self._sync_seen = _seen
            # The key carries the row count: keyed by tag alone, the profile
            # run's width would claim it and silence every later call.
            _tag = f"moe.prefill.enter:{int(hidden_states.shape[0])}"
            if _tag not in _seen:
                _seen.add(_tag)
                if not torch.cuda.is_current_stream_capturing():
                    try:
                        torch.cuda.synchronize()
                        logger.info("[sync-stage] ok %s %s", _tag, self.layer_name)
                    except Exception as exc:  # noqa: BLE001
                        logger.error("[sync-stage] FAIL %s %s: %s",
                                     _tag, self.layer_name, str(exc)[:120])
                        raise
        ev, gout = drv.prefill_gpu(hidden_states, topk_ids, topk_weights)
        torch.cuda.current_stream().wait_event(ev)
        output = gout.to(hidden_states.dtype)
        if self.check_nan_in_output:
            bad_mask = torch.isnan(output) | torch.isinf(output)
            if bad_mask.any():
                output.masked_fill_(bad_mask, 0.0)
        return output

    def _init_gpu_prefill_driver(self):
        """Arm the GPU-prefill engine for this layer (lk_moe 2.8.x API)."""
        engine = get_gpu_prefill_engine()
        if engine == "cutlass":
            from lk_moe.prefill_cutlass import CutlassPrefill

            drv = CutlassPrefill.probe(self.lk_moe)
        elif engine == "flashinfer":
            # SM120 NVFP4-only engine sharing the staging tier's pool; probe()
            # raises for a layer whose format/shape it cannot serve.
            from lk_moe.prefill_flashinfer import FlashinferPrefill

            drv = FlashinferPrefill.probe(self.lk_moe)
        else:
            # lk_moe 2.9.x: StagingPrefill removed, TritonPrefill is the
            # default engine.
            from lk_moe.prefill_triton import TritonPrefill

            drv = TritonPrefill.probe(self.lk_moe)
        if drv is None:
            raise RuntimeError(
                f"GPU-prefill layer {self.layer_name}: {engine} engine probe "
                f"failed (build lacks the prefill binding or the arena was "
                f"not initialized -- check cfg.gpu_prefill_engine)"
            )
        self._gpu_prefill_driver = drv
        self._arm_prefill_quant(drv)
        logger.info(
            "[lk_moe] gpu-prefill driver %s armed for layer %s",
            engine,
            self.layer_name,
        )

    def _arm_prefill_quant(self, drv) -> None:
        """Resolve LK_GPU_PREFILL_QUANT for this layer and arm the engine.

        The engine claims what it implements (``w4a4_support`` today); the
        request/fallback policy is the validity table in
        :mod:`vllm.utils.lk_moe_env`, shared with sglang. A mode the engine
        lacks degrades to the safe mode with one warning -- precision is a
        speed setting here, not a correctness setting.
        """
        weight_format = getattr(self, "_lk_weight_format", None)
        if weight_format is None:
            raise RuntimeError(
                f"layer {self.layer_name}: no expert-weight format recorded -- "
                f"every lk_moe layer path sets _lk_weight_format where it calls "
                f"fill_lk_moe_config()"
            )
        requested = get_lk_moe_config().prefill_quant
        mode = resolve_gpu_prefill_quant_for_layer(weight_format)
        self._lk_prefill_quant_mode = mode
        if mode == "w4a4":
            self.lk_moe_arm_w4a4()
        key = (requested, weight_format, mode)
        if key not in _PREFILL_QUANT_LOGGED:
            _PREFILL_QUANT_LOGGED.add(key)
            logger.info(
                "[prefill] quant=%s (requested %s, weights %s)",
                mode,
                requested,
                weight_format,
            )

    def lk_moe_arm_w4a4(self):
        """Hand this checkpoint's calibrated FP4 activation multipliers to the
        engine driver. Which formats carry what is a property of the checkpoint
        (recorded in ``_lk_weight_format`` by the path that built this layer):

        * ``nvfp4`` -- e4m3 scales at 16-element blocks -- carries
          ``w13/w2_input_scale`` (the calibrated per-layer activation scales)
          plus ``w13_weight_scale_2``, which is what the gate/up ratio below is
          read from.
        * ``mxfp4`` -- e8m0 scales at 32-element blocks -- carries no
          input_scale: MXFP4 derives the activation scale per block, so the
          engine discards the global multiplier for it (lk_moe
          csrc/cuda/moe_v2_gpu_quant.cuh, "global_scale is ignored for MXFP4").
          Nothing to arm, so nothing to read.

        Reading the NVFP4 names unconditionally booted the first MXFP4 W4A4
        attempt into ``AttributeError: 'w13_weight_scale_2'`` (sglang,
        2026-11-10, DeepSeek-V4-Flash-0731). The engine answers for itself via
        ``w4a4_support()`` either way.
        """
        drv = getattr(self, "_gpu_prefill_driver", None)
        if drv is None or not drv.w4a4_support():
            return
        if self._lk_weight_format != "nvfp4":
            return
        one = torch.ones((), dtype=torch.float32)
        gs13 = getattr(self, "w13_weight_scale_2", None)
        a13 = getattr(self, "w13_input_scale", None)
        a2 = getattr(self, "w2_input_scale", None)
        if gs13 is None or a13 is None or a2 is None:
            logger.warning(
                "[lk_moe] W4A4 requested for %s but the checkpoint has no "
                "calibrated input scales; staying W4A16",
                self.layer_name,
            )
            return
        gs13 = gs13.detach().to(torch.float32)
        ratio = one
        if gs13.dim() > 1 and gs13.shape[-1] >= 2:
            gate, up = gs13[..., 0], gs13[..., 1]
            ratio = torch.where(gate > 0, up / gate, torch.ones_like(up)).amax()
        drv.enable_w4a4(
            one / a13.detach().to(torch.float32).amax(),
            one / (ratio * a2.detach().to(torch.float32).amax()),
        )
        logger.info("[lk_moe] W4A4 armed for layer %s", self.layer_name)

# Mark the RoutedExperts weight_loader as supporting MoE-specific parameters
RoutedExperts.weight_loader.supports_moe_loading = True  # type: ignore[attr-defined]
