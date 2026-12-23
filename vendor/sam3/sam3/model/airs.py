# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""Instance-aware feature restoration for SAM3."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


TensorOrNested = Union[torch.Tensor, object]


def _feature_tensor(feature: TensorOrNested) -> torch.Tensor:
    return getattr(feature, "tensors", feature)


def _replace_feature_tensor(feature: TensorOrNested, tensor: torch.Tensor) -> TensorOrNested:
    if hasattr(feature, "tensors") and hasattr(feature, "mask"):
        return type(feature)(tensor, feature.mask)
    return tensor


def _total_variation(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-2] < 2 or x.shape[-1] < 2:
        return x.new_zeros(())
    tv_h = (x[..., 1:, :] - x[..., :-1, :]).abs().mean()
    tv_w = (x[..., :, 1:] - x[..., :, :-1]).abs().mean()
    return tv_h + tv_w


def scale_delta_consistency_loss(
    core_delta: torch.Tensor,
    scale_deltas: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Align existing FPN adapter residual directions at a common resolution."""
    if core_delta.ndim != 4:
        raise ValueError("core_delta must have shape [B,C,H,W]")
    if not scale_deltas:
        raise ValueError("scale_deltas must contain at least one tensor")
    losses = []
    # The shared AIRS residual is the fixed target for this auxiliary term.
    # Detaching it confines the new P32 gradient to the existing scale adapters.
    reference = core_delta.detach().float()
    reference_norm = torch.linalg.vector_norm(
        reference, dim=1, keepdim=True
    ).clamp_min(1.0e-6)
    for scale_delta in scale_deltas:
        if scale_delta.ndim != 4 or scale_delta.shape[:2] != core_delta.shape[:2]:
            raise ValueError("scale delta batch and channel dimensions must match")
        aligned = F.interpolate(
            scale_delta.float(),
            size=core_delta.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        # Scale adapters start near zero. A relative norm floor avoids the
        # singular cosine gradient that an ordinary normalization would create
        # at initialization while preserving a bounded directional objective.
        aligned_norm = torch.linalg.vector_norm(
            aligned, dim=1, keepdim=True
        ).detach()
        stable_aligned_norm = torch.maximum(
            aligned_norm, 0.25 * reference_norm
        )
        cosine = (aligned * reference).sum(dim=1, keepdim=True) / (
            stable_aligned_norm * reference_norm
        )
        cosine = cosine.clamp(-1.0, 1.0)
        losses.append(1.0 - cosine.mean())
    return torch.stack(losses).mean()


class AlbedoReflectanceDisentangler(nn.Module):
    """Splits SAM3 visual features into stable instance and reflection residual maps."""

    def __init__(self, dim: int = 256, hidden_dim: int = 256) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(32, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(32, hidden_dim),
            nn.GELU(),
        )
        self.instance_head = nn.Conv2d(hidden_dim, dim, kernel_size=1)
        self.reflectance_head = nn.Conv2d(hidden_dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        shared = self.shared(x)
        f_ins = self.instance_head(shared)
        f_ref = self.reflectance_head(shared)
        return f_ins, f_ref


class DenseGraphAttentionLayer(nn.Module):
    """A small dense GAT layer with an explicit adjacency mask."""

    def __init__(self, dim: int = 256, num_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        bsz, num_nodes, dim = x.shape
        qkv = self.qkv(self.norm(x))
        qkv = qkv.view(bsz, num_nodes, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = adjacency[:, None].to(torch.bool)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attn = self.dropout(scores.softmax(dim=-1))
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(bsz, num_nodes, dim)
        return x + self.proj(out)


class DenseGAT(nn.Module):
    """Two-layer dense graph attention over pooled AIRS region tokens."""

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        similarity_threshold: float = 0.1,
        spatial_radius: float = 0.22,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                DenseGraphAttentionLayer(dim=dim, num_heads=num_heads, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        self.similarity_threshold = similarity_threshold
        self.spatial_radius = spatial_radius

    def build_adjacency(self, tokens: torch.Tensor, grid_size: Tuple[int, int]) -> torch.Tensor:
        bsz, num_nodes, _ = tokens.shape
        norm_tokens = F.normalize(tokens, dim=-1)
        sim = torch.matmul(norm_tokens, norm_tokens.transpose(1, 2))

        h, w = grid_size
        ys, xs = torch.meshgrid(
            torch.linspace(0, 1, h, device=tokens.device, dtype=tokens.dtype),
            torch.linspace(0, 1, w, device=tokens.device, dtype=tokens.dtype),
            indexing="ij",
        )
        coords = torch.stack([ys.reshape(-1), xs.reshape(-1)], dim=-1)
        dist = torch.cdist(coords, coords, p=2)
        spatial_adj = dist <= self.spatial_radius
        sim_adj = sim >= self.similarity_threshold
        eye = torch.eye(num_nodes, device=tokens.device, dtype=torch.bool)
        return (sim_adj & spatial_adj[None]) | eye[None].expand(bsz, -1, -1)

    def forward(
        self,
        tokens: torch.Tensor,
        grid_size: Optional[Tuple[int, int]] = None,
        adjacency: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if adjacency is None:
            if grid_size is None:
                raise ValueError("grid_size is required when adjacency is not supplied")
            adjacency = self.build_adjacency(tokens, grid_size)
        out = tokens
        for layer in self.layers:
            out = layer(out, adjacency)
        return out, adjacency


class PrototypeMemory(nn.Module):
    """Prototype retrieval bank with learnable and frozen non-parametric modes."""

    def __init__(
        self,
        dim: int = 256,
        num_prototypes: int = 64,
        topk: int = 4,
        map_size: int = 16,
        mode: str = "learnable",
    ) -> None:
        super().__init__()
        if mode not in {"learnable", "nonparametric_frozen"}:
            raise ValueError("memory mode must be learnable or nonparametric_frozen")
        self.topk = topk
        self.map_size = map_size
        self.mode = mode
        prototype_keys = torch.randn(num_prototypes, dim) * 0.02
        prototype_maps = torch.randn(num_prototypes, 1, map_size, map_size) * 0.02
        if mode == "learnable":
            self.prototype_keys = nn.Parameter(prototype_keys)
            self.prototype_maps = nn.Parameter(prototype_maps)
        else:
            # The candidate protocol converts the already-trained prototype
            # store to immutable buffers. Retrieval therefore adds no trainable
            # parameters and checkpoint values remain exactly load-compatible.
            self.register_buffer("prototype_keys", prototype_keys)
            self.register_buffer("prototype_maps", prototype_maps)

    def forward(self, query: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.prototype_keys.numel() == 0:
            zero_map = query.new_zeros(query.shape[0], 1, self.map_size, self.map_size)
            return {
                "prototype_vector": query.new_zeros(query.shape),
                "prototype_map": zero_map,
                "similarities": query.new_zeros(query.shape[0], 0),
                "indices": torch.empty(query.shape[0], 0, dtype=torch.long, device=query.device),
                "loss_memory": query.new_zeros(()),
            }

        query_n = F.normalize(query, dim=-1)
        key_n = F.normalize(self.prototype_keys, dim=-1)
        sim = torch.matmul(query_n, key_n.t())
        k = min(self.topk, self.prototype_keys.shape[0])
        top_sim, top_idx = torch.topk(sim, k=k, dim=-1)
        weights = top_sim.softmax(dim=-1)

        keys = self.prototype_keys[top_idx]
        maps = self.prototype_maps[top_idx]
        prototype_vector = (weights[..., None] * keys).sum(dim=1)
        prototype_map = (weights[..., None, None, None] * maps).sum(dim=1)
        # Symmetric stop-gradient alignment: the query branch and the selected
        # prototype branch both receive a useful gradient, without allowing
        # either side to collapse by chasing the other in the same term.
        query_to_memory = 1.0 - F.cosine_similarity(
            query, prototype_vector.detach(), dim=-1
        ).mean()
        memory_to_query = 1.0 - F.cosine_similarity(
            query.detach(), prototype_vector, dim=-1
        ).mean()
        loss_memory = 0.5 * (query_to_memory + memory_to_query)
        return {
            "prototype_vector": prototype_vector,
            "prototype_map": prototype_map,
            "similarities": top_sim,
            "indices": top_idx,
            "loss_memory": loss_memory,
        }


class PrototypeGuidedFeatureAdapter(nn.Module):
    """Injects AIRS instance and prototype priors back into SAM3 feature space."""

    def __init__(self, dim: int = 256) -> None:
        super().__init__()
        self.prototype_map_proj = nn.Conv2d(1, dim, kernel_size=1)
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * 3, dim, kernel_size=1),
            nn.GroupNorm(32, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1),
        )
        self.modulation = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        base: torch.Tensor,
        f_ins: torch.Tensor,
        prototype_vector: torch.Tensor,
        prototype_map: torch.Tensor,
    ) -> torch.Tensor:
        proto_spatial = F.interpolate(
            prototype_map,
            size=base.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        proto_spatial = self.prototype_map_proj(proto_spatial)
        fused = self.fuse(torch.cat([base, f_ins, proto_spatial], dim=1))
        gamma, beta = self.modulation(prototype_vector).chunk(2, dim=-1)
        gamma = gamma.tanh().unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        enhanced = fused * (1.0 + gamma) + beta
        return base + self.residual_scale.to(base.dtype) * enhanced


# AIRS-SAM3 modification begin
class AIRSDecoupler(AlbedoReflectanceDisentangler):
    """Reflection-Robust Feature Decoupler."""


class AIRSRelationGraph(DenseGAT):
    """Cross-Region Instance Relation Graph."""


class AIRSMemoryPrototype(PrototypeMemory):
    """Memory-Guided Instance Prototype Augmentation."""
# AIRS-SAM3 modification end


class AIRSModule(nn.Module):
    """Reflection-aware feature enhancement module for SAM3 image grounding."""

    def __init__(
        self,
        dim: int = 256,
        graph_size: int = 24,
        graph_heads: int = 4,
        graph_layers: int = 2,
        graph_similarity_threshold: float = 0.1,
        graph_spatial_radius: float = 0.22,
        graph_iou_threshold: float = 0.35,
        graph_edge_mode: str = "legacy",
        graph_residual_strength: float = 1.0,
        use_dbscan: bool = False,
        dbscan_eps: float = 0.35,
        dbscan_min_samples: int = 2,
        memory_size: int = 64,
        memory_topk: int = 4,
        memory_map_size: int = 16,
        memory_mode: str = "learnable",
        memory_residual_strength: float = 1.0,
        memory_reliability_mode: str = "none",
        distill_temperature: float = 0.2,
        reflectance_tv_weight: float = 0.25,
        use_decoupler: bool = True,
        use_graph: bool = True,
        use_memory: bool = True,
        airs_fusion_alpha: float = 0.25,
        fusion_interface: str = "zero_gate",
        num_fpn_scales: int = 3,
        fusion_gate_init: float = 0.02,
        fusion_gate_max: float = 0.3,
        graph_node_mode: str = "grid",
        use_teacher_proposals: bool = False,
        teacher_proposal_score_threshold: float = 0.20,
        teacher_proposal_max_per_image: int = 64,
        scale_delta_consistency_enabled: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 <= float(airs_fusion_alpha) <= 1.0:
            raise ValueError("airs_fusion_alpha must be in [0, 1]")
        if fusion_interface not in {"zero_gate", "legacy_alpha"}:
            raise ValueError("fusion_interface must be zero_gate or legacy_alpha")
        if num_fpn_scales <= 0:
            raise ValueError("num_fpn_scales must be positive")
        if not 0.0 <= float(fusion_gate_init) <= float(fusion_gate_max):
            raise ValueError("fusion_gate_init must be in [0, fusion_gate_max]")
        if float(fusion_gate_max) <= 0.0:
            raise ValueError("fusion_gate_max must be positive")
        if graph_node_mode not in {"grid", "proposal"}:
            raise ValueError("graph_node_mode must be grid or proposal")
        if not 0.0 <= float(teacher_proposal_score_threshold) <= 1.0:
            raise ValueError("teacher_proposal_score_threshold must be in [0, 1]")
        if int(teacher_proposal_max_per_image) <= 0:
            raise ValueError("teacher_proposal_max_per_image must be positive")
        if not 0.0 <= float(graph_iou_threshold) <= 1.0:
            raise ValueError("graph_iou_threshold must be in [0, 1]")
        if graph_edge_mode not in {"legacy", "iou_or_similarity"}:
            raise ValueError("graph_edge_mode must be legacy or iou_or_similarity")
        if not 0.0 <= float(graph_residual_strength) <= 1.0:
            raise ValueError("graph_residual_strength must be in [0, 1]")
        if float(dbscan_eps) < 0.0:
            raise ValueError("dbscan_eps must be non-negative")
        if int(dbscan_min_samples) <= 0:
            raise ValueError("dbscan_min_samples must be positive")
        if memory_mode not in {"learnable", "nonparametric_frozen"}:
            raise ValueError("memory_mode must be learnable or nonparametric_frozen")
        if not 0.0 <= float(memory_residual_strength) <= 1.0:
            raise ValueError("memory_residual_strength must be in [0, 1]")
        if memory_reliability_mode not in {"none", "cosine"}:
            raise ValueError("memory_reliability_mode must be none or cosine")
        self.graph_size = graph_size
        self.distill_temperature = distill_temperature
        self.reflectance_tv_weight = reflectance_tv_weight
        self.use_decoupler = use_decoupler
        self.use_graph = use_graph
        self.use_memory = use_memory
        # This is deliberately a plain runtime value instead of a parameter or
        # buffer.  Old AIRS checkpoints therefore remain strictly loadable, and
        # validation can sweep alpha without mutating checkpoint state.
        self.airs_fusion_alpha = float(airs_fusion_alpha)
        self.fusion_interface = fusion_interface
        self.num_fpn_scales = int(num_fpn_scales)
        self.fusion_gate_max = float(fusion_gate_max)
        self.graph_node_mode = graph_node_mode
        self.use_teacher_proposals = bool(use_teacher_proposals)
        self.teacher_proposal_score_threshold = float(teacher_proposal_score_threshold)
        self.teacher_proposal_max_per_image = int(teacher_proposal_max_per_image)
        self.scale_delta_consistency_enabled = bool(
            scale_delta_consistency_enabled
        )
        self.graph_iou_threshold = float(graph_iou_threshold)
        self.graph_edge_mode = graph_edge_mode
        self.graph_residual_strength = float(graph_residual_strength)
        self.use_dbscan = bool(use_dbscan)
        self.dbscan_eps = float(dbscan_eps)
        self.dbscan_min_samples = int(dbscan_min_samples)
        self.memory_residual_strength = float(memory_residual_strength)
        self.memory_reliability_mode = memory_reliability_mode
        self.force_zero_gate = False
        # AIRS-SAM3 modification begin
        self.disentangler = AIRSDecoupler(dim=dim, hidden_dim=dim)
        self.graph = AIRSRelationGraph(
            dim=dim,
            num_heads=graph_heads,
            num_layers=graph_layers,
            similarity_threshold=graph_similarity_threshold,
            spatial_radius=graph_spatial_radius,
        )
        self.memory = AIRSMemoryPrototype(
            dim=dim,
            num_prototypes=memory_size,
            topk=memory_topk,
            map_size=memory_map_size,
            mode=memory_mode,
        )
        # AIRS-SAM3 modification end
        self.adapter = PrototypeGuidedFeatureAdapter(dim=dim)
        # New clean-training interface.  The three AIRS core modules above are
        # unchanged; only their delta-to-SAM3 fusion is replaced.  Each FPN
        # scale gets an independent bounded gate and a near-zero-output 1x1
        # adapter.  An exactly-zero final adapter would sever the first-step
        # gradient to the AIRS core, memory, prototype adapter and gate.  The
        # tiny initialization below preserves the near-baseline start while
        # keeping the entire path trainable.  Setting gate=0 is still an exact
        # numerical SAM3 identity, as verified separately.
        self.scale_delta_adapters = nn.ModuleList(
            [nn.Conv2d(dim, dim, kernel_size=1) for _ in range(self.num_fpn_scales)]
        )
        for scale_adapter in self.scale_delta_adapters:
            nn.init.normal_(scale_adapter.weight, mean=0.0, std=1.0e-3)
            nn.init.zeros_(scale_adapter.bias)
        normalized_gate_init = float(fusion_gate_init) / self.fusion_gate_max
        self.fusion_gate_parameters = nn.Parameter(
            torch.full((self.num_fpn_scales,), normalized_gate_init, dtype=torch.float32)
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Strictly load legacy AIRS checkpoints while initializing new gates safely."""
        compatibility_values = {
            f"{prefix}fusion_gate_parameters": self.fusion_gate_parameters.detach().clone(),
        }
        for index, adapter in enumerate(self.scale_delta_adapters):
            compatibility_values[f"{prefix}scale_delta_adapters.{index}.weight"] = adapter.weight.detach().clone()
            compatibility_values[f"{prefix}scale_delta_adapters.{index}.bias"] = adapter.bias.detach().clone()
        for key, value in compatibility_values.items():
            if key not in state_dict:
                state_dict[key] = value
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def set_fusion_alpha(self, alpha: float) -> None:
        """Set the validation/inference residual strength without touching weights."""
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError("airs_fusion_alpha must be in [0, 1]")
        self.airs_fusion_alpha = float(alpha)

    def set_force_zero_gate(self, enabled: bool) -> None:
        """Disable residual updates for identity tests."""
        self.force_zero_gate = bool(enabled)

    def effective_fusion_gates(self) -> torch.Tensor:
        if self.force_zero_gate:
            return self.fusion_gate_parameters.new_zeros(self.num_fpn_scales)
        bounded = self.fusion_gate_parameters.clamp(0.0, 1.0) * self.fusion_gate_max
        return bounded * self.airs_fusion_alpha

    def forward(
        self,
        backbone_fpn: Sequence[TensorOrNested],
        proposal_masks: Optional[Union[List[torch.Tensor], torch.Tensor]] = None,
        proposal_scores: Optional[Union[List[torch.Tensor], torch.Tensor]] = None,
        return_debug: bool = False,
    ) -> Tuple[List[TensorOrNested], Dict[str, torch.Tensor]]:
        if len(backbone_fpn) == 0:
            raise ValueError("AIRSModule expects at least one FPN feature")

        features = list(backbone_fpn)
        base_feature = _feature_tensor(features[-1])
        if self.use_decoupler:
            f_ins, f_ref = self.disentangler(base_feature)
            reflectance_loss = self._reflectance_loss(f_ref)
        else:
            f_ins = base_feature
            f_ref = base_feature.new_zeros(base_feature.shape)
            reflectance_loss = base_feature.new_zeros(())

        if self.graph_node_mode == "proposal" and proposal_masks is not None:
            graph_result = self._proposal_graph_and_memory(
                f_ins,
                proposal_masks=proposal_masks,
                proposal_scores=proposal_scores,
            )
            graph_tokens = graph_result["graph_tokens"]
            adjacency = graph_result["adjacency"]
            instance_embedding = graph_result["instance_embedding"]
            memory_out = graph_result["memory_out"]
            distill_loss = graph_result["distill_loss"]
        else:
            pooled = F.adaptive_avg_pool2d(
                f_ins, output_size=(self.graph_size, self.graph_size)
            )
            tokens = pooled.flatten(2).transpose(1, 2)
            if self.use_graph:
                graph_update, adjacency = self.graph(
                    tokens, grid_size=(self.graph_size, self.graph_size)
                )
                if self.graph_residual_strength == 1.0:
                    graph_tokens = graph_update
                elif self.graph_residual_strength == 0.0:
                    graph_tokens = tokens
                else:
                    graph_tokens = tokens + self.graph_residual_strength * (
                        graph_update - tokens
                    )
                distill_loss = self._distillation_loss(graph_tokens)
            else:
                graph_tokens = tokens
                adjacency = torch.eye(
                    tokens.shape[1],
                    device=tokens.device,
                    dtype=torch.bool,
                )[None].expand(tokens.shape[0], -1, -1)
                distill_loss = tokens.new_zeros(())
            instance_embedding = graph_tokens.mean(dim=1)
            memory_out = self._run_memory(instance_embedding, base_feature)
            memory_out = self._apply_memory_residual(instance_embedding, memory_out)
        adapted = self.adapter(
            base=base_feature,
            f_ins=f_ins,
            prototype_vector=memory_out["prototype_vector"],
            prototype_map=memory_out["prototype_map"],
        )
        core_delta = adapted - base_feature
        scale_consistency_loss = core_delta.sum() * 0.0
        if self.fusion_interface == "legacy_alpha":
            # Diagnostic-only compatibility path for the archived 20-epoch
            # checkpoint.  New training must use ``zero_gate``.
            enhanced = base_feature + self.airs_fusion_alpha * core_delta
            features[-1] = _replace_feature_tensor(features[-1], enhanced)
            effective_gates = base_feature.new_zeros(len(features))
            effective_gates[-1] = self.airs_fusion_alpha
        else:
            if len(features) != self.num_fpn_scales:
                raise ValueError(
                    f"zero_gate expected {self.num_fpn_scales} FPN scales, got {len(features)}"
                )
            effective_gates = self.effective_fusion_gates().to(base_feature.device)
            scale_deltas = []
            for scale_index, feature in enumerate(features):
                scale_base = _feature_tensor(feature)
                scale_delta = F.interpolate(
                    core_delta,
                    size=scale_base.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                scale_delta = self.scale_delta_adapters[scale_index](scale_delta)
                if self.training and self.scale_delta_consistency_enabled:
                    scale_deltas.append(scale_delta)
                scale_out = scale_base + effective_gates[scale_index].to(scale_base.dtype) * scale_delta
                features[scale_index] = _replace_feature_tensor(feature, scale_out)
            if self.training and self.scale_delta_consistency_enabled:
                scale_consistency_loss = scale_delta_consistency_loss(
                    core_delta, scale_deltas
                )

        losses = {
            "loss_airs_ins": self._region_consistency_loss(
                f_ins, proposal_masks, proposal_scores
            ),
            "loss_airs_ref": reflectance_loss,
            "loss_airs_distill": distill_loss,
            "loss_airs_memory": memory_out["loss_memory"],
            "loss_airs_scale_consistency": scale_consistency_loss,
        }
        out: Dict[str, torch.Tensor] = {
            "losses": losses,
            "f_ins": f_ins,
            "f_ref": f_ref,
            "instance_embedding": instance_embedding,
            "airs_fusion_alpha": base_feature.new_tensor(self.airs_fusion_alpha),
            "effective_fusion_gates": effective_gates,
            "fusion_interface": self.fusion_interface,
            "graph_node_mode": self.graph_node_mode,
            "graph_edge_mode": self.graph_edge_mode,
            "graph_residual_strength": base_feature.new_tensor(
                self.graph_residual_strength
            ),
            "memory_residual_strength": base_feature.new_tensor(
                self.memory_residual_strength
            ),
            "memory_reliability_mode": self.memory_reliability_mode,
            "use_dbscan": self.use_dbscan,
            "scale_delta_consistency_enabled": self.scale_delta_consistency_enabled,
        }
        if return_debug:
            out.update(
                {
                    "graph_adjacency": adjacency,
                    "prototype_indices": memory_out["indices"],
                    "prototype_similarities": memory_out["similarities"],
                    "prototype_map": memory_out["prototype_map"],
                    "memory_reliability": memory_out["reliability"],
                }
            )
        return features, out

    def _run_memory(
        self, instance_embedding: torch.Tensor, base_feature: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        if self.use_memory:
            return self.memory(instance_embedding)
        return {
            "prototype_vector": instance_embedding,
            "prototype_map": base_feature.new_zeros(
                instance_embedding.shape[0],
                1,
                self.memory.map_size,
                self.memory.map_size,
            ),
            "indices": torch.empty(
                instance_embedding.shape[0],
                0,
                dtype=torch.long,
                device=instance_embedding.device,
            ),
            "similarities": instance_embedding.new_zeros(instance_embedding.shape[0], 0),
            "loss_memory": instance_embedding.new_zeros(()),
        }

    def _apply_memory_residual(
        self,
        query: torch.Tensor,
        memory_out: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Reliability-weighted memory residual with an explicit bounded gain."""
        if not self.use_memory:
            reliability = query.new_zeros(query.shape[0])
            memory_out["reliability"] = reliability
            return memory_out
        if self.memory_reliability_mode == "cosine":
            similarities = memory_out["similarities"]
            if similarities.shape[-1] == 0:
                reliability = query.new_zeros(query.shape[0])
            else:
                reliability = ((similarities.max(dim=-1).values + 1.0) * 0.5).clamp(
                    0.0, 1.0
                )
        else:
            reliability = query.new_ones(query.shape[0])
        if self.memory_reliability_mode == "none" and self.memory_residual_strength == 1.0:
            memory_out["reliability"] = reliability
            return memory_out
        gain = self.memory_residual_strength * reliability
        retrieved = memory_out["prototype_vector"]
        memory_out["prototype_vector"] = query + gain[:, None] * (retrieved - query)
        memory_out["reliability"] = reliability
        return memory_out

    def _dbscan_labels(self, tokens: torch.Tensor) -> torch.Tensor:
        """Deterministic cosine-DBSCAN; noise proposals remain singleton clusters."""
        count = tokens.shape[0]
        if count == 0:
            return torch.empty(0, dtype=torch.long, device=tokens.device)
        normalized = F.normalize(tokens.detach().float(), dim=-1)
        distance = 1.0 - torch.matmul(normalized, normalized.t())
        neighbors = (distance <= self.dbscan_eps).cpu()
        labels = [-1] * count
        visited = [False] * count
        cluster_id = 0
        for point in range(count):
            if visited[point]:
                continue
            visited[point] = True
            point_neighbors = torch.nonzero(neighbors[point], as_tuple=False).flatten().tolist()
            if len(point_neighbors) < self.dbscan_min_samples:
                continue
            labels[point] = cluster_id
            seeds = list(point_neighbors)
            seed_set = set(seeds)
            cursor = 0
            while cursor < len(seeds):
                candidate = seeds[cursor]
                cursor += 1
                if not visited[candidate]:
                    visited[candidate] = True
                    candidate_neighbors = torch.nonzero(
                        neighbors[candidate], as_tuple=False
                    ).flatten().tolist()
                    if len(candidate_neighbors) >= self.dbscan_min_samples:
                        for neighbor in candidate_neighbors:
                            if neighbor not in seed_set:
                                seeds.append(neighbor)
                                seed_set.add(neighbor)
                if labels[candidate] < 0:
                    labels[candidate] = cluster_id
            cluster_id += 1
        for point, label in enumerate(labels):
            if label < 0:
                labels[point] = cluster_id
                cluster_id += 1
        return torch.tensor(labels, dtype=torch.long, device=tokens.device)

    def _proposal_graph_and_memory(
        self,
        f_ins: torch.Tensor,
        *,
        proposal_masks: Union[List[torch.Tensor], torch.Tensor],
        proposal_scores: Optional[Union[List[torch.Tensor], torch.Tensor]],
    ) -> Dict[str, object]:
        if isinstance(proposal_masks, torch.Tensor):
            masks_by_image = (
                [proposal_masks]
                if proposal_masks.ndim == 3
                else [proposal_masks[index] for index in range(proposal_masks.shape[0])]
            )
        else:
            masks_by_image = list(proposal_masks)
        if isinstance(proposal_scores, torch.Tensor):
            scores_by_image = (
                [proposal_scores]
                if proposal_scores.ndim == 1
                else [proposal_scores[index] for index in range(proposal_scores.shape[0])]
            )
        elif proposal_scores is None:
            scores_by_image = []
        else:
            scores_by_image = list(proposal_scores)

        per_image_embeddings = []
        per_image_maps = []
        graph_token_debug = []
        adjacency_debug = []
        prototype_indices_debug = []
        prototype_similarities_debug = []
        cluster_labels_debug = []
        memory_reliability_debug = []
        distill_losses = []
        memory_losses = []

        for batch_index in range(f_ins.shape[0]):
            masks = (
                masks_by_image[batch_index]
                if batch_index < len(masks_by_image)
                else f_ins.new_zeros((0, *f_ins.shape[-2:]))
            )
            masks = masks.to(device=f_ins.device, dtype=f_ins.dtype)
            if masks.ndim == 2:
                masks = masks[None]
            if masks.numel() == 0:
                masks = f_ins.new_ones((1, *f_ins.shape[-2:]))
            else:
                masks = F.interpolate(
                    masks[:, None],
                    size=f_ins.shape[-2:],
                    mode="nearest",
                )[:, 0]
                masks = (masks > 0.5).to(f_ins.dtype)

            flat_masks = masks.flatten(1)
            valid = flat_masks.sum(1) > 0
            masks = masks[valid]
            flat_masks = flat_masks[valid]
            if masks.shape[0] == 0:
                masks = f_ins.new_ones((1, *f_ins.shape[-2:]))
                flat_masks = masks.flatten(1)
            feature_flat = f_ins[batch_index].flatten(1).transpose(0, 1)
            tokens = torch.matmul(flat_masks, feature_flat)
            tokens = tokens / flat_masks.sum(1, keepdim=True).clamp_min(1.0)

            ys, xs = torch.meshgrid(
                torch.linspace(0.0, 1.0, f_ins.shape[-2], device=f_ins.device, dtype=f_ins.dtype),
                torch.linspace(0.0, 1.0, f_ins.shape[-1], device=f_ins.device, dtype=f_ins.dtype),
                indexing="ij",
            )
            coords = torch.stack((ys.flatten(), xs.flatten()), dim=1)
            centers = torch.matmul(flat_masks, coords)
            centers = centers / flat_masks.sum(1, keepdim=True).clamp_min(1.0)
            spatial_close = torch.cdist(centers, centers) <= self.graph.spatial_radius
            normalized = F.normalize(tokens, dim=-1)
            similarity = torch.matmul(normalized, normalized.t())
            intersection = torch.matmul(flat_masks, flat_masks.t())
            union = (
                flat_masks.sum(1)[:, None]
                + flat_masks.sum(1)[None, :]
                - intersection
            )
            mask_iou = intersection / union.clamp_min(1.0)
            legacy_adjacency = spatial_close & (
                similarity >= self.graph.similarity_threshold
            )
            if self.graph_edge_mode == "iou_or_similarity":
                adjacency = (mask_iou >= self.graph_iou_threshold) | legacy_adjacency
            else:
                adjacency = legacy_adjacency
            adjacency.fill_diagonal_(True)

            if self.use_graph:
                graph_update, adjacency_batched = self.graph(
                    tokens[None], adjacency=adjacency[None]
                )
                graph_update = graph_update[0]
                if self.graph_residual_strength == 1.0:
                    graph_tokens = graph_update
                elif self.graph_residual_strength == 0.0:
                    graph_tokens = tokens
                else:
                    graph_tokens = tokens + self.graph_residual_strength * (
                        graph_update - tokens
                    )
                adjacency = adjacency_batched[0]
                distill_losses.append(self._distillation_loss(graph_tokens[None]))
            else:
                graph_tokens = tokens
                distill_losses.append(tokens.new_zeros(()))

            scores = (
                scores_by_image[batch_index].to(device=f_ins.device, dtype=torch.float32)
                if batch_index < len(scores_by_image)
                else torch.ones(graph_tokens.shape[0], device=f_ins.device)
            )
            scores = scores.flatten()
            if scores.shape[0] != valid.shape[0]:
                scores = torch.ones(graph_tokens.shape[0], device=f_ins.device)
            else:
                scores = scores[valid]
            if scores.shape[0] != graph_tokens.shape[0]:
                scores = torch.ones(graph_tokens.shape[0], device=f_ins.device)
            if self.use_dbscan:
                cluster_labels = self._dbscan_labels(graph_tokens)
            else:
                cluster_labels = torch.arange(
                    graph_tokens.shape[0], device=graph_tokens.device
                )
            cluster_queries = []
            cluster_scores = []
            for cluster_id in torch.unique(cluster_labels, sorted=True).tolist():
                members = cluster_labels == cluster_id
                member_scores = scores[members].clamp_min(0.0)
                member_weights = member_scores / member_scores.sum().clamp_min(1.0e-6)
                cluster_queries.append(
                    (member_weights[:, None] * graph_tokens[members]).sum(0)
                )
                cluster_scores.append(member_scores.max())
            cluster_queries = torch.stack(cluster_queries)
            cluster_scores = torch.stack(cluster_scores)
            region_memory = self._run_memory(
                cluster_queries, f_ins[batch_index : batch_index + 1]
            )
            region_memory = self._apply_memory_residual(cluster_queries, region_memory)
            weights = cluster_scores.clamp_min(0.0)
            weights = weights / weights.sum().clamp_min(1.0e-6)
            per_image_embeddings.append(
                (weights[:, None] * region_memory["prototype_vector"]).sum(0)
            )
            per_image_maps.append(
                (weights[:, None, None, None] * region_memory["prototype_map"]).sum(0)
            )
            memory_losses.append(region_memory["loss_memory"])
            graph_token_debug.append(graph_tokens)
            adjacency_debug.append(adjacency)
            prototype_indices_debug.append(region_memory["indices"])
            prototype_similarities_debug.append(region_memory["similarities"])
            cluster_labels_debug.append(cluster_labels)
            memory_reliability_debug.append(region_memory["reliability"])

        instance_embedding = torch.stack(per_image_embeddings)
        prototype_map = torch.stack(per_image_maps)
        memory_out = {
            "prototype_vector": instance_embedding,
            "prototype_map": prototype_map,
            "indices": prototype_indices_debug,
            "similarities": prototype_similarities_debug,
            "loss_memory": torch.stack(memory_losses).mean(),
            "reliability": memory_reliability_debug,
        }
        return {
            "graph_tokens": graph_token_debug,
            "adjacency": adjacency_debug,
            "instance_embedding": instance_embedding,
            "memory_out": memory_out,
            "distill_loss": torch.stack(distill_losses).mean(),
            "cluster_labels": cluster_labels_debug,
        }

    def _reflectance_loss(self, f_ref: torch.Tensor) -> torch.Tensor:
        sparse = f_ref.abs().mean()
        return sparse + self.reflectance_tv_weight * _total_variation(f_ref)

    def _distillation_loss(self, graph_tokens: torch.Tensor) -> torch.Tensor:
        flat = graph_tokens.reshape(-1, graph_tokens.shape[-1])
        if flat.shape[0] < 2:
            return flat.new_zeros(())
        query = F.normalize(flat, dim=-1)
        target = F.normalize(flat.detach(), dim=-1)
        logits = torch.matmul(query, target.t()) / self.distill_temperature
        labels = torch.arange(flat.shape[0], device=flat.device)
        return F.cross_entropy(logits, labels)

    def _region_consistency_loss(
        self,
        f_ins: torch.Tensor,
        proposal_masks: Optional[Union[List[torch.Tensor], torch.Tensor]],
        proposal_scores: Optional[Union[List[torch.Tensor], torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Low-memory region consistency loss.

        The previous implementation explicitly built a tensor with shape
        [num_masks, 1, channels, height * width] via:

            centered = flat_feat.unsqueeze(0) - means[:, :, :, None]

        For images with many proposal masks, this can allocate tens of GB.
        This implementation computes the same masked feature variance using
        E[x^2] - E[x]^2 and processes masks in small chunks, avoiding the
        num_masks x channels x pixels intermediate tensor.
        """
        if proposal_masks is None:
            return f_ins.new_zeros(())

        if isinstance(proposal_masks, torch.Tensor):
            if proposal_masks.dim() == 3:
                proposal_list: List[torch.Tensor] = [proposal_masks]
            elif proposal_masks.dim() == 4:
                proposal_list = [proposal_masks[i] for i in range(proposal_masks.shape[0])]
            else:
                return f_ins.new_zeros(())
        else:
            proposal_list = proposal_masks

        if isinstance(proposal_scores, torch.Tensor):
            score_list = (
                [proposal_scores]
                if proposal_scores.ndim == 1
                else [proposal_scores[i] for i in range(proposal_scores.shape[0])]
            )
        elif proposal_scores is None:
            score_list = []
        else:
            score_list = list(proposal_scores)

        losses = []
        chunk_size = 32

        for batch_idx, masks in enumerate(proposal_list[: f_ins.shape[0]]):
            if masks is None or masks.numel() == 0:
                continue

            masks = masks.to(device=f_ins.device, dtype=f_ins.dtype)
            if masks.dim() == 2:
                masks = masks.unsqueeze(0)
            elif masks.dim() > 3:
                masks = masks.reshape(-1, masks.shape[-2], masks.shape[-1])

            masks = F.interpolate(
                masks.unsqueeze(1),
                size=f_ins.shape[-2:],
                mode="nearest",
            ).squeeze(1)

            flat_masks = masks.flatten(1)
            mask_area = flat_masks.sum(dim=1)
            valid = mask_area > 0
            if not valid.any():
                continue

            flat_masks = flat_masks[valid]
            feat = f_ins[batch_idx]
            flat_feat = feat.flatten(1)  # [C, K]
            feat_t = flat_feat.transpose(0, 1).contiguous()  # [K, C]
            feat_sq_t = feat_t.square()

            scores = (
                score_list[batch_idx].to(device=f_ins.device, dtype=torch.float32).flatten()
                if batch_idx < len(score_list)
                else torch.ones(valid.shape[0], device=f_ins.device)
            )
            if scores.shape[0] == valid.shape[0]:
                scores = scores[valid]
            else:
                scores = torch.ones(flat_masks.shape[0], device=f_ins.device)
            per_region_losses = []
            per_region_weights = []
            for start in range(0, flat_masks.shape[0], chunk_size):
                chunk_masks = flat_masks[start : start + chunk_size]
                denom = chunk_masks.sum(dim=1).clamp_min(1.0)

                means = torch.matmul(chunk_masks, feat_t) / denom[:, None]
                second_moments = torch.matmul(chunk_masks, feat_sq_t) / denom[:, None]

                # Var[x] = E[x^2] - E[x]^2. Clamp avoids tiny negative values
                # from mixed-precision numerical round-off.
                variances = (second_moments - means.square()).clamp_min(0.0)
                per_region_losses.append(variances.mean(dim=1))
                per_region_weights.append(scores[start : start + chunk_size])

            if per_region_losses:
                region_losses = torch.cat(per_region_losses)
                region_weights = torch.cat(per_region_weights).clamp_min(0.0)
                losses.append(
                    (region_losses * region_weights).sum()
                    / region_weights.sum().clamp_min(1.0e-6)
                )

        if not losses:
            return f_ins.new_zeros(())
        return torch.stack(losses).mean()
