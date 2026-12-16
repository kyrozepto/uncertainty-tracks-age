"""The model, and the typed contract it returns.

``AgeModel`` is deliberately small. All three scenarios -- scalar anchor,
fixed-width DLDL, adaptive-width DLDL -- are the same forward pass with a
different head and an optional sigma branch, so there is no branching on task,
no flag interaction matrix, and nothing for a caller to feature-detect.

The previous codebase returned a dict populated at 38 different sites, with a
docstring instructing consumers to probe for keys. :class:`ModelOutput` replaces
that with six named fields: a consumer that needs the distribution asks for it
and gets a named error naming the head that failed to produce it, rather than a
``KeyError`` several thousand steps into training.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from torch import Tensor, nn

from ..config import ModelConfig
from .ambiguity import FaithfulAsymModule, SextantEvidenceModule
from .auxiliary import PixelClassifier
from .evidence import ToothEvidence
from .heads import build_head, build_sigma_branch
from .literature import CoralHead, DexHead, LaplaceNllHead, build_literature_model
from .pairwise import PairComparator
from .patches import PatchBranch
from .pooling import SpatialAttentionPool
from .uncertainty import ErrorCoupledHeads

__all__ = ["ModelOutput", "AgeModel", "backbone_layer_ids", "batch_inputs", "build_backbone",
           "build_model"]


class ModelOutputError(RuntimeError):
    """Raised when a consumer needs a field the configured head does not produce."""


@dataclass(frozen=True, slots=True)
class ModelOutput:
    """One forward pass.

    ``pooled`` and ``age_pred`` are always present -- every head predicts an age,
    which is why the training loop can compute its selection metric without
    knowing which head it is driving.

    ``sigma`` is the width of the *target* distribution and needs a label, so it
    appears only under the adaptive variant. ``spread`` is the width of the
    *predicted* distribution and needs no label, so it is available at inference.
    Keeping them as separate fields is what stops the uncertainty analysis from
    silently reading one where it meant the other.
    """

    pooled: Tensor
    age_pred: Tensor
    logits: Tensor | None = None
    probs: Tensor | None = None
    spread: Tensor | None = None
    sigma: Tensor | None = None
    extras: Mapping[str, Tensor] = field(default_factory=dict)

    def require_distribution(self) -> tuple[Tensor, Tensor]:
        """``(probs, spread)``, or a named error explaining what is missing."""
        if self.probs is None or self.spread is None:
            raise ModelOutputError(
                "this output carries no distribution; a distribution head is required "
                "(set model.head.kind='distribution')"
            )
        return self.probs, self.spread

    def require_logits(self) -> Tensor:
        """The pre-softmax scores, or a named error.

        Distillation tempers the logits rather than the probabilities, so it needs
        this field specifically -- ``probs`` has already been softmaxed at tau = 1
        and re-tempering it is a different quantity.
        """
        if self.logits is None:
            raise ModelOutputError(
                "this output carries no logits; a distribution head is required "
                "(set model.head.kind='distribution')"
            )
        return self.logits

    def require_sigma(self) -> Tensor:
        if self.sigma is None:
            raise ModelOutputError(
                "this output carries no predicted width; the sigma branch is required "
                "(set model.sigma.mode='adaptive')"
            )
        return self.sigma


def build_backbone(cfg: ModelConfig) -> tuple[nn.Module, int]:
    """Any timm model, by name.

    One function replaces the previous codebase's twenty near-identical wrapper
    functions; a different backbone is a string in YAML, not new code.
    """
    import timm

    extra = {"dynamic_img_size": True} if cfg.backbone.dynamic_img_size else {}
    backbone = timm.create_model(
        cfg.backbone.timm_name,
        pretrained=cfg.backbone.pretrained,
        num_classes=0,       # drop the classifier
        global_pool="avg",   # global average pooling -> (B, D)
        **extra,
    )
    if cfg.backbone.grad_checkpointing:
        backbone.set_grad_checkpointing(True)
    return backbone, backbone.num_features


def backbone_layer_ids(backbone: nn.Module) -> dict[str, int]:
    """Parameter name -> depth index, from timm's own fine-grained group matcher.

    Depth 0 is the stem; the largest index is the last block before pooling. This
    is the grouping timm's BEiT-style layer decay uses, read without its
    weight-decay rules, so a decayed cell differs from its reference in the
    learning rates alone.
    """
    from timm.models import group_parameters

    matcher = getattr(backbone, "group_matcher", None)
    if not callable(matcher):
        raise ValueError(
            f"{type(backbone).__name__} has no group_matcher; train.optim.layer_decay "
            "needs a timm backbone that declares its layers"
        )
    layers = group_parameters(backbone, matcher(coarse=False), reverse=True)
    names = [name for name, _ in backbone.named_parameters()]
    missing = [name for name in names if name not in layers]
    if missing:
        raise ValueError(f"group_matcher left parameters without a layer: {missing[:5]}")
    return {name: int(layers[name]) for name in names}


class AgeModel(nn.Module):
    """Backbone -> pooled feature -> head, plus an optional sigma branch."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone, feature_dim = build_backbone(cfg)
        self.feature_dim = feature_dim
        if cfg.literature.kind == "coral":
            self.head: nn.Module = CoralHead(feature_dim, cfg)
        elif cfg.literature.kind == "dex":
            self.head = DexHead(feature_dim, cfg)
        elif cfg.literature.kind == "laplace_nll":
            self.head = LaplaceNllHead(feature_dim, cfg)
        else:
            self.head = build_head(feature_dim, cfg)
        self.sigma_branch = (
            build_sigma_branch(feature_dim, cfg.sigma) if cfg.sigma.mode == "adaptive" else None
        )
        # Construct last: paired seeds keep every shared module's initialization.
        self.pooling = (
            SpatialAttentionPool(feature_dim, cfg.pooling)
            if cfg.pooling.kind == "spatial_attention" else None
        )
        # Training-only, zero-initialised, and drawn from no generator, so its
        # presence moves neither the shared initialisation nor the data order.
        self.local_head = (
            PixelClassifier(feature_dim, cfg.bins.num_bins)
            if cfg.auxiliary.kind == "pixel" else None
        )
        # U1. Read-out heads for the error scale, built from a private generator and
        # zeroed outputs, so they too leave the shared initialisation where it was.
        self.uncertainty = (
            ErrorCoupledHeads(feature_dim, cfg)
            if cfg.uncertainty.kind == "error_coupled" else None
        )
        # O1. The comparator, built inside a forked random state, so it too leaves
        # the shared initialisation and the global generator where they were.
        self.comparator = (
            PairComparator(feature_dim, cfg.pairwise)
            if cfg.pairwise.kind == "distribution" else None
        )
        # N1. Also built last from a forked state, so a seed's shared modules start
        # where they start in the whole-image arm.
        self.patch_branch = (
            PatchBranch(feature_dim, cfg.patches)
            if cfg.patches.kind == "tooth" and cfg.evidence.kind == "none" else None
        )
        # N2. The same tiles read as experts over the age bins and pooled with the head's
        # logits, in place of N1's feature-level branch. Built last, from a forked state.
        self.evidence = ToothEvidence(cfg) if cfg.evidence.kind != "none" else None
        # U2. Per-case forensic ambiguity modules (SEDA-CRPS and FaithfulAsym), built last
        # from a forked random state so paired seeds keep identical shared initialisation.
        if cfg.ambiguity.kind == "seda_crps":
            self.ambiguity: nn.Module | None = SextantEvidenceModule(feature_dim, cfg)
        elif cfg.ambiguity.kind == "faithful_asym":
            self.ambiguity = FaithfulAsymModule(feature_dim, cfg)
        else:
            self.ambiguity = None

    def set_age_prior(self, log_prior: Tensor) -> None:
        """The training age distribution on the bin grid; a no-op without the evidence block."""
        if self.evidence is not None:
            self.evidence.set_age_prior(log_prior)

    def forward(
        self, images: Tensor, patches: Tensor | None = None, patch_mask: Tensor | None = None
    ) -> ModelOutput:
        extras: dict[str, Tensor] = {}
        needs_spatial = (
            self.pooling is not None
            or self.local_head is not None
            or isinstance(self.ambiguity, SextantEvidenceModule)
        )
        features: Tensor | None = None
        if not needs_spatial:
            pooled = self.backbone(images)
        else:
            if not callable(getattr(self.backbone, "forward_features", None)):
                raise ValueError(
                    "spatial_attention, pixel auxiliary and seda_crps require backbone.forward_features"
                )
            features = self.backbone.forward_features(images)
            if self.pooling is not None:
                pooled = self.pooling(features)
            elif callable(getattr(self.backbone, "forward_head", None)):
                # timm's own forward is forward_features then forward_head, so the
                # holistic path is the reference model's to the last operation.
                pooled = self.backbone.forward_head(features)
            else:
                pooled = features.mean(dim=(2, 3))
            if self.local_head is not None:
                extras["local_logits"] = self.local_head(features)
        if self.patch_branch is not None:
            if patches is None or patch_mask is None:
                raise ValueError("model.patches.kind='tooth' needs patches and patch_mask")
            pooled = pooled + self.patch_branch(patches, patch_mask)
        outputs = self.head(pooled)
        if self.evidence is not None:
            if patches is None or patch_mask is None:
                raise ValueError("model.evidence.kind='product' needs patches and patch_mask")
            # The pooled posterior replaces the head's own; its logits are the head's evidence.
            outputs = {**outputs, **self.evidence(outputs["logits"], patches, patch_mask)}
        if isinstance(self.ambiguity, SextantEvidenceModule):
            assert features is not None
            # The fused sextant-holistic posterior replaces the head's own; holistic probs
            # stay available in extras for hierarchical CRPS supervision.
            outputs = {
                **outputs,
                **self.ambiguity(features, pooled, outputs["probs"], outputs["spread"]),
            }
        elif isinstance(self.ambiguity, FaithfulAsymModule):
            asym_out = self.ambiguity(pooled, outputs["age_pred"])
            outputs = {**outputs, **asym_out}
        if self.uncertainty is not None:
            extras.update(self.uncertainty(pooled, outputs["age_pred"]))
        if self.comparator is not None:
            extras.update(self.comparator(pooled))

        sigma = self.sigma_branch(pooled) if self.sigma_branch is not None else None

        return ModelOutput(
            pooled=pooled,
            age_pred=outputs["age_pred"],
            logits=outputs.get("logits"),
            probs=outputs.get("probs"),
            spread=outputs.get("spread"),
            sigma=sigma,
            extras={**{k: v for k, v in outputs.items() if k not in _CORE_KEYS}, **extras},
        )

    def parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """``(backbone, head)`` parameters, for the two-rate optimiser."""
        backbone = list(self.backbone.parameters())
        head = list(self.head.parameters())
        if self.patch_branch is not None:
            # The pretrained encoder trains at the backbone's rate, the new layers at the head's.
            backbone += list(self.patch_branch.encoder.parameters())
            head += [p for name, p in self.patch_branch.named_parameters()
                     if not name.startswith("encoder.")]
        if self.evidence is not None:
            backbone += list(self.evidence.encoder.parameters())
            head += [p for name, p in self.evidence.named_parameters()
                     if not name.startswith("encoder.")]
        if self.sigma_branch is not None:
            head += list(self.sigma_branch.parameters())
        if self.pooling is not None:
            head += list(self.pooling.parameters())
        if self.local_head is not None:
            head += list(self.local_head.parameters())
        if self.uncertainty is not None:
            head += list(self.uncertainty.parameters())
        if self.comparator is not None:
            head += list(self.comparator.parameters())
        if self.ambiguity is not None:
            head += list(self.ambiguity.parameters())
        return backbone, head

    def backbone_layer_groups(self, layer_decay: float) -> list[tuple[float, list[nn.Parameter]]]:
        """``(lr_scale, parameters)`` per backbone depth, deepest block at scale 1 (R1).

        Only the plain backbone is supported: the extra encoders of N1 and N2 would
        need their own depth map, and no R1 cell uses them.
        """
        if self.patch_branch is not None or self.evidence is not None:
            raise ValueError("train.optim.layer_decay does not support the patch or evidence encoders")
        layers = backbone_layer_ids(self.backbone)
        top = max(layers.values())
        groups: dict[int, list[nn.Parameter]] = {}
        for name, parameter in self.backbone.named_parameters():
            groups.setdefault(layers[name], []).append(parameter)
        return [(layer_decay ** (top - depth), groups[depth]) for depth in sorted(groups)]


_CORE_KEYS = frozenset({"age_pred", "logits", "probs", "spread"})


def batch_inputs(batch: Mapping[str, Any]) -> dict[str, Tensor]:
    """Forward arguments beyond the image that this batch carries."""
    if "patches" not in batch:
        return {}
    return {"patches": batch["patches"], "patch_mask": batch["patch_mask"]}


def build_model(cfg: ModelConfig) -> nn.Module:
    standalone = build_literature_model(cfg)
    if standalone is not None:
        return standalone
    return AgeModel(cfg)


def count_parameters(module: nn.Module, *, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad or not trainable_only)


def enable_dropout(module: nn.Module) -> None:
    """Put dropout layers into training mode while leaving norms in eval.

    Reserved for Monte-Carlo dropout intervals at inference; the training loop
    never calls it.
    """
    for submodule in module.modules():
        if isinstance(submodule, nn.Dropout):
            submodule.train()
