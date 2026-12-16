"""Published OPG forensic age estimation architectures and ordinal/DEX heads (B1, F0047).

Faithful, fair replications of landmark panoramic radiograph (OPG) age estimation
methods and controlled formulation comparators, built to run inside the exact
same data pipeline, splits, preprocessing, effective batch size (64), optimizer
schedule, and evaluation framework as M1/M2/M3:

1. ``DANetModel``      -- Vila-Blanco et al. (IEEE TMI, 2020): 5-block VGG-style
                          sequential CNN for direct chronological age regression.
2. ``DASNetModel``     -- Vila-Blanco et al. (IEEE TMI, 2020): dual-path multi-task
                          CNN with an auxiliary sex-classification path whose
                          features and predicted sex probability fuse into the age path.
3. ``DENSENModel``     -- Wang et al. (BMC Bioinformatics, 2022) / SSR-Net (Yang et al.,
                          IJCAI 2018): compact dual-stream 3-stage Soft Stagewise
                          Regression Network with learned shift and dynamic scale.
4. ``ResNetViTHybrid`` -- Yeom et al. (Scientific Reports, 2023): ImageNet-pretrained
                          ResNet-50 local feature extractor + 2D-positioned Vision
                          Transformer global self-attention encoder + regression head.
5. ``CoralHead``       -- Cao et al. (Pattern Recognition Letters, 2020): rank-consistent
                          ordinal regression (K-1 cumulative binary thresholds sharing
                          one weight vector with ordered biases) on ResNeXt-50 SWSL.
6. ``DexHead``         -- Rothe et al. (IJCV, 2018): Deep EXpectation (K=101 one-year
                          classes trained with hard Cross-Entropy + softmax expectation)
                          on ResNeXt-50 SWSL.

DentAge (Bizjak & Robic, J. Forensic Sci., 2024: pretrained ResNet-50 + L1) and
Oliveira et al. (Scientific Reports, 2024: pretrained Inception-V4 + L1) use
``AgeModel`` directly via ``model.backbone.timm_name`` and ``ScalarHead`` + ``scalar_l1``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import ModelConfig
from ..losses.targets import expectation, spread
from .heads import ScalarHead, _mlp

__all__ = [
    "DANetModel",
    "DASNetModel",
    "DENSENModel",
    "ResNetViTHybrid",
    "CoralHead",
    "DexHead",
    "build_literature_model",
]


# --------------------------------------------------------------------------
# 1 & 2. DANet & DASNet (Vila-Blanco et al., IEEE TMI 2020)
# --------------------------------------------------------------------------


class _VGGBlock(nn.Module):
    """Two 3x3 Conv-BN-ReLU layers followed by 2x2 MaxPool."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class _DANetEncoder(nn.Module):
    """5-block sequential convolutional encoder (32 -> 64 -> 128 -> 256 -> 512)."""

    def __init__(self, in_ch: int = 3) -> None:
        super().__init__()
        self.stages = nn.Sequential(
            _VGGBlock(in_ch, 32),
            _VGGBlock(32, 64),
            _VGGBlock(64, 128),
            _VGGBlock(128, 256),
            _VGGBlock(256, 512),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = 512
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.pool(self.stages(x)).flatten(1)


class DANetModel(nn.Module):
    """DANet: sequential CNN for chronological age regression (Vila-Blanco et al., 2020)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.age_min = cfg.bins.age_min
        self.age_span = cfg.bins.age_max - cfg.bins.age_min
        self.encoder = _DANetEncoder(in_ch=3)
        self.feature_dim = self.encoder.out_dim
        self.regressor = nn.Sequential(
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.head.dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self, images: Tensor, patches: Tensor | None = None, patch_mask: Tensor | None = None
    ):
        from .model import ModelOutput

        pooled = self.encoder(images)
        raw = self.regressor(pooled).squeeze(-1)
        age_pred = self.age_min + self.age_span * torch.sigmoid(raw)
        return ModelOutput(pooled=pooled, age_pred=age_pred)

    def parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        return list(self.encoder.parameters()), list(self.regressor.parameters())

    def backbone_layer_groups(self, layer_decay: float):
        raise ValueError("DANetModel does not support layer_decay")


class DASNetModel(nn.Module):
    """DASNet: dual-path Age + Sex multi-task CNN (Vila-Blanco et al., IEEE TMI 2020).

    The auxiliary sex path predicts biological sex (BCE loss) and passes both its
    512-d pooled representation and predicted sex probability into the age head,
    allowing the age regressor to exploit sex-dimorphic dental development.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.age_min = cfg.bins.age_min
        self.age_span = cfg.bins.age_max - cfg.bins.age_min
        self.age_encoder = _DANetEncoder(in_ch=3)
        self.sex_encoder = _DANetEncoder(in_ch=3)
        self.feature_dim = self.age_encoder.out_dim + self.sex_encoder.out_dim

        self.sex_head = nn.Sequential(
            nn.Linear(self.sex_encoder.out_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.head.dropout),
            nn.Linear(64, 1),
        )
        self.age_head = nn.Sequential(
            nn.Linear(self.feature_dim + 1, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.head.dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self, images: Tensor, patches: Tensor | None = None, patch_mask: Tensor | None = None
    ):
        from .model import ModelOutput

        age_feat = self.age_encoder(images)
        sex_feat = self.sex_encoder(images)
        sex_logit = self.sex_head(sex_feat).squeeze(-1)
        sex_prob = torch.sigmoid(sex_logit).unsqueeze(-1)
        fused = torch.cat([age_feat, sex_feat, sex_prob], dim=-1)
        age_raw = self.age_head(fused).squeeze(-1)
        age_pred = self.age_min + self.age_span * torch.sigmoid(age_raw)
        pooled = torch.cat([age_feat, sex_feat], dim=-1)
        return ModelOutput(
            pooled=pooled,
            age_pred=age_pred,
            extras={"sex_logit": sex_logit},
        )

    def parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        backbone = list(self.age_encoder.parameters()) + list(self.sex_encoder.parameters())
        head = list(self.sex_head.parameters()) + list(self.age_head.parameters())
        return backbone, head

    def backbone_layer_groups(self, layer_decay: float):
        raise ValueError("DASNetModel does not support layer_decay")


# --------------------------------------------------------------------------
# 3. DENSEN / SSR-Net (Wang et al., BMC Bioinformatics 2022; Yang et al., IJCAI 2018)
# --------------------------------------------------------------------------


class DENSENModel(nn.Module):
    """DENSEN: compact dual-stream 3-stage Soft Stagewise Regression Network.

    Implements SSR-Net's coarse-to-fine 3-stage formulation (s1=s2=s3=3 bins,
    lambda_local=0.25, lambda_d=0.25) with dual heterogeneous streams (ReLU+AvgPool
    and Tanh+MaxPool), fused at three spatial scales to predict per-stage bin
    distributions p^(k), local index shifts eta_k, and dynamic bin-width scales
    delta_k:

        a_hat = age_min + sum_{k=1}^{3} (sum_{i=0}^{s_k - 1} p^(k)_i * (i + eta_k))
                * (age_span / prod_{j=1}^{k} (s_j * (1 + delta_j)))
    """

    def __init__(
        self,
        cfg: ModelConfig,
        stage_num: tuple[int, int, int] = (3, 3, 3),
        lambda_local: float = 0.25,
        lambda_d: float = 0.25,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.age_min = cfg.bins.age_min
        self.age_span = cfg.bins.age_max - cfg.bins.age_min
        self.stage_num = stage_num
        self.lambda_local = lambda_local
        self.lambda_d = lambda_d

        # Stream 1: Conv-BN-ReLU + AvgPool
        self.x_layer1 = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2, 2),
        )
        self.x_layer2 = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2, 2),
        )
        self.x_layer3 = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2, 2),
        )
        self.x_layer4 = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2, 2),
        )

        # Stream 2: Conv-BN-Tanh + MaxPool
        self.s_layer1 = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.Tanh(),
            nn.MaxPool2d(2, 2),
        )
        self.s_layer2 = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.Tanh(),
            nn.MaxPool2d(2, 2),
        )
        self.s_layer3 = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.Tanh(),
            nn.MaxPool2d(2, 2),
        )
        self.s_layer4 = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.Tanh(),
            nn.MaxPool2d(2, 2),
        )

        # Stage-level 1x1 projections + adaptive pooling to fixed 4x8 descriptors (32*10 = 320 -> 32)
        self.x_proj = nn.ModuleList([
            nn.Sequential(nn.Conv2d(32, 10, 1), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((4, 8))),
            nn.Sequential(nn.Conv2d(32, 10, 1), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((4, 8))),
            nn.Sequential(nn.Conv2d(32, 10, 1), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((4, 8))),
        ])
        self.s_proj = nn.ModuleList([
            nn.Sequential(nn.Conv2d(16, 10, 1), nn.Tanh(), nn.AdaptiveMaxPool2d((4, 8))),
            nn.Sequential(nn.Conv2d(16, 10, 1), nn.Tanh(), nn.AdaptiveMaxPool2d((4, 8))),
            nn.Sequential(nn.Conv2d(16, 10, 1), nn.Tanh(), nn.AdaptiveMaxPool2d((4, 8))),
        ])

        flat_dim = 10 * 4 * 8
        self.stage_fc = nn.ModuleList([
            nn.Sequential(nn.Linear(flat_dim, 64), nn.ReLU(inplace=True))
            for _ in range(3)
        ])
        self.delta_fc = nn.ModuleList([nn.Linear(64, 1) for _ in range(3)])
        self.local_fc = nn.ModuleList([nn.Linear(64, s) for s in stage_num])
        self.pred_fc = nn.ModuleList([nn.Linear(64, s) for s in stage_num])
        self.feature_dim = 64 * 3

    def forward(
        self, images: Tensor, patches: Tensor | None = None, patch_mask: Tensor | None = None
    ):
        from .model import ModelOutput

        x1 = self.x_layer1(images)
        x2 = self.x_layer2(x1)
        x3 = self.x_layer3(x2)
        x4 = self.x_layer4(x3)

        s1 = self.s_layer1(images)
        s2 = self.s_layer2(s1)
        s3 = self.s_layer3(s2)
        s4 = self.s_layer4(s3)

        # Three stages read from progressively deeper scales: (x2,s2), (x3,s3), (x4,s4).
        pairs = ((x2, s2), (x3, s3), (x4, s4))
        stage_feats: list[Tensor] = []
        deltas: list[Tensor] = []
        locals_shift: list[Tensor] = []
        probs_list: list[Tensor] = []

        for k, (xk, sk) in enumerate(pairs):
            fused = (self.x_proj[k](xk) * self.s_proj[k](sk)).flatten(1)
            feat = self.stage_fc[k](fused)
            stage_feats.append(feat)
            deltas.append(torch.tanh(self.delta_fc[k](feat)).squeeze(-1))
            locals_shift.append(torch.tanh(self.local_fc[k](feat)))
            probs_list.append(F.softmax(self.pred_fc[k](feat).float(), dim=-1))

        # Exact SSR-Net soft stagewise expectation in float32.
        with torch.autocast(device_type=images.device.type, enabled=False):
            s_a, s_b, s_c = self.stage_num
            d1 = s_a * (1.0 + self.lambda_d * deltas[0].float())
            d2 = s_b * (1.0 + self.lambda_d * deltas[1].float())
            d3 = s_c * (1.0 + self.lambda_d * deltas[2].float())

            idx0 = torch.arange(s_a, device=images.device, dtype=torch.float32)
            idx1 = torch.arange(s_b, device=images.device, dtype=torch.float32)
            idx2 = torch.arange(s_c, device=images.device, dtype=torch.float32)

            a_stage = (probs_list[0] * (idx0 + self.lambda_local * locals_shift[0].float())).sum(-1)
            b_stage = (probs_list[1] * (idx1 + self.lambda_local * locals_shift[1].float())).sum(-1)
            c_stage = (probs_list[2] * (idx2 + self.lambda_local * locals_shift[2].float())).sum(-1)

            norm_age = a_stage / d1 + b_stage / (d1 * d2) + c_stage / (d1 * d2 * d3)
            age_pred = (self.age_min + self.age_span * norm_age).clamp(
                self.age_min, self.age_min + self.age_span
            )

        pooled = torch.cat(stage_feats, dim=-1)
        return ModelOutput(pooled=pooled, age_pred=age_pred)

    def parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        conv_params: list[nn.Parameter] = []
        for module in (
            self.x_layer1, self.x_layer2, self.x_layer3, self.x_layer4,
            self.s_layer1, self.s_layer2, self.s_layer3, self.s_layer4,
        ):
            conv_params.extend(module.parameters())
        conv_ids = {id(p) for p in conv_params}
        head_params = [p for p in self.parameters() if id(p) not in conv_ids]
        return conv_params, head_params

    def backbone_layer_groups(self, layer_decay: float):
        raise ValueError("DENSENModel does not support layer_decay")


# --------------------------------------------------------------------------
# 4. ResNet-50 + ViT Hybrid (Yeom et al., Scientific Reports 2023)
# --------------------------------------------------------------------------


class ResNetViTHybrid(nn.Module):
    """Local CNN (ResNet-50) + Global Vision Transformer hybrid (Yeom et al., 2023).

    ResNet-50 extracts local dental feature maps (B, C, H', W'). A 1x1 convolution
    projects them to ``vit_dim`` tokens, adds learnable 2D positional embeddings
    (interpolated cleanly if input resolution changes), passes through a Pre-LN
    Transformer Encoder for global arch-wide reasoning, and pools into ``ScalarHead``.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        import timm

        self.cfg = cfg
        lit = cfg.literature
        self.backbone = timm.create_model(
            cfg.backbone.timm_name,
            pretrained=cfg.backbone.pretrained,
            num_classes=0,
            global_pool="",
        )
        if cfg.backbone.grad_checkpointing:
            self.backbone.set_grad_checkpointing(True)

        in_ch = self.backbone.num_features
        self.vit_dim = lit.vit_dim
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, self.vit_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.vit_dim),
            nn.GELU(),
        )
        # Canonical 384x768 -> 12x24 grid for ResNet-50 (stride 32).
        self.pos_h = 12
        self.pos_w = 24
        self.pos_embed = nn.Parameter(torch.zeros(1, self.vit_dim, self.pos_h, self.pos_w))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.vit_dim,
            nhead=lit.vit_heads,
            dim_feedforward=self.vit_dim * 4,
            dropout=lit.vit_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=lit.vit_depth)
        self.norm = nn.LayerNorm(self.vit_dim)
        self.feature_dim = self.vit_dim
        self.head = ScalarHead(self.vit_dim, cfg)

    def _interp_pos(self, h: int, w: int) -> Tensor:
        if h == self.pos_h and w == self.pos_w:
            return self.pos_embed
        return F.interpolate(self.pos_embed, size=(h, w), mode="bicubic", align_corners=False)

    def forward(
        self, images: Tensor, patches: Tensor | None = None, patch_mask: Tensor | None = None
    ):
        from .model import ModelOutput

        fmap = self.backbone.forward_features(images)  # (B, C, H', W')
        tokens = self.proj(fmap)
        tokens = tokens + self._interp_pos(tokens.shape[2], tokens.shape[3])
        seq = tokens.flatten(2).transpose(1, 2)  # (B, N, D)
        seq = self.norm(self.transformer(seq))
        pooled = seq.mean(dim=1)
        out = self.head(pooled)
        return ModelOutput(pooled=pooled, age_pred=out["age_pred"])

    def parameter_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        backbone = list(self.backbone.parameters())
        head = (
            list(self.proj.parameters())
            + [self.pos_embed]
            + list(self.transformer.parameters())
            + list(self.norm.parameters())
            + list(self.head.parameters())
        )
        return backbone, head

    def backbone_layer_groups(self, layer_decay: float):
        from .model import backbone_layer_ids

        layers = backbone_layer_ids(self.backbone)
        top = max(layers.values())
        groups: dict[int, list[nn.Parameter]] = {}
        for name, parameter in self.backbone.named_parameters():
            groups.setdefault(layers[name], []).append(parameter)
        return [(layer_decay ** (top - depth), groups[depth]) for depth in sorted(groups)]


# --------------------------------------------------------------------------
# 5. CORAL Ordinal Regression Head (Cao et al., Pattern Recognition Letters 2020)
# --------------------------------------------------------------------------


class CoralHead(nn.Module):
    """Consistent Rank Logits (CORAL) head on top of the shared ResNeXt-50 backbone.

    Uses the exact same 3-layer 512-unit LayerNorm-GELU-Dropout feature MLP as
    M1/M2/M3, projecting to a single shared scalar score g(z) plus K-1 rank biases
    b_k (Cao et al., 2020):

        P(age > t_k | x) = sigmoid(g(z) + b_k),   k = 1, ..., K - 1

    Expected age is ``age_min + step * sum_k P(age > t_k | x)``. Implied bin
    probabilities ``p_0 = 1 - P_1``, ``p_k = P_k - P_{k+1}``, ``p_{K-1} = P_{K-1}``
    are also computed so CORAL emits ``spread`` for uniform uncertainty diagnostics.
    """

    def __init__(self, in_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        head = cfg.head
        self.num_bins = cfg.literature.coral_bins
        self.num_thresholds = self.num_bins - 1
        self.age_min = cfg.bins.age_min
        self.age_max = cfg.bins.age_max
        self.step = (self.age_max - self.age_min) / self.num_thresholds

        self.mlp = _mlp(in_dim, head.hidden, head.depth, head.dropout, head.norm, 1)
        # Remove the final linear bias because CORAL owns the K-1 rank biases.
        final = self.mlp[-1]
        assert isinstance(final, nn.Linear)
        final.bias = None
        # Initialize rank biases linearly decreasing so initial cumulative probs are ordered.
        init_biases = torch.linspace(2.0, -2.0, self.num_thresholds)
        self.coral_biases = nn.Parameter(init_biases)

        centers = torch.linspace(self.age_min, self.age_max, self.num_bins)
        thresholds = centers[:-1] + 0.5 * self.step
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("thresholds", thresholds, persistent=False)

    def forward(self, pooled: Tensor) -> dict[str, Tensor]:
        score = self.mlp(pooled)  # (B, 1)
        cum_logits = score.float() + self.coral_biases.float().unsqueeze(0)  # (B, K-1)
        cum_probs = torch.sigmoid(cum_logits)  # P(age > t_k)
        age_pred = self.age_min + self.step * cum_probs.sum(dim=-1)

        # Implied discrete distribution for spread diagnostics (clamped non-negative).
        ones = torch.ones((cum_probs.shape[0], 1), device=cum_probs.device, dtype=cum_probs.dtype)
        zeros = torch.zeros_like(ones)
        padded = torch.cat([ones, cum_probs, zeros], dim=-1)
        probs = (padded[:, :-1] - padded[:, 1:]).clamp_min(1e-12)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        std = spread(probs, self.centers, age_pred)
        return {
            "logits": cum_logits,
            "probs": probs,
            "age_pred": age_pred,
            "spread": std,
            "coral_logits": cum_logits,
        }


# --------------------------------------------------------------------------
# 6. DEX: Deep EXpectation Head (Rothe et al., IJCV 2018)
# --------------------------------------------------------------------------


class DexHead(nn.Module):
    """Deep EXpectation (DEX): K=101 one-year age classes with softmax expectation.

    Uses the exact same 3-layer 512-unit MLP as M2/M3, but trained with standard
    hard one-hot Cross-Entropy (no Gaussian label smoothing and no L1 term) over
    1-year bins ``[0, 1, ..., 100]``. Directly isolates DLDL's Gaussian target
    smoothing from the softmax-expectation readout.
    """

    def __init__(self, in_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        head = cfg.head
        self.num_bins = cfg.literature.dex_bins
        self.mlp = _mlp(in_dim, head.hidden, head.depth, head.dropout, head.norm, self.num_bins)
        centers = torch.linspace(cfg.bins.age_min, cfg.bins.age_max, self.num_bins)
        self.register_buffer("centers", centers, persistent=False)

    def forward(self, pooled: Tensor) -> dict[str, Tensor]:
        logits = self.mlp(pooled)
        probs = torch.softmax(logits.float(), dim=-1)
        mean = expectation(probs, self.centers)
        return {
            "logits": logits,
            "probs": probs,
            "age_pred": mean,
            "spread": spread(probs, self.centers, mean),
        }


# --------------------------------------------------------------------------
# 7. End-to-end heteroscedastic Laplace NLL head (Kendall and Gal, NeurIPS 2017)
# --------------------------------------------------------------------------

# Bounds on ln b (years), as the OpenBHB Laplace head of panocnn/d2/model.py.
LAPLACE_LOG_SCALE_MIN = -3.0
LAPLACE_LOG_SCALE_MAX = 4.0
LAPLACE_LOG_SCALE_INIT = math.log(3.0)


class LaplaceNllHead(nn.Module):
    """Location and log scale of a Laplace age density, trained end to end (TMI F0090).

    The same 3-layer 512-unit MLP as M1-M3 projects to two units: the age
    ``a_hat`` (sigmoid-bounded onto the age range, as :class:`ScalarHead`) and
    ``ln b``. :class:`~panocnn.losses.objectives.LaplaceNllLoss` trains both by
    ``ln b + |a - a_hat| / b`` with no stop-gradient, so the scale reweights the
    point loss and its gradient reaches the backbone.

    ``spread`` is the Laplace standard deviation ``sqrt(2) b``, the feature the
    audit reads as ``s``. ``probs`` is the density discretised on the head's bin
    grid, emitted only so that consumers written for distribution heads run; the
    audit does not read it.
    """

    def __init__(self, in_dim: int, cfg: ModelConfig) -> None:
        super().__init__()
        head = cfg.head
        self.age_min = cfg.bins.age_min
        self.age_span = cfg.bins.age_max - cfg.bins.age_min
        self.mlp = _mlp(in_dim, head.hidden, head.depth, head.dropout, head.norm, 2)
        final = self.mlp[-1]
        assert isinstance(final, nn.Linear)
        with torch.no_grad():
            # A fresh scale unit predicts b = 3 y for every image, as the D2 head.
            final.weight[1].mul_(0.01)
            final.bias[1].fill_(LAPLACE_LOG_SCALE_INIT)
        self.register_buffer(
            "centers", torch.linspace(self.age_min, cfg.bins.age_max, cfg.bins.num_bins), persistent=False
        )

    def forward(self, pooled: Tensor) -> dict[str, Tensor]:
        raw = self.mlp(pooled).float()
        normalised = torch.sigmoid(raw[:, 0])
        age_pred = self.age_min + self.age_span * normalised
        log_scale = raw[:, 1].clamp(LAPLACE_LOG_SCALE_MIN, LAPLACE_LOG_SCALE_MAX)
        scale = torch.exp(log_scale)
        with torch.no_grad():
            log_density = -(self.centers.unsqueeze(0) - age_pred.unsqueeze(-1)).abs() / scale.unsqueeze(-1)
            probs = torch.softmax(log_density, dim=-1)
        return {
            "logits": log_density,
            "probs": probs,
            "age_pred": age_pred,
            "age_norm": normalised,
            "spread": math.sqrt(2.0) * scale,
            "log_scale": log_scale,
        }


def build_literature_model(cfg: ModelConfig) -> nn.Module | None:
    """Instantiate a standalone literature architecture, or None if using AgeModel."""
    kind = cfg.literature.kind
    if kind == "danet":
        return DANetModel(cfg)
    if kind == "dasnet":
        return DASNetModel(cfg)
    if kind == "densen":
        return DENSENModel(cfg)
    if kind == "resnet_vit":
        return ResNetViTHybrid(cfg)
    return None
