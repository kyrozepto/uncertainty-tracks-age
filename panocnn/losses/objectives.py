"""Training objectives.

Registered rather than dispatched through a conditional chain. The previous
codebase routed every formulation through one 984-line class with 35 methods and
an ``if`` ladder; here a new objective is a new class plus a
``@LOSSES.register`` line, and nothing else moves. ``DldlDistillLoss`` is that
claim being tested: it adds a term to ``DldlJointLoss`` by composing it, and no
existing objective changed.

Objectives are stateless. The previous implementation carried epoch state, which
coupled it to the training loop and made a loss impossible to test in isolation.
Distillation does not break that: the teacher is owned by the training loop and
its logits arrive as an argument, so the loss is still a pure function of the
batch and remains testable without a checkpoint on disk.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor, nn

from ..config import ExperimentConfig
from ..models.model import ModelOutput
from ..utils import Registry
from .targets import centers_for, gaussian_target, target_grid_for, warp_ages, warp_knots

__all__ = [
    "LOSSES",
    "LossResult",
    "DldlJointLoss",
    "ScalarRegressionLoss",
    "ScalarL1Loss",
    "LaplaceNllLoss",
    "DldlDistillLoss",
    "EvidenceFusionLoss",
    "PixelAuxiliaryLoss",
    "ErrorCoupledLoss",
    "PairwiseLoss",
    "CrpsProperLoss",
    "FaithfulAsymLoss",
    "SedaCrpsLoss",
    "DasnetMultiTaskLoss",
    "CoralOrdinalLoss",
    "DexCrossEntropyLoss",
    "laplace_nll",
    "load_error_table",
    "error_table_path",
    "unimodal_penalty",
    "concentrated_nll",
    "build_objective",
]

LOSSES: Registry = Registry("loss")


@dataclass(frozen=True, slots=True)
class LossResult:
    """Total loss plus its parts.

    ``components`` are plain floats, logged verbatim. Reporting the KL and point
    terms separately is what makes the scale argument in ch03:1064-1078 checkable
    against real runs instead of only on paper.
    """

    total: Tensor
    components: dict[str, float] = field(default_factory=dict)


class DldlJointLoss(nn.Module):
    """``lambda_KL * D_KL(q || p) + |a - a_hat|`` (ch03:1060).

    The point term is a plain absolute error in **years**: unnormalised, and not
    softened to Smooth-L1. The two terms therefore carry different units, and
    lambda_KL = 1.0 is a choice tied to years -- expressing age in months would
    multiply the point term by twelve and leave the divergence untouched.

    Under the adaptive variant the width comes from the sigma branch and the
    log-space anchor ``lambda_sigma * (ln sigma - ln sigma_prior)^2`` is added.
    Gradient reaches sigma through the *target* shape, since sigma appears only
    in q.
    """

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        self.lambda_kl = cfg.loss.lambda_kl
        self.lambda_sigma = cfg.loss.lambda_sigma
        self.sigma_prior = cfg.loss.sigma_prior
        self.adaptive = cfg.model.sigma.mode == "adaptive"
        self.fixed_sigma = cfg.model.sigma.value
        # The grid the target is built on. Uniform by construction: in years when
        # no warp is active, in the warped coordinate otherwise. It is not the
        # head's grid, which stays in years so that age_pred and spread do too.
        self.age_min = cfg.model.bins.age_min
        self.age_max = cfg.model.bins.age_max
        self.register_buffer("centers", target_grid_for(cfg.model.bins), persistent=False)
        self.register_buffer("warp_knots", warp_knots(cfg.model.bins), persistent=False)

    def forward(self, output: ModelOutput, ages: Tensor) -> LossResult:
        probs, _ = output.require_distribution()
        sigma = output.require_sigma() if self.adaptive else self.fixed_sigma

        # float32 throughout: KL over hundreds of small per-bin masses underflows
        # in fp16, and an underflowed tail silently removes the shape signal.
        with torch.autocast(device_type=probs.device.type, enabled=False):
            probs = probs.float()
            # The label moves onto the grid the target lives on; sigma is a width
            # in that same coordinate. Under no warp this is the identity and the
            # line below is the unchanged construction.
            centred = ages
            if self.warp_knots is not None:
                centred = warp_ages(ages, self.warp_knots, self.age_min, self.age_max)
            target = gaussian_target(centred, self.centers, sigma)

            kl = (target * (torch.log(target.clamp_min(1e-12)) - torch.log(probs.clamp_min(1e-12))))
            kl = kl.sum(dim=-1).mean()

            point = (ages.float() - output.age_pred.float()).abs().mean()
            total = self.lambda_kl * kl + point

            components = {"kl": kl.item(), "l1": point.item()}

            if self.adaptive:
                assert isinstance(sigma, Tensor)
                penalty = (torch.log(sigma) - torch.log(torch.as_tensor(self.sigma_prior))) ** 2
                penalty = penalty.mean()
                total = total + self.lambda_sigma * penalty
                components["sigma_reg"] = penalty.item()
                components["sigma_mean"] = sigma.mean().item()

        return LossResult(total=total, components=components)


class ScalarRegressionLoss(nn.Module):
    """Smooth-L1 on the normalised residual (ch03:702-704).

    Both the prediction and the label lie in [0, 1] after normalisation, so the
    residual never exceeds beta = 1 and the linear branch never activates: in
    practice this is a pure quadratic loss, and the outlier robustness usually
    cited for Smooth-L1 does not materialise. ch03 records that as a limitation
    of the anchor and leaves beta at 1.0 anyway, because changing it would move
    the baseline that every comparison is measured against.
    """

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        self.beta = cfg.loss.smooth_l1_beta
        self.age_min = cfg.model.bins.age_min
        self.age_span = cfg.model.bins.age_max - cfg.model.bins.age_min

    def forward(self, output: ModelOutput, ages: Tensor) -> LossResult:
        predicted = (output.age_pred.float() - self.age_min) / self.age_span
        target = (ages.float() - self.age_min) / self.age_span

        total = nn.functional.smooth_l1_loss(predicted, target, beta=self.beta)
        mae_years = (ages.float() - output.age_pred.float()).abs().mean()

        return LossResult(
            total=total,
            components={"smooth_l1": total.item(), "mae_years": mae_years.item()},
        )


class ScalarL1Loss(nn.Module):
    """Plain absolute error in **years** on the scalar head.

    The matched control for ``DldlJointLoss``'s point term. The registered anchor
    trains on a normalised Smooth-L1 that is quadratic in practice, so a scalar
    head losing to DLDL confounds the head with the objective. This objective is
    ``DldlJointLoss`` at ``lambda_KL = 0`` with the distribution replaced by one
    output: same units, same point term, nothing else.
    """

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()

    def forward(self, output: ModelOutput, ages: Tensor) -> LossResult:
        total = (ages.float() - output.age_pred.float()).abs().mean()
        return LossResult(total=total, components={"l1": total.item(), "mae_years": total.item()})


class DldlDistillLoss(nn.Module):
    """``DldlJointLoss`` plus a frozen teacher's tempered cross-entropy.

    Post-registration (Lampiran G): ch01 Batasan 3 caps the registered comparison
    at three formulations, so nothing built here may carry a significance verdict.

    The teacher term is **added to** the joint objective rather than replacing any
    part of it, and that is the whole design. The reference implementation this
    ports from (``panocnn-repository-banana``, Li et al. 2020 LRN) has a variant
    that substitutes an offspring label-distribution term for the DLDL term; doing
    so removes the sigma branch's only gradient, because sigma reaches the loss
    solely through the shape of the Gaussian target ``q``. Their own measurements
    record the consequence -- sigma collapsed to its initialisation at std 0.0000
    and every width-conditioned quantity downstream froze with it. Composition
    keeps ``q`` in the graph, so the adaptive width stays trainable and the
    distilled arm remains the same model class as the one it is measured against.

    ``kd_weight = 0`` reduces this to ``DldlJointLoss`` exactly, which is what the
    compute-matched control arm runs: same warm start, same schedule, same teacher
    forward pass, one scalar different.

    No ``tau^2`` gradient rescaling. Temperature is fixed for the campaign, so the
    factor is a constant and is absorbed into ``kd_weight`` rather than applied
    twice under two names.
    """

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        self.base = DldlJointLoss(cfg)
        self.kd_weight = cfg.loss.kd_weight
        self.temperature = cfg.loss.kd_temperature

    def forward(
        self, output: ModelOutput, ages: Tensor, *, teacher_logits: Tensor | None = None
    ) -> LossResult:
        result = self.base(output, ages)

        if teacher_logits is None:
            raise ValueError(
                "dldl_distill needs the teacher's logits for this batch. They are "
                "computed by the training loop from loss.teacher_checkpoint; a None "
                "here means the teacher was never loaded, which would silently turn "
                "the distilled arm into its own control."
            )

        student_logits = output.require_logits()

        # float32 for the same reason the base objective disables autocast: the
        # tempered distribution spreads mass over hundreds of bins, and an
        # underflowed tail is exactly the part distillation is meant to transfer.
        with torch.autocast(device_type=student_logits.device.type, enabled=False):
            tau = self.temperature
            teacher = torch.softmax(teacher_logits.float().detach() / tau, dim=-1)
            log_student = torch.log_softmax(student_logits.float() / tau, dim=-1)
            kd = -(teacher * log_student).sum(dim=-1).mean()

        total = result.total + self.kd_weight * kd
        components = {**result.components, "kd": kd.item()}
        return LossResult(total=total, components=components)


def unimodal_penalty(probs: Tensor, centers: Tensor, ages: Tensor) -> Tensor:
    """Li et al. (2022) eq. 4 for one distribution per label, shape ``probs.shape[:-1]``.

    ``sum_j max(0, -(p_j - p_{j+1}) * sign(c_j - a))``: below the label the mass
    may only rise from bin to bin and above it only fall, so a positive value
    counts the mass that breaks unimodality about the label. The paper's labels
    are bin indices; a label in years lies between two centres, and the one pair
    that straddles it is left free, since either of its bins may be the mode.

    ``ages`` broadcasts against ``probs.shape[:-1]``.
    """
    step = probs[..., 1:] - probs[..., :-1]
    label = ages.unsqueeze(-1)
    zero = torch.zeros_like(step)
    rising = torch.where(centers[1:] <= label, (-step).clamp_min(0.0), zero)
    falling = torch.where(centers[:-1] >= label, step.clamp_min(0.0), zero)
    return (rising + falling).sum(dim=-1)


def concentrated_nll(mean: Tensor, variance: Tensor, ages: Tensor) -> Tensor:
    """Li et al. (2022) eq. 10 without its constant: ``ln(v) / 2 + (mean - a)^2 / 2v``.

    The Gaussian likelihood of the label under the distribution's own mean and
    variance. Its gradient on the mean is ``(mean - a) / v``, so a distribution
    that reports itself wide is corrected less: the variance is a learned,
    per-distribution weight on the point error, minimised at ``v = (mean - a)^2``.
    """
    return 0.5 * torch.log(variance) + (mean - ages) ** 2 / (2.0 * variance)


class PixelAuxiliaryLoss(nn.Module):
    """The holistic objective plus ``weight`` times a loss at every spatial position.

    GLAE's pixel-level auxiliary learning (Bao et al., 2023): ``L_hol + L_loc``,
    where ``L_loc`` averages a per-position loss over the ``H x W`` map of local
    distributions the pixel branch predicts. The holistic objective is composed
    rather than edited, like ``DldlDistillLoss``, so ``kind='none'`` is the
    reference objective and not a second copy of it.

    ``dldl_joint`` is GLAE's own local loss: KL to the Gaussian target at the
    fixed width, plus the point error of each position's expectation. Every
    position is held to the same narrow target with the same weight, which suits
    a face, where every region ages. A panoramic radiograph is not like that: the
    dentition carries the evidence and much of the frame -- the ramus, the spine,
    the air around the arch -- carries little.

    ``unimodal_concentrated`` is UCL (Li et al., 2022) applied per position:
    each local distribution's own variance weights its point error, so a
    position with little evidence can report itself wide and is corrected less,
    and the unimodal hinge keeps every local distribution ordinal about the
    label. UCL's ablation records the concentrated term alone diverging; the
    hinge is what makes it trainable, which is why the two are not separated.
    The floor is added to the variance, not clamped under it: below a clamp the
    term that widens a narrow, wrong distribution has no gradient.

    ``warmup_epochs`` scales the local term by ``min(1, progress / warmup)``,
    where the trainer reports ``progress`` in epochs through ``set_progress``.
    Applied in full from the first step, the unimodal-concentrated term drove the
    backbone's features to a constant within one epoch (deviations.md, G1). An
    objective that is never told its progress applies the term in full.

    Everything is computed in float32 for the reason ``DldlJointLoss`` gives.
    """

    def __init__(self, cfg: ExperimentConfig, base: nn.Module) -> None:
        super().__init__()
        auxiliary = cfg.model.auxiliary
        self.base = base
        self.weight = auxiliary.weight
        self.objective = auxiliary.objective
        self.lambda_unimodal = auxiliary.lambda_unimodal
        self.variance_floor = auxiliary.variance_floor
        self.warmup_epochs = auxiliary.warmup_epochs
        self.progress: float | None = None
        self.lambda_kl = cfg.loss.lambda_kl
        self.sigma = cfg.model.sigma.value
        self.age_min = cfg.model.bins.age_min
        self.age_max = cfg.model.bins.age_max
        # Point estimates and variances are in years, on the head's own grid; the
        # Gaussian target is built on the grid it is uniform on, as in DldlJointLoss.
        self.register_buffer("centers", centers_for(cfg.model.bins), persistent=False)
        self.register_buffer("target_grid", target_grid_for(cfg.model.bins), persistent=False)
        self.register_buffer("warp_knots", warp_knots(cfg.model.bins), persistent=False)

    def set_progress(self, epochs: float) -> None:
        """Training progress in epochs, fractional within an epoch."""
        self.progress = float(epochs)

    @property
    def ramp(self) -> float:
        if self.warmup_epochs == 0 or self.progress is None:
            return 1.0
        return min(1.0, max(0.0, self.progress / self.warmup_epochs))

    def forward(self, output: ModelOutput, ages: Tensor, **kwargs: Tensor) -> LossResult:
        result = self.base(output, ages, **kwargs)
        logits = output.extras.get("local_logits")
        if logits is None:
            raise ValueError(
                "model.auxiliary.kind='pixel' needs the local logits in ModelOutput.extras; "
                "a None here means the model was built without the pixel branch"
            )

        with torch.autocast(device_type=logits.device.type, enabled=False):
            batch, bins = logits.shape[:2]
            # (B, K, H, W) -> (B, H*W, K): one distribution per position.
            log_probs = torch.log_softmax(
                logits.float().reshape(batch, bins, -1).transpose(1, 2), dim=-1
            )
            probs = log_probs.exp()
            labels = ages.float().reshape(batch, 1)
            mean = (probs * self.centers).sum(dim=-1)
            parts = {"local_l1": (mean - labels).abs().mean()}

            if self.objective == "dldl_joint":
                centred = ages.float()
                if self.warp_knots is not None:
                    centred = warp_ages(centred, self.warp_knots, self.age_min, self.age_max)
                target = gaussian_target(centred, self.target_grid, self.sigma).unsqueeze(1)
                kl = (target * (torch.log(target.clamp_min(1e-12)) - log_probs)).sum(dim=-1)
                parts["local_kl"] = kl.mean()
                local = self.lambda_kl * parts["local_kl"] + parts["local_l1"]
            else:
                variance = (probs * (self.centers - mean.unsqueeze(-1)) ** 2).sum(dim=-1)
                # The distribution's own width, before the floor.
                parts["local_sd"] = variance.detach().sqrt().mean()
                floored = variance + self.variance_floor
                parts["local_con"] = concentrated_nll(mean, floored, labels).mean()
                parts["local_uni"] = unimodal_penalty(probs, self.centers, labels).mean()
                local = parts["local_con"] + self.lambda_unimodal * parts["local_uni"]

            ramp = self.ramp
            total = result.total + ramp * self.weight * local

        components = {
            **result.components,
            "local": local.item(),
            "local_ramp": ramp,
            **{key: value.item() for key, value in parts.items()},
        }
        return LossResult(total=total, components=components)


def laplace_nll(log_scale: Tensor, error: Tensor) -> Tensor:
    """``ln b + e / b`` per image: the Laplace negative log-likelihood of ``|a - a_hat|``.

    Minimised at ``b = e`` for one image and at ``b = E[e]`` over a population, so a
    scale trained on it is pulled to the size of the error itself -- the coupling
    the adaptive width lacks (``UncertaintyConfig``). Its gradient in ``ln b`` is
    ``1 - e / b``: the width grows where the error is larger than the width says
    and shrinks where it is smaller.
    """
    return log_scale + error * torch.exp(-log_scale)


# Columns of a U1 error table. ``err`` is the out-of-sample absolute error of the
# image; ``teacher`` names the run (or runs) that produced it.
ERROR_TABLE_COLUMNS = ("id", "a", "a_hat", "err", "teacher")


def error_table_path(cfg: ExperimentConfig) -> Path:
    """``model.uncertainty.error_table`` anchored at ``paths.runs_dir`` unless absolute."""
    template = cfg.model.uncertainty.error_table
    if not template:
        raise ValueError("model.uncertainty.error_table is not set")
    path = Path(template.format(fold=cfg.split.fold) if "{fold}" in template else template)
    return path if path.is_absolute() else Path(cfg.paths.runs_dir) / path


def load_error_table(path: str | Path) -> dict[str, float]:
    """``id -> err`` from a U1 error table, refusing duplicates and invalid errors."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"error table not found: {path}. U1's two half-data teachers write it after "
            "both have trained (panocnn.exp.error_coupled.build_error_table)."
        )
    errors: dict[str, float] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(ERROR_TABLE_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: error table is missing column(s) {sorted(missing)}")
        for row in reader:
            value = float(row["err"])
            if row["id"] in errors or not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{path}: duplicate or invalid error for id {row['id']!r}")
            errors[row["id"]] = value
    if not errors:
        raise ValueError(f"{path}: error table is empty")
    return errors


class ErrorCoupledLoss(nn.Module):
    """The point objective plus the Laplace terms of the three U1 heads.

    Composed around whichever objective the cell names, like the pixel branch,
    so the point path is trained by exactly the reference loss. With the heads
    detached (the default), nothing added here reaches the backbone or the head.

    Per image, with ``e_x`` the cross-fitted error and ``e_s = |a - a_hat|`` the
    network's own, detached::

        xfit   L(g_x, e_x) + L(sg(g_x) + r_x, e_x) + lambda_r r_x^2
        self   L(g_s, e_s) + L(sg(g_s) + r_s, e_s) + lambda_r r_s^2
        flat   L(f, e_x)

    where ``L`` is :func:`laplace_nll` and ``sg`` stops the gradient. The curve is
    fit by its own term, so it becomes ``ln E[e | a_hat]``; the residual sees the
    curve as a fixed offset, so its target is the error *relative to* what age
    predicts, and ``E[e / e^g | a_hat] = 1`` where both have converged. That is
    the deconfounding: what the residual reports is not age.

    Images without a cross-fitted error are masked out of ``xfit`` and ``flat``.
    That is the held-out fold at evaluation; in training every image must have
    one, and a missing one raises rather than silently training on part of the
    batch.
    """

    wants_ids = True

    def __init__(self, cfg: ExperimentConfig, base: nn.Module, errors: dict[str, float]) -> None:
        super().__init__()
        unc = cfg.model.uncertainty
        self.base = base
        self.errors = dict(errors)
        self.weight = unc.weight
        self.residual_l2 = unc.residual_l2
        self.smooth = unc.smooth
        self.warmup_epochs = unc.warmup_epochs
        self.progress: float | None = None

    def set_progress(self, epochs: float) -> None:
        self.progress = float(epochs)
        forward = getattr(self.base, "set_progress", None)
        if forward is not None:
            forward(epochs)

    @property
    def ramp(self) -> float:
        if self.warmup_epochs == 0 or self.progress is None:
            return 1.0
        return min(1.0, max(0.0, self.progress / self.warmup_epochs))

    def forward(
        self, output: ModelOutput, ages: Tensor, *, ids: list[str] | None = None, **kwargs: Tensor
    ) -> LossResult:
        result = self.base(output, ages, **kwargs)
        extras = output.extras
        if ids is None or "unc_xfit_age" not in extras:
            raise ValueError(
                "model.uncertainty.kind='error_coupled' needs the batch ids and the heads' "
                "outputs; the trainer passes ids to objectives that set wants_ids"
            )

        with torch.autocast(device_type=ages.device.type, enabled=False):
            labels = ages.float()
            own = (labels - output.age_pred.float().detach()).abs()
            cross = torch.tensor(
                [self.errors.get(i, math.nan) for i in ids], dtype=torch.float32,
                device=labels.device,
            )
            known = torch.isfinite(cross)
            if torch.is_grad_enabled() and not bool(known.all()):
                raise ValueError(
                    "a training image has no cross-fitted error; the error table must cover "
                    "the whole training subset"
                )
            cross = torch.where(known, cross, torch.zeros_like(cross))
            mask = known.float()
            count = mask.sum().clamp_min(1.0)

            def masked(values: Tensor) -> Tensor:
                return (values * mask).sum() / count

            g_x, r_x = extras["unc_xfit_age"].float(), extras["unc_xfit_res"].float()
            g_s, r_s = extras["unc_self_age"].float(), extras["unc_self_res"].float()
            flat = extras["unc_flat"].float()

            parts = {
                "unc_xfit_age": masked(laplace_nll(g_x, cross)),
                "unc_xfit_res": masked(
                    laplace_nll(g_x.detach() + r_x, cross) + self.residual_l2 * r_x**2
                ),
                "unc_self_age": laplace_nll(g_s, own).mean(),
                "unc_self_res": (
                    laplace_nll(g_s.detach() + r_s, own) + self.residual_l2 * r_s**2
                ).mean(),
                "unc_flat": masked(laplace_nll(flat, cross)),
            }
            roughness = extras["unc_roughness"].float()
            term = sum(parts.values()) + self.smooth * roughness
            ramp = self.ramp
            total = result.total + ramp * self.weight * term

            # Diagnostics, not loss terms: each head's likelihood of the error it is
            # read against, and how far the residual moves off the curve.
            with torch.no_grad():
                diagnostics = {
                    "unc_roughness": roughness,
                    "unc_xfit_nll": masked(laplace_nll(g_x + r_x, cross)),
                    "unc_xfit_curve_nll": masked(laplace_nll(g_x, cross)),
                    "unc_flat_nll": masked(laplace_nll(flat, cross)),
                    "unc_self_nll": laplace_nll(g_s + r_s, own).mean(),
                    "unc_self_nll_on_xfit": masked(laplace_nll(g_s + r_s, cross)),
                    "unc_xfit_res_sd": r_x.std(unbiased=False),
                    "unc_self_res_sd": r_s.std(unbiased=False),
                    "unc_own_err": own.mean(),
                    "unc_cross_err": masked(cross),
                    "unc_known_frac": mask.mean(),
                }

        components = {
            **result.components,
            "unc": float(term.item()),
            "unc_ramp": ramp,
            **{key: float(value.item()) for key, value in parts.items()},
            **{key: float(value.item()) for key, value in diagnostics.items()},
        }
        return LossResult(total=total, components=components)


class PairwiseLoss(nn.Module):
    """``base + weight * KL(q_Delta || p_Delta)`` over every ordered pair (O1, F0031).

    The comparator's ``pair_log_probs`` hold ``log p(phi(a_i) - phi(a_j))`` for
    every ``(i, j)`` of the per-process batch. The target of each pair is a
    Gaussian of width ``model.pairwise.sigma`` at the true difference, clipped onto
    the grid, built by the same :func:`gaussian_target` as the absolute target. The
    diagonal compares an image with itself and is left out, so a batch of ``B``
    gives ``B (B - 1)`` terms; both orders of a pair are kept, which the
    comparator's antisymmetry makes one constraint seen twice rather than two.

    Wraps the absolute objective and forwards its schedule, so it composes with
    whatever the cell's ``loss.name`` is.
    """

    def __init__(self, cfg: ExperimentConfig, base: nn.Module) -> None:
        super().__init__()
        from ..models.pairwise import delta_centers

        pairwise = cfg.model.pairwise
        self.base = base
        self.weight = pairwise.weight
        self.sigma = pairwise.sigma
        self.delta_max = pairwise.delta_max
        self.register_buffer("centers", delta_centers(pairwise), persistent=False)
        self.wants_ids = getattr(base, "wants_ids", False)

    def set_progress(self, epochs: float) -> None:
        forward = getattr(self.base, "set_progress", None)
        if forward is not None:
            forward(epochs)

    def forward(self, output: ModelOutput, ages: Tensor, **kwargs: object) -> LossResult:
        from ..models.pairwise import phi

        result = self.base(output, ages, **kwargs)
        log_probs = output.extras.get("pair_log_probs")
        if log_probs is None:
            raise ValueError(
                "model.pairwise.kind='distribution' needs the comparator's pair_log_probs; "
                "the model was built without a comparator"
            )

        with torch.autocast(device_type=ages.device.type, enabled=False):
            log_probs = log_probs.float()
            size = ages.shape[0]
            coordinate = phi(ages)
            delta = (coordinate[:, None] - coordinate[None, :]).clamp(-self.delta_max, self.delta_max)
            off_diagonal = ~torch.eye(size, dtype=torch.bool, device=ages.device)
            if not bool(off_diagonal.any()):
                # A batch of one image has no pair. Contributes nothing rather than NaN.
                return LossResult(
                    total=result.total,
                    components={**result.components, "pair_kl": 0.0, "pair_count": 0.0},
                )
            delta = delta[off_diagonal]
            pairs = log_probs[off_diagonal]
            target = gaussian_target(delta, self.centers, self.sigma)
            kl = (target * (torch.log(target.clamp_min(1e-12)) - pairs)).sum(dim=-1).mean()
            total = result.total + self.weight * kl

            # Diagnostics, not loss terms: how far the comparator's expected
            # difference sits from the true one, and how often it orders a pair
            # correctly once the two ages are more than one target width apart.
            with torch.no_grad():
                expected = (pairs.exp() * self.centers).sum(dim=-1)
                separated = delta.abs() > self.sigma
                order = (torch.sign(expected) == torch.sign(delta)).float()
                diagnostics = {
                    "pair_delta_mae": (expected - delta).abs().mean(),
                    "pair_order_acc": (
                        order[separated].mean() if bool(separated.any())
                        else torch.ones((), device=ages.device)
                    ),
                }

        components = {
            **result.components,
            "pair_kl": float(kl.item()),
            "pair_count": float(delta.numel()),
            **{key: float(value.item()) for key, value in diagnostics.items()},
        }
        return LossResult(total=total, components=components)


class EvidenceFusionLoss(nn.Module):
    """The pooled objective plus each expert's own term (N2).

    Composed around ``dldl_joint`` like the pixel branch: ``base`` reads ``output.probs`` and
    ``output.age_pred``, which under the evidence block are the pooled posterior, so the
    pooled term is the reference objective to the last operation. Added to it::

        weight_global * [lambda_KL * KL(q || p_0) + |a - E_{p_0}|]
        weight_teeth  * mean over images with a tile of mean over their tiles of KL(q || p_t)

    ``p_0 = softmax(log pi + g)`` and ``p_t = softmax(log pi + l_t)``. Cross-entropy against
    the Gaussian target is minimised by the expert's posterior blurred by that target, however
    wide the posterior is, so a tooth that says little is allowed to say little. With
    ``log pi`` inside the softmax what the expert's network learns is evidence relative to the
    prior, which is the quantity that may be added across experts.

    Rows of absent teeth are masked: their logits are never read.
    """

    def __init__(self, cfg: ExperimentConfig, base: nn.Module) -> None:
        super().__init__()
        evidence = cfg.model.evidence
        self.base = base
        self.weight_teeth = evidence.weight_teeth
        self.weight_global = evidence.weight_global
        self.lambda_kl = cfg.loss.lambda_kl
        self.sigma = cfg.model.sigma.value
        self.register_buffer("centers", centers_for(cfg.model.bins), persistent=False)
        self.wants_ids = getattr(base, "wants_ids", False)

    def set_progress(self, epochs: float) -> None:
        forward = getattr(self.base, "set_progress", None)
        if forward is not None:
            forward(epochs)

    def forward(self, output: ModelOutput, ages: Tensor, **kwargs: object) -> LossResult:
        result = self.base(output, ages, **kwargs)
        extras = output.extras
        if "evidence_tooth_log_probs" not in extras:
            raise ValueError(
                "model.evidence.kind='product' needs the experts' posteriors in "
                "ModelOutput.extras; the model was built without the evidence block"
            )

        with torch.autocast(device_type=ages.device.type, enabled=False):
            labels = ages.float()
            target = gaussian_target(labels, self.centers, self.sigma)
            log_target = torch.log(target.clamp_min(1e-12))

            whole = extras["evidence_global_log_probs"].float()
            kl_global = (target * (log_target - whole)).sum(dim=-1).mean()
            l1_global = (labels - (whole.exp() * self.centers).sum(dim=-1)).abs().mean()

            tooth = extras["evidence_tooth_log_probs"].float()
            present = extras["evidence_tooth_mask"].to(tooth.dtype)
            kl_tooth = (target.unsqueeze(1) * (log_target.unsqueeze(1) - tooth)).sum(dim=-1)
            per_image = (kl_tooth * present).sum(dim=1) / present.sum(dim=1).clamp_min(1.0)
            has_tile = (present.sum(dim=1) > 0).to(tooth.dtype)
            kl_teeth = (per_image * has_tile).sum() / has_tile.sum().clamp_min(1.0)

            total = (result.total
                     + self.weight_global * (self.lambda_kl * kl_global + l1_global)
                     + self.weight_teeth * kl_teeth)

            # Diagnostics, not loss terms: the two partial readings beside the pooled one.
            with torch.no_grad():
                diagnostics = {
                    "ev_teeth_mae": (labels - extras["evidence_teeth_age"].float()).abs().mean(),
                    "ev_dependence": extras["evidence_dependence"].float(),
                    "ev_gain": extras["evidence_gain"].float(),
                    "ev_effective_teeth": extras["evidence_effective_teeth"].float().mean(),
                    "ev_tiles": present.sum(dim=1).mean(),
                }

        components = {
            **result.components,
            "ev_kl_teeth": float(kl_teeth.item()),
            "ev_kl_global": float(kl_global.item()),
            "ev_global_mae": float(l1_global.item()),
            **{key: float(value.item()) for key, value in diagnostics.items()},
        }
        return LossResult(total=total, components=components)


class CrpsProperLoss(nn.Module):
    """Strictly proper exact discrete CRPS on the predicted distribution (U2, F0046).

    Replaces the Gaussian-target KL + L1 loss completely: there is no target width
    ``q_sigma``, so spread, skewness and tail shape are supervised directly by the
    realised residual via a strictly proper scoring rule in years.
    """

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        self.register_buffer("centers", centers_for(cfg.model.bins), persistent=False)

    def forward(self, output: ModelOutput, ages: Tensor) -> LossResult:
        from ..models.ambiguity import crps_discrete_torch

        probs, dist_spread = output.require_distribution()
        with torch.autocast(device_type=probs.device.type, enabled=False):
            crps = crps_discrete_torch(probs, self.centers, ages).mean()
            l1 = (ages.float() - output.age_pred.float()).abs().mean()
            components = {
                "crps": float(crps.item()),
                "l1": float(l1.item()),
                "spread_mean": float(dist_spread.detach().float().mean().item()),
            }
        return LossResult(total=crps, components=components)


class FaithfulAsymLoss(nn.Module):
    """Faithful L1 age loss + asymmetric two-piece Laplace beta-NLL + 7-quantile pinball (U2).

    ``L = |a - a_hat| + w_nll * beta_asym_nll(e; b_low, b_high) + w_pin * qcrps(a, q)``,
    where ``e = a - sg(a_hat)`` and ``qcrps = 2 * mean_tau rho_tau(a - q_tau)`` sits
    on the same year-unit scale as continuous CRPS.
    """

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        from ..models.ambiguity import ASYM_QUANTILE_LEVELS

        amb = cfg.model.ambiguity
        self.beta_nll = amb.beta_nll
        self.weight_asym_nll = amb.weight_asym_nll
        self.weight_pinball = amb.weight_pinball
        self.register_buffer(
            "taus", torch.tensor(ASYM_QUANTILE_LEVELS, dtype=torch.float32), persistent=False
        )

    def forward(self, output: ModelOutput, ages: Tensor) -> LossResult:
        extras = output.extras
        if "asym_quantiles" not in extras:
            raise ValueError(
                "model.ambiguity.kind='faithful_asym' needs asym_quantiles in ModelOutput.extras"
            )
        with torch.autocast(device_type=ages.device.type, enabled=False):
            labels = ages.float()
            age_pred = output.age_pred.float()
            l1 = (labels - age_pred).abs().mean()

            # Residual wrt detached point estimate: scale/quantile losses never bias age_pred.
            residual = labels - age_pred.detach()
            b_low = extras["asym_b_low"].float()
            b_high = extras["asym_b_high"].float()
            b_mean = 0.5 * (b_low + b_high)

            neg = (-residual).clamp_min(0.0)
            pos = residual.clamp_min(0.0)
            nll_raw = torch.log(b_low + b_high) + neg / b_low + pos / b_high
            if self.beta_nll > 0.0:
                weights = b_mean.detach().pow(self.beta_nll)
                weights = weights / weights.mean().clamp_min(1e-6)
                asym_nll = (nll_raw * weights).mean()
            else:
                asym_nll = nll_raw.mean()

            quantiles = extras["asym_quantiles"].float()  # (B, 7)
            diff = labels.unsqueeze(-1) - quantiles
            pinball = torch.maximum(self.taus * diff, (self.taus - 1.0) * diff)
            qcrps = 2.0 * pinball.mean()

            total = l1 + self.weight_asym_nll * asym_nll + self.weight_pinball * qcrps

            with torch.no_grad():
                components = {
                    "l1": float(l1.item()),
                    "asym_nll": float(asym_nll.item()),
                    "qcrps": float(qcrps.item()),
                    "b_low_mean": float(b_low.mean().item()),
                    "b_high_mean": float(b_high.mean().item()),
                    "iqr90_mean": float(extras["asym_iqr90"].float().mean().item()),
                    "qskew_mean": float(extras["asym_qskew"].float().mean().item()),
                }
        return LossResult(total=total, components=components)


class SedaCrpsLoss(nn.Module):
    """Hierarchical exact discrete CRPS for Spatial Sextant Evidence Decomposition (U2).

    Supervises five levels with exact discrete CRPS in years:
      1. ``p_final``    -- gated fusion of holistic and sextant mixture distributions.
      2. ``p_hol``      -- holistic distribution head.
      3. ``p_sex``      -- full 6-sextant reliability-weighted mixture.
      4. ``p_sex_drop`` -- sextant mixture under stochastic sextant dropout (train only).
      5. ``p_z``        -- each individual sextant distribution, averaged across zones.
    """

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        amb = cfg.model.ambiguity
        self.weight_holistic = amb.weight_holistic
        self.weight_mixture = amb.weight_mixture
        self.weight_dropped = amb.weight_dropped
        self.weight_sextants = amb.weight_sextants
        self.register_buffer("centers", centers_for(cfg.model.bins), persistent=False)

    def forward(self, output: ModelOutput, ages: Tensor) -> LossResult:
        from ..models.ambiguity import crps_discrete_torch

        probs, _ = output.require_distribution()
        extras = output.extras
        if "seda_zone_probs" not in extras:
            raise ValueError(
                "model.ambiguity.kind='seda_crps' needs SEDA outputs in ModelOutput.extras"
            )
        with torch.autocast(device_type=probs.device.type, enabled=False):
            labels = ages.float()
            crps_final = crps_discrete_torch(probs, self.centers, labels).mean()
            crps_hol = crps_discrete_torch(extras["seda_hol_probs"], self.centers, labels).mean()
            crps_sex = crps_discrete_torch(extras["seda_sex_probs"], self.centers, labels).mean()
            crps_drop = crps_discrete_torch(extras["seda_drop_probs"], self.centers, labels).mean()
            zone_probs = extras["seda_zone_probs"]  # (B, 6, K)
            crps_zones = crps_discrete_torch(
                zone_probs, self.centers, labels.unsqueeze(1).expand(-1, zone_probs.shape[1])
            ).mean()

            total = (
                crps_final
                + self.weight_holistic * crps_hol
                + self.weight_mixture * crps_sex
                + self.weight_dropped * crps_drop
                + self.weight_sextants * crps_zones
            )

            with torch.no_grad():
                l1 = (labels - output.age_pred.float()).abs().mean()
                l1_med = (labels - extras["seda_a_med"].float()).abs().mean()
                components = {
                    "crps": float(crps_final.item()),
                    "crps_hol": float(crps_hol.item()),
                    "crps_sex": float(crps_sex.item()),
                    "crps_drop": float(crps_drop.item()),
                    "crps_zones": float(crps_zones.item()),
                    "l1": float(l1.item()),
                    "l1_med": float(l1_med.item()),
                    "s_intra_mean": float(extras["seda_s_intra"].float().mean().item()),
                    "s_inter_mean": float(extras["seda_s_inter"].float().mean().item()),
                    "jsd_mean": float(extras["seda_jsd"].float().mean().item()),
                    "loso_sd_mean": float(extras["seda_loso_sd"].float().mean().item()),
                    "lr_asym_mean": float(extras["seda_lr_asym"].float().mean().item()),
                    "ul_asym_mean": float(extras["seda_ul_asym"].float().mean().item()),
                    "n_eff_mean": float(extras["seda_n_eff"].float().mean().item()),
                    "gate_mean": float(extras["seda_gate"].float().mean().item()),
                }
        return LossResult(total=total, components=components)


class DasnetMultiTaskLoss(nn.Module):
    """Multi-task Age (L1 in years) + Sex (BCE) loss for DASNet (Vila-Blanco et al., 2020)."""

    wants_sex = True

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        self.sex_weight = cfg.model.literature.sex_weight

    def forward(
        self, output: ModelOutput, ages: Tensor, *, sex: Tensor | None = None
    ) -> LossResult:
        if "sex_logit" not in output.extras:
            raise ValueError("DasnetMultiTaskLoss requires extras['sex_logit'] from DASNetModel")
        if sex is None:
            raise ValueError("DasnetMultiTaskLoss requires batch['sex'] targets")

        with torch.autocast(device_type=ages.device.type, enabled=False):
            age_l1 = (ages.float() - output.age_pred.float()).abs().mean()
            sex_logit = output.extras["sex_logit"].float()
            sex_target = sex.to(device=sex_logit.device, dtype=torch.float32)
            sex_bce = nn.functional.binary_cross_entropy_with_logits(sex_logit, sex_target)
            total = age_l1 + self.sex_weight * sex_bce

            with torch.no_grad():
                sex_acc = ((sex_logit >= 0.0).float() == sex_target).float().mean()
                components = {
                    "l1": float(age_l1.item()),
                    "sex_bce": float(sex_bce.item()),
                    "sex_acc": float(sex_acc.item()),
                    "mae_years": float(age_l1.item()),
                }
        return LossResult(total=total, components=components)


class CoralOrdinalLoss(nn.Module):
    """Consistent Rank Logits (CORAL) ordinal BCE loss (Cao et al., PRL 2020).

    Supervises K-1 binary rank tasks ``y_k = 1[age > t_k]`` with binary cross-entropy
    summed/averaged across thresholds, preserving rank consistency via shared weights.
    """

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        num_bins = cfg.model.literature.coral_bins
        age_min = cfg.model.bins.age_min
        age_max = cfg.model.bins.age_max
        step = (age_max - age_min) / (num_bins - 1)
        centers = torch.linspace(age_min, age_max, num_bins)
        self.register_buffer("thresholds", centers[:-1] + 0.5 * step, persistent=False)

    def forward(self, output: ModelOutput, ages: Tensor) -> LossResult:
        if "coral_logits" not in output.extras:
            raise ValueError("CoralOrdinalLoss requires extras['coral_logits'] from CoralHead")

        logits = output.extras["coral_logits"]
        with torch.autocast(device_type=logits.device.type, enabled=False):
            logits_f = logits.float()
            labels = ages.float().unsqueeze(-1)  # (B, 1)
            targets = (labels > self.thresholds.unsqueeze(0)).float()  # (B, K-1)
            # Sum over thresholds (standard CORAL scaling) divided by (K-1) for stable LR
            bce = nn.functional.binary_cross_entropy_with_logits(logits_f, targets, reduction="none")
            total = bce.sum(dim=-1).mean()

            with torch.no_grad():
                l1 = (ages.float() - output.age_pred.float()).abs().mean()
                components = {
                    "coral_bce": float(total.item()),
                    "l1": float(l1.item()),
                    "mae_years": float(l1.item()),
                }
        return LossResult(total=total, components=components)


class DexCrossEntropyLoss(nn.Module):
    """Deep EXpectation (DEX) hard Cross-Entropy loss over integer age bins (Rothe et al., 2018)."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        self.num_bins = cfg.model.literature.dex_bins
        self.age_min = cfg.model.bins.age_min
        self.age_max = cfg.model.bins.age_max
        self.step = (self.age_max - self.age_min) / (self.num_bins - 1)

    def forward(self, output: ModelOutput, ages: Tensor) -> LossResult:
        logits = output.require_logits()
        with torch.autocast(device_type=logits.device.type, enabled=False):
            class_idx = torch.round((ages.float() - self.age_min) / self.step).long()
            class_idx = class_idx.clamp(0, self.num_bins - 1)
            ce = nn.functional.cross_entropy(logits.float(), class_idx)

            with torch.no_grad():
                l1 = (ages.float() - output.age_pred.float()).abs().mean()
                components = {
                    "ce": float(ce.item()),
                    "l1": float(l1.item()),
                    "mae_years": float(l1.item()),
                }
        return LossResult(total=ce, components=components)


class LaplaceNllLoss(nn.Module):
    """End-to-end heteroscedastic Laplace NLL, ``ln b + |a - a_hat| / b`` (TMI F0090).

    No stop-gradient and no separate point term: the error reaches ``a_hat`` and
    the backbone through ``1 / b``, so images the network calls uncertain pull
    less on the point estimate (Kendall and Gal, 2017). This is the standard
    likelihood baseline the D2 Laplace head (L1 + NLL of the stop-gradient error)
    deliberately is not.
    """

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()

    def forward(self, output: ModelOutput, ages: Tensor) -> LossResult:
        if "log_scale" not in output.extras:
            raise ValueError("LaplaceNllLoss requires extras['log_scale'] from LaplaceNllHead")
        with torch.autocast(device_type=output.age_pred.device.type, enabled=False):
            log_scale = output.extras["log_scale"].float()
            error = (ages.float() - output.age_pred.float()).abs()
            total = (log_scale + error * torch.exp(-log_scale)).mean()
            with torch.no_grad():
                l1 = error.mean()
                components = {
                    "laplace_nll": float(total.item()),
                    "scale_mean": float(torch.exp(log_scale).mean().item()),
                    "l1": float(l1.item()),
                    "mae_years": float(l1.item()),
                }
        return LossResult(total=total, components=components)


@LOSSES.register("dldl_joint")
def _build_dldl_joint(cfg: ExperimentConfig) -> nn.Module:
    return DldlJointLoss(cfg)


@LOSSES.register("dldl_distill")
def _build_dldl_distill(cfg: ExperimentConfig) -> nn.Module:
    return DldlDistillLoss(cfg)


@LOSSES.register("scalar_regression")
def _build_scalar_regression(cfg: ExperimentConfig) -> nn.Module:
    return ScalarRegressionLoss(cfg)


@LOSSES.register("scalar_l1")
def _build_scalar_l1(cfg: ExperimentConfig) -> nn.Module:
    return ScalarL1Loss(cfg)


def build_objective(cfg: ExperimentConfig) -> nn.Module:
    """Instantiate the objective named by ``cfg.loss.name``.

    A pixel branch adds its loss to whichever holistic objective the cell names,
    so the reference and the auxiliary arms share ``loss.*`` and differ in
    ``model.auxiliary.*`` alone. U2 ambiguity heads replace the base objective
    with their strictly proper scoring rule when ``model.ambiguity.kind != 'none'``.
    """
    if cfg.model.ambiguity.kind == "crps_holistic":
        return CrpsProperLoss(cfg)
    if cfg.model.ambiguity.kind == "faithful_asym":
        return FaithfulAsymLoss(cfg)
    if cfg.model.ambiguity.kind == "seda_crps":
        return SedaCrpsLoss(cfg)
    if cfg.model.literature.kind == "dasnet":
        return DasnetMultiTaskLoss(cfg)
    if cfg.model.literature.kind == "coral":
        return CoralOrdinalLoss(cfg)
    if cfg.model.literature.kind == "dex":
        return DexCrossEntropyLoss(cfg)
    if cfg.model.literature.kind == "laplace_nll":
        return LaplaceNllLoss(cfg)

    objective = LOSSES.get(cfg.loss.name)(cfg)
    if cfg.model.auxiliary.kind == "pixel":
        objective = PixelAuxiliaryLoss(cfg, objective)
    if cfg.model.pairwise.kind == "distribution":
        objective = PairwiseLoss(cfg, objective)
    if cfg.model.evidence.kind == "product":
        objective = EvidenceFusionLoss(cfg, objective)
    # Outermost, because it consumes the batch ids that no inner objective takes.
    if cfg.model.uncertainty.kind == "error_coupled":
        objective = ErrorCoupledLoss(cfg, objective, load_error_table(error_table_path(cfg)))
    return objective
