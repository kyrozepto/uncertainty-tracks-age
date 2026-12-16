"""Representation and attribution artifacts, persisted like everything else.

Two things a prediction table cannot hold, and both are figures a publication is
asked for:

* **The pooled feature.** ``predictions_<subset>.csv`` keeps the expectation and
  the spread of the predicted distribution; the ``d``-dimensional vector they
  were read off is gone. A projection of that vector coloured by age is what
  shows whether an ordered target produced an ordered representation, which is
  the mechanism the thesis argues for rather than the score it reports.
* **Where the network looked.** Gradient attribution needs the feature map and a
  backward pass, so it needs the weights.

Both therefore cost a forward pass over a checkpoint, which is exactly what the
reporting notebook is built not to do. So they are written **here**, once, into
the run directory beside the prediction table, and every figure downstream reads
the file -- the same contract as ``distributions_<subset>.npz``. Notebook 06 is
the session that runs it; notebook 05 stays CPU-only and reads what it left.

Attribution is post-hoc and exploratory. Nothing in chapters one to three
registers it, no verdict attaches to it, and `experiments/deviations.md` records
it as an extension. It answers plausibility, not correctness: an estimator
reading the dentition and one reading the film border can reach the same MAE,
and only this tells them apart.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "FEATURES_STEM",
    "CAM_STEM",
    "features_path",
    "cam_path",
    "write_features",
    "read_features",
    "write_cams",
    "read_cams",
    "select_cases",
    "PROJECTION_SEED",
    "tsne_perplexity",
    "project_features",
    "projection_caption",
    "RepresentationMetrics",
    "representation_metrics",
    "dump_features",
    "gradcam_maps",
    "gradcam_dual_maps",
    "dump_gradcam",
    "run_explain",
    "signed_cam_path",
]

FEATURES_STEM = "features"
CAM_STEM = "gradcam"
SIGNED_CAM_STEM = "gradcam_signed"


def features_path(run_dir: str | Path, subset: str) -> Path:
    return Path(run_dir) / f"{FEATURES_STEM}_{subset}.npz"


def cam_path(run_dir: str | Path, subset: str) -> Path:
    return Path(run_dir) / f"{CAM_STEM}_{subset}.npz"


def signed_cam_path(run_dir: str | Path, subset: str) -> Path:
    """Where the two-direction maps live, beside the rectified ones.

    A separate file rather than a second array in the same one: the rectified
    maps are what every existing panel reads, and a reader that suddenly finds
    an unfamiliar key in a file it has been loading for months is a worse
    failure than a file that is simply absent.
    """
    return Path(run_dir) / f"{SIGNED_CAM_STEM}_{subset}.npz"


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------


def write_features(path: str | Path, ids: Sequence[str], features: Any, ages: Sequence[float]) -> Path:
    """Pooled features as float16.

    Half precision on purpose: these feed a projection and a scatter, not an
    arithmetic claim, and 5202 x 2048 in float32 is 43 MB against a 20 GB
    session output cap shared with every other artifact.
    """
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        ids=np.asarray([str(i) for i in ids]),
        features=np.asarray(features, dtype=np.float16),
        ages=np.asarray(list(ages), dtype=np.float32),
    )
    return path


def read_features(path: str | Path) -> tuple[list[str], Any, Any]:
    """``(ids, features, ages)``; features come back as float32."""
    import numpy as np

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"feature file not found: {path}. Run `panocnn explain` for this cell; the "
            "per-sample CSV keeps no pooled feature."
        )
    with np.load(path, allow_pickle=False) as data:
        return (
            [str(i) for i in data["ids"]],
            data["features"].astype(np.float32),
            data["ages"].astype(np.float32),
        )


def write_cams(path: str | Path, ids: Sequence[str], cams: Any) -> Path:
    """Attribution maps at model input resolution, float16."""
    import numpy as np

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        ids=np.asarray([str(i) for i in ids]),
        cams=np.asarray(cams, dtype=np.float16),
    )
    return path


def read_cams(path: str | Path) -> tuple[list[str], Any]:
    import numpy as np

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"attribution file not found: {path}. Run `panocnn explain`.")
    with np.load(path, allow_pickle=False) as data:
        return [str(i) for i in data["ids"]], data["cams"].astype(np.float32)


# --------------------------------------------------------------------------
# Which cases
# --------------------------------------------------------------------------


def select_cases(rows: Sequence[Any], n_per_band: int = 1) -> list[tuple[str, Any]]:
    """Cases picked by error rank, and by nothing else.

    Same principle as the distribution examples: the selection rule is fixed in
    code, so the panel cannot become a display of whichever radiographs happened
    to look convincing. Three bands -- the smallest errors, the median, the
    largest -- because a qualitative panel of successes is not evidence, and the
    tail is where the interesting question is (was the predicted density wide
    where the prediction was wrong?).
    """
    ordered = sorted(rows, key=lambda r: (abs(r.a_hat - r.a), r.id))
    if not ordered:
        return []

    middle = len(ordered) // 2
    bands = [
        ("kesalahan terkecil", ordered[:n_per_band]),
        ("kesalahan median", ordered[middle : middle + n_per_band]),
        ("kesalahan terbesar", ordered[-n_per_band:][::-1]),
    ]

    cases: list[tuple[str, Any]] = []
    for label, members in bands:
        for index, row in enumerate(members):
            suffix = f" {index + 1}" if n_per_band > 1 else ""
            cases.append((f"{label}{suffix}\n$|e| = {abs(row.a_hat - row.a):.1f}$ th", row))
    return cases


# --------------------------------------------------------------------------
# Projection
# --------------------------------------------------------------------------


PROJECTION_SEED = 20260808
PCA_COMPONENTS = 50


def tsne_perplexity(n: int) -> float:
    """The perplexity ``project_features`` will use for ``n`` points.

    Exposed rather than inlined because the figure has to state it. Perplexity is
    the single knob that decides what a t-SNE map looks like, so a projection
    printed without it is a projection nobody can reproduce or argue with.
    """
    return min(30.0, max(5.0, (n - 1) / 3.0))


def _orient_projection(coords: Any, values: Any) -> Any:
    """Flip each projection axis so that ``values`` runs the same way on every map.

    A projection fitted per model carries an arbitrary reflection: t-SNE is
    invariant under it, and the PCA initialisation inherits whichever sign
    ``svd_flip`` picked for that model's own features. Nothing about the
    representation is encoded in that choice, so two panels of the same subset
    can arrive mirrored for no reason a reader can see -- and a reader compares
    shapes across a row whatever the caption says.

    The convention fixed here is that the ordering quantity decreases along both
    axes, so old ages sit at the low-coordinate corner of every panel. Axes with
    no monotone relation to ``values`` are left alone: their sign is arbitrary
    either way, and flipping on the sign of noise would only move the arbitrary
    choice somewhere less predictable.

    This is presentation, not measurement. A reflection is an isometry, so every
    distance, neighbourhood and metric in ``representation_metrics`` -- all of
    which are computed in the original feature space anyway -- is untouched.
    """
    import numpy as np

    coords = np.asarray(coords, dtype=np.float32)
    values = np.asarray(values, dtype=np.float64)
    if coords.shape[0] != values.shape[0] or coords.shape[0] < 3:
        return coords

    from scipy.stats import spearmanr

    coords = coords.copy()
    for axis in range(coords.shape[1]):
        rho = spearmanr(coords[:, axis], values).statistic
        if rho == rho and rho > 0.0:
            coords[:, axis] = -coords[:, axis]
    return coords


def project_features(
    features: Any,
    *,
    method: str = "tsne",
    seed: int = PROJECTION_SEED,
    max_points: int = 2000,
    orient_by: Any = None,
) -> tuple[Any, Any, str]:
    """Project to two dimensions. Returns ``(coords, kept indices, method label)``.

    PCA to 50 dimensions first, then t-SNE, which is the standard recipe and the
    one that keeps the run tractable; ``max_points`` subsamples deterministically
    for the out-of-fold set, where 5202 points would take minutes and read as a
    solid mass anyway. t-SNE rather than UMAP because scikit-learn is already a
    declared dependency and umap-learn is not -- a figure that only renders on a
    machine with an extra package is a figure that stops rendering.

    ``method="pca"`` returns the first two principal components instead, and it
    is drawn beside the t-SNE map rather than instead of it. The two answer
    different questions and the thesis asks the second one: t-SNE preserves local
    neighbourhoods and distorts global distance by construction, so "age runs
    along a path" -- a statement about global structure -- is a reading t-SNE
    cannot support on its own. PCA preserves the global variance structure
    exactly, which makes "age runs along PC1" a claim a reader can check, and
    ``representation_metrics`` then attaches a number to it.

    ``orient_by`` holds one value per input row -- the ages, in practice -- and
    fixes the reflection the fit leaves arbitrary, so that a row of panels can be
    compared by eye. See ``_orient_projection``; it changes no distance.
    """
    import numpy as np

    features = np.asarray(features, dtype=np.float32)
    n = features.shape[0]

    indices = np.arange(n)
    if n > max_points:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(n, size=max_points, replace=False))
        features = features[indices]

    orient = None if orient_by is None else np.asarray(orient_by)[indices]

    from sklearn.decomposition import PCA

    components = min(PCA_COMPONENTS, features.shape[0] - 1, features.shape[1])
    reduced = PCA(n_components=components, random_state=seed).fit_transform(features)

    if method == "pca" or reduced.shape[0] < 10:
        coords = reduced[:, :2]
        if orient is not None:
            coords = _orient_projection(coords, orient)
        return coords, indices, "PCA"

    from sklearn.manifold import TSNE

    coords = TSNE(
        n_components=2,
        random_state=seed,
        init="pca",
        perplexity=tsne_perplexity(reduced.shape[0]),
    ).fit_transform(reduced)
    if orient is not None:
        coords = _orient_projection(coords, orient)
    return coords, indices, "t-SNE"


def projection_caption(method: str, n: int, *, seed: int = PROJECTION_SEED) -> str:
    """The settings line printed under a projection, in the thesis language.

    A t-SNE map is a function of its perplexity, its initialisation and its seed
    as much as of the data. Printing the three inside the figure means the
    parameters travel with the panel into the chapter, where a caption written
    months later cannot get them wrong.
    """
    if method == "PCA":
        return f"PCA pada fitur pooled; n = {n}"
    return (
        f"t-SNE (perpleksitas {tsne_perplexity(n):g}, inisialisasi PCA, seed {seed}) "
        f"atas pra-reduksi PCA-{PCA_COMPONENTS}; n = {n}"
    )


# --------------------------------------------------------------------------
# Is the representation ordered? -- the number behind the picture
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RepresentationMetrics:
    """What a projection can only suggest, measured instead.

    Every field is computed in the **original** feature space, or on a component
    of it, never on the two-dimensional map: a quantity read off a t-SNE layout
    inherits that layout's distortions, and the point of these numbers is to be
    free of them.
    """

    n: int
    dim: int
    k: int
    spearman_pc1: float
    pc1_variance: float
    neighbour_dispersion: float
    chance_dispersion: float
    dispersion_ratio: float
    knn_mae: float


def _mean_absolute_pair_difference(ages: Any) -> float:
    """Mean ``|a_i - a_j|`` over all distinct pairs, in ``n log n`` rather than ``n^2``.

    This is what the neighbourhood dispersion takes as its value when the
    representation carries no age information at all, so it is the only thing
    that makes the dispersion readable: 4.1 years is small or large depending
    entirely on the spread of the ages it was drawn from.
    """
    import numpy as np

    ordered = np.sort(np.asarray(ages, dtype=np.float64))
    n = ordered.size
    if n < 2:
        return float("nan")
    weights = 2.0 * np.arange(1, n + 1) - n - 1.0
    return float(2.0 * float(weights @ ordered) / (n * (n - 1)))


def representation_metrics(
    features: Any,
    ages: Sequence[float],
    *,
    k: int = 10,
    seed: int = PROJECTION_SEED,
    max_points: int = 2000,
) -> RepresentationMetrics:
    """Three readings of "did an ordered target produce an ordered representation".

    The chapter's claim is that a distributional target over an ordered support
    should leave the representation ordered too. A projection is the picture of
    that claim and not evidence for it, because the picture is a function of the
    projection's own parameters. These are the same claim as numbers:

    * ``spearman_pc1`` -- rank correlation between age and the first principal
      component, reported as a magnitude because the sign of an eigenvector is
      arbitrary. This is the global reading: it asks whether age lies along the
      direction the representation itself varies most in.
    * ``neighbour_dispersion`` -- mean ``|age_i - age_j|`` over each point's ``k``
      nearest neighbours in the full feature space, against ``chance_dispersion``,
      the value it takes when neighbourhoods carry no age information. Their
      ratio is the local reading, and it is scale-free: 0.2 means neighbours are
      five times closer in age than two images drawn at random.
    * ``knn_mae`` -- leave-one-out k-nearest-neighbour regression on the features
      alone. It answers how much age is recoverable from the representation
      without the head that was trained to read it, in the same unit as the MAE
      the tables report.

    Subsampling uses the projection's seed and bound, so the numbers describe the
    same points the figure draws.
    """
    import numpy as np

    features = np.asarray(features, dtype=np.float32)
    ages_array = np.asarray(list(ages), dtype=np.float64)
    if features.shape[0] != ages_array.size:
        raise ValueError(f"{features.shape[0]} features against {ages_array.size} ages")

    n = features.shape[0]
    if n > max_points:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(n, size=max_points, replace=False))
        features, ages_array = features[indices], ages_array[indices]
        n = max_points
    if n < 3:
        raise ValueError(f"representation metrics need at least 3 points, got {n}")

    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    from .stats import spearman

    pca = PCA(n_components=1, random_state=seed).fit(features)
    pc1 = pca.transform(features)[:, 0]
    rho = spearman(ages_array.tolist(), pc1.tolist())

    # k + 1 neighbours, then drop the point itself. Comparing indices rather than
    # assuming the self-match comes first: duplicate feature vectors are exactly
    # ties, and which of them a tree returns first is not defined.
    neighbours = min(k, n - 1)
    finder = NearestNeighbors(n_neighbors=neighbours + 1).fit(features)
    _, found = finder.kneighbors(features)

    gaps: list[float] = []
    predictions = np.empty(n, dtype=np.float64)
    for i, row in enumerate(found):
        others = [j for j in row if j != i][:neighbours]
        gaps += [abs(float(ages_array[i] - ages_array[j])) for j in others]
        predictions[i] = float(np.mean(ages_array[others]))

    dispersion = float(np.mean(gaps))
    chance = _mean_absolute_pair_difference(ages_array)
    return RepresentationMetrics(
        n=n,
        dim=int(features.shape[1]),
        k=neighbours,
        spearman_pc1=abs(float(rho)),
        pc1_variance=float(pca.explained_variance_ratio_[0]),
        neighbour_dispersion=dispersion,
        chance_dispersion=chance,
        dispersion_ratio=dispersion / chance if chance else float("nan"),
        knn_mae=float(np.mean(np.abs(predictions - ages_array))),
    )


# --------------------------------------------------------------------------
# The passes that need a checkpoint
# --------------------------------------------------------------------------


def _loader_for(cfg: Any, subset: str, *, batch_size: int | None = None) -> tuple[Any, list[Any]]:
    from ..data.dataset import AgeDataset, build_dataloader
    from ..train.run import prepare_split

    table, _ = prepare_split(cfg)
    rows = [r for r in table.rows if r.subset == subset]
    if not rows:
        raise ValueError(f"split contains no rows for subset {subset!r}")

    dataset = AgeDataset(cfg.paths.cache_dir, rows, cfg.data, cfg.augment, train=False)
    loader = build_dataloader(
        dataset, cfg.data, batch_size or cfg.train.batch_size, shuffle=False
    )
    return loader, rows


def _load_model(cfg: Any, run_dir: Path, checkpoint: str | Path | None):
    from ..models.model import build_model
    from ..train.checkpoint import load_model_weights

    weights = Path(checkpoint) if checkpoint else run_dir / "checkpoints" / "best.pt"
    model = build_model(cfg.model)
    load_model_weights(model, weights)
    return model


def dump_features(
    cfg: Any,
    *,
    run_dir: str | Path,
    subset: str = "test",
    checkpoint: str | Path | None = None,
) -> Path:
    """One forward pass, keeping the pooled feature this time."""
    import numpy as np
    import torch

    run_dir = Path(run_dir)
    loader, _ = _loader_for(cfg, subset)
    model = _load_model(cfg, run_dir, checkpoint)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    ids: list[str] = []
    ages: list[float] = []
    chunks: list[Any] = []

    with torch.no_grad():
        for batch in loader:
            output = model(batch["image"].to(device))
            chunks.append(output.pooled.float().cpu().numpy())
            ids += list(batch["id"])
            ages += [float(a) for a in batch["age"]]

    return write_features(features_path(run_dir, subset), ids, np.concatenate(chunks, 0), ages)


def _feature_map_and_gradient(model: Any, images: Any) -> tuple[Any, Any]:
    """The backbone's last feature map and the gradient of the estimate on it.

    Separated because this is the part that can be silently wrong and none of it
    shows up in the output: the feature map has to keep its gradient
    (``retain_grad`` on a non-leaf tensor), the pooling here has to reproduce the
    backbone's own head, and the attributed quantity has to be the estimate
    rather than a class logit.
    """
    import torch

    maps = model.backbone.forward_features(images)
    if maps.dim() != 4:
        raise ValueError(
            f"the backbone returned a {maps.dim()}-d feature map; Grad-CAM++ needs (B, C, H, W)"
        )
    maps.retain_grad()

    # The reference backbone's head is global average pooling and nothing else,
    # so pooling here reproduces `backbone(images)` exactly while keeping the
    # feature map in the graph. A backbone whose forward_head does more than
    # pool would need that step mirrored here.
    pooled = maps.mean(dim=(2, 3))
    outputs = model.head(pooled)

    # The target is the predicted age, not a class logit: this is a regression,
    # so the quantity to attribute is the scalar every head produces. One
    # implementation therefore covers all three scenarios, and their maps are
    # readable against each other.
    model.zero_grad(set_to_none=True)
    outputs["age_pred"].sum().backward()

    gradients = maps.grad
    if gradients is None:  # pragma: no cover - defensive
        raise RuntimeError("the feature map received no gradient; the graph was detached")

    with torch.no_grad():
        return maps.detach(), gradients.detach()


def _plus_plus_cam(maps: Any, gradients: Any) -> Any:
    """One rectified Grad-CAM++ map per image, unnormalised.

    Grad-CAM weights a channel by its spatially averaged gradient, so one region
    with a large gradient sets the weight for the whole channel and several
    smaller regions of the same evidence are averaged down. Grad-CAM++ weights
    each *position* first, by

        alpha_ij = g_ij^2 / (2 g_ij^2 + sum_ab(A_ab) g_ij^3),

    and pools ``alpha * relu(g)`` into the channel weight. The closed form is the
    one the paper derives for an exponential score, where the second and third
    derivatives collapse into powers of the first, which is why a single backward
    pass is enough; it applies here because the head's estimate is smooth in the
    feature map, and the exponential's factor cancels in the ratio.

    The rectification of ``g`` inside the weight is the part that carries the
    direction: only evidence pushing the estimate the way the target asks for is
    pooled, so the opposite direction is obtained by attributing the negated
    estimate rather than by reading negative values off this map.
    """
    import torch

    squared = gradients * gradients
    cubed = squared * gradients
    channel_sum = maps.sum(dim=(2, 3), keepdim=True)

    denominator = 2.0 * squared + channel_sum * cubed
    alpha = torch.where(
        denominator.abs() > 1e-12, squared / denominator, torch.zeros_like(squared)
    )
    # A position with no gradient carries no evidence; the ratio above is 0/0
    # there and the paper's alpha is defined as zero.
    alpha = torch.where(gradients != 0, alpha, torch.zeros_like(alpha))

    weights = (alpha * torch.relu(gradients)).sum(dim=(2, 3), keepdim=True)
    return torch.relu((weights * maps).sum(dim=1))


def _normalised(cams: Any) -> Any:
    """Each map min-max normalised to ``[0, 1]``, one case at a time."""
    import numpy as np

    values = cams.detach().cpu().numpy()
    normalised = np.empty_like(values, dtype=np.float32)
    for index, cam in enumerate(values):
        span = float(cam.max() - cam.min())
        normalised[index] = (cam - float(cam.min())) / span if span > 0 else np.zeros_like(cam)
    return normalised


def gradcam_maps(model: Any, images: Any) -> Any:
    """Grad-CAM++ over the backbone's last feature map, for one batch.

    Returns ``(B, h, w)`` at feature-map resolution, each map min-max normalised
    to ``[0, 1]`` so two cases are readable against each other -- attribution has
    no absolute scale, and leaving the raw magnitudes in would make the panel a
    comparison of gradient norms.

    The ``++`` variant rather than plain Grad-CAM because that is what chapter
    one and chapter three of the thesis commit to, and the difference is not
    cosmetic on this data: a panoramic radiograph carries the same kind of
    evidence at several places at once -- four quadrants of dentition, both rami
    -- and plain Grad-CAM's channel-average weight lets the largest of them set
    the weight for all.
    """
    maps, gradients = _feature_map_and_gradient(model, images)
    return _normalised(_plus_plus_cam(maps, gradients))


def gradcam_dual_maps(model: Any, images: Any) -> Any:
    """Both directions of the estimate, on one shared scale: ``(B, 2, h, w)``.

    Index 0 is the evidence that pushed the estimate towards an older age and
    index 1 towards a younger one. The second is the map of the *negated*
    estimate rather than the negative part of the first: Grad-CAM++ rectifies the
    gradient inside its own weight, so the opposite direction has to be asked
    for, not read off. One backward pass still covers both, because negating a
    scalar target negates its gradient exactly.

    Both maps of a case are divided by the larger of the two peaks, so a reader
    can see which direction carried more of the decision. Normalising each
    direction to its own peak would draw a negligible direction as loudly as a
    dominant one, which is the comparison the two-direction panel exists for.
    """
    import numpy as np

    maps, gradients = _feature_map_and_gradient(model, images)
    older = _plus_plus_cam(maps, gradients).detach().cpu().numpy()
    younger = _plus_plus_cam(maps, -gradients).detach().cpu().numpy()

    pair = np.stack([older, younger], axis=1).astype(np.float32)
    for index, both in enumerate(pair):
        largest = float(both.max())
        pair[index] = both / largest if largest > 0 else np.zeros_like(both)
    return pair


def dump_gradcam(
    cfg: Any,
    *,
    run_dir: str | Path,
    image_ids: Sequence[str],
    subset: str = "test",
    checkpoint: str | Path | None = None,
    signed: bool = False,
) -> Path:
    """The attribution maps for a handful of cases, resized to the input.

    Only the requested ids are computed. Each one costs a forward and a backward
    pass at full resolution, and the panel shows three. The maps are stored at
    input resolution rather than at the feature map's, so a figure can overlay
    one on the radiograph without knowing the backbone's stride.

    ``signed=True`` writes both directions of the estimate to their own file
    instead, as ``(N, 2, H, W)`` on one shared scale per case. The pass is the
    same one either way; what changes is whether the opposite direction is asked
    for as well, and a figure that separates the two cannot recover the second
    from a file that stores only the first.
    """
    import cv2
    import numpy as np
    import torch

    run_dir = Path(run_dir)
    wanted = list(dict.fromkeys(image_ids))
    if not wanted:
        raise ValueError("dump_gradcam was asked for no image ids")

    loader, _ = _loader_for(cfg, subset, batch_size=1)
    model = _load_model(cfg, run_dir, checkpoint)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()

    collected: dict[str, Any] = {}
    for batch in loader:
        image_id = str(batch["id"][0])
        if image_id not in wanted:
            continue

        image = batch["image"].to(device)
        size = (cfg.data.image_width, cfg.data.image_height)
        if signed:
            pair = gradcam_dual_maps(model, image)[0]
            collected[image_id] = np.stack(
                [
                    cv2.resize(one.astype(np.float32), size, interpolation=cv2.INTER_CUBIC)
                    for one in pair
                ],
                0,
            )
        else:
            collected[image_id] = cv2.resize(
                gradcam_maps(model, image)[0].astype(np.float32),
                size,
                interpolation=cv2.INTER_CUBIC,
            )

        if len(collected) == len(wanted):
            break

    missing = [i for i in wanted if i not in collected]
    if missing:
        raise ValueError(
            f"{len(missing)} requested id(s) are not in the {subset!r} subset of this run: "
            f"{missing[:5]}"
        )

    ordered = [i for i in wanted if i in collected]
    destination = signed_cam_path(run_dir, subset) if signed else cam_path(run_dir, subset)
    return write_cams(destination, ordered, np.stack([collected[i] for i in ordered], 0))


def run_explain(
    cfg: Any,
    *,
    run_dir: str | Path,
    subset: str = "test",
    checkpoint: str | Path | None = None,
    n_cases: int = 1,
    features: bool = True,
    attribution: bool = True,
    case_ids: Sequence[str] | None = None,
) -> list[Path]:
    """Both artifacts for one cell, from the cell's own prediction table.

    The cases come from the persisted table rather than from a fresh ranking, so
    the radiographs in the panel are the ones the reported metrics were computed
    over -- the same table, the same subset, the same rows.

    ``case_ids`` overrides that ranking with ids chosen elsewhere. Each cell's own
    ranking picks its own three subjects, so two cells' panels compare two sets of
    patients rather than two models; a figure that puts the cells side by side has
    to attribute the *same* subjects, and that is the only thing this argument is
    for. The ids are still required to be in this cell's subset, so a cell cannot
    be attributed over images it never held out.
    """
    from .predict import read_predictions

    run_dir = Path(run_dir)
    written: list[Path] = []

    if features:
        written.append(dump_features(cfg, run_dir=run_dir, subset=subset, checkpoint=checkpoint))

    if attribution:
        table = run_dir / f"predictions_{subset}.csv"
        if not table.is_file():
            raise FileNotFoundError(
                f"{table} is missing, so there is no error ranking to pick cases from. "
                "Run `panocnn predict` for this cell first."
            )
        rows = list(read_predictions(table))
        wanted = (
            list(dict.fromkeys(str(i) for i in case_ids))
            if case_ids is not None
            else [row.id for _, row in select_cases(rows, n_per_band=n_cases)]
        )
        written.append(
            dump_gradcam(
                cfg,
                run_dir=run_dir,
                image_ids=wanted,
                subset=subset,
                checkpoint=checkpoint,
            )
        )
    return written


def cached_image(cache_dir: str | Path, row: Any) -> Any:
    """The cached radiograph behind one prediction row, as a greyscale array.

    The cache names a file by id, sex and age together, so the row already holds
    everything the path needs. The glob fallback covers a rounding difference in
    the age component between the CSV and the file name; a missing image raises
    rather than substituting a blank, for the same reason the dataset does.
    """
    import cv2

    cache_dir = Path(cache_dir)
    candidate = cache_dir / f"{row.id}_{row.sex}_{row.a:.2f}.jpg"
    if not candidate.is_file():
        matches = sorted(cache_dir.glob(f"{row.id}_*.jpg"))
        if not matches:
            raise FileNotFoundError(f"no cached image for id {row.id!r} under {cache_dir}")
        candidate = matches[0]

    image = cv2.imread(str(candidate), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"could not read cached image: {candidate}")
    return image


def preprocessing_stages(cache_root: str | Path, row: Any, *, resolutions: Sequence[str] = ()) -> list[tuple[str, Any]]:
    """The pipeline stages available offline, for one specimen.

    The raw source radiograph is not on the machine that renders the figures --
    the cache is what ships -- so the panel shows what can be shown honestly:
    the CLAHE-normalised image at each cached resolution, which is what the
    ablation arms actually read. Labelling it as the raw input would be a
    caption the artifact cannot support.
    """
    cache_root = Path(cache_root)
    directories = (
        [cache_root / name for name in resolutions]
        if resolutions
        else sorted(p for p in cache_root.iterdir() if p.is_dir() and p.name.startswith("img_"))
    )

    stages: list[tuple[str, Any]] = []
    for directory in directories:
        try:
            image = cached_image(directory, row)
        except (FileNotFoundError, OSError):
            continue
        height, width = image.shape[:2]
        stages.append((f"CLAHE, {height}×{width}", image))
    return stages
