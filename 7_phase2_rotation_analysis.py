from __future__ import annotations

import argparse
import gc
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - plotting is optional
    plt = None

try:
    import torch
except ImportError:  # pragma: no cover - torch is required to run the model
    torch = None


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_BOOK_PATH = ROOT_DIR.parent / "database" / "Book" / "The Wealth of Nations.md"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "Results" / "wealth_phase2_rotation"
DEFAULT_MODEL_NAME = "nvidia/llama-nemotron-embed-vl-1b-v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run phase-2 rotation and shell-dynamics analysis on contextual hidden states."
    )
    parser.add_argument("--book-path", type=Path, default=DEFAULT_BOOK_PATH, help="Markdown book to analyze.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for plots and JSON output.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="Local Hugging Face model name.")
    parser.add_argument("--device", default="auto", help="Device to use: auto, cuda, or cpu.")
    parser.add_argument("--max-batch-size", type=int, default=16, help="Batch size for hidden-state extraction.")
    parser.add_argument("--segment-words", type=int, default=180, help="Target words per contiguous text segment.")
    parser.add_argument("--min-segment-words", type=int, default=90, help="Minimum words required to keep a segment.")
    parser.add_argument(
        "--chapter-indices",
        default="",
        help="Comma-separated 1-based chapter indices to analyze, for example '1' or '1,2,3'.",
    )
    parser.add_argument("--pca-dim", type=int, default=16, help="Low-dimensional shell subspace dimension.")
    parser.add_argument("--ridge-alpha", type=float, default=1.0, help="Ridge regularization for the affine transport fit.")
    parser.add_argument(
        "--max-fit-samples",
        type=int,
        default=12000,
        help="Maximum number of transition samples used when fitting PCA or transport maps.",
    )
    parser.add_argument(
        "--max-holdout-chapters",
        type=int,
        default=8,
        help="Maximum number of held-out chapters used to test the universal transport map.",
    )
    parser.add_argument(
        "--embedding-cache",
        type=Path,
        default=None,
        help="Optional NPZ cache for extracted block embeddings. Defaults to <output-dir>/block_embeddings.npz.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed for sampling and baselines.")
    return parser.parse_args()


def load_module(module_path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_rows(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, eps)
    return matrix / safe_norms


def row_cosine(left: np.ndarray, right: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    left_n = np.linalg.norm(left, axis=1)
    right_n = np.linalg.norm(right, axis=1)
    denom = np.maximum(left_n * right_n, eps)
    return np.sum(left * right, axis=1) / denom


def sample_rows(
    matrix: np.ndarray,
    max_samples: int,
    rng: np.random.Generator,
    partner: np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    if len(matrix) <= max_samples:
        if partner is None:
            return matrix
        return matrix, partner
    indices = rng.choice(len(matrix), size=max_samples, replace=False)
    if partner is None:
        return matrix[indices]
    return matrix[indices], partner[indices]


def fit_pca(train_x: np.ndarray, target_dim: int, max_samples: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    pca_source = sample_rows(train_x, max_samples=max_samples, rng=rng)
    if isinstance(pca_source, tuple):
        raise TypeError("Unexpected tuple returned while fitting PCA.")
    mean = pca_source.mean(axis=0, keepdims=True, dtype=np.float32)
    centered = pca_source - mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    dim = max(1, min(target_dim, vt.shape[0]))
    components = vt[:dim].T.astype(np.float32, copy=False)
    explained = ((singular_values[:dim] ** 2) / max(len(pca_source) - 1, 1)).astype(np.float32, copy=False)
    return {"mean": mean, "components": components, "explained": explained}


def transform_pca(x: np.ndarray, pca: dict[str, np.ndarray]) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    return (x32 - pca["mean"]) @ pca["components"]


def inverse_transform_pca(z: np.ndarray, pca: dict[str, np.ndarray]) -> np.ndarray:
    z32 = z.astype(np.float32, copy=False)
    return z32 @ pca["components"].T + pca["mean"]


def fit_affine_ridge(train_x: np.ndarray, train_y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_mean = train_x.mean(axis=0, keepdims=True)
    y_mean = train_y.mean(axis=0, keepdims=True)
    x_centered = train_x - x_mean
    y_centered = train_y - y_mean
    gram = x_centered.T @ x_centered
    weights = np.linalg.solve(gram + alpha * np.eye(gram.shape[0], dtype=train_x.dtype), x_centered.T @ y_centered)
    bias = y_mean - x_mean @ weights
    return weights, bias, x_mean, y_mean


def predict_affine(x: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return x @ weights + bias


def nearest_rotation(weights: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(weights, full_matrices=False)
    candidate = u @ vt
    if np.linalg.det(candidate) < 0:
        u[:, -1] *= -1.0
        candidate = u @ vt
    return candidate.astype(np.float32, copy=False)


def polar_decomposition(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[float]]:
    rotation = nearest_rotation(weights)
    stretch = 0.5 * (rotation.T @ weights + weights.T @ rotation)
    singular_values = np.linalg.svd(stretch, compute_uv=False).astype(np.float32, copy=False)
    return rotation, stretch.astype(np.float32, copy=False), singular_values.tolist()


def score_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    residual = float(np.sum((y_true - y_pred) ** 2))
    baseline = float(np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2))
    if baseline <= 1e-12:
        return 0.0
    return 1.0 - residual / baseline


def mean_directional_cosine(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    predicted_unit = normalize_rows(y_pred)
    actual_unit = normalize_rows(y_true)
    return float(np.mean(row_cosine(predicted_unit, actual_unit)))


def fit_scalar_ar1(train_x: np.ndarray, train_y: np.ndarray) -> tuple[float, float]:
    x_mean = float(np.mean(train_x))
    y_mean = float(np.mean(train_y))
    x_centered = train_x - x_mean
    denom = float(np.dot(x_centered, x_centered))
    slope = float(np.dot(x_centered, train_y - y_mean) / denom) if denom > 1e-12 else 0.0
    intercept = y_mean - slope * x_mean
    return slope, intercept


def predict_scalar_ar1(values: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    return slope * values + intercept


def score_r2_scalar(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    residual = float(np.sum((y_true - y_pred) ** 2))
    baseline = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if baseline <= 1e-12:
        return 0.0
    return 1.0 - residual / baseline


def build_transition_dataset(
    blocks: list[np.ndarray],
    metadata: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    x_prev_rows: list[np.ndarray] = []
    x_next_rows: list[np.ndarray] = []
    u_prev_rows: list[np.ndarray] = []
    u_next_rows: list[np.ndarray] = []
    log_r_prev_rows: list[np.ndarray] = []
    log_r_next_rows: list[np.ndarray] = []
    chapter_ids: list[np.ndarray] = []
    segment_ids: list[np.ndarray] = []
    angles: list[np.ndarray] = []

    for segment_id, (block, meta) in enumerate(zip(blocks, metadata)):
        if len(block) <= 1:
            continue
        x_prev = block[:-1].astype(np.float32, copy=False)
        x_next = block[1:].astype(np.float32, copy=False)
        r_prev = np.linalg.norm(x_prev, axis=1)
        r_next = np.linalg.norm(x_next, axis=1)
        valid = (r_prev > 1e-8) & (r_next > 1e-8)
        if not np.any(valid):
            continue

        x_prev = x_prev[valid]
        x_next = x_next[valid]
        r_prev = r_prev[valid]
        r_next = r_next[valid]
        u_prev = x_prev / r_prev[:, None]
        u_next = x_next / r_next[:, None]

        cosines = np.clip(row_cosine(u_prev, u_next), -1.0, 1.0)

        x_prev_rows.append(x_prev)
        x_next_rows.append(x_next)
        u_prev_rows.append(u_prev.astype(np.float32, copy=False))
        u_next_rows.append(u_next.astype(np.float32, copy=False))
        log_r_prev_rows.append(np.log(r_prev).astype(np.float32, copy=False))
        log_r_next_rows.append(np.log(r_next).astype(np.float32, copy=False))
        chapter_ids.append(np.full(len(u_prev), meta["chapter_index"], dtype=np.int32))
        segment_ids.append(np.full(len(u_prev), segment_id, dtype=np.int32))
        angles.append(np.arccos(cosines).astype(np.float32, copy=False))

    if not u_prev_rows:
        raise ValueError("No valid transition pairs were created from the hidden states.")

    return {
        "x_prev": np.vstack(x_prev_rows).astype(np.float32, copy=False),
        "x_next": np.vstack(x_next_rows).astype(np.float32, copy=False),
        "u_prev": np.vstack(u_prev_rows).astype(np.float32, copy=False),
        "u_next": np.vstack(u_next_rows).astype(np.float32, copy=False),
        "log_r_prev": np.concatenate(log_r_prev_rows).astype(np.float32, copy=False),
        "log_r_next": np.concatenate(log_r_next_rows).astype(np.float32, copy=False),
        "chapter_ids": np.concatenate(chapter_ids),
        "segment_ids": np.concatenate(segment_ids),
        "step_angle": np.concatenate(angles).astype(np.float32, copy=False),
    }


def evaluate_holdouts(
    data: dict[str, np.ndarray],
    chapter_titles: list[str],
    pca_dim: int,
    ridge_alpha: float,
    max_fit_samples: int,
    max_holdouts: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    chapter_ids = data["chapter_ids"]
    unique_chapters = list(dict.fromkeys(chapter_ids.tolist()))
    holdouts = unique_chapters[:max_holdouts]
    results: list[dict[str, Any]] = []

    for chapter_id in holdouts:
        train_mask = chapter_ids != chapter_id
        test_mask = chapter_ids == chapter_id
        if train_mask.sum() < max(20, pca_dim + 5) or test_mask.sum() < 10:
            continue

        pca = fit_pca(data["u_prev"][train_mask], target_dim=pca_dim, max_samples=max_fit_samples, rng=rng)
        train_prev = transform_pca(data["u_prev"][train_mask], pca)
        train_next = transform_pca(data["u_next"][train_mask], pca)
        test_prev = transform_pca(data["u_prev"][test_mask], pca)
        test_next = transform_pca(data["u_next"][test_mask], pca)

        train_prev_fit, train_next_fit = sample_rows(train_prev, max_samples=max_fit_samples, rng=rng, partner=train_next)
        weights, bias, _, _ = fit_affine_ridge(train_prev_fit, train_next_fit, alpha=ridge_alpha)

        test_pred = predict_affine(test_prev, weights, bias)
        actual_shell = data["u_next"][test_mask]
        observed_dir_cos = mean_directional_cosine(actual_shell, inverse_transform_pca(test_pred, pca))
        observed_z_r2 = score_r2(test_next, test_pred)

        identity_dir_cos = float(np.mean(row_cosine(data["u_prev"][test_mask], actual_shell)))
        identity_z_r2 = score_r2(test_next, test_prev)

        shuffled_next = train_next_fit.copy()
        rng.shuffle(shuffled_next, axis=0)
        shuffled_weights, shuffled_bias, _, _ = fit_affine_ridge(train_prev_fit, shuffled_next, alpha=ridge_alpha)
        shuffled_pred = predict_affine(test_prev, shuffled_weights, shuffled_bias)
        shuffled_dir_cos = mean_directional_cosine(actual_shell, inverse_transform_pca(shuffled_pred, pca))
        shuffled_z_r2 = score_r2(test_next, shuffled_pred)

        radial_train_prev = data["log_r_prev"][train_mask]
        radial_train_next = data["log_r_next"][train_mask]
        radial_test_prev = data["log_r_prev"][test_mask]
        radial_test_next = data["log_r_next"][test_mask]
        radial_slope, radial_intercept = fit_scalar_ar1(radial_train_prev, radial_train_next)
        radial_pred = predict_scalar_ar1(radial_test_prev, radial_slope, radial_intercept)
        radial_mean_pred = np.full_like(radial_test_next, fill_value=np.mean(radial_train_next))

        results.append(
            {
                "chapter_index": int(chapter_id),
                "chapter_title": chapter_titles[int(chapter_id)],
                "train_samples": int(train_mask.sum()),
                "test_samples": int(test_mask.sum()),
                "pca_dim": int(train_prev.shape[1]),
                "direction_cosine": float(observed_dir_cos),
                "direction_cosine_identity": float(identity_dir_cos),
                "direction_cosine_shuffled": float(shuffled_dir_cos),
                "z_r2": float(observed_z_r2),
                "z_r2_identity": float(identity_z_r2),
                "z_r2_shuffled": float(shuffled_z_r2),
                "log_radius_r2": float(score_r2_scalar(radial_test_next, radial_pred)),
                "log_radius_r2_mean": float(score_r2_scalar(radial_test_next, radial_mean_pred)),
                "log_radius_slope": float(radial_slope),
                "log_radius_intercept": float(radial_intercept),
            }
        )

    return results


def fit_global_transport(
    data: dict[str, np.ndarray],
    pca_dim: int,
    ridge_alpha: float,
    max_fit_samples: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    pca = fit_pca(data["u_prev"], target_dim=pca_dim, max_samples=max_fit_samples, rng=rng)
    z_prev = transform_pca(data["u_prev"], pca)
    z_next = transform_pca(data["u_next"], pca)
    z_prev_fit, z_next_fit = sample_rows(z_prev, max_samples=max_fit_samples, rng=rng, partner=z_next)
    weights, bias, _, _ = fit_affine_ridge(z_prev_fit, z_next_fit, alpha=ridge_alpha)
    rotation, stretch, stretch_singular_values = polar_decomposition(weights)
    z_pred = predict_affine(z_prev, weights, bias)
    z_rot_only = predict_affine(z_prev, rotation, bias)
    u_pred = normalize_rows(inverse_transform_pca(z_pred, pca))
    u_rot_only = normalize_rows(inverse_transform_pca(z_rot_only, pca))
    residual = z_next - z_pred

    residual_cov = np.cov(residual, rowvar=False)
    if np.ndim(residual_cov) == 0:
        residual_cov = np.array([[float(residual_cov)]], dtype=np.float32)
    residual_eigs = np.linalg.eigvalsh(residual_cov)
    residual_eigs = np.sort(np.maximum(residual_eigs, 0.0))[::-1]

    rotation_eigs = np.linalg.eigvals(rotation.astype(np.float64, copy=False))
    rotation_angles = sorted(
        float(abs(np.angle(value)))
        for value in rotation_eigs
        if abs(np.imag(value)) > 1e-8 and abs(np.angle(value)) > 1e-8
    )

    radial_slope, radial_intercept = fit_scalar_ar1(data["log_r_prev"], data["log_r_next"])
    radial_pred = predict_scalar_ar1(data["log_r_prev"], radial_slope, radial_intercept)

    return {
        "pca": pca,
        "weights": weights.astype(np.float32, copy=False),
        "bias": bias.astype(np.float32, copy=False),
        "rotation": rotation,
        "stretch": stretch,
        "z_prev": z_prev,
        "z_next": z_next,
        "z_pred": z_pred.astype(np.float32, copy=False),
        "residual": residual.astype(np.float32, copy=False),
        "summary": {
            "pca_dim": int(z_prev.shape[1]),
            "direction_cosine": float(np.mean(row_cosine(u_pred, data["u_next"]))),
            "direction_cosine_identity": float(np.mean(row_cosine(data["u_prev"], data["u_next"]))),
            "direction_cosine_rotation_only": float(np.mean(row_cosine(u_rot_only, data["u_next"]))),
            "z_r2": float(score_r2(z_next, z_pred)),
            "residual_trace_ratio": float(np.trace(residual_cov) / max(np.trace(np.cov(z_next, rowvar=False)), 1e-12)),
            "residual_mean_norm": float(np.mean(np.linalg.norm(residual, axis=1))),
            "residual_std_norm": float(np.std(np.linalg.norm(residual, axis=1))),
            "residual_top_eigenvalues": residual_eigs[: min(10, len(residual_eigs))].tolist(),
            "residual_anisotropy": float(residual_eigs[0] / np.mean(residual_eigs)) if len(residual_eigs) else 0.0,
            "stretch_singular_values": stretch_singular_values,
            "rotation_eigen_angles_rad": rotation_angles[: min(10, len(rotation_angles))],
            "log_radius_slope": float(radial_slope),
            "log_radius_intercept": float(radial_intercept),
            "log_radius_r2": float(score_r2_scalar(data["log_r_next"], radial_pred)),
        },
    }


def fit_per_chapter_transport(
    data: dict[str, np.ndarray],
    pca: dict[str, np.ndarray],
    chapter_titles: list[str],
    ridge_alpha: float,
    max_fit_samples: int,
    rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    chapter_ids = data["chapter_ids"]
    unique_chapters = sorted(set(chapter_ids.tolist()))
    chapter_models: list[dict[str, Any]] = []

    for chapter_id in unique_chapters:
        mask = chapter_ids == chapter_id
        if mask.sum() < max(20, pca["components"].shape[1] + 5):
            continue

        chapter_prev = transform_pca(data["u_prev"][mask], pca)
        chapter_next = transform_pca(data["u_next"][mask], pca)
        chapter_prev_fit, chapter_next_fit = sample_rows(
            chapter_prev,
            max_samples=max_fit_samples,
            rng=rng,
            partner=chapter_next,
        )
        weights, bias, _, _ = fit_affine_ridge(chapter_prev_fit, chapter_next_fit, alpha=ridge_alpha)
        rotation, stretch, stretch_singular_values = polar_decomposition(weights)
        chapter_pred = predict_affine(chapter_prev, weights, bias)

        chapter_models.append(
            {
                "chapter_index": int(chapter_id),
                "chapter_title": chapter_titles[int(chapter_id)],
                "samples": int(mask.sum()),
                "direction_cosine": float(
                    mean_directional_cosine(
                        data["u_next"][mask],
                        inverse_transform_pca(chapter_pred, pca),
                    )
                ),
                "z_r2": float(score_r2(chapter_next, chapter_pred)),
                "rotation": rotation,
                "stretch": stretch,
                "stretch_singular_values": stretch_singular_values,
            }
        )

    count = len(chapter_models)
    distance_matrix = np.zeros((count, count), dtype=np.float32)
    for i in range(count):
        for j in range(i + 1, count):
            left = chapter_models[i]["rotation"]
            right = chapter_models[j]["rotation"]
            distance = float(np.linalg.norm(left - right, ord="fro") / np.sqrt(left.shape[0]))
            distance_matrix[i, j] = distance
            distance_matrix[j, i] = distance
    return chapter_models, distance_matrix


def build_cache_paths(cache_path: Path) -> tuple[Path, Path]:
    meta_path = cache_path.with_suffix(cache_path.suffix + ".json")
    return cache_path, meta_path


def save_embedding_cache(cache_path: Path, blocks: list[np.ndarray], metadata: list[dict[str, Any]]) -> None:
    blocks_path, meta_path = build_cache_paths(cache_path)
    blocks_array = np.empty(len(blocks), dtype=object)
    for index, block in enumerate(blocks):
        blocks_array[index] = block.astype(np.float32, copy=False)
    np.savez_compressed(blocks_path, blocks=blocks_array)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_embedding_cache(cache_path: Path) -> tuple[list[np.ndarray], list[dict[str, Any]]] | None:
    blocks_path, meta_path = build_cache_paths(cache_path)
    if not blocks_path.exists() or not meta_path.exists():
        return None
    with np.load(blocks_path, allow_pickle=True) as data:
        blocks = [np.asarray(block, dtype=np.float32) for block in data["blocks"]]
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return blocks, metadata


def save_plots(
    output_dir: Path,
    data: dict[str, np.ndarray],
    holdouts: list[dict[str, Any]],
    global_transport: dict[str, Any],
    chapter_models: list[dict[str, Any]],
    chapter_rotation_distances: np.ndarray,
) -> list[str]:
    if plt is None:
        return []

    created_files: list[str] = []

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(data["step_angle"], bins=40, density=True, color="#1f77b4", alpha=0.85)
    axes[0].set_title("Lag-1 Angular Step PDF")
    axes[0].set_xlabel("angle(u_t, u_{t+1}) [rad]")
    axes[0].set_ylabel("Density")

    axes[1].hist(data["log_r_next"] - data["log_r_prev"], bins=40, density=True, color="#2ca02c", alpha=0.85)
    axes[1].set_title("Log-Radius Increment PDF")
    axes[1].set_xlabel("log ||x_{t+1}|| - log ||x_t||")
    axes[1].set_ylabel("Density")
    fig.tight_layout()
    step_path = output_dir / "step_statistics.png"
    fig.savefig(step_path, dpi=150)
    plt.close(fig)
    created_files.append(step_path.name)

    if holdouts:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        positions = np.arange(len(holdouts))
        labels = [result["chapter_index"] + 1 for result in holdouts]
        width = 0.25
        axes[0].bar(positions - width, [item["direction_cosine"] for item in holdouts], width=width, label="Universal map")
        axes[0].bar(positions, [item["direction_cosine_identity"] for item in holdouts], width=width, label="Identity")
        axes[0].bar(positions + width, [item["direction_cosine_shuffled"] for item in holdouts], width=width, label="Shuffled")
        axes[0].set_xticks(positions)
        axes[0].set_xticklabels(labels)
        axes[0].set_xlabel("Held-out chapter index")
        axes[0].set_ylabel("Mean directional cosine")
        axes[0].set_title("Universal Shell Transport")
        axes[0].legend()

        axes[1].bar(positions - width / 2, [item["log_radius_r2"] for item in holdouts], width=width, label="AR(1) log-radius")
        axes[1].bar(positions + width / 2, [item["log_radius_r2_mean"] for item in holdouts], width=width, label="Mean baseline")
        axes[1].set_xticks(positions)
        axes[1].set_xticklabels(labels)
        axes[1].set_xlabel("Held-out chapter index")
        axes[1].set_ylabel("R^2")
        axes[1].set_title("Radial Extension / Contraction")
        axes[1].legend()
        fig.tight_layout()
        holdout_path = output_dir / "holdout_transport.png"
        fig.savefig(holdout_path, dpi=150)
        plt.close(fig)
        created_files.append(holdout_path.name)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    stretch = global_transport["summary"]["stretch_singular_values"]
    ax.plot(range(1, len(stretch) + 1), stretch, marker="o", linewidth=1.6)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_title("Stretch Spectrum of Global Transport")
    ax.set_xlabel("Mode rank")
    ax.set_ylabel("Singular value")
    fig.tight_layout()
    stretch_path = output_dir / "stretch_spectrum.png"
    fig.savefig(stretch_path, dpi=150)
    plt.close(fig)
    created_files.append(stretch_path.name)

    if len(chapter_models) >= 2:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        image = ax.imshow(chapter_rotation_distances, cmap="viridis")
        ax.set_title("Chapter-to-Chapter Rotation Distance")
        tick_labels = [model["chapter_index"] + 1 for model in chapter_models]
        ax.set_xticks(np.arange(len(tick_labels)))
        ax.set_yticks(np.arange(len(tick_labels)))
        ax.set_xticklabels(tick_labels)
        ax.set_yticklabels(tick_labels)
        ax.set_xlabel("Chapter")
        ax.set_ylabel("Chapter")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        rotation_path = output_dir / "chapter_rotation_distance.png"
        fig.savefig(rotation_path, dpi=150)
        plt.close(fig)
        created_files.append(rotation_path.name)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    residual_norms = np.linalg.norm(global_transport["residual"], axis=1)
    ax.hist(residual_norms, bins=40, density=True, color="#d62728", alpha=0.85)
    ax.set_title("Residual Noise Norm PDF")
    ax.set_xlabel("||eta_t|| in PCA shell coordinates")
    ax.set_ylabel("Density")
    fig.tight_layout()
    residual_path = output_dir / "residual_noise_norms.png"
    fig.savefig(residual_path, dpi=150)
    plt.close(fig)
    created_files.append(residual_path.name)

    return created_files


def write_summary_json(output_dir: Path, summary: dict[str, Any]) -> None:
    output_path = output_dir / "summary.json"
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = (args.embedding_cache or (output_dir / "block_embeddings.npz")).resolve()

    if torch is None:
        raise ImportError("PyTorch is required to run this script.")

    rng = np.random.default_rng(args.seed)

    phase1 = load_module(ROOT_DIR / "6_phase1_analysis.py", "llm_phase1_module_6")
    module_5 = load_module(ROOT_DIR / "5.py", "llm_phase2_module_5")

    device = phase1.resolve_device(args.device)
    book_text = phase1.read_book_text(args.book_path.resolve())
    chapters = phase1.select_chapters(
        phase1.split_into_chapters(book_text),
        phase1.parse_chapter_indices(args.chapter_indices),
    )
    segments = phase1.build_segments(chapters, target_words=args.segment_words, min_words=args.min_segment_words)
    if not segments:
        raise ValueError("No usable text segments were created from the book.")

    cached = load_embedding_cache(cache_path)
    if cached is None:
        predictor = module_5.BatchedVelocityPredictor(
            model_name=args.model_name,
            device=device,
            max_batch_size=args.max_batch_size,
        )
        block_embeddings = predictor.get_embeddings_batched([segment["text"] for segment in segments], show_progress=True)
        save_embedding_cache(cache_path, block_embeddings, segments)
        del predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        block_embeddings, segments = cached

    transition_data = build_transition_dataset(block_embeddings, segments)
    chapter_titles = [chapter["title"] for chapter in chapters]

    holdout_results = evaluate_holdouts(
        data=transition_data,
        chapter_titles=chapter_titles,
        pca_dim=args.pca_dim,
        ridge_alpha=args.ridge_alpha,
        max_fit_samples=args.max_fit_samples,
        max_holdouts=args.max_holdout_chapters,
        rng=rng,
    )
    global_transport = fit_global_transport(
        data=transition_data,
        pca_dim=args.pca_dim,
        ridge_alpha=args.ridge_alpha,
        max_fit_samples=args.max_fit_samples,
        rng=rng,
    )
    chapter_models, chapter_rotation_distances = fit_per_chapter_transport(
        data=transition_data,
        pca=global_transport["pca"],
        chapter_titles=chapter_titles,
        ridge_alpha=args.ridge_alpha,
        max_fit_samples=args.max_fit_samples,
        rng=rng,
    )

    plot_files = save_plots(
        output_dir=output_dir,
        data=transition_data,
        holdouts=holdout_results,
        global_transport=global_transport,
        chapter_models=chapter_models,
        chapter_rotation_distances=chapter_rotation_distances,
    )

    chapter_rotation_summary = [
        {
            "chapter_index": model["chapter_index"],
            "chapter_title": model["chapter_title"],
            "samples": model["samples"],
            "direction_cosine": model["direction_cosine"],
            "z_r2": model["z_r2"],
            "stretch_singular_values": model["stretch_singular_values"],
        }
        for model in chapter_models
    ]

    summary = {
        "book_path": str(args.book_path.resolve()),
        "output_dir": str(output_dir),
        "model_name": args.model_name,
        "device": device,
        "chapter_count": len(chapters),
        "segment_count": len(segments),
        "transition_count": int(len(transition_data["u_prev"])),
        "shell_statistics": {
            "x_norm_mean": float(np.mean(np.linalg.norm(transition_data["x_prev"], axis=1))),
            "x_norm_std": float(np.std(np.linalg.norm(transition_data["x_prev"], axis=1))),
            "step_angle_mean_rad": float(np.mean(transition_data["step_angle"])),
            "step_angle_std_rad": float(np.std(transition_data["step_angle"])),
            "log_radius_increment_mean": float(np.mean(transition_data["log_r_next"] - transition_data["log_r_prev"])),
            "log_radius_increment_std": float(np.std(transition_data["log_r_next"] - transition_data["log_r_prev"])),
        },
        "global_transport": global_transport["summary"],
        "holdout_universal_transport": holdout_results,
        "chapter_transports": chapter_rotation_summary,
        "chapter_rotation_distance_matrix": chapter_rotation_distances.tolist(),
        "cache_files": {
            "embeddings": str(cache_path),
            "metadata": str(build_cache_paths(cache_path)[1]),
        },
        "plot_files": plot_files,
    }
    write_summary_json(output_dir, summary)

    print(
        json.dumps(
            {
                "summary_json": str(output_dir / "summary.json"),
                "plots": plot_files,
                "transitions": summary["transition_count"],
                "chapters": len(chapters),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()