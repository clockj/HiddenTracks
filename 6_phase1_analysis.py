from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import re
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
DEFAULT_OUTPUT_DIR = ROOT_DIR / "Results" / "wealth_phase1"
DEFAULT_MODEL_NAME = "nvidia/llama-nemotron-embed-vl-1b-v2"
CHAPTER_PATTERN = re.compile(r"^\s*##\s+CHAPTER\b.*$", flags=re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run phase-1 hidden-state analysis on Wealth of Nations using the local embedding model."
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
    parser.add_argument("--max-lag", type=int, default=12, help="Maximum lag for cosine autocorrelation curves.")
    parser.add_argument("--max-pca-samples", type=int, default=8000, help="Maximum number of states used for covariance and PCA analysis.")
    parser.add_argument("--pca-dim", type=int, default=32, help="Target PCA dimension for ridge prediction.")
    parser.add_argument("--ridge-alpha", type=float, default=1.0, help="Ridge regularization strength.")
    parser.add_argument("--max-holdout-chapters", type=int, default=8, help="Maximum number of chapter holdouts to evaluate.")
    parser.add_argument("--run-stability-checks", action="store_true", help="Run the context-extension stability checks from 5_check.py.")
    parser.add_argument("--stability-samples", type=int, default=8, help="Number of real book snippets to test in stability mode.")
    parser.add_argument(
        "--stability-lengths",
        default="12,24,48,96",
        help="Comma-separated base sentence lengths in words used for stability probes.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed for sampling and controls.")
    return parser.parse_args()


def load_module(module_path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def read_book_text(book_path: Path) -> str:
    return book_path.read_text(encoding="utf-8")


def parse_chapter_indices(raw_value: str) -> list[int]:
    if not raw_value.strip():
        return []
    selected: list[int] = []
    for piece in raw_value.split(","):
        value = piece.strip()
        if not value:
            continue
        chapter_index = int(value)
        if chapter_index <= 0:
            raise ValueError("Chapter indices must be 1-based positive integers.")
        selected.append(chapter_index - 1)
    return selected


def parse_positive_int_list(raw_value: str, field_name: str) -> list[int]:
    values: list[int] = []
    for piece in raw_value.split(","):
        value = piece.strip()
        if not value:
            continue
        parsed = int(value)
        if parsed <= 0:
            raise ValueError(f"{field_name} must contain positive integers.")
        values.append(parsed)
    if not values:
        raise ValueError(f"{field_name} must contain at least one positive integer.")
    return values


def split_into_chapters(text: str) -> list[dict[str, Any]]:
    lines = text.splitlines()
    chapters: list[dict[str, Any]] = []
    current_title: str | None = None
    current_lines: list[str] = []

    for line in lines:
        if CHAPTER_PATTERN.match(line.strip()):
            if current_title and current_lines:
                chapters.append({"title": current_title, "text": "\n".join(current_lines).strip()})
            current_title = line.strip().lstrip("#").strip()
            current_lines = []
            continue
        if current_title is not None:
            current_lines.append(line)

    if current_title and current_lines:
        chapters.append({"title": current_title, "text": "\n".join(current_lines).strip()})

    if chapters:
        return chapters

    fallback_text = text.strip()
    return [{"title": "Full Text", "text": fallback_text}] if fallback_text else []


def select_chapters(chapters: list[dict[str, Any]], chapter_indices: list[int]) -> list[dict[str, Any]]:
    if not chapter_indices:
        return chapters
    selected: list[dict[str, Any]] = []
    for chapter_index in chapter_indices:
        if chapter_index < 0 or chapter_index >= len(chapters):
            raise ValueError(f"Requested chapter index {chapter_index + 1} but only {len(chapters)} chapters were found.")
        selected.append(chapters[chapter_index])
    return selected


def segment_chapter_text(chapter_text: str, target_words: int, min_words: int) -> list[str]:
    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n+", chapter_text) if paragraph.strip()]
    segments: list[str] = []
    buffer: list[str] = []
    buffer_words = 0

    for paragraph in paragraphs:
        paragraph_words = len(paragraph.split())
        if paragraph_words == 0:
            continue
        if buffer and buffer_words + paragraph_words > target_words:
            segment = "\n\n".join(buffer).strip()
            if len(segment.split()) >= min_words:
                segments.append(segment)
            buffer = [paragraph]
            buffer_words = paragraph_words
            continue
        buffer.append(paragraph)
        buffer_words += paragraph_words

    if buffer:
        segment = "\n\n".join(buffer).strip()
        if len(segment.split()) >= min_words:
            segments.append(segment)

    if not segments and chapter_text.strip():
        words = chapter_text.split()
        if len(words) >= min_words:
            segments.append(" ".join(words[:target_words]))

    return segments


def build_segments(chapters: list[dict[str, Any]], target_words: int, min_words: int) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for chapter_index, chapter in enumerate(chapters):
        chapter_segments = segment_chapter_text(chapter["text"], target_words=target_words, min_words=min_words)
        for segment_index, segment_text in enumerate(chapter_segments):
            segments.append(
                {
                    "chapter_index": chapter_index,
                    "chapter_title": chapter["title"],
                    "segment_index": segment_index,
                    "text": segment_text,
                    "word_count": len(segment_text.split()),
                }
            )
    return segments


def compute_norms(blocks: list[np.ndarray]) -> np.ndarray:
    pieces = [np.linalg.norm(block, axis=1) for block in blocks if len(block) > 0]
    return np.concatenate(pieces) if pieces else np.array([], dtype=np.float64)


def mean_cosine_for_lag(blocks: list[np.ndarray], lag: int) -> float | None:
    numerators: list[np.ndarray] = []
    denominators: list[np.ndarray] = []

    for block in blocks:
        if len(block) <= lag:
            continue
        left = block[:-lag]
        right = block[lag:]
        numerators.append(np.sum(left * right, axis=1))
        denominators.append(np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1))

    if not numerators:
        return None

    num = np.concatenate(numerators)
    den = np.concatenate(denominators)
    valid = den > 1e-12
    if not np.any(valid):
        return None
    return float(np.mean(num[valid] / den[valid]))


def build_lag_curve(blocks: list[np.ndarray], max_lag: int) -> dict[str, list[float | None]]:
    lags = list(range(1, max_lag + 1))
    values = [mean_cosine_for_lag(blocks, lag) for lag in lags]
    return {"lags": lags, "values": values}


def shuffle_block_rows(blocks: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    shuffled: list[np.ndarray] = []
    for block in blocks:
        if len(block) <= 1:
            shuffled.append(block.copy())
            continue
        permutation = rng.permutation(len(block))
        shuffled.append(block[permutation])
    return shuffled


def sample_rows(matrix: np.ndarray, max_samples: int, rng: np.random.Generator) -> np.ndarray:
    if len(matrix) <= max_samples:
        return matrix
    indices = rng.choice(len(matrix), size=max_samples, replace=False)
    return matrix[indices]


def covariance_summary(matrix: np.ndarray, max_samples: int, rng: np.random.Generator) -> dict[str, Any]:
    sample = sample_rows(matrix, max_samples=max_samples, rng=rng)
    centered = sample - sample.mean(axis=0, keepdims=True)
    _, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    eigenvalues = (singular_values ** 2) / max(len(centered) - 1, 1)
    total = float(eigenvalues.sum()) if len(eigenvalues) else 0.0
    cumulative = np.cumsum(eigenvalues) / total if total > 0 else np.array([])
    d_eff_90 = int(np.searchsorted(cumulative, 0.9) + 1) if len(cumulative) else 0
    participation_ratio = float((eigenvalues.sum() ** 2) / np.sum(eigenvalues ** 2)) if np.sum(eigenvalues ** 2) > 0 else 0.0
    explained_top10 = (eigenvalues[:10] / total).tolist() if total > 0 else []
    return {
        "sample_count": int(len(sample)),
        "dimension": int(sample.shape[1]) if sample.ndim == 2 else 0,
        "total_variance": total,
        "d_eff_90": d_eff_90,
        "participation_ratio": participation_ratio,
        "top_eigenvalues": eigenvalues[:25].tolist(),
        "top10_explained_ratio": explained_top10,
    }


def flatten_blocks(blocks: list[np.ndarray], metadata: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_rows: list[np.ndarray] = []
    v_rows: list[np.ndarray] = []
    chapter_ids: list[np.ndarray] = []
    segment_ids: list[np.ndarray] = []

    for segment_id, (block, meta) in enumerate(zip(blocks, metadata)):
        if len(block) <= 1:
            continue
        x_rows.append(block[:-1])
        v_rows.append(np.diff(block, axis=0))
        n_rows = len(block) - 1
        chapter_ids.append(np.full(n_rows, meta["chapter_index"], dtype=np.int32))
        segment_ids.append(np.full(n_rows, segment_id, dtype=np.int32))

    if not x_rows:
        raise ValueError("No segments produced enough tokens to compute velocities.")

    return (
        np.vstack(x_rows).astype(np.float32, copy=False),
        np.vstack(v_rows).astype(np.float32, copy=False),
        np.concatenate(chapter_ids),
        np.concatenate(segment_ids),
    )


def fit_pca(train_x: np.ndarray, target_dim: int, max_samples: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    pca_source = sample_rows(train_x, max_samples=max_samples, rng=rng).astype(np.float32, copy=False)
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


def fit_ridge(train_z: np.ndarray, train_y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    bias = train_y.mean(axis=0, keepdims=True)
    centered_y = train_y - bias
    gram = train_z.T @ train_z
    weights = np.linalg.solve(gram + alpha * np.eye(gram.shape[0], dtype=train_z.dtype), train_z.T @ centered_y)
    return weights, bias


def score_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    residual = float(np.sum((y_true - y_pred) ** 2))
    baseline = float(np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2))
    if baseline <= 1e-12:
        return 0.0
    return 1.0 - residual / baseline


def chapter_holdout_regression(
    x: np.ndarray,
    v: np.ndarray,
    chapter_ids: np.ndarray,
    chapter_titles: list[str],
    pca_dim: int,
    max_pca_samples: int,
    ridge_alpha: float,
    max_holdouts: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    unique_chapters = list(dict.fromkeys(chapter_ids.tolist()))
    holdouts = unique_chapters[:max_holdouts]
    results: list[dict[str, Any]] = []

    for chapter_id in holdouts:
        train_mask = chapter_ids != chapter_id
        test_mask = chapter_ids == chapter_id
        if train_mask.sum() < 10 or test_mask.sum() < 10:
            continue

        pca = fit_pca(x[train_mask], target_dim=pca_dim, max_samples=max_pca_samples, rng=rng)
        train_z = transform_pca(x[train_mask], pca)
        test_z = transform_pca(x[test_mask], pca)

        weights, bias = fit_ridge(train_z, v[train_mask], alpha=ridge_alpha)
        predictions = test_z @ weights + bias
        actual_r2 = score_r2(v[test_mask], predictions)

        shuffled_v = v[train_mask].copy()
        rng.shuffle(shuffled_v, axis=0)
        shuffled_weights, shuffled_bias = fit_ridge(train_z, shuffled_v, alpha=ridge_alpha)
        shuffled_predictions = test_z @ shuffled_weights + shuffled_bias
        shuffled_r2 = score_r2(v[test_mask], shuffled_predictions)

        mean_prediction = np.repeat(v[train_mask].mean(axis=0, keepdims=True), test_mask.sum(), axis=0)
        mean_r2 = score_r2(v[test_mask], mean_prediction)

        results.append(
            {
                "chapter_index": int(chapter_id),
                "chapter_title": chapter_titles[int(chapter_id)],
                "train_samples": int(train_mask.sum()),
                "test_samples": int(test_mask.sum()),
                "pca_fit_samples": int(min(train_mask.sum(), max_pca_samples)),
                "pca_dim": int(train_z.shape[1]),
                "r2": float(actual_r2),
                "shuffled_velocity_r2": float(shuffled_r2),
                "mean_baseline_r2": float(mean_r2),
            }
        )

    return results


def chapter_summaries(blocks: list[np.ndarray], metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, dict[str, Any]] = {}
    for block, meta in zip(blocks, metadata):
        entry = grouped.setdefault(
            meta["chapter_index"],
            {
                "chapter_index": meta["chapter_index"],
                "chapter_title": meta["chapter_title"],
                "segments": 0,
                "token_count": 0,
                "x_norms": [],
                "v_norms": [],
            },
        )
        entry["segments"] += 1
        entry["token_count"] += int(len(block))
        if len(block) > 0:
            entry["x_norms"].append(np.linalg.norm(block, axis=1))
        if len(block) > 1:
            entry["v_norms"].append(np.linalg.norm(np.diff(block, axis=0), axis=1))

    summaries: list[dict[str, Any]] = []
    for chapter_id in sorted(grouped):
        entry = grouped[chapter_id]
        x_norms = np.concatenate(entry["x_norms"]) if entry["x_norms"] else np.array([])
        v_norms = np.concatenate(entry["v_norms"]) if entry["v_norms"] else np.array([])
        summaries.append(
            {
                "chapter_index": int(entry["chapter_index"]),
                "chapter_title": entry["chapter_title"],
                "segments": int(entry["segments"]),
                "token_count": int(entry["token_count"]),
                "x_norm_mean": float(x_norms.mean()) if len(x_norms) else 0.0,
                "x_norm_std": float(x_norms.std()) if len(x_norms) else 0.0,
                "v_norm_mean": float(v_norms.mean()) if len(v_norms) else 0.0,
                "v_norm_std": float(v_norms.std()) if len(v_norms) else 0.0,
            }
        )
    return summaries


def build_per_chapter_plot_data(
    blocks: list[np.ndarray],
    metadata: list[dict[str, Any]],
    max_lag: int,
) -> list[dict[str, Any]]:
    grouped: dict[int, dict[str, Any]] = {}
    for block, meta in zip(blocks, metadata):
        entry = grouped.setdefault(
            meta["chapter_index"],
            {
                "chapter_index": int(meta["chapter_index"]),
                "chapter_title": meta["chapter_title"],
                "blocks": [],
            },
        )
        entry["blocks"].append(block)

    chapter_data: list[dict[str, Any]] = []
    for chapter_index in sorted(grouped):
        entry = grouped[chapter_index]
        chapter_blocks = entry["blocks"]
        velocity_blocks = [np.diff(block, axis=0) for block in chapter_blocks if len(block) > 1]
        x_lag_cosine_samples = build_lag_cosine_sample_map(chapter_blocks, max_lag=max_lag)
        chapter_data.append(
            {
                "chapter_index": entry["chapter_index"],
                "chapter_title": entry["chapter_title"],
                "x_norms": compute_norms(chapter_blocks),
                "v_norms": compute_norms(velocity_blocks),
                "x_curve": build_lag_curve(chapter_blocks, max_lag=max_lag),
                "v_curve": build_lag_curve(velocity_blocks, max_lag=max_lag),
                "x_lag_cosine_samples": x_lag_cosine_samples,
                "x_lag_cosine_std": {
                    lag: float(np.std(samples)) if len(samples) > 0 else 0.0
                    for lag, samples in x_lag_cosine_samples.items()
                },
            }
        )

    return chapter_data


def build_stability_cases(segments: list[dict[str, Any]], sample_count: int) -> list[tuple[str, str]]:
    return build_stability_cases_with_lengths(segments, sample_count=sample_count, lengths=[24])


def build_stability_cases_with_lengths(
    segments: list[dict[str, Any]],
    sample_count: int,
    lengths: list[int],
) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    if sample_count <= 0:
        return cases

    seen: set[tuple[int, int, int]] = set()
    per_length_target = max(1, int(np.ceil(sample_count / max(len(lengths), 1))))

    for base_length in lengths:
        length_count = 0
        for segment_idx, segment in enumerate(segments):
            words = segment["text"].split()
            if len(words) <= base_length:
                continue

            candidate_starts = [0]
            if len(words) > base_length + 1:
                candidate_starts.append(max(0, (len(words) - (base_length + 1)) // 2))
            if len(words) > 2 * (base_length + 1):
                candidate_starts.append(len(words) - (base_length + 1))

            for start in candidate_starts:
                if start + base_length >= len(words):
                    continue
                key = (segment_idx, base_length, start)
                if key in seen:
                    continue

                base_text = " ".join(words[start:start + base_length])
                added_token = " " + words[start + base_length]
                cases.append(
                    {
                        "base_text": base_text,
                        "added_token": added_token,
                        "base_length_words": base_length,
                        "start_word_index": start,
                        "chapter_index": int(segment["chapter_index"]),
                        "chapter_title": segment["chapter_title"],
                        "segment_index": int(segment["segment_index"]),
                    }
                )
                seen.add(key)
                length_count += 1
                if len(cases) >= sample_count or length_count >= per_length_target:
                    break
            if len(cases) >= sample_count or length_count >= per_length_target:
                break
        if len(cases) >= sample_count:
            break

    return cases[:sample_count]


def mean_cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    numerators = np.sum(left * right, axis=1)
    denominators = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    valid = denominators > 1e-12
    if not np.any(valid):
        return 0.0
    return float(np.mean(numerators[valid] / denominators[valid]))


def evaluate_second_order_predictor(blocks: list[np.ndarray]) -> dict[str, Any]:
    x_targets: list[np.ndarray] = []
    x_pred_second: list[np.ndarray] = []
    x_pred_persistence: list[np.ndarray] = []
    v_targets: list[np.ndarray] = []
    v_pred_prev: list[np.ndarray] = []

    for block in blocks:
        if len(block) < 3:
            continue
        x_prev = block[:-2]
        x_curr = block[1:-1]
        x_next = block[2:]
        v_prev = x_curr - x_prev
        v_next = x_next - x_curr

        x_targets.append(x_next)
        x_pred_second.append(x_curr + v_prev)
        x_pred_persistence.append(x_curr)
        v_targets.append(v_next)
        v_pred_prev.append(v_prev)

    if not x_targets:
        return {}

    x_true = np.vstack(x_targets).astype(np.float32, copy=False)
    x_second = np.vstack(x_pred_second).astype(np.float32, copy=False)
    x_persist = np.vstack(x_pred_persistence).astype(np.float32, copy=False)
    v_true = np.vstack(v_targets).astype(np.float32, copy=False)
    v_prev = np.vstack(v_pred_prev).astype(np.float32, copy=False)

    x_second_error = np.linalg.norm(x_true - x_second, axis=1)
    x_persist_error = np.linalg.norm(x_true - x_persist, axis=1)
    v_prev_error = np.linalg.norm(v_true - v_prev, axis=1)
    v_zero = np.zeros_like(v_true)

    return {
        "sample_count": int(len(x_true)),
        "x_next_from_previous_velocity": {
            "mean_cosine_similarity": mean_cosine_similarity(x_true, x_second),
            "mean_absolute_error": float(np.mean(x_second_error)),
            "median_absolute_error": float(np.median(x_second_error)),
            "r2": score_r2(x_true, x_second),
        },
        "x_next_persistence_baseline": {
            "mean_cosine_similarity": mean_cosine_similarity(x_true, x_persist),
            "mean_absolute_error": float(np.mean(x_persist_error)),
            "median_absolute_error": float(np.median(x_persist_error)),
            "r2": score_r2(x_true, x_persist),
        },
        "v_next_equals_v_previous": {
            "mean_cosine_similarity": mean_cosine_similarity(v_true, v_prev),
            "mean_absolute_error": float(np.mean(v_prev_error)),
            "median_absolute_error": float(np.median(v_prev_error)),
            "r2": score_r2(v_true, v_prev),
        },
        "v_next_zero_baseline": {
            "mean_cosine_similarity": 0.0,
            "mean_absolute_error": float(np.mean(np.linalg.norm(v_true, axis=1))),
            "median_absolute_error": float(np.median(np.linalg.norm(v_true, axis=1))),
            "r2": score_r2(v_true, v_zero),
        },
    }


def run_stability_checks(
    module_5_check: Any,
    model_name: str,
    device: str,
    segments: list[dict[str, Any]],
    sample_count: int,
    lengths: list[int],
) -> dict[str, Any]:
    cases = build_stability_cases_with_lengths(segments, sample_count=sample_count, lengths=lengths)
    if not cases:
        return {"cases": [], "aggregate": {}}

    checker = module_5_check.VelocityStabilityChecker(model_name=model_name, device=device)
    case_results: list[dict[str, Any]] = []

    for case in cases:
        result = checker.compare_context_change(case["base_text"], case["added_token"], verbose=False)
        case_results.append(
            {
                "base_text": case["base_text"],
                "added_token": case["added_token"],
                "base_length_words": int(case["base_length_words"]),
                "start_word_index": int(case["start_word_index"]),
                "chapter_index": int(case["chapter_index"]),
                "chapter_title": case["chapter_title"],
                "segment_index": int(case["segment_index"]),
                "x_mean_diff": float(result.get("x_mean_diff", 0.0)),
                "v_mean_diff": float(result.get("v_mean_diff", 0.0)),
                "x_max_diff": float(result.get("x_max_diff", 0.0)),
                "v_max_diff": float(result.get("v_max_diff", 0.0)),
                "mean_x_cosine_similarity": float(np.mean(result.get("x_cosine_similarity", [0.0]))),
                "mean_v_cosine_similarity": float(np.mean(result.get("v_cosine_similarity", [0.0]))),
            }
        )

    by_length: dict[int, list[dict[str, Any]]] = {}
    for case in case_results:
        by_length.setdefault(case["base_length_words"], []).append(case)

    by_length_summary = {
        str(length): {
            "case_count": len(length_cases),
            "mean_x_mean_diff": float(np.mean([item["x_mean_diff"] for item in length_cases])),
            "mean_v_mean_diff": float(np.mean([item["v_mean_diff"] for item in length_cases])),
            "mean_x_cosine_similarity": float(np.mean([item["mean_x_cosine_similarity"] for item in length_cases])),
            "mean_v_cosine_similarity": float(np.mean([item["mean_v_cosine_similarity"] for item in length_cases])),
        }
        for length, length_cases in sorted(by_length.items())
    }

    return {
        "cases": case_results,
        "aggregate": {
            "case_count": len(case_results),
            "mean_x_mean_diff": float(np.mean([case["x_mean_diff"] for case in case_results])),
            "mean_v_mean_diff": float(np.mean([case["v_mean_diff"] for case in case_results])),
            "mean_x_cosine_similarity": float(np.mean([case["mean_x_cosine_similarity"] for case in case_results])),
            "mean_v_cosine_similarity": float(np.mean([case["mean_v_cosine_similarity"] for case in case_results])),
            "by_length": by_length_summary,
        },
    }


def write_summary_json(output_dir: Path, summary: dict[str, Any]) -> None:
    output_path = output_dir / "summary.json"
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def histogram_bin_centers(values: np.ndarray, bins: Any, density: bool) -> tuple[np.ndarray, np.ndarray]:
    if len(values) == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    counts, edges = np.histogram(values, bins=bins, density=density)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, counts


def plot_histogram_line(
    ax: Any,
    values: np.ndarray,
    bins: int,
    color: str | None,
    label: str | None = None,
    density: bool = True,
    linewidth: float = 1.8,
) -> None:
    centers, counts = histogram_bin_centers(values, bins=bins, density=density)
    if len(centers) == 0:
        return
    plot_kwargs: dict[str, Any] = {"linewidth": linewidth}
    if label is not None:
        plot_kwargs["label"] = label
    if color is not None:
        plot_kwargs["color"] = color
    ax.plot(centers, counts, **plot_kwargs)


def cosine_samples_for_lag(blocks: list[np.ndarray], lag: int) -> np.ndarray:
    samples: list[np.ndarray] = []

    for block in blocks:
        if len(block) <= lag:
            continue
        left = block[:-lag]
        right = block[lag:]
        numerators = np.sum(left * right, axis=1)
        denominators = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
        valid = denominators > 1e-12
        if np.any(valid):
            samples.append((numerators[valid] / denominators[valid]).astype(np.float32, copy=False))

    if not samples:
        return np.array([], dtype=np.float32)
    return np.concatenate(samples)


def build_lag_cosine_sample_map(blocks: list[np.ndarray], max_lag: int) -> dict[int, np.ndarray]:
    return {lag: cosine_samples_for_lag(blocks, lag) for lag in range(1, max_lag + 1)}


def plot_lag_curve_loglog(
    ax: Any,
    curve: dict[str, list[float | None]],
    label: str,
    color: str | None,
    use_absolute: bool,
) -> None:
    lags = np.asarray(curve["lags"], dtype=np.float64)
    raw_values = np.array([np.nan if value is None else value for value in curve["values"]], dtype=np.float64)
    values = np.abs(raw_values) if use_absolute else raw_values
    valid = np.isfinite(values) & (lags > 0) & (values > 0)
    if not np.any(valid):
        return
    plot_kwargs: dict[str, Any] = {"marker": "o", "linewidth": 1.6, "label": label}
    if color is not None:
        plot_kwargs["color"] = color
    ax.plot(lags[valid], values[valid], **plot_kwargs)
    ax.set_xscale("log")
    ax.set_yscale("log")


def plot_lag_curve_linear(
    ax: Any,
    curve: dict[str, list[float | None]],
    label: str,
    color: str | None,
) -> None:
    lags = np.asarray(curve["lags"], dtype=np.float64)
    values = np.array([np.nan if value is None else value for value in curve["values"]], dtype=np.float64)
    valid = np.isfinite(values) & (lags > 0)
    if not np.any(valid):
        return
    plot_kwargs: dict[str, Any] = {"marker": "o", "linewidth": 1.6, "label": label}
    if color is not None:
        plot_kwargs["color"] = color
    ax.plot(lags[valid], values[valid], **plot_kwargs)


def add_loglog_abs_inset(
    ax: Any,
    observed_curve: dict[str, list[float | None]],
    shuffled_curve: dict[str, list[float | None]] | None,
    observed_color: str,
    shuffled_color: str | None,
) -> None:
    inset = ax.inset_axes([0.48, 0.25, 0.5, 0.5])
    plot_lag_curve_loglog(inset, observed_curve, label="Obs", color=observed_color, use_absolute=True)
    if shuffled_curve is not None and shuffled_color is not None:
        plot_lag_curve_loglog(inset, shuffled_curve, label="Shuf", color=shuffled_color, use_absolute=True)
    inset.set_title("log-log |cos|", fontsize=8)
    inset.tick_params(axis="both", which="major", labelsize=7)
    inset.grid(True, which="both", alpha=0.2)


def save_plots(
    output_dir: Path,
    x_norms: np.ndarray,
    v_norms: np.ndarray,
    x_curve: dict[str, list[float | None]],
    v_curve: dict[str, list[float | None]],
    shuffled_x_curve: dict[str, list[float | None]],
    shuffled_v_curve: dict[str, list[float | None]],
    covariance: dict[str, Any],
    holdout_results: list[dict[str, Any]],
    per_chapter_plot_data: list[dict[str, Any]],
    recurrence_summary: dict[str, Any],
) -> list[str]:
    if plt is None:
        return []

    created_files: list[str] = []

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    plot_histogram_line(axes[0], x_norms, bins=40, color="#1f77b4", density=True)
    axes[0].set_title("Hidden-State Norm PDF")
    axes[0].set_xlabel("||x||")
    axes[0].set_ylabel("Density")
    plot_histogram_line(axes[1], v_norms, bins=40, color="#d62728", density=True)
    axes[1].set_title("Velocity Norm PDF")
    axes[1].set_xlabel("||v||")
    axes[1].set_ylabel("Density")
    fig.tight_layout()
    hist_path = output_dir / "norm_histograms.png"
    fig.savefig(hist_path, dpi=150)
    plt.close(fig)
    created_files.append(hist_path.name)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    plot_lag_curve_loglog(axes[0], x_curve, label="Observed", color="#1f77b4", use_absolute=False)
    plot_lag_curve_loglog(axes[0], shuffled_x_curve, label="Shuffled token order", color="#6baed6", use_absolute=False)
    axes[0].set_title("Position Lag Cosine (log-log)")
    axes[0].set_xlabel("Lag")
    axes[0].set_ylabel("Mean cosine")
    axes[0].legend()
    plot_lag_curve_linear(axes[1], v_curve, label="Observed", color="#d62728")
    plot_lag_curve_linear(axes[1], shuffled_v_curve, label="Shuffled token order", color="#fcae91")
    axes[1].set_title("Velocity Lag Cosine")
    axes[1].set_xlabel("Lag")
    axes[1].set_ylabel("Mean cosine")
    axes[1].legend()
    add_loglog_abs_inset(axes[1], v_curve, shuffled_v_curve, observed_color="#d62728", shuffled_color="#fcae91")
    fig.tight_layout()
    corr_path = output_dir / "lag_correlations.png"
    fig.savefig(corr_path, dpi=150)
    plt.close(fig)
    created_files.append(corr_path.name)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    eigenvalues = covariance.get("top_eigenvalues", [])
    if eigenvalues:
        ax.plot(range(1, len(eigenvalues) + 1), eigenvalues, marker="o")
        ax.set_yscale("log")
    ax.set_title("Top Covariance Eigenvalues")
    ax.set_xlabel("Component rank")
    ax.set_ylabel("Eigenvalue")
    fig.tight_layout()
    spectrum_path = output_dir / "covariance_spectrum.png"
    fig.savefig(spectrum_path, dpi=150)
    plt.close(fig)
    created_files.append(spectrum_path.name)

    if holdout_results:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        labels = [result["chapter_index"] + 1 for result in holdout_results]
        width = 0.25
        positions = np.arange(len(labels))
        ax.bar(positions - width, [result["r2"] for result in holdout_results], width=width, label="Observed")
        ax.bar(positions, [result["shuffled_velocity_r2"] for result in holdout_results], width=width, label="Shuffled v")
        ax.bar(positions + width, [result["mean_baseline_r2"] for result in holdout_results], width=width, label="Mean baseline")
        ax.set_xticks(positions)
        ax.set_xticklabels(labels)
        ax.set_xlabel("Held-out chapter index")
        ax.set_ylabel("R^2")
        ax.set_title("Low-Dimensional Ridge Prediction")
        ax.legend()
        fig.tight_layout()
        r2_path = output_dir / "holdout_r2.png"
        fig.savefig(r2_path, dpi=150)
        plt.close(fig)
        created_files.append(r2_path.name)

    if recurrence_summary:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        labels = [
            "x_next\n2x_t-x_t-1",
            "x_next\npersist x_t",
            "v_next\nprev v_t",
            "v_next\nzero",
        ]
        values = [
            recurrence_summary["x_next_from_previous_velocity"]["mean_cosine_similarity"],
            recurrence_summary["x_next_persistence_baseline"]["mean_cosine_similarity"],
            recurrence_summary["v_next_equals_v_previous"]["mean_cosine_similarity"],
            recurrence_summary["v_next_zero_baseline"]["mean_cosine_similarity"],
        ]
        ax.bar(np.arange(len(labels)), values, color=["#1f77b4", "#6baed6", "#d62728", "#fcae91"])
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_ylabel("Mean cosine similarity")
        ax.set_title("Second-Order Prediction Baselines")
        fig.tight_layout()
        recurrence_path = output_dir / "recurrence_baselines.png"
        fig.savefig(recurrence_path, dpi=150)
        plt.close(fig)
        created_files.append(recurrence_path.name)

    if per_chapter_plot_data:
        chapter_dir = output_dir / "chapters"
        chapter_dir.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(8.5, 5.0))
        for chapter in per_chapter_plot_data:
            lag_std_items = [(lag, std_value) for lag, std_value in chapter["x_lag_cosine_std"].items() if std_value > 0]
            if not lag_std_items:
                continue
            lags = [item[0] for item in lag_std_items]
            std_values = [item[1] for item in lag_std_items]
            ax.plot(lags, std_values, marker="o", linewidth=1.6, label=f"Ch {chapter['chapter_index'] + 1}")
        ax.set_title("Chapter Comparison: Std of cos(x_t, x_{t+lag})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Lag")
        ax.set_ylabel("Std")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
        fig.tight_layout()
        chapter_std_comparison_path = chapter_dir / "chapter_x_lag_cosine_std_comparison.png"
        fig.savefig(chapter_std_comparison_path, dpi=150)
        plt.close(fig)
        created_files.append(str(Path("chapters") / chapter_std_comparison_path.name))

        max_lag_available = max(
            (max(chapter["x_lag_cosine_samples"].keys(), default=0) for chapter in per_chapter_plot_data),
            default=0,
        )
        if max_lag_available > 0:
            ncols = min(4, max_lag_available)
            nrows = int(np.ceil(max_lag_available / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.2 * nrows), squeeze=False)
            standardized_bins = np.linspace(-6.0, 6.0, 73)
            gaussian_x = np.linspace(-6.0, 6.0, 400)
            gaussian_pdf = np.exp(-0.5 * gaussian_x ** 2) / np.sqrt(2.0 * np.pi)
            for lag in range(1, max_lag_available + 1):
                row = (lag - 1) // ncols
                col = (lag - 1) % ncols
                ax = axes[row][col]
                has_curve = False
                for chapter in per_chapter_plot_data:
                    samples = chapter["x_lag_cosine_samples"].get(lag, np.array([], dtype=np.float32))
                    if len(samples) == 0:
                        continue
                    sample_mean = float(np.mean(samples))
                    sample_std = float(np.std(samples))
                    if sample_std <= 1e-12:
                        continue
                    standardized_samples = (samples - sample_mean) / sample_std
                    centers, counts = histogram_bin_centers(standardized_samples, bins=standardized_bins, density=True)
                    valid = counts > 0
                    if not np.any(valid):
                        continue
                    ax.plot(
                        centers[valid],
                        counts[valid],
                        linewidth=1.2,
                        label=f"Ch {chapter['chapter_index'] + 1}",
                    )
                    has_curve = True
                ax.plot(gaussian_x, gaussian_pdf, color="black", linestyle="--", linewidth=1.2, label="N(0,1)")
                ax.set_title(f"lag {lag}")
                ax.set_xlim(-4, 4)
                ax.set_ylim(1e-4, 1.0)
                ax.set_yscale("log")
                ax.grid(True, alpha=0.2)
                if row == nrows - 1:
                    ax.set_xlabel(r"$(x-\mu)/\sigma$")
                if col == 0:
                    ax.set_ylabel("Density")
                if has_curve:
                    ax.legend(fontsize=7)
            total_axes = nrows * ncols
            for empty_index in range(max_lag_available + 1, total_axes + 1):
                row = (empty_index - 1) // ncols
                col = (empty_index - 1) % ncols
                fig.delaxes(axes[row][col])
            fig.suptitle("Chapter Comparison: PDF of standardized cos(x_t, x_{t+lag})", fontsize=12)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            chapter_pdf_comparison_path = chapter_dir / "chapter_x_lag_cosine_pdf_comparison.png"
            fig.savefig(chapter_pdf_comparison_path, dpi=150)
            plt.close(fig)
            created_files.append(str(Path("chapters") / chapter_pdf_comparison_path.name))

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        for chapter in per_chapter_plot_data:
            label = f"Ch {chapter['chapter_index'] + 1}"
            if len(chapter["x_norms"]):
                plot_histogram_line(axes[0, 0], chapter["x_norms"], bins=35, color=None, label=label, density=True, linewidth=1.4)
            if len(chapter["v_norms"]):
                plot_histogram_line(axes[0, 1], chapter["v_norms"], bins=35, color=None, label=label, density=True, linewidth=1.4)
            plot_lag_curve_loglog(axes[1, 0], chapter["x_curve"], label=label, color=None, use_absolute=False)
            plot_lag_curve_linear(axes[1, 1], chapter["v_curve"], label=label, color=None)

        axes[0, 0].set_title("Chapter Hidden-State Norm PDF")
        axes[0, 0].set_xlabel("||x||")
        axes[0, 0].set_ylabel("Density")
        axes[0, 1].set_title("Chapter Velocity Norm PDF")
        axes[0, 1].set_xlabel("||v||")
        axes[0, 1].set_ylabel("Density")
        axes[1, 0].set_title("Chapter Position Lag Cosine (log-log)")
        axes[1, 0].set_xlabel("Lag")
        axes[1, 0].set_ylabel("Mean cosine")
        axes[1, 1].set_title("Chapter Velocity Lag Cosine")
        axes[1, 1].set_xlabel("Lag")
        axes[1, 1].set_ylabel("Mean cosine")
        for ax in axes.flat:
            ax.legend(fontsize=8)
        inset = axes[1, 1].inset_axes([0.48, 0.25, 0.5, 0.5])
        for chapter in per_chapter_plot_data:
            label = f"Ch {chapter['chapter_index'] + 1}"
            plot_lag_curve_loglog(inset, chapter["v_curve"], label=label, color=None, use_absolute=True)
        inset.set_title("log-log |cos|", fontsize=8)
        inset.tick_params(axis="both", which="major", labelsize=7)
        inset.grid(True, which="both", alpha=0.2)
        fig.tight_layout()
        comparison_path = chapter_dir / "chapter_comparison.png"
        fig.savefig(comparison_path, dpi=150)
        plt.close(fig)
        created_files.append(str(Path("chapters") / comparison_path.name))

        for chapter in per_chapter_plot_data:
            chapter_label = f"chapter_{chapter['chapter_index'] + 1:02d}"

            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
            if len(chapter["x_norms"]):
                plot_histogram_line(axes[0], chapter["x_norms"], bins=35, color="#1f77b4", density=True)
            axes[0].set_title(f"{chapter_label} Hidden-State Norm PDF")
            axes[0].set_xlabel("||x||")
            axes[0].set_ylabel("Density")
            if len(chapter["v_norms"]):
                plot_histogram_line(axes[1], chapter["v_norms"], bins=35, color="#d62728", density=True)
            axes[1].set_title(f"{chapter_label} Velocity Norm PDF")
            axes[1].set_xlabel("||v||")
            axes[1].set_ylabel("Density")
            fig.tight_layout()
            chapter_hist_path = chapter_dir / f"{chapter_label}_norms.png"
            fig.savefig(chapter_hist_path, dpi=150)
            plt.close(fig)
            created_files.append(str(Path("chapters") / chapter_hist_path.name))

            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
            plot_lag_curve_loglog(axes[0], chapter["x_curve"], label="Observed", color="#1f77b4", use_absolute=False)
            axes[0].set_title(f"{chapter_label} Position Lag Cosine (log-log)")
            axes[0].set_xlabel("Lag")
            axes[0].set_ylabel("Mean cosine")
            plot_lag_curve_linear(axes[1], chapter["v_curve"], label="Observed", color="#d62728")
            axes[1].set_title(f"{chapter_label} Velocity Lag Cosine")
            axes[1].set_xlabel("Lag")
            axes[1].set_ylabel("Mean cosine")
            add_loglog_abs_inset(axes[1], chapter["v_curve"], None, observed_color="#d62728", shuffled_color=None)
            fig.tight_layout()
            chapter_curve_path = chapter_dir / f"{chapter_label}_lags.png"
            fig.savefig(chapter_curve_path, dpi=150)
            plt.close(fig)
            created_files.append(str(Path("chapters") / chapter_curve_path.name))

            fig, ax = plt.subplots(figsize=(6, 4))
            standardized_bins = np.linspace(-6.0, 6.0, 73)
            lag_items = [(lag, samples) for lag, samples in chapter["x_lag_cosine_samples"].items() if len(samples) > 0]
            lag_count = len(lag_items)
            for index, (lag, samples) in enumerate(lag_items):
                if len(samples) == 0:
                    continue
                sample_mean = float(np.mean(samples))
                sample_std = float(np.std(samples))
                if sample_std <= 1e-12:
                    continue
                standardized_samples = (samples - sample_mean) / sample_std
                color_value = 0.25 + 0.65 * (index / max(lag_count - 1, 1))
                line_color = plt.cm.Blues(color_value)
                centers, counts = histogram_bin_centers(standardized_samples, bins=standardized_bins, density=True)
                valid = counts > 0
                if not np.any(valid):
                    continue
                ax.plot(
                    centers[valid],
                    counts[valid],
                    color=line_color,
                    label=f"lag {lag}",
                    linewidth=1.2,
                )
            gaussian_x = np.linspace(-6.0, 6.0, 400)
            gaussian_pdf = np.exp(-0.5 * gaussian_x ** 2) / np.sqrt(2.0 * np.pi)
            ax.plot(
                gaussian_x,
                gaussian_pdf,
                color="black",
                linestyle="--",
                linewidth=1.4,
                label="N(0,1)",
            )
            ax.set_xlim(-4,4)
            ax.set_ylim(1e-4, 1.0)
            ax.set_title(f"{chapter_label} PDF of standardized cos(x_t, x_{{t+lag}})")
            ax.set_xlabel(r"$(x-\mu)/\sigma$")
            ax.set_ylabel("Density")
            ax.set_yscale("log")
            ax.legend(fontsize=7, ncol=3)
            ax.grid(True, alpha=0.2)
            fig.tight_layout()
            chapter_cosine_pdf_path = chapter_dir / f"{chapter_label}_x_lag_cosine_pdfs.png"
            fig.savefig(chapter_cosine_pdf_path, dpi=150)
            plt.close(fig)
            created_files.append(str(Path("chapters") / chapter_cosine_pdf_path.name))

            fig, ax = plt.subplots(figsize=(6, 4))
            lag_std_items = [(lag, std_value) for lag, std_value in chapter["x_lag_cosine_std"].items() if std_value > 0]
            if lag_std_items:
                lags = [item[0] for item in lag_std_items]
                std_values = [item[1] for item in lag_std_items]
                ax.plot(lags, std_values, marker="o", color="#1f77b4", linewidth=1.6)
            ax.set_title(f"{chapter_label} Std of cos(x_t, x_{{t+lag}})")
            ax.set_xlabel("Lag")
            ax.set_ylabel("Std")
            ax.grid(True, alpha=0.25)
            fig.tight_layout()
            chapter_cosine_std_path = chapter_dir / f"{chapter_label}_x_lag_cosine_std.png"
            fig.savefig(chapter_cosine_std_path, dpi=150)
            plt.close(fig)
            created_files.append(str(Path("chapters") / chapter_cosine_std_path.name))

    return created_files


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if torch is None:
        raise ImportError("PyTorch is required to run this script.")

    rng = np.random.default_rng(args.seed)
    device = resolve_device(args.device)
    stability_lengths = parse_positive_int_list(args.stability_lengths, field_name="stability-lengths")

    module_5 = load_module(ROOT_DIR / "5.py", "llm_phase1_module_5")
    module_5_check = load_module(ROOT_DIR / "5_check.py", "llm_phase1_module_5_check")

    book_text = read_book_text(args.book_path.resolve())
    chapters = select_chapters(split_into_chapters(book_text), parse_chapter_indices(args.chapter_indices))
    segments = build_segments(chapters, target_words=args.segment_words, min_words=args.min_segment_words)
    if not segments:
        raise ValueError("No usable text segments were created from the book.")

    predictor = module_5.BatchedVelocityPredictor(
        model_name=args.model_name,
        device=device,
        max_batch_size=args.max_batch_size,
    )
    block_embeddings = predictor.get_embeddings_batched([segment["text"] for segment in segments], show_progress=True)

    x_norms = compute_norms(block_embeddings)
    velocity_blocks = [np.diff(block, axis=0) for block in block_embeddings if len(block) > 1]
    v_norms = compute_norms(velocity_blocks)

    if len(x_norms) == 0 or len(v_norms) == 0:
        raise ValueError("The extracted hidden states did not produce enough position or velocity samples.")

    x_curve = build_lag_curve(block_embeddings, max_lag=args.max_lag)
    v_curve = build_lag_curve(velocity_blocks, max_lag=args.max_lag)
    shuffled_position_blocks = shuffle_block_rows(block_embeddings, rng=rng)
    shuffled_velocity_blocks = [np.diff(block, axis=0) for block in shuffled_position_blocks if len(block) > 1]
    shuffled_x_curve = build_lag_curve(shuffled_position_blocks, max_lag=args.max_lag)
    shuffled_v_curve = build_lag_curve(shuffled_velocity_blocks, max_lag=args.max_lag)

    x_rows, v_rows, chapter_ids, _ = flatten_blocks(block_embeddings, segments)
    covariance = covariance_summary(x_rows, max_samples=args.max_pca_samples, rng=rng)
    chapter_titles = [chapter["title"] for chapter in chapters]
    holdout_results = chapter_holdout_regression(
        x=x_rows,
        v=v_rows,
        chapter_ids=chapter_ids,
        chapter_titles=chapter_titles,
        pca_dim=args.pca_dim,
        max_pca_samples=args.max_pca_samples,
        ridge_alpha=args.ridge_alpha,
        max_holdouts=args.max_holdout_chapters,
        rng=rng,
    )
    per_chapter = chapter_summaries(block_embeddings, segments)
    per_chapter_plot_data = build_per_chapter_plot_data(block_embeddings, segments, max_lag=args.max_lag)
    recurrence_summary = evaluate_second_order_predictor(block_embeddings)

    del predictor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    stability_summary: dict[str, Any] | None = None
    if args.run_stability_checks:
        stability_summary = run_stability_checks(
            module_5_check=module_5_check,
            model_name=args.model_name,
            device=device,
            segments=segments,
            sample_count=args.stability_samples,
            lengths=stability_lengths,
        )

    plot_files = save_plots(
        output_dir=output_dir,
        x_norms=x_norms,
        v_norms=v_norms,
        x_curve=x_curve,
        v_curve=v_curve,
        shuffled_x_curve=shuffled_x_curve,
        shuffled_v_curve=shuffled_v_curve,
        covariance=covariance,
        holdout_results=holdout_results,
        per_chapter_plot_data=per_chapter_plot_data,
        recurrence_summary=recurrence_summary,
    )

    summary = {
        "book_path": str(args.book_path.resolve()),
        "output_dir": str(output_dir),
        "model_name": args.model_name,
        "device": device,
        "chapter_count": len(chapters),
        "segment_count": len(segments),
        "token_state_count": int(sum(len(block) for block in block_embeddings)),
        "velocity_count": int(sum(max(len(block) - 1, 0) for block in block_embeddings)),
        "x_norm": {
            "mean": float(x_norms.mean()),
            "std": float(x_norms.std()),
            "min": float(x_norms.min()),
            "max": float(x_norms.max()),
        },
        "v_norm": {
            "mean": float(v_norms.mean()),
            "std": float(v_norms.std()),
            "min": float(v_norms.min()),
            "max": float(v_norms.max()),
        },
        "lag_curves": {
            "x": x_curve,
            "v": v_curve,
            "x_shuffled_token_order": shuffled_x_curve,
            "v_shuffled_token_order": shuffled_v_curve,
        },
        "covariance": covariance,
        "chapter_holdout_ridge": holdout_results,
        "recurrence_baseline": recurrence_summary,
        "chapter_summaries": per_chapter,
        "stability": stability_summary,
        "plot_files": plot_files,
    }
    write_summary_json(output_dir, summary)

    print(json.dumps(
        {
            "summary_json": str((output_dir / "summary.json")),
            "plot_files": plot_files,
            "chapters": len(chapters),
            "segments": len(segments),
            "token_states": summary["token_state_count"],
            "velocities": summary["velocity_count"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()