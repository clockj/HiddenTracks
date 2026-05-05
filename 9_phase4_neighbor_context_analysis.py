from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import re
from collections import defaultdict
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
DEFAULT_OUTPUT_DIR = ROOT_DIR / "Results" / "wealth_phase4_neighbor_context"
DEFAULT_MODEL_NAME = "nvidia/llama-nemotron-embed-vl-1b-v2"
WORD_PATTERN = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run phase-4 analysis on contextual cosine between neighboring words while sweeping "
            "previous and latter context lengths."
        )
    )
    parser.add_argument("--book-path", type=Path, default=DEFAULT_BOOK_PATH, help="Markdown book to analyze.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for JSON, CSV, and plots.")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="Local Hugging Face model name.")
    parser.add_argument("--device", default="auto", help="Device to use: auto, cuda, or cpu.")
    parser.add_argument("--max-batch-size", type=int, default=16, help="Batch size for contextual embedding requests.")
    parser.add_argument(
        "--chapter-indices",
        default="",
        help="Comma-separated 1-based chapter indices to analyze, for example '1' or '1,2,3'.",
    )
    parser.add_argument(
        "--left-context-lengths",
        default="0,1,2,4,8,16,32,64,100",
        help="Comma-separated previous-context lengths used in the left-only sweep.",
    )
    parser.add_argument(
        "--fixed-previous-context",
        type=int,
        default=16,
        help="Previous-context length held fixed while sweeping latter-context lengths.",
    )
    parser.add_argument(
        "--right-context-lengths",
        default="0,1,2,4,8,16,32,64,100",
        help="Comma-separated latter-context lengths used in the right-context sweep.",
    )
    parser.add_argument(
        "--lags",
        default="1,2,3,4,5,10",
        help="Comma-separated word lags to analyze. Lag k compares word t with word t+k while keeping the words in between unchanged.",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=512,
        help="Maximum tokens for each contextual request, including special tokens.",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=1500,
        help="Maximum number of neighboring word pairs kept for the sweep after even spacing over the corpus.",
    )
    parser.add_argument(
        "--min-word-chars",
        type=int,
        default=1,
        help="Minimum alphabetic characters required for a token to be included as a word.",
    )
    parser.add_argument(
        "--snippet-chars",
        type=int,
        default=70,
        help="Character radius used for saved pair previews.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed for reproducible subsampling when needed.")
    return parser.parse_args()


def load_module(module_path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def letter_count(surface: str) -> int:
    return sum(1 for char in surface if char.isalpha())


def parse_positive_int_list(raw_value: str, field_name: str) -> list[int]:
    values: list[int] = []
    for piece in raw_value.split(","):
        value = piece.strip()
        if not value:
            continue
        parsed = int(value)
        if parsed < 0:
            raise ValueError(f"{field_name} must contain non-negative integers.")
        values.append(parsed)
    if not values:
        raise ValueError(f"{field_name} must contain at least one integer.")
    return sorted(set(values))


def extract_word_occurrences(text: str, min_word_chars: int) -> list[dict[str, Any]]:
    occurrences: list[dict[str, Any]] = []
    for word_index, match in enumerate(WORD_PATTERN.finditer(text)):
        surface = match.group(0)
        if letter_count(surface) < min_word_chars:
            continue
        occurrences.append(
            {
                "surface": surface,
                "normalized": surface.lower(),
                "start": match.start(),
                "end": match.end(),
                "word_index": word_index,
            }
        )
    return occurrences


def build_snippet(text: str, start: int, end: int, radius: int) -> str:
    snippet = text[max(0, start - radius):min(len(text), end + radius)]
    return re.sub(r"\s+", " ", snippet).strip()


def count_tokens_without_specials(tokenizer: Any, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def context_token_budget(tokenizer: Any) -> int:
    return int(tokenizer.num_special_tokens_to_add(pair=False))


def row_cosine(left: np.ndarray, right: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    left_norm = np.linalg.norm(left, axis=1)
    right_norm = np.linalg.norm(right, axis=1)
    denom = np.maximum(left_norm * right_norm, eps)
    return np.sum(left * right, axis=1) / denom


def choose_evenly_spaced(items: list[dict[str, Any]], max_items: int) -> list[dict[str, Any]]:
    if len(items) <= max_items:
        return list(items)
    selected_positions = np.linspace(0, len(items) - 1, num=max_items, dtype=int)
    unique_positions = sorted(set(int(position) for position in selected_positions))
    return [items[position] for position in unique_positions]


def build_lagged_pairs(
    chapters: list[dict[str, Any]],
    min_word_chars: int,
    snippet_chars: int,
    lags: list[int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    chapter_records: list[dict[str, Any]] = []
    all_pairs: list[dict[str, Any]] = []

    for chapter_index, chapter in enumerate(chapters):
        chapter_text = chapter["text"]
        occurrences = extract_word_occurrences(chapter_text, min_word_chars=min_word_chars)
        chapter_records.append(
            {
                "chapter_index": chapter_index,
                "chapter_title": chapter["title"],
                "text": chapter_text,
                "word_occurrences": occurrences,
            }
        )

        for lag in lags:
            for pair_index in range(len(occurrences) - lag):
                first = occurrences[pair_index]
                second = occurrences[pair_index + lag]
                all_pairs.append(
                    {
                        "pair_id": len(all_pairs),
                        "lag_words": int(lag),
                        "chapter_index": chapter_index,
                        "chapter_title": chapter["title"],
                        "pair_word_index": pair_index,
                        "left_word": first["surface"],
                        "right_word": second["surface"],
                        "first_word_index": pair_index,
                        "second_word_index": pair_index + lag,
                        "intervening_word_count": int(max(lag - 1, 0)),
                        "first_start": first["start"],
                        "first_end": first["end"],
                        "second_start": second["start"],
                        "second_end": second["end"],
                        "snippet": build_snippet(chapter_text, first["start"], second["end"], radius=snippet_chars),
                    }
                )

    return chapter_records, all_pairs


def build_request_for_pair(
    pair: dict[str, Any],
    chapter_record: dict[str, Any],
    tokenizer: Any,
    left_context_words: int,
    right_context_words: int,
    max_context_tokens: int,
) -> dict[str, Any] | None:
    occurrences = chapter_record["word_occurrences"]
    start_word = max(0, int(pair["first_word_index"]) - left_context_words)
    end_word = min(len(occurrences), int(pair["second_word_index"]) + right_context_words + 1)
    context_start = int(occurrences[start_word]["start"])
    context_end = int(occurrences[end_word - 1]["end"])
    context_text = chapter_record["text"][context_start:context_end]
    token_count = count_tokens_without_specials(tokenizer, context_text) + context_token_budget(tokenizer)
    if token_count > max_context_tokens:
        return None

    return {
        "pair_id": int(pair["pair_id"]),
        "lag_words": int(pair["lag_words"]),
        "chapter_index": int(pair["chapter_index"]),
        "chapter_title": pair["chapter_title"],
        "pair_word_index": int(pair["pair_word_index"]),
        "left_word": pair["left_word"],
        "right_word": pair["right_word"],
        "snippet": pair["snippet"],
        "intervening_word_count": int(pair["intervening_word_count"]),
        "requested_left_context_words": int(left_context_words),
        "requested_right_context_words": int(right_context_words),
        "effective_left_context_words": int(pair["first_word_index"] - start_word),
        "effective_right_context_words": int(end_word - pair["second_word_index"] - 1),
        "context_text": context_text,
        "first_target_start": int(pair["first_start"] - context_start),
        "first_target_end": int(pair["first_end"] - context_start),
        "second_target_start": int(pair["second_start"] - context_start),
        "second_target_end": int(pair["second_end"] - context_start),
    }


def embed_neighbor_pair_cosines(
    predictor: Any,
    requests: list[dict[str, Any]],
    max_batch_size: int,
    max_context_tokens: int,
) -> list[float]:
    cosines: list[float] = []
    tokenizer = predictor.tokenizer

    for batch_start in range(0, len(requests), max_batch_size):
        batch = requests[batch_start:batch_start + max_batch_size]
        batch_texts = [item["context_text"] for item in batch]
        encoded = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_context_tokens,
            return_offsets_mapping=True,
        )
        offset_mapping = encoded.pop("offset_mapping")
        input_ids = encoded["input_ids"].cpu().numpy()
        attention_mask = encoded["attention_mask"].cpu().numpy()
        offsets = offset_mapping.cpu().numpy()
        model_inputs = {name: value.to(predictor.device) for name, value in encoded.items()}

        with torch.no_grad():
            outputs = predictor.model(**model_inputs, output_hidden_states=True)

        hidden_states = outputs.hidden_states[-1].float().cpu().numpy()

        for row_index, request in enumerate(batch):
            valid_length = int(attention_mask[row_index].sum())
            row_offsets = offsets[row_index][:valid_length]
            first_indices = [
                token_index
                for token_index, (start, end) in enumerate(row_offsets.tolist())
                if end > start and end > request["first_target_start"] and start < request["first_target_end"]
            ]
            second_indices = [
                token_index
                for token_index, (start, end) in enumerate(row_offsets.tolist())
                if end > start and end > request["second_target_start"] and start < request["second_target_end"]
            ]
            if not first_indices or not second_indices:
                tokens = tokenizer.convert_ids_to_tokens(input_ids[row_index][:valid_length].tolist())
                raise ValueError(
                    "Unable to align neighboring word spans to token offsets. "
                    f"Pair={request['left_word']} {request['right_word']} chapter={request['chapter_index'] + 1} tokens={tokens}"
                )
            first_vector = hidden_states[row_index, np.asarray(first_indices), :].mean(axis=0, keepdims=True)
            second_vector = hidden_states[row_index, np.asarray(second_indices), :].mean(axis=0, keepdims=True)
            cosines.append(float(row_cosine(first_vector, second_vector)[0]))

    return cosines


def write_csv(output_path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(",".join(fieldnames) + "\n")
        for row in rows:
            values: list[str] = []
            for field in fieldnames:
                text = str(row.get(field, ""))
                if any(char in text for char in [",", "\n", '"']):
                    text = '"' + text.replace('"', '""') + '"'
                values.append(text)
            handle.write(",".join(values) + "\n")


def summarize_setting(
    experiment: str,
    lag_words: int,
    sweep_length_words: int,
    left_context_words: int,
    right_context_words: int,
    samples: np.ndarray,
    requested_pair_count: int,
) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "lag_words": int(lag_words),
        "sweep_length_words": int(sweep_length_words),
        "requested_left_context_words": int(left_context_words),
        "requested_right_context_words": int(right_context_words),
        "sample_count": int(len(samples)),
        "requested_pair_count": int(requested_pair_count),
        "coverage_ratio": float(len(samples) / requested_pair_count) if requested_pair_count else None,
        "mean_cosine": float(np.mean(samples)) if len(samples) else None,
        "std_cosine": float(np.std(samples)) if len(samples) else None,
        "min_cosine": float(np.min(samples)) if len(samples) else None,
        "max_cosine": float(np.max(samples)) if len(samples) else None,
    }


def save_experiment_plot(
    output_path: Path,
    experiment_title: str,
    x_label: str,
    lag_words: int,
    setting_rows: list[dict[str, Any]],
    sample_rows: list[dict[str, Any]],
) -> str | None:
    if plt is None or not setting_rows:
        return None

    figure, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    lengths = [int(row["sweep_length_words"]) for row in setting_rows]
    means = [float(row["mean_cosine"]) for row in setting_rows if row["mean_cosine"] is not None]
    stds = [float(row["std_cosine"]) for row in setting_rows if row["std_cosine"] is not None]
    valid_lengths_for_means = [int(row["sweep_length_words"]) for row in setting_rows if row["mean_cosine"] is not None]
    valid_lengths_for_stds = [int(row["sweep_length_words"]) for row in setting_rows if row["std_cosine"] is not None]

    axes[0].plot(valid_lengths_for_means, means, marker="o", color="#1f77b4")
    axes[0].set_title(f"Mean of Lag-{lag_words} Cosine")
    axes[0].set_xlabel(x_label)
    axes[0].set_ylabel("Mean cosine")

    axes[1].plot(valid_lengths_for_stds, stds, marker="o", color="#d62728")
    axes[1].set_title(f"Std of Lag-{lag_words} Cosine")
    axes[1].set_xlabel(x_label)
    axes[1].set_ylabel("Std cosine")

    bins = np.linspace(-4.0, 4.0, 81)
    cmap = plt.cm.viridis(np.linspace(0.1, 0.9, max(len(lengths), 2)))
    for color, row in zip(cmap, setting_rows):
        values = np.asarray(
            [
                sample["cosine"]
                for sample in sample_rows
                if int(sample["sweep_length_words"]) == int(row["sweep_length_words"])
                and int(sample["lag_words"]) == int(lag_words)
            ],
            dtype=np.float64,
        )
        if len(values) == 0:
            continue
        mean_value = float(np.mean(values))
        std_value = float(np.std(values))
        if std_value <= 1e-12:
            continue
        standardized = (values - mean_value) / std_value
        counts, edges = np.histogram(standardized, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        positive = counts > 0.0
        axes[2].plot(
            centers[positive],
            counts[positive],
            color=color,
            linewidth=1.8,
            label=f"{int(row['sweep_length_words'])} words",
        )
    gaussian_x = np.linspace(-4.0, 4.0, 400)
    gaussian_y = np.exp(-0.5 * gaussian_x ** 2) / np.sqrt(2.0 * np.pi)
    axes[2].plot(gaussian_x, gaussian_y, "k--", linewidth=1.8, label="N(0,1)")
    axes[2].set_title(f"Standardized PDF of Lag-{lag_words} Cosine")
    axes[2].set_xlabel(r"$(x-\mu)/\sigma$")
    axes[2].set_ylabel("Density")
    axes[2].set_yscale("log")
    axes[2].set_ylim(bottom=1e-4)
    axes[2].legend(fontsize=8)

    figure.suptitle(experiment_title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path.name


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if torch is None:
        raise ImportError("PyTorch is required to run this script.")

    phase1 = load_module(ROOT_DIR / "6_phase1_analysis.py", "llm_phase4_module_6")
    module_5 = load_module(ROOT_DIR / "5.py", "llm_phase4_module_5")

    left_context_lengths = parse_positive_int_list(args.left_context_lengths, "left_context_lengths")
    right_context_lengths = parse_positive_int_list(args.right_context_lengths, "right_context_lengths")
    lags = parse_positive_int_list(args.lags, "lags")
    device = phase1.resolve_device(args.device)
    book_text = phase1.read_book_text(args.book_path.resolve())
    chapters = phase1.select_chapters(
        phase1.split_into_chapters(book_text),
        phase1.parse_chapter_indices(args.chapter_indices),
    )
    if not chapters:
        raise ValueError("No chapters were found in the requested document.")

    predictor = module_5.BatchedVelocityPredictor(
        model_name=args.model_name,
        device=device,
        max_batch_size=args.max_batch_size,
    )
    tokenizer = predictor.tokenizer

    chapter_records, all_pairs = build_lagged_pairs(
        chapters=chapters,
        min_word_chars=args.min_word_chars,
        snippet_chars=args.snippet_chars,
        lags=lags,
    )
    if not all_pairs:
        raise ValueError("No lagged word pairs were found in the requested chapters.")

    selected_pairs: list[dict[str, Any]] = []
    selected_pair_counts_by_lag: dict[int, int] = {}
    for lag_words in lags:
        lag_pairs = [pair for pair in all_pairs if int(pair["lag_words"]) == int(lag_words)]
        chosen_pairs = choose_evenly_spaced(lag_pairs, max_items=args.max_pairs)
        selected_pairs.extend(chosen_pairs)
        selected_pair_counts_by_lag[int(lag_words)] = len(chosen_pairs)
    chapter_lookup = {record["chapter_index"]: record for record in chapter_records}

    setting_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []

    experiments: list[dict[str, Any]] = []
    for lag_words in lags:
        experiments.extend(
            [
                {
                    "name": "previous_context_only",
                    "lag_words": int(lag_words),
                    "lengths": left_context_lengths,
                    "left_from_length": True,
                    "right_from_length": False,
                    "fixed_left": None,
                    "fixed_right": 0,
                },
                {
                    "name": "fixed_previous_plus_latter_context",
                    "lag_words": int(lag_words),
                    "lengths": right_context_lengths,
                    "left_from_length": False,
                    "right_from_length": True,
                    "fixed_left": int(args.fixed_previous_context),
                    "fixed_right": None,
                },
            ]
        )

    for experiment in experiments:
        for sweep_length in experiment["lengths"]:
            left_context_words = sweep_length if experiment["left_from_length"] else int(experiment["fixed_left"])
            right_context_words = sweep_length if experiment["right_from_length"] else int(experiment["fixed_right"])
            experiment_pairs = [pair for pair in selected_pairs if int(pair["lag_words"]) == int(experiment["lag_words"])]

            requests: list[dict[str, Any]] = []
            skipped_for_budget = 0
            for pair in experiment_pairs:
                chapter_record = chapter_lookup[int(pair["chapter_index"])]
                request = build_request_for_pair(
                    pair=pair,
                    chapter_record=chapter_record,
                    tokenizer=tokenizer,
                    left_context_words=left_context_words,
                    right_context_words=right_context_words,
                    max_context_tokens=args.max_context_tokens,
                )
                if request is None:
                    skipped_for_budget += 1
                    continue
                requests.append(request)

            if not requests:
                raise ValueError(
                    "All requests exceeded the token budget for setting "
                    f"experiment={experiment['name']} left={left_context_words} right={right_context_words}."
                )

            cosines = embed_neighbor_pair_cosines(
                predictor=predictor,
                requests=requests,
                max_batch_size=args.max_batch_size,
                max_context_tokens=args.max_context_tokens,
            )
            samples = np.asarray(cosines, dtype=np.float64)
            setting_rows.append(
                summarize_setting(
                    experiment=experiment["name"],
                    lag_words=int(experiment["lag_words"]),
                    sweep_length_words=sweep_length,
                    left_context_words=left_context_words,
                    right_context_words=right_context_words,
                    samples=samples,
                    requested_pair_count=len(experiment_pairs),
                )
                | {"skipped_for_token_budget": int(skipped_for_budget)}
            )

            for request, cosine in zip(requests, cosines):
                sample_rows.append(
                    {
                        "experiment": experiment["name"],
                        "lag_words": int(request["lag_words"]),
                        "sweep_length_words": int(sweep_length),
                        "requested_left_context_words": int(left_context_words),
                        "requested_right_context_words": int(right_context_words),
                        "effective_left_context_words": int(request["effective_left_context_words"]),
                        "effective_right_context_words": int(request["effective_right_context_words"]),
                        "pair_id": int(request["pair_id"]),
                        "chapter_index": int(request["chapter_index"]),
                        "chapter_title": request["chapter_title"],
                        "pair_word_index": int(request["pair_word_index"]),
                        "intervening_word_count": int(request["intervening_word_count"]),
                        "left_word": request["left_word"],
                        "right_word": request["right_word"],
                        "cosine": float(cosine),
                        "snippet": request["snippet"],
                    }
                )

    del predictor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    stats_csv_path = output_dir / "neighbor_context_setting_stats.csv"
    samples_csv_path = output_dir / "neighbor_context_cosine_samples.csv"
    write_csv(
        stats_csv_path,
        setting_rows,
        fieldnames=[
            "experiment",
            "lag_words",
            "sweep_length_words",
            "requested_left_context_words",
            "requested_right_context_words",
            "sample_count",
            "requested_pair_count",
            "coverage_ratio",
            "skipped_for_token_budget",
            "mean_cosine",
            "std_cosine",
            "min_cosine",
            "max_cosine",
        ],
    )
    write_csv(
        samples_csv_path,
        sample_rows,
        fieldnames=[
            "experiment",
            "lag_words",
            "sweep_length_words",
            "requested_left_context_words",
            "requested_right_context_words",
            "effective_left_context_words",
            "effective_right_context_words",
            "pair_id",
            "chapter_index",
            "chapter_title",
            "pair_word_index",
            "intervening_word_count",
            "left_word",
            "right_word",
            "cosine",
            "snippet",
        ],
    )

    previous_only_rows = sorted(
        [row for row in setting_rows if row["experiment"] == "previous_context_only"],
        key=lambda row: int(row["sweep_length_words"]),
    )
    previous_only_samples = [row for row in sample_rows if row["experiment"] == "previous_context_only"]
    latter_rows = sorted(
        [row for row in setting_rows if row["experiment"] == "fixed_previous_plus_latter_context"],
        key=lambda row: int(row["sweep_length_words"]),
    )
    latter_samples = [row for row in sample_rows if row["experiment"] == "fixed_previous_plus_latter_context"]

    plot_files = [
        file_name
        for file_name in [
            *[
                save_experiment_plot(
                    output_dir / f"previous_context_only_lag_{lag_words}_sweep.png",
                    experiment_title=(
                        f"Lag-{lag_words} Cosine vs Previous Context Length "
                        "(No Latter Context)"
                    ),
                    x_label="Previous context length [words]",
                    lag_words=lag_words,
                    setting_rows=[row for row in previous_only_rows if int(row["lag_words"]) == int(lag_words)],
                    sample_rows=previous_only_samples,
                )
                for lag_words in sorted({int(row["lag_words"]) for row in previous_only_rows})
            ],
            *[
                save_experiment_plot(
                    output_dir / f"fixed_previous_plus_latter_context_lag_{lag_words}_sweep.png",
                    experiment_title=(
                        f"Lag-{lag_words} Cosine vs Latter Context Length "
                        f"(Fixed Previous Context = {int(args.fixed_previous_context)} words)"
                    ),
                    x_label="Latter context length [words]",
                    lag_words=lag_words,
                    setting_rows=[row for row in latter_rows if int(row["lag_words"]) == int(lag_words)],
                    sample_rows=latter_samples,
                )
                for lag_words in sorted({int(row["lag_words"]) for row in latter_rows})
            ],
        ]
        if file_name is not None
    ]

    summary = {
        "book_path": str(args.book_path.resolve()),
        "output_dir": str(output_dir),
        "model_name": args.model_name,
        "device": device,
        "chapter_count": len(chapters),
        "lag_pair_count_total": len(all_pairs),
        "lag_pair_count_selected": len(selected_pairs),
        "pair_counts_by_lag_selected": selected_pair_counts_by_lag,
        "max_context_tokens": int(args.max_context_tokens),
        "lags": lags,
        "left_context_lengths": left_context_lengths,
        "fixed_previous_context": int(args.fixed_previous_context),
        "right_context_lengths": right_context_lengths,
        "previous_context_only": previous_only_rows,
        "fixed_previous_plus_latter_context": latter_rows,
        "setting_stats_csv": str(stats_csv_path),
        "cosine_samples_csv": str(samples_csv_path),
        "plot_files": plot_files,
    }
    phase1.write_summary_json(output_dir, summary)

    print(
        json.dumps(
            {
                "summary_json": str(output_dir / "summary.json"),
                "setting_stats_csv": str(stats_csv_path),
                "cosine_samples_csv": str(samples_csv_path),
                "plots": plot_files,
                "lags": lags,
                "selected_pairs": len(selected_pairs),
                "total_samples": len(sample_rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()