from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import re
from collections import Counter, defaultdict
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
DEFAULT_OUTPUT_DIR = ROOT_DIR / "Results" / "wealth_phase3_context_meaning"
DEFAULT_MODEL_NAME = "nvidia/llama-nemotron-embed-vl-1b-v2"
WORD_PATTERN = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "also", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by",
    "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself",
    "his", "how", "however", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "may",
    "me", "might", "more", "most", "much", "must", "my", "myself", "no", "nor", "not", "now", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own",
    "same", "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself", "yourselves",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run phase-3 context-sensitivity analysis on repeated words in chapter-level hidden states."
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
    parser.add_argument("--min-word-chars", type=int, default=4, help="Minimum alphabetic characters required for a candidate word.")
    parser.add_argument("--min-occurrences", type=int, default=3, help="Minimum repeated occurrences required for a word to be analyzed.")
    parser.add_argument("--max-words", type=int, default=40, help="Maximum number of repeated words to analyze after filtering.")
    parser.add_argument(
        "--max-occurrences-per-word",
        type=int,
        default=12,
        help="Maximum number of occurrences retained per word to keep the run bounded.",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=512,
        help="Maximum tokens for each contextual request, including special tokens.",
    )
    parser.add_argument(
        "--context-window-words",
        type=int,
        default=180,
        help="Fallback total word window when a chapter is longer than the token budget.",
    )
    parser.add_argument(
        "--snippet-chars",
        type=int,
        default=90,
        help="Character radius used for saved occurrence previews.",
    )
    parser.add_argument(
        "--top-plot-words",
        type=int,
        default=15,
        help="Number of words shown in each bar chart.",
    )
    parser.add_argument("--include-stopwords", action="store_true", help="Keep common function words in the analysis.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for occurrence downsampling.")
    return parser.parse_args()


def load_module(module_path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalize_word(surface: str) -> str:
    return surface.lower()


def letter_count(surface: str) -> int:
    return sum(1 for char in surface if char.isalpha())


def extract_word_occurrences(text: str, min_word_chars: int, include_stopwords: bool) -> list[dict[str, Any]]:
    occurrences: list[dict[str, Any]] = []
    for word_index, match in enumerate(WORD_PATTERN.finditer(text)):
        surface = match.group(0)
        normalized = normalize_word(surface)
        if letter_count(surface) < min_word_chars:
            continue
        if not include_stopwords and normalized in STOPWORDS:
            continue
        occurrences.append(
            {
                "surface": surface,
                "normalized": normalized,
                "start": match.start(),
                "end": match.end(),
                "word_index": word_index,
            }
        )
    return occurrences


def build_snippet(text: str, start: int, end: int, radius: int) -> str:
    snippet = text[max(0, start - radius):min(len(text), end + radius)]
    snippet = re.sub(r"\s+", " ", snippet).strip()
    return snippet


def count_tokens_without_specials(tokenizer: Any, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def context_token_budget(tokenizer: Any) -> int:
    return int(tokenizer.num_special_tokens_to_add(pair=False))


def chapter_fits_budget(chapter_text: str, tokenizer: Any, max_context_tokens: int) -> bool:
    return count_tokens_without_specials(tokenizer, chapter_text) + context_token_budget(tokenizer) <= max_context_tokens


def choose_occurrences(occurrences: list[dict[str, Any]], max_occurrences: int) -> list[dict[str, Any]]:
    if len(occurrences) <= max_occurrences:
        return list(occurrences)
    selected_positions = np.linspace(0, len(occurrences) - 1, num=max_occurrences, dtype=int)
    unique_positions = sorted(set(int(position) for position in selected_positions))
    return [occurrences[position] for position in unique_positions]


def choose_window_for_occurrence(
    chapter_text: str,
    chapter_occurrences: list[dict[str, Any]],
    occurrence: dict[str, Any],
    tokenizer: Any,
    max_context_tokens: int,
    context_window_words: int,
) -> dict[str, Any]:
    if chapter_fits_budget(chapter_text, tokenizer, max_context_tokens):
        return {
            "context_text": chapter_text,
            "target_start": occurrence["start"],
            "target_end": occurrence["end"],
            "context_mode": "full_chapter",
            "context_word_count": len(chapter_occurrences),
        }

    center_index = int(occurrence["occurrence_index_in_chapter_words"])
    half_window = max(context_window_words // 2, 1)
    start_word = max(0, center_index - half_window)
    end_word = min(len(chapter_occurrences), center_index + half_window + 1)

    while True:
        context_start = chapter_occurrences[start_word]["start"]
        context_end = chapter_occurrences[end_word - 1]["end"]
        context_text = chapter_text[context_start:context_end]
        token_count = count_tokens_without_specials(tokenizer, context_text) + context_token_budget(tokenizer)
        if token_count <= max_context_tokens:
            return {
                "context_text": context_text,
                "target_start": occurrence["start"] - context_start,
                "target_end": occurrence["end"] - context_start,
                "context_mode": "chapter_window",
                "context_word_count": end_word - start_word,
            }
        if start_word == center_index and end_word == center_index + 1:
            return {
                "context_text": chapter_text[occurrence["start"]:occurrence["end"]],
                "target_start": 0,
                "target_end": occurrence["end"] - occurrence["start"],
                "context_mode": "single_word_fallback",
                "context_word_count": 1,
            }
        left_size = center_index - start_word
        right_size = end_word - center_index - 1
        if left_size >= right_size and start_word < center_index:
            start_word += 1
            continue
        if end_word > center_index + 1:
            end_word -= 1
            continue
        start_word = min(start_word + 1, center_index)


def row_cosine(matrix: np.ndarray, vector: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    left_norm = np.linalg.norm(matrix, axis=1)
    right_norm = max(float(np.linalg.norm(vector)), eps)
    denom = np.maximum(left_norm * right_norm, eps)
    return (matrix @ vector) / denom


def mean_pairwise_cosine(matrix: np.ndarray) -> float | None:
    if len(matrix) < 2:
        return None
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    normalized = matrix / np.maximum(norms, 1e-12)
    gram = normalized @ normalized.T
    upper = gram[np.triu_indices(len(matrix), k=1)]
    if upper.size == 0:
        return None
    return float(np.mean(upper))


def mean_within_chapter_pairwise_cosine(embeddings: np.ndarray, chapter_indices: list[int]) -> tuple[float | None, int]:
    by_chapter: dict[int, list[int]] = defaultdict(list)
    for row_index, chapter_index in enumerate(chapter_indices):
        by_chapter[int(chapter_index)].append(row_index)

    chapter_values: list[float] = []
    pair_count = 0
    for indices in by_chapter.values():
        if len(indices) < 2:
            continue
        chapter_matrix = embeddings[indices]
        score = mean_pairwise_cosine(chapter_matrix)
        if score is None:
            continue
        chapter_values.append(score)
        pair_count += len(indices) * (len(indices) - 1) // 2

    if not chapter_values:
        return None, 0
    return float(np.mean(chapter_values)), pair_count


def embed_isolated_words(predictor: Any, words: list[str]) -> dict[str, np.ndarray]:
    isolated_blocks = predictor.get_embeddings_batched(words, show_progress=False)
    isolated_embeddings: dict[str, np.ndarray] = {}
    for word, block in zip(words, isolated_blocks):
        if len(block) == 0:
            continue
        isolated_embeddings[word] = block.mean(axis=0).astype(np.float32, copy=False)
    return isolated_embeddings


def embed_target_spans_batched(
    predictor: Any,
    requests: list[dict[str, Any]],
    max_batch_size: int,
    max_context_tokens: int,
) -> list[np.ndarray]:
    vectors: list[np.ndarray] = []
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
            overlap_indices = [
                token_index
                for token_index, (start, end) in enumerate(row_offsets.tolist())
                if end > start and end > request["target_start"] and start < request["target_end"]
            ]
            if not overlap_indices:
                tokens = tokenizer.convert_ids_to_tokens(input_ids[row_index][:valid_length].tolist())
                raise ValueError(
                    "Unable to align target word span to token offsets. "
                    f"Word={request['word']} chapter={request['chapter_index'] + 1} tokens={tokens}"
                )
            vector = hidden_states[row_index, np.asarray(overlap_indices), :].mean(axis=0)
            vectors.append(vector.astype(np.float32, copy=False))

    return vectors


def build_requests(
    groups: dict[str, list[dict[str, Any]]],
    chapter_records: list[dict[str, Any]],
    tokenizer: Any,
    min_occurrences: int,
    max_words: int,
    max_occurrences_per_word: int,
    max_context_tokens: int,
    context_window_words: int,
    snippet_chars: int,
) -> tuple[list[str], list[dict[str, Any]], Counter[str]]:
    ranked_words = sorted(
        (
            (word, len(occurrences))
            for word, occurrences in groups.items()
            if len(occurrences) >= min_occurrences
        ),
        key=lambda item: (-item[1], item[0]),
    )
    selected_words = [word for word, _ in ranked_words[:max_words]]

    requests: list[dict[str, Any]] = []
    context_modes: Counter[str] = Counter()

    for word in selected_words:
        chosen_occurrences = choose_occurrences(groups[word], max_occurrences=max_occurrences_per_word)
        for occurrence_index, occurrence in enumerate(chosen_occurrences):
            chapter_record = chapter_records[int(occurrence["chapter_index"])]
            chapter_occurrences = chapter_record["word_occurrences"]
            context = choose_window_for_occurrence(
                chapter_text=chapter_record["text"],
                chapter_occurrences=chapter_occurrences,
                occurrence=occurrence,
                tokenizer=tokenizer,
                max_context_tokens=max_context_tokens,
                context_window_words=context_window_words,
            )
            context_modes.update([context["context_mode"]])
            requests.append(
                {
                    "word": word,
                    "surface": occurrence["surface"],
                    "chapter_index": int(occurrence["chapter_index"]),
                    "chapter_title": occurrence["chapter_title"],
                    "occurrence_rank_for_word": occurrence_index,
                    "occurrence_start": int(occurrence["start"]),
                    "occurrence_end": int(occurrence["end"]),
                    "chapter_word_index": int(occurrence["occurrence_index_in_chapter_words"]),
                    "snippet": build_snippet(chapter_record["text"], occurrence["start"], occurrence["end"], radius=snippet_chars),
                    "context_text": context["context_text"],
                    "target_start": int(context["target_start"]),
                    "target_end": int(context["target_end"]),
                    "context_mode": context["context_mode"],
                    "context_word_count": int(context["context_word_count"]),
                }
            )

    return selected_words, requests, context_modes


def summarize_requests(
    requests: list[dict[str, Any]],
    contextual_vectors: list[np.ndarray],
    isolated_vectors: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    by_word: dict[str, list[dict[str, Any]]] = defaultdict(list)
    occurrence_rows: list[dict[str, Any]] = []

    all_cosines: list[float] = []
    all_delta_norms: list[float] = []

    for request, vector in zip(requests, contextual_vectors):
        isolated = isolated_vectors[request["word"]]
        cosine_to_isolated = float(row_cosine(vector[None, :], isolated)[0])
        delta_norm = float(np.linalg.norm(vector - isolated))
        row = {
            "word": request["word"],
            "surface": request["surface"],
            "chapter_index": int(request["chapter_index"]),
            "chapter_title": request["chapter_title"],
            "chapter_word_index": int(request["chapter_word_index"]),
            "context_mode": request["context_mode"],
            "context_word_count": int(request["context_word_count"]),
            "isolated_cosine": cosine_to_isolated,
            "delta_norm_to_isolated": delta_norm,
            "snippet": request["snippet"],
            "vector": vector,
        }
        occurrence_rows.append(row)
        by_word[request["word"]].append(row)
        all_cosines.append(cosine_to_isolated)
        all_delta_norms.append(delta_norm)

    word_rows: list[dict[str, Any]] = []
    pairwise_scores: list[float] = []
    within_chapter_scores: list[float] = []

    for word, rows in sorted(by_word.items()):
        vectors = np.vstack([row["vector"] for row in rows]).astype(np.float32, copy=False)
        isolated = isolated_vectors[word]
        chapter_indices = [int(row["chapter_index"]) for row in rows]
        isolated_cosines = row_cosine(vectors, isolated)
        pairwise_cosine = mean_pairwise_cosine(vectors)
        within_chapter_cosine, within_chapter_pair_count = mean_within_chapter_pairwise_cosine(vectors, chapter_indices)
        context_mean = vectors.mean(axis=0)
        centroid_cosine = row_cosine(vectors, context_mean)
        top_examples = sorted(rows, key=lambda row: row["isolated_cosine"])[:3]
        chapter_counts = Counter(chapter_indices)

        if pairwise_cosine is not None:
            pairwise_scores.append(pairwise_cosine)
        if within_chapter_cosine is not None:
            within_chapter_scores.append(within_chapter_cosine)

        word_rows.append(
            {
                "word": word,
                "occurrence_count": len(rows),
                "chapter_count": len(chapter_counts),
                "mean_cosine_to_isolated": float(np.mean(isolated_cosines)),
                "std_cosine_to_isolated": float(np.std(isolated_cosines)),
                "min_cosine_to_isolated": float(np.min(isolated_cosines)),
                "max_cosine_to_isolated": float(np.max(isolated_cosines)),
                "mean_delta_norm_to_isolated": float(np.mean([row["delta_norm_to_isolated"] for row in rows])),
                "mean_cosine_to_context_centroid": float(np.mean(centroid_cosine)),
                "pairwise_context_cosine": None if pairwise_cosine is None else float(pairwise_cosine),
                "within_chapter_pairwise_cosine": None if within_chapter_cosine is None else float(within_chapter_cosine),
                "within_chapter_pair_count": int(within_chapter_pair_count),
                "full_chapter_count": int(sum(row["context_mode"] == "full_chapter" for row in rows)),
                "window_count": int(sum(row["context_mode"] == "chapter_window" for row in rows)),
                "single_word_fallback_count": int(sum(row["context_mode"] == "single_word_fallback" for row in rows)),
                "example_snippets": [row["snippet"] for row in top_examples],
            }
        )

    for row in occurrence_rows:
        del row["vector"]

    overall = {
        "occurrence_count": len(occurrence_rows),
        "word_count": len(word_rows),
        "mean_occurrence_cosine_to_isolated": float(np.mean(all_cosines)) if all_cosines else None,
        "median_occurrence_cosine_to_isolated": float(np.median(all_cosines)) if all_cosines else None,
        "mean_occurrence_delta_norm_to_isolated": float(np.mean(all_delta_norms)) if all_delta_norms else None,
        "mean_word_pairwise_context_cosine": float(np.mean(pairwise_scores)) if pairwise_scores else None,
        "mean_word_within_chapter_pairwise_cosine": float(np.mean(within_chapter_scores)) if within_chapter_scores else None,
    }
    return word_rows, occurrence_rows, overall


def write_csv(output_path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(",".join(fieldnames) + "\n")
        for row in rows:
            values: list[str] = []
            for field in fieldnames:
                value = row.get(field, "")
                if isinstance(value, list):
                    value = " | ".join(str(item) for item in value)
                text = str(value)
                if any(char in text for char in [",", "\n", '"']):
                    text = '"' + text.replace('"', '""') + '"'
                values.append(text)
            handle.write(",".join(values) + "\n")


def save_plots(output_dir: Path, word_rows: list[dict[str, Any]], occurrence_rows: list[dict[str, Any]], top_plot_words: int) -> list[str]:
    if plt is None:
        return []

    created_files: list[str] = []

    isolated_cosines = np.asarray([row["isolated_cosine"] for row in occurrence_rows], dtype=np.float64)
    if isolated_cosines.size:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.hist(isolated_cosines, bins=24, color="#1f77b4", alpha=0.9)
        ax.set_title("Occurrence Cosine to Isolated Word Embedding")
        ax.set_xlabel("cos(x_context, x_isolated)")
        ax.set_ylabel("Count")
        fig.tight_layout()
        hist_path = output_dir / "isolated_cosine_histogram.png"
        fig.savefig(hist_path, dpi=150)
        plt.close(fig)
        created_files.append(hist_path.name)

    top_drift = sorted(word_rows, key=lambda row: row["mean_cosine_to_isolated"])[:top_plot_words]
    if top_drift:
        fig, ax = plt.subplots(figsize=(10, 0.45 * len(top_drift) + 2.0))
        labels = [row["word"] for row in top_drift]
        values = [1.0 - row["mean_cosine_to_isolated"] for row in top_drift]
        ax.barh(np.arange(len(labels)), values, color="#d62728")
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel("1 - mean cos(x_context, x_isolated)")
        ax.set_title("Most Context-Sensitive Repeated Words")
        fig.tight_layout()
        drift_path = output_dir / "top_context_sensitive_words.png"
        fig.savefig(drift_path, dpi=150)
        plt.close(fig)
        created_files.append(drift_path.name)

    within_chapter = [row for row in word_rows if row["within_chapter_pairwise_cosine"] is not None]
    within_chapter = sorted(within_chapter, key=lambda row: row["within_chapter_pairwise_cosine"])[:top_plot_words]
    if within_chapter:
        fig, ax = plt.subplots(figsize=(10, 0.45 * len(within_chapter) + 2.0))
        labels = [row["word"] for row in within_chapter]
        values = [1.0 - float(row["within_chapter_pairwise_cosine"]) for row in within_chapter]
        ax.barh(np.arange(len(labels)), values, color="#2ca02c")
        ax.set_yticks(np.arange(len(labels)))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel("1 - mean within-chapter pairwise cosine")
        ax.set_title("Same-Word Variation Within a Chapter")
        fig.tight_layout()
        chapter_path = output_dir / "within_chapter_variation.png"
        fig.savefig(chapter_path, dpi=150)
        plt.close(fig)
        created_files.append(chapter_path.name)

    scatter_rows = [row for row in word_rows if row["pairwise_context_cosine"] is not None]
    if scatter_rows:
        fig, ax = plt.subplots(figsize=(7, 5))
        x_values = [row["mean_cosine_to_isolated"] for row in scatter_rows]
        y_values = [float(row["pairwise_context_cosine"]) for row in scatter_rows]
        ax.scatter(x_values, y_values, color="#9467bd", alpha=0.8)
        ax.set_xlabel("mean cos(x_context, x_isolated)")
        ax.set_ylabel("mean pairwise cos among contexts")
        ax.set_title("Word-Level Context Drift vs Context Stability")
        annotate_rows = sorted(scatter_rows, key=lambda row: row["mean_cosine_to_isolated"])[: min(8, len(scatter_rows))]
        for row in annotate_rows:
            ax.annotate(row["word"], (row["mean_cosine_to_isolated"], float(row["pairwise_context_cosine"])), fontsize=8)
        fig.tight_layout()
        scatter_path = output_dir / "context_drift_scatter.png"
        fig.savefig(scatter_path, dpi=150)
        plt.close(fig)
        created_files.append(scatter_path.name)

    return created_files


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if torch is None:
        raise ImportError("PyTorch is required to run this script.")

    phase1 = load_module(ROOT_DIR / "6_phase1_analysis.py", "llm_phase3_module_6")
    module_5 = load_module(ROOT_DIR / "5.py", "llm_phase3_module_5")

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
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    chapter_records: list[dict[str, Any]] = []
    for chapter_index, chapter in enumerate(chapters):
        chapter_text = chapter["text"]
        chapter_occurrences = extract_word_occurrences(
            chapter_text,
            min_word_chars=args.min_word_chars,
            include_stopwords=args.include_stopwords,
        )
        for occurrence_index, occurrence in enumerate(chapter_occurrences):
            occurrence["occurrence_index_in_chapter_words"] = occurrence_index
            occurrence["chapter_index"] = chapter_index
            occurrence["chapter_title"] = chapter["title"]
            groups[occurrence["normalized"]].append(occurrence)
        chapter_records.append(
            {
                "chapter_index": chapter_index,
                "chapter_title": chapter["title"],
                "text": chapter_text,
                "word_occurrences": chapter_occurrences,
                "full_chapter_token_count": count_tokens_without_specials(tokenizer, chapter_text) + context_token_budget(tokenizer),
            }
        )

    selected_words, requests, context_modes = build_requests(
        groups=groups,
        chapter_records=chapter_records,
        tokenizer=tokenizer,
        min_occurrences=args.min_occurrences,
        max_words=args.max_words,
        max_occurrences_per_word=args.max_occurrences_per_word,
        max_context_tokens=args.max_context_tokens,
        context_window_words=args.context_window_words,
        snippet_chars=args.snippet_chars,
    )
    if not requests:
        raise ValueError("No repeated words satisfied the current filters. Try lowering --min-occurrences or --min-word-chars.")

    contextual_vectors = embed_target_spans_batched(
        predictor=predictor,
        requests=requests,
        max_batch_size=args.max_batch_size,
        max_context_tokens=args.max_context_tokens,
    )
    isolated_vectors = embed_isolated_words(predictor, selected_words)

    missing_isolated = [word for word in selected_words if word not in isolated_vectors]
    if missing_isolated:
        raise ValueError(f"Failed to compute isolated embeddings for: {missing_isolated}")

    word_rows, occurrence_rows, overall = summarize_requests(
        requests=requests,
        contextual_vectors=contextual_vectors,
        isolated_vectors=isolated_vectors,
    )

    del predictor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    word_csv_path = output_dir / "word_context_stats.csv"
    occurrence_csv_path = output_dir / "occurrence_context_samples.csv"
    write_csv(
        word_csv_path,
        word_rows,
        fieldnames=[
            "word",
            "occurrence_count",
            "chapter_count",
            "mean_cosine_to_isolated",
            "std_cosine_to_isolated",
            "min_cosine_to_isolated",
            "max_cosine_to_isolated",
            "mean_delta_norm_to_isolated",
            "mean_cosine_to_context_centroid",
            "pairwise_context_cosine",
            "within_chapter_pairwise_cosine",
            "within_chapter_pair_count",
            "full_chapter_count",
            "window_count",
            "single_word_fallback_count",
            "example_snippets",
        ],
    )
    write_csv(
        occurrence_csv_path,
        occurrence_rows,
        fieldnames=[
            "word",
            "surface",
            "chapter_index",
            "chapter_title",
            "chapter_word_index",
            "context_mode",
            "context_word_count",
            "isolated_cosine",
            "delta_norm_to_isolated",
            "snippet",
        ],
    )

    plot_files = save_plots(
        output_dir=output_dir,
        word_rows=word_rows,
        occurrence_rows=occurrence_rows,
        top_plot_words=args.top_plot_words,
    )

    summary = {
        "book_path": str(args.book_path.resolve()),
        "output_dir": str(output_dir),
        "model_name": args.model_name,
        "device": device,
        "chapter_count": len(chapters),
        "selected_word_count": len(selected_words),
        "context_request_count": len(requests),
        "max_context_tokens": int(args.max_context_tokens),
        "context_window_words": int(args.context_window_words),
        "context_modes": dict(context_modes),
        "overall": overall,
        "top_context_sensitive_words": sorted(word_rows, key=lambda row: row["mean_cosine_to_isolated"])[:10],
        "top_within_chapter_variation": [
            row
            for row in sorted(
                [item for item in word_rows if item["within_chapter_pairwise_cosine"] is not None],
                key=lambda item: float(item["within_chapter_pairwise_cosine"]),
            )[:10]
        ],
        "word_stats_csv": str(word_csv_path),
        "occurrence_samples_csv": str(occurrence_csv_path),
        "plot_files": plot_files,
    }
    phase1.write_summary_json(output_dir, summary)

    print(
        json.dumps(
            {
                "summary_json": str(output_dir / "summary.json"),
                "word_stats_csv": str(word_csv_path),
                "occurrence_samples_csv": str(occurrence_csv_path),
                "plots": plot_files,
                "words": len(selected_words),
                "occurrences": len(requests),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()