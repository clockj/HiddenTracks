from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Iterable

import numpy as np
from openai import OpenAI
from openai import NotFoundError

try:
	import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover - optional dependency for plotting only
	plt = None


DEFAULT_MD_PATH = Path(r"D:\ResearchData\AI_agent\database\AI\opus_4.5\1.md")
DEFAULT_TEST6_PATH = Path(r"D:\ResearchData\AI_agent\AI_agent\test_6.py")
OUTPUT_DIR_NAME = "analysis_2604_like"
WORD_PATTERN = re.compile(r"\w+(?:[-']\w+)*|[^\w\s]", re.UNICODE)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description=(
			"Run a 2604.05536-inspired spectral analysis on the # Answer body of a markdown file "
			"using overlapping NVIDIA embedding windows."
		)
	)
	parser.add_argument("--md-path", type=Path, default=DEFAULT_MD_PATH, help="Markdown file containing # Prompt and # Answer sections.")
	parser.add_argument(
		"--config-path",
		type=Path,
		default=DEFAULT_TEST6_PATH,
		help="Path to test_6.py for default embedding model/base_url/api key discovery.",
	)
	parser.add_argument("--window-size", type=int, default=96, help="Number of word tokens per embedding window.")
	parser.add_argument("--stride", type=int, default=24, help="Stride between embedding windows.")
	parser.add_argument("--batch-size", type=int, default=16, help="Batch size for embedding API calls.")
	parser.add_argument("--shuffle-runs", type=int, default=24, help="Number of shuffled-order control runs.")
	parser.add_argument(
		"--fit-band",
		type=float,
		nargs=2,
		metavar=("LOW", "HIGH"),
		default=(0.08, 0.45),
		help="Fraction of max frequency used for log-log slope fitting.",
	)
	return parser.parse_args()


def read_markdown_sections(md_path: Path) -> tuple[str, str, str | None]:
	text = md_path.read_text(encoding="utf-8")
	prompt_match = re.search(r"(?ms)^# Prompt\s*(.*?)^# Answer\s*", text)
	answer_match = re.search(r"(?ms)^# Answer\s*(.*)$", text)

	if not prompt_match or not answer_match:
		raise ValueError(f"Expected '# Prompt' and '# Answer' sections in {md_path}")

	prompt_text = prompt_match.group(1).strip()
	answer_text = answer_match.group(1).strip()

	section_match = re.search(r"section:\s*\[([^\]]+)\]", prompt_text, flags=re.IGNORECASE)
	section_name = section_match.group(1).strip() if section_match else None
	answer_text = strip_section_title(answer_text, section_name)
	return prompt_text, answer_text, section_name


def strip_section_title(answer_text: str, section_name: str | None) -> str:
	if not section_name:
		return answer_text.strip()

	lines = [line for line in answer_text.splitlines()]
	non_empty = [line for line in lines if line.strip()]
	if not non_empty:
		return answer_text.strip()

	first_line = non_empty[0].strip().lstrip("#").strip().rstrip(":")
	if first_line.casefold() != section_name.casefold():
		return answer_text.strip()

	removed = False
	filtered_lines: list[str] = []
	for line in lines:
		if not removed and line.strip() and line.strip().lstrip("#").strip().rstrip(":").casefold() == section_name.casefold():
			removed = True
			continue
		filtered_lines.append(line)
	return "\n".join(filtered_lines).strip()


def extract_settings_from_test6(config_path: Path) -> dict[str, str]:
	if not config_path.exists():
		return {}

	text = config_path.read_text(encoding="utf-8")
	settings: dict[str, str] = {}
	for name in ("embed_model", "embed_api_key", "embed_base_url"):
		match = re.search(rf"^{name}\s*=\s*\"([^\"]+)\"", text, flags=re.MULTILINE)
		if match:
			settings[name] = match.group(1)
	return settings


def resolve_embedding_config(config_path: Path) -> dict[str, str]:
	defaults = extract_settings_from_test6(config_path)
	embed_model = os.getenv("NVIDIA_EMBED_MODEL") or defaults.get("embed_model")
	embed_api_key = os.getenv("NVIDIA_EMBED_API_KEY") or os.getenv("NVIDIA_API_KEY") or defaults.get("embed_api_key")
	embed_base_url = os.getenv("NVIDIA_EMBED_BASE_URL") or defaults.get("embed_base_url") or "https://integrate.api.nvidia.com/v1"

	missing = [name for name, value in {
		"embed_model": embed_model,
		"embed_api_key": embed_api_key,
		"embed_base_url": embed_base_url,
	}.items() if not value]
	if missing:
		raise ValueError(f"Missing embedding config values: {', '.join(missing)}")

	fallback_models = [
		embed_model,
		"nvidia/llama-nemotron-embed-1b-v2",
		"nvidia/nv-embed-v1",
		"nvidia/llama-3.2-nv-embedqa-1b-v2",
		"baai/bge-m3",
	]
	unique_candidates = []
	for candidate in fallback_models:
		if candidate and candidate not in unique_candidates:
			unique_candidates.append(candidate)

	return {
		"embed_model": embed_model,
		"embed_api_key": embed_api_key,
		"embed_base_url": embed_base_url,
		"embed_model_candidates": unique_candidates,
	}


def tokenize_words(text: str) -> list[str]:
	return WORD_PATTERN.findall(text)


def build_windows(tokens: list[str], window_size: int, stride: int) -> list[dict[str, object]]:
	if window_size <= 1:
		raise ValueError("window_size must be greater than 1")
	if stride <= 0:
		raise ValueError("stride must be greater than 0")
	if len(tokens) < window_size:
		raise ValueError(
			f"Not enough tokens ({len(tokens)}) for window_size={window_size}. Reduce --window-size."
		)

	starts = list(range(0, len(tokens) - window_size + 1, stride))
	last_start = len(tokens) - window_size
	if starts[-1] != last_start:
		starts.append(last_start)

	windows: list[dict[str, object]] = []
	for index, start in enumerate(starts):
		end = start + window_size
		window_tokens = tokens[start:end]
		windows.append(
			{
				"index": index,
				"start_token": start,
				"end_token": end,
				"text": " ".join(window_tokens),
			}
		)
	return windows


def batched(items: Iterable[str], batch_size: int) -> Iterable[list[str]]:
	batch: list[str] = []
	for item in items:
		batch.append(item)
		if len(batch) == batch_size:
			yield batch
			batch = []
	if batch:
		yield batch


def try_embed_batch(client: OpenAI, batch: list[str], model_name: str) -> list[list[float]]:
	response = client.embeddings.create(
		input=batch,
		model=model_name,
		encoding_format="float",
		extra_body={"input_type": "passage", "truncate": "NONE"},
	)
	return [item.embedding for item in response.data]


def embed_windows(
	windows: list[dict[str, object]],
	model_candidates: list[str],
	api_key: str,
	base_url: str,
	batch_size: int,
) -> tuple[np.ndarray, str]:
	client = OpenAI(api_key=api_key, base_url=base_url)
	embeddings: list[list[float]] = []
	texts = [str(window["text"]) for window in windows]
	active_model: str | None = None

	if not model_candidates:
		raise ValueError("No embedding model candidates were provided")

	for batch in batched(texts, batch_size):
		if active_model is None:
			last_error: Exception | None = None
			for candidate in model_candidates:
				try:
					batch_embeddings = try_embed_batch(client, batch, candidate)
					embeddings.extend(batch_embeddings)
					active_model = candidate
					break
				except NotFoundError as exc:
					last_error = exc
					continue

			if active_model is None:
				if last_error is not None:
					raise RuntimeError(
						"None of the embedding model candidates accepted embedding requests. "
						f"Tried: {', '.join(model_candidates)}"
					) from last_error
				raise RuntimeError("Unable to initialize an embedding model")
			continue

		batch_embeddings = try_embed_batch(client, batch, active_model)
		embeddings.extend(batch_embeddings)

	return np.asarray(embeddings, dtype=np.float64), active_model


def compute_normalized_spectrum(sequence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	if sequence.shape[0] < 3:
		raise ValueError("Need at least 3 embedding windows to compute a step spectrum")

	steps = np.diff(sequence, axis=0)
	steps = steps - steps.mean(axis=0, keepdims=True)
	fft_values = np.fft.rfft(steps, axis=0)
	power = (np.abs(fft_values) ** 2) / max(steps.shape[0], 1)
	freqs = np.fft.rfftfreq(steps.shape[0], d=1.0)

	positive = freqs > 0
	freqs = freqs[positive]
	spectrum = power[positive].mean(axis=1)
	norm = np.trapezoid(spectrum, freqs / freqs.max()) if np.any(spectrum) else 0.0
	if norm > 0:
		spectrum = spectrum / norm
	return freqs, spectrum


def fit_power_law(freqs: np.ndarray, spectrum: np.ndarray, low_frac: float, high_frac: float) -> dict[str, float | int]:
	if not 0 < low_frac < high_frac < 1:
		raise ValueError("fit band fractions must satisfy 0 < low < high < 1")

	max_freq = float(freqs.max())
	mask = (freqs >= low_frac * max_freq) & (freqs <= high_frac * max_freq) & (spectrum > 0)
	if mask.sum() < 3:
		raise ValueError("Not enough frequency bins inside fit band to estimate a slope")

	x = np.log10(freqs[mask])
	y = np.log10(spectrum[mask])
	slope, intercept = np.polyfit(x, y, 1)
	fitted = slope * x + intercept
	ss_res = float(np.sum((y - fitted) ** 2))
	ss_tot = float(np.sum((y - y.mean()) ** 2))
	r_squared = 1.0 - ss_res / ss_tot if ss_tot else 1.0
	return {
		"slope": float(slope),
		"intercept": float(intercept),
		"r_squared": float(r_squared),
		"points": int(mask.sum()),
		"low_frequency": float(freqs[mask][0]),
		"high_frequency": float(freqs[mask][-1]),
	}


def compute_shuffle_control(embeddings: np.ndarray, shuffle_runs: int) -> tuple[np.ndarray, np.ndarray]:
	rng = np.random.default_rng(42)
	control_spectra: list[np.ndarray] = []
	freqs: np.ndarray | None = None

	for _ in range(shuffle_runs):
		shuffled = embeddings[rng.permutation(len(embeddings))]
		freqs, spectrum = compute_normalized_spectrum(shuffled)
		control_spectra.append(spectrum)

	return freqs, np.mean(np.vstack(control_spectra), axis=0)


def save_outputs(
	md_path: Path,
	answer_text: str,
	section_name: str | None,
	windows: list[dict[str, object]],
	freqs: np.ndarray,
	spectrum: np.ndarray,
	shuffle_freqs: np.ndarray,
	shuffle_spectrum: np.ndarray,
	fit_result: dict[str, float | int],
	config: dict[str, str],
) -> Path:
	output_dir = md_path.parent / OUTPUT_DIR_NAME
	output_dir.mkdir(parents=True, exist_ok=True)

	stem = md_path.stem
	json_path = output_dir / f"{stem}_spectrum.json"
	csv_path = output_dir / f"{stem}_spectrum.csv"
	summary_path = output_dir / f"{stem}_summary.txt"

	summary = {
		"input_markdown": str(md_path),
		"section_name_removed_from_answer": section_name,
		"answer_word_token_count": len(tokenize_words(answer_text)),
		"window_count": len(windows),
		"window_size": int(windows[0]["end_token"]) - int(windows[0]["start_token"]),
		"stride": int(windows[1]["start_token"]) - int(windows[0]["start_token"]) if len(windows) > 1 else None,
		"embedding_model_requested": config["embed_model"],
		"embedding_model_used": config["active_embed_model"],
		"power_law_fit": fit_result,
		"note": (
			"This is an adaptation of arXiv:2604.05536 for API-accessible sequence embeddings: "
			"it uses overlapping answer-text windows rather than per-token hidden states."
		),
	}
	json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

	csv_lines = ["frequency,original_spectrum,shuffle_spectrum"]
	for frequency, original_value, shuffle_value in zip(freqs, spectrum, shuffle_spectrum):
		csv_lines.append(f"{frequency:.10f},{original_value:.10e},{shuffle_value:.10e}")
	csv_path.write_text("\n".join(csv_lines), encoding="utf-8")

	summary_lines = [
		f"Input markdown: {md_path}",
		f"Section title removed from answer if present: {section_name or 'None'}",
		f"Answer word tokens: {len(tokenize_words(answer_text))}",
		f"Embedding windows: {len(windows)}",
		f"Embedding model requested: {config['embed_model']}",
		f"Embedding model used: {config['active_embed_model']}",
		f"Fitted log-log slope: {fit_result['slope']:.4f}",
		f"|slope| vs 5/3: {abs(abs(fit_result['slope']) - (5.0 / 3.0)):.4f}",
		f"Fit R^2: {fit_result['r_squared']:.4f}",
		"Interpretation: if the original spectrum stays above the shuffled control in the mid-band and the fitted slope magnitude is near 1.67, the answer exhibits a turbulence-like multiscale ordering signal under this embedding-window approximation.",
	]
	summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

	if plt is not None:
		fig, ax = plt.subplots(figsize=(8, 5))
		ax.loglog(freqs, spectrum, label="Original answer", linewidth=2)
		ax.loglog(shuffle_freqs, shuffle_spectrum, label="Shuffled control", linewidth=1.5, linestyle="--")

		ref_freqs = freqs
		anchor_x = ref_freqs[0]
		anchor_y = spectrum[0]
		reference = anchor_y * (ref_freqs / anchor_x) ** (5.0 / 3.0)
		ax.loglog(ref_freqs, reference, color="gray", linestyle=":", label="Reference slope 5/3")

		ax.set_title("2604.05536-like spectrum on answer embeddings")
		ax.set_xlabel("Normalized frequency")
		ax.set_ylabel("Normalized power spectrum")
		ax.legend()
		ax.grid(True, which="both", alpha=0.25)
		fig.tight_layout()
		fig.savefig(output_dir / f"{stem}_spectrum.png", dpi=200)
		plt.close(fig)

	return output_dir


def main() -> None:
	args = parse_args()
	_, answer_text, section_name = read_markdown_sections(args.md_path)
	embed_config = resolve_embedding_config(args.config_path)

	tokens = tokenize_words(answer_text)
	windows = build_windows(tokens, window_size=args.window_size, stride=args.stride)
	embeddings, active_model = embed_windows(
		windows,
		model_candidates=embed_config["embed_model_candidates"],
		api_key=embed_config["embed_api_key"],
		base_url=embed_config["embed_base_url"],
		batch_size=args.batch_size,
	)

	freqs, spectrum = compute_normalized_spectrum(embeddings)
	shuffle_freqs, shuffle_spectrum = compute_shuffle_control(embeddings, args.shuffle_runs)
	fit_result = fit_power_law(freqs, spectrum, low_frac=args.fit_band[0], high_frac=args.fit_band[1])
	output_dir = save_outputs(
		md_path=args.md_path,
		answer_text=answer_text,
		section_name=section_name,
		windows=windows,
		freqs=freqs,
		spectrum=spectrum,
		shuffle_freqs=shuffle_freqs,
		shuffle_spectrum=shuffle_spectrum,
		fit_result=fit_result,
		config={**embed_config, "active_embed_model": active_model},
	)

	print(f"Answer tokens analyzed: {len(tokens)}")
	print(f"Embedding windows: {len(windows)}")
	print(f"Embedding model used: {active_model}")
	print(f"Fitted slope: {fit_result['slope']:.4f}")
	print(f"R^2: {fit_result['r_squared']:.4f}")
	print(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
	main()
