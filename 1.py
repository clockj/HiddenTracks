from __future__ import annotations

import re
from pathlib import Path

import fitz


PDF_PATH = Path(r"D:\ResearchData\AI_agent\database\Airfoil\752_1.pdf")
OUTPUT_PATH = PDF_PATH.with_suffix(".md")


def clean_text(text: str) -> str:
	text = text.replace("\xa0", " ")
	text = re.sub(r"[ \t]+", " ", text)
	return text.strip()


def heading_prefix(font_size: float, body_font_size: float) -> str:
	if font_size >= body_font_size * 1.8:
		return "#"
	if font_size >= body_font_size * 1.45:
		return "##"
	if font_size >= body_font_size * 1.2:
		return "###"
	return ""


def line_to_markdown(text: str, font_size: float, body_font_size: float) -> str:
	bullet_match = re.match(r"^([\u2022\-\*])\s+(.+)$", text)
	if bullet_match:
		return f"- {bullet_match.group(2).strip()}"

	prefix = heading_prefix(font_size, body_font_size)
	if prefix:
		return f"{prefix} {text}"
	return text


def page_to_markdown(page: fitz.Page) -> str:
	text_dict = page.get_text("dict", sort=True)
	lines_with_sizes: list[tuple[str, float]] = []
	body_sizes: list[float] = []

	for block in text_dict.get("blocks", []):
		if block.get("type") != 0:
			continue

		for line in block.get("lines", []):
			spans = line.get("spans", [])
			if not spans:
				continue

			text = clean_text("".join(span.get("text", "") for span in spans))
			if not text:
				continue

			font_size = max(span.get("size", 0.0) for span in spans)
			body_sizes.extend(span.get("size", 0.0) for span in spans if span.get("text", "").strip())
			lines_with_sizes.append((text, font_size))

	if not lines_with_sizes:
		return ""

	positive_sizes = sorted(size for size in body_sizes if size > 0)
	body_font_size = positive_sizes[len(positive_sizes) // 2] if positive_sizes else 11.0

	markdown_lines: list[str] = [f"## Page {page.number + 1}", ""]
	paragraph_buffer: list[str] = []

	def flush_paragraph() -> None:
		if not paragraph_buffer:
			return
		paragraph = " ".join(paragraph_buffer)
		paragraph = re.sub(r"\s+([,.;:?!])", r"\1", paragraph)
		markdown_lines.append(paragraph)
		markdown_lines.append("")
		paragraph_buffer.clear()

	for text, font_size in lines_with_sizes:
		md_line = line_to_markdown(text, font_size, body_font_size)
		if md_line.startswith(("#", "- ")):
			flush_paragraph()
			markdown_lines.append(md_line)
			markdown_lines.append("")
			continue

		if paragraph_buffer and paragraph_buffer[-1].endswith("-"):
			paragraph_buffer[-1] = paragraph_buffer[-1][:-1] + md_line
		else:
			paragraph_buffer.append(md_line)

	flush_paragraph()
	return "\n".join(markdown_lines).strip()


def convert_pdf_to_markdown(pdf_path: Path, output_path: Path) -> Path:
	if not pdf_path.exists():
		raise FileNotFoundError(f"PDF not found: {pdf_path}")

	with fitz.open(pdf_path) as doc:
		pages = [page_to_markdown(page) for page in doc]

	markdown = "\n\n".join(page for page in pages if page)
	output_path.write_text(markdown, encoding="utf-8")
	return output_path


if __name__ == "__main__":
	written_path = convert_pdf_to_markdown(PDF_PATH, OUTPUT_PATH)
	print(f"Markdown written to: {written_path}")
