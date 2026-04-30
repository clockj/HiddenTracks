#%%
import numpy as np
import os
import re
import glob
import json
from pathlib import Path

import base64
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

import fitz  # pyMuPDF

from langchain_core.documents import Document
from openai import OpenAI


# ==================== CONFIG ====================
@dataclass
class Config:
    """Central configuration with model-specific URLs"""
    
    # Model names
    embed_model: str = "nvidia/llama-3.2-nemoretriever-1b-vlm-embed-v1"
    vlm_model: str = "nvidia/nemotron-nano-12b-v2-vl"
    
    # API keys (can be same or different)
    embed_api_key: str = os.environ.get("NVIDIA_EMBED_API_KEY", "")
    
    # Model-specific invoke URLs
    embed_base_url: str = "https://integrate.api.nvidia.com/v1"
    
    # Chunking params
    max_chunk_chars: int = 1800
    chunk_overlap: int = 200
    
    def __post_init__(self):
        if not self.embed_api_key:
            raise ValueError(
                "Set NVIDIA_EMBED_API_KEY environment variable, or provide embed_api_key in Config"
            )


# ==================== PDF TEXT PROCESSOR ====================
class PDFProcessor:
    """Handles PDF text extraction and chunking"""
    
    def __init__(self, config: Config):
        self.config = config
    
    def chunk_text_by_page(self, pdf_path: str) -> List[Document]:
        """Extract and chunk text from PDF"""
        doc = fitz.open(pdf_path)
        chunks: List[Document] = []
        
        for p in range(len(doc)):
            page = doc[p]
            text = page.get_text("text")
            text = re.sub(r"[ \t]+", " ", text or "").strip()
            if not text:
                continue
            
            paras = [s.strip() for s in text.split("\n") if s.strip()]
            buf = ""
            for para in paras:
                if len(buf) + len(para) + 1 <= self.config.max_chunk_chars:
                    buf = para if not buf else buf + "\n" + para
                else:
                    if buf:
                        chunks.append(Document(
                            page_content=buf,
                            metadata={"kind": "text", "source": pdf_path, "page": p + 1}
                        ))
                    overlap = self.config.chunk_overlap
                    buf = (buf[-overlap:] + "\n" + para) if overlap and len(buf) > overlap else para
            
            if buf:
                chunks.append(Document(
                    page_content=buf,
                    metadata={"kind": "text", "source": pdf_path, "page": p + 1}
                ))
        
        return chunks
    
    def process_all_pdfs(self) -> List[Document]:
        """Process all PDFs in pdf_dir"""
        all_chunks = []
        for pdf in glob.glob(os.path.join(self.config.pdf_dir, "*.pdf")):
            print(f"Processing text from {os.path.basename(pdf)}...")
            all_chunks.extend(self.chunk_text_by_page(pdf))
        return all_chunks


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


# ==================== MULTIMODAL EMBEDDER ====================
class MultimodalNVIDIAEmbedder:
    """Handles both text and image embeddings"""
    
    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(
            api_key=config.embed_api_key,
            base_url=config.embed_base_url
        )
    
    def embed_text(self, text: str, input_type: str = "passage") -> List[float]:
        """Embed text"""
        try:
            response = self.client.embeddings.create(
                input=[text],
                model=self.config.embed_model,
                encoding_format="float",
                extra_body={"input_type": input_type, "truncate": "NONE"}
            )
            return response
        except Exception as e:
            print(f"Text embedding failed: {e}")
            return [0.0] * 1024
    
    def embed_image(self, image_path: str, input_type: str = "passage") -> List[float]:
        """Embed image"""
        try:
            with open(image_path, "rb") as image_file:
                image_b64 = base64.b64encode(image_file.read()).decode()
            
            response = self.client.embeddings.create(
                input=[f"data:image/png,{image_b64}"],
                model=self.config.embed_model,
                encoding_format="float",
                extra_body={"modality": ["image"], "input_type": input_type, "truncate": "NONE"}
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Image embedding failed for {os.path.basename(image_path)}: {e}")
            return [0.0] * 1024
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple text documents"""
        return [self.embed_text(text, input_type="passage") for text in texts]
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a query"""
        return self.embed_text(text, input_type="query")
    
    def __call__(self, text: str) -> List[float]:
        """Make embedder callable for FAISS"""
        return self.embed_query(text)


#%%
# ==================== USAGE EXAMPLE ====================
embed_model = "nvidia/llama-nemotron-embed-1b-v2"
embed_api_key = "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"
embed_base_url = "https://integrate.api.nvidia.com/v1"

config = Config(
    embed_model=embed_model,
    embed_api_key=embed_api_key,
    embed_base_url=embed_base_url
)

embedder = MultimodalNVIDIAEmbedder(config)

#%% load text 
folder = '../database/AI/'
subfolder_model = 'opus_4.5'

file = os.path.join(folder, subfolder_model, '1.md')
prompt, answer, section = read_markdown_sections(Path(file))
# print("Prompt:", prompt)
# print("Answer:", answer)

answer_embedding = embedder.embed_text(answer)


# %%
