#%%
import torch
from transformers import AutoModel, AutoTokenizer

import numpy as np
import os
import re
from pathlib import Path
import matplotlib.pyplot as plt


#%% functions 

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

#%% load model
model = AutoModel.from_pretrained(
	"nvidia/llama-nemotron-embed-vl-1b-v2",
	trust_remote_code=True,
	dtype="auto"
)

tokenizer = AutoTokenizer.from_pretrained("nvidia/llama-nemotron-embed-vl-1b-v2", trust_remote_code=True)

#%% load text 
# folder = '../database/AI/'
# subfolder_model = 'opus_4.5'
# file_id = 1

folder = '../database/Speech/'
subfolder_model = ''
file_id = 1

file = os.path.join(folder, subfolder_model, f'{file_id}.md')
prompt, answer, section = read_markdown_sections(Path(file))
# print("Prompt:", prompt)
# print("Answer:", answer)

# %%
# Tokenize
inputs = tokenizer(answer, return_tensors="pt")

# Get outputs with hidden states
with torch.no_grad():
    outputs = model(**inputs, output_hidden_states=True)

# Access token embeddings
last_hidden_state = outputs.hidden_states[-1]  # Shape: [batch, seq_len, hidden_dim]

# Get individual token vectors
tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

print(f"Number of tokens: {len(tokens)}")
print(f"Embedding shape: {last_hidden_state.shape}")

# Print each token with its vector
for i, token in enumerate(tokens):
    token_vector = last_hidden_state[0, i, :]
    print(f"Token: '{token}' | Vector shape: {token_vector.shape}")

# %%
last_hidden_state = outputs.hidden_states[-1][0][1:-1].float()

x = last_hidden_state.cpu().numpy()

# Step signal v(t) = x(t+1) - x(t)
v = np.diff(x, axis=0)

# Remove mean along token axis
v = v - v.mean(axis=0, keepdims=True)

fft_vals = np.fft.rfft(v, axis=0)
power = (np.abs(fft_vals) ** 2) / max(v.shape[0], 1)
freqs = np.fft.rfftfreq(v.shape[0], d=1.0)

positive = freqs > 0
freqs = freqs[positive]
power = power[positive]

spectrum = power.mean(axis=1)

# Normalize by total variance
if np.any(spectrum):
    norm = np.trapezoid(spectrum, freqs / freqs.max())
    freqs = freqs / freqs.max()  # Normalize frequencies to [0, 1]
    if norm > 0:
        spectrum = spectrum / norm

plt.figure()
plt.plot(freqs, spectrum)
plt.plot(freqs, freqs ** (5/3), label=r"$f^{5/3}$", linestyle="--")
plt.xscale("log")
plt.yscale("log")
plt.legend()
plt.xlabel(r'$f/f_{\rm max}$')
plt.ylabel(r'$E(f) / \sigma^2$')
plt.show()

# %% calculate structure function S2(l) = <|v(t+l) - v(t)|^2>
lags = np.arange(10, v.shape[0] // 2)
# S2 = np.array([np.mean(np.linalg.norm(v[l:] - v[:-l], axis=1) ** 2) for l in lags])

dim_id = 1
S2 = np.array([np.mean((v[l:, dim_id] - v[:-l, dim_id]) ** 2) for l in lags])

plt.figure()
plt.plot(lags, S2)
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Lag (tokens)")
plt.ylabel(r'$S_2(l)$')
plt.show()


# %% calculate pdf of v 
nbins = 100
edges = np.linspace(-5,5, nbins+1)
bins = (edges[:-1] + edges[1:]) / 2

last_hidden_state = outputs.hidden_states[-1][0][1:-1].float()

x = last_hidden_state.cpu().numpy()
v = np.diff(x, axis=0)
v = v - v.mean(axis=0, keepdims=True)
v_mag = np.linalg.norm(v, axis=1)

# x = v_mag.copy()
# x_avg = np.mean(x)
# x_std = np.std(x)
# x_norm = (x - x_avg) / x_std
# pdf, _ = np.histogram(x_norm, bins=edges, density=True)

pdf_list = []
for dim_id in range(v.shape[1]):
	x = v[:, dim_id].copy()

	x_avg = np.mean(x)
	x_std = np.std(x)
	x_norm = (x - x_avg) / x_std

	pdf, _ = np.histogram(x_norm, bins=edges, density=True)
	pdf_list.append(pdf)
pdf = np.mean(pdf_list, axis=0)

plt.figure()


colors = plt.cm.Blues(np.linspace(0, 1, v.shape[1]))
for pdf_i, color in zip(pdf_list, colors):
	plt.plot(bins, pdf_i, color=color, alpha=0.5)

plt.plot(bins, pdf, 'r', label=r"$v$")
plt.plot(bins, 0.5 * np.exp(-0.5 * bins**2) / np.sqrt(2 * np.pi), linestyle="--")


plt.yscale("log")
plt.xlim(-5, 5)
plt.xlabel(r'$(|v| - \langle |v| \rangle) / \sigma$')
plt.ylabel("PDF")

plt.show()

# %%
