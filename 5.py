#%% Velocity-Based Language Generation - GPU Batched Version
# Massive speedup via batched embedding of all candidates

import torch
from transformers import AutoModel, AutoTokenizer, AutoConfig
import numpy as np
from scipy import stats
from typing import Optional, List
import matplotlib.pyplot as plt
from tqdm import tqdm
import pickle
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import threading


class BatchedVelocityPredictor:
    """
    Velocity-based prediction with BATCHED candidate evaluation.
    
    Key optimizations:
    1. Batch all candidates into single forward pass
    2. Use GPU parallelism
    3. Optional multi-threading for CPU operations
    """
    
    def __init__(
        self,
        model_name: str = "nvidia/llama-nemotron-embed-vl-1b-v2",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        max_batch_size: int = 64  # Adjust based on GPU memory
    ):
        self.device = device
        self.model_name = model_name
        self.max_batch_size = max_batch_size
        
        print(f"Loading model: {model_name}")
        print(f"Device: {device}")
        
        self.config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        ).to(device)
        self.model.eval()
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        # Enable padding
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Vocabulary
        self.vocab_size = self.tokenizer.vocab_size
        print(f"Vocabulary size: {self.vocab_size}")
        
        # Pre-decode tokens
        print("Pre-decoding vocabulary...")
        self.vocab_tokens = []
        for i in tqdm(range(self.vocab_size), desc="Decoding"):
            try:
                self.vocab_tokens.append(self.tokenizer.decode([i]))
            except:
                self.vocab_tokens.append("")
        
        # Velocity distribution
        self.v_mean: Optional[np.ndarray] = None
        self.v_std: Optional[np.ndarray] = None
        self.training_x: Optional[np.ndarray] = None
        self.training_v: Optional[np.ndarray] = None
        
        # Valid tokens
        self.valid_token_ids: Optional[List[int]] = None
        self._build_valid_token_ids()
        
        # For KNN acceleration (optional)
        self.knn_index = None
    
    def _build_valid_token_ids(self):
        """Build list of valid token IDs."""
        self.valid_token_ids = []
        for i, token in enumerate(self.vocab_tokens):
            if not token:
                continue
            if token.startswith('<') or token.startswith('['):
                continue
            if token.startswith('</') or token.endswith('>'):
                continue
            if len(token.strip()) == 0 and len(token) > 2:
                continue
            self.valid_token_ids.append(i)
        print(f"Valid tokens: {len(self.valid_token_ids)} / {self.vocab_size}")
    
    def get_embeddings_single(self, text: str) -> tuple[np.ndarray, List[str]]:
        """Get embeddings for single text."""
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
        
        embeddings = outputs.hidden_states[-1][0].float().cpu().numpy()
        
        # Remove special tokens
        if len(tokens) >= 2:
            if tokens[0] in ['[CLS]', '<s>', '<|begin_of_text|>']:
                embeddings = embeddings[1:]
                tokens = tokens[1:]
            if len(tokens) > 0 and tokens[-1] in ['[SEP]', '</s>', '<|end_of_text|>']:
                embeddings = embeddings[:-1]
                tokens = tokens[:-1]
        
        return embeddings, tokens
    
    def get_embeddings_batched(
        self,
        texts: List[str],
        show_progress: bool = False
    ) -> List[np.ndarray]:
        """
        Get embeddings for multiple texts in BATCHED forward passes.
        
        This is the key optimization - process many texts at once!
        """
        all_embeddings = []
        
        # Process in batches
        n_batches = (len(texts) + self.max_batch_size - 1) // self.max_batch_size
        
        iterator = range(0, len(texts), self.max_batch_size)
        if show_progress:
            iterator = tqdm(iterator, total=n_batches, desc="Batched embedding")
        
        for batch_start in iterator:
            batch_texts = texts[batch_start:batch_start + self.max_batch_size]
            
            # Tokenize batch with padding
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=True)
            
            # Get last hidden states: [batch_size, seq_len, hidden_dim]
            hidden_states = outputs.hidden_states[-1].float().cpu().numpy()
            
            # Extract embeddings for each text (handle padding)
            attention_mask = inputs['attention_mask'].cpu().numpy()
            
            for i, (text, mask) in enumerate(zip(batch_texts, attention_mask)):
                # Find actual sequence length (excluding padding)
                seq_len = mask.sum()
                emb = hidden_states[i, :seq_len, :]
                
                # Remove special tokens
                tokens = self.tokenizer.convert_ids_to_tokens(
                    inputs['input_ids'][i][:seq_len]
                )
                
                if len(tokens) >= 2:
                    if tokens[0] in ['[CLS]', '<s>', '<|begin_of_text|>']:
                        emb = emb[1:]
                    if tokens[-1] in ['[SEP]', '</s>', '<|end_of_text|>']:
                        emb = emb[:-1]
                
                all_embeddings.append(emb)
        
        return all_embeddings
    
    def get_last_embeddings_batched(
        self,
        texts: List[str],
        show_progress: bool = False
    ) -> np.ndarray:
        """
        Get ONLY the last token embedding for each text.
        
        More memory efficient when we only need the final position.
        Returns: [n_texts, hidden_dim]
        """
        all_last_embeddings = []
        
        n_batches = (len(texts) + self.max_batch_size - 1) // self.max_batch_size
        
        iterator = range(0, len(texts), self.max_batch_size)
        if show_progress:
            iterator = tqdm(iterator, total=n_batches, desc="Batched embedding")
        
        for batch_start in iterator:
            batch_texts = texts[batch_start:batch_start + self.max_batch_size]
            
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=True)
            
            hidden_states = outputs.hidden_states[-1]  # [batch, seq, dim]
            attention_mask = inputs['attention_mask']
            
            # Get last non-padding position for each sequence
            # Shape: [batch_size]
            seq_lengths = attention_mask.sum(dim=1) - 1  # -1 for 0-indexing
            
            # Handle special tokens (subtract 1 if there's an end token)
            # This is approximate - adjust based on your model
            seq_lengths = seq_lengths - 1  # Assume one special token at end
            seq_lengths = torch.clamp(seq_lengths, min=0)
            
            # Gather last embeddings
            batch_size = hidden_states.size(0)
            batch_indices = torch.arange(batch_size, device=self.device)
            last_embeddings = hidden_states[batch_indices, seq_lengths, :]
            
            all_last_embeddings.append(last_embeddings.float().cpu().numpy())
        
        return np.vstack(all_last_embeddings)
    
    def learn_velocity_distribution(
        self,
        texts: List[str],
        verbose: bool = True
    ):
        """Learn velocity distribution from texts."""
        if verbose:
            print(f"\nLearning velocity distribution from {len(texts)} texts...")
        
        all_v = []
        all_x = []
        
        # Use batched embedding for training texts too
        embeddings_list = self.get_embeddings_batched(texts, show_progress=verbose)
        
        for embeddings in embeddings_list:
            if len(embeddings) > 1:
                v = np.diff(embeddings, axis=0)
                all_v.append(v)
                all_x.append(embeddings[:-1])
        
        if not all_v:
            raise ValueError("No valid velocity samples!")
        
        V = np.vstack(all_v)
        X = np.vstack(all_x)
        
        self.v_mean = V.mean(axis=0)
        self.v_std = V.std(axis=0) + 1e-8
        self.training_x = X
        self.training_v = V
        
        if verbose:
            print(f"  Velocity samples: {V.shape[0]}")
            print(f"  Dimensions: {V.shape[1]}")
        
        # Build KNN index for fast conditional lookup
        self._build_knn_index()
        
        return self
    
    def _build_knn_index(self):
        """Build FAISS index for fast KNN lookup."""
        if self.training_x is None:
            return
        
        try:
            import faiss
            
            d = self.training_x.shape[1]
            
            # Use GPU if available
            if self.device == "cuda" and faiss.get_num_gpus() > 0:
                res = faiss.StandardGpuResources()
                index = faiss.IndexFlatL2(d)
                self.knn_index = faiss.index_cpu_to_gpu(res, 0, index)
            else:
                self.knn_index = faiss.IndexFlatL2(d)
            
            self.knn_index.add(self.training_x.astype(np.float32))
            print(f"  Built FAISS index with {self.training_x.shape[0]} vectors")
            
        except ImportError:
            print("  FAISS not available, using numpy for KNN (slower)")
            self.knn_index = None
    
    def get_velocity_params(
        self,
        x_current: np.ndarray,
        use_conditional: bool = True,
        n_neighbors: int = 50
    ) -> tuple[np.ndarray, np.ndarray]:
        """Get velocity parameters with optional FAISS acceleration."""
        if not use_conditional or self.training_x is None:
            return self.v_mean, self.v_std
        
        if self.knn_index is not None:
            # Fast FAISS lookup
            x_query = x_current.reshape(1, -1).astype(np.float32)
            _, indices = self.knn_index.search(x_query, n_neighbors)
            nearest_idx = indices[0]
        else:
            # Numpy fallback
            distances = np.linalg.norm(self.training_x - x_current, axis=1)
            nearest_idx = np.argsort(distances)[:n_neighbors]
        
        local_v = self.training_v[nearest_idx]
        return local_v.mean(axis=0), local_v.std(axis=0) + 1e-8
    
    def score_candidates_batched(
        self,
        context: str,
        candidate_token_ids: Optional[List[int]] = None,
        use_conditional: bool = True,
        n_neighbors: int = 50,
        show_progress: bool = False
    ) -> List[dict]:
        """
        Score ALL candidates using BATCHED embedding.
        
        This is the main optimization - embed all candidates at once!
        """
        # Get context embedding (single)
        x_context, _ = self.get_embeddings_single(context)
        x_current = x_context[-1]
        
        # Get velocity parameters
        v_mean, v_std = self.get_velocity_params(x_current, use_conditional, n_neighbors)
        
        # Prepare candidates
        if candidate_token_ids is None:
            candidate_token_ids = self.valid_token_ids
        
        # Build all candidate texts
        candidate_texts = []
        valid_candidates = []
        
        for token_id in candidate_token_ids:
            token_str = self.vocab_tokens[token_id]
            if token_str:  # Skip empty tokens
                candidate_texts.append(context + token_str)
                valid_candidates.append((token_id, token_str))
        
        if not candidate_texts:
            return []
        
        if show_progress:
            print(f"  Scoring {len(candidate_texts)} candidates in batches of {self.max_batch_size}...")
        
        # BATCHED embedding - this is the speedup!
        candidate_last_embeddings = self.get_last_embeddings_batched(
            candidate_texts,
            show_progress=show_progress
        )
        
        # Compute velocities and scores (vectorized)
        velocities = candidate_last_embeddings - x_current  # [n_candidates, d]
        
        # Compute log probabilities (vectorized)
        z = (velocities - v_mean) / v_std  # [n_candidates, d]
        log_probs = -0.5 * np.sum(z ** 2, axis=1)  # [n_candidates]
        
        # Build results
        results = []
        for i, (token_id, token_str) in enumerate(valid_candidates):
            results.append({
                'token_id': token_id,
                'token': token_str,
                'velocity_log_prob': float(log_probs[i]),
                'velocity_magnitude': float(np.linalg.norm(velocities[i])),
                'z_norm': float(np.linalg.norm(z[i]))
            })
        
        # Sort by log probability
        results.sort(key=lambda x: x['velocity_log_prob'], reverse=True)
        
        return results
    
    def predict_next_token(
        self,
        context: str,
        candidate_token_ids: Optional[List[int]] = None,
        use_conditional: bool = True,
        n_neighbors: int = 50,
        temperature: float = 1.0,
        top_k: int = 50,
        show_progress: bool = False
    ) -> dict:
        """Predict next token using batched scoring."""
        results = self.score_candidates_batched(
            context,
            candidate_token_ids=candidate_token_ids,
            use_conditional=use_conditional,
            n_neighbors=n_neighbors,
            show_progress=show_progress
        )
        
        if not results:
            return {'error': 'No valid candidates'}
        
        top_results = results[:top_k]
        
        log_probs = np.array([r['velocity_log_prob'] for r in top_results])
        log_probs = log_probs / temperature
        log_probs = log_probs - log_probs.max()
        
        probs = np.exp(log_probs)
        probs = probs / probs.sum()
        
        chosen_idx = np.random.choice(len(probs), p=probs)
        chosen = top_results[chosen_idx]
        
        return {
            'token': chosen['token'],
            'token_id': chosen['token_id'],
            'probability': float(probs[chosen_idx]),
            'velocity_log_prob': chosen['velocity_log_prob'],
            'z_norm': chosen['z_norm'],
            'top_candidates': [
                {
                    'token': r['token'],
                    'probability': float(p),
                    'velocity_log_prob': r['velocity_log_prob']
                }
                for r, p in zip(top_results[:10], probs[:10])
            ]
        }
    
    def generate(
        self,
        prompt: str,
        max_tokens: int = 20,
        candidate_token_ids: Optional[List[int]] = None,
        use_conditional: bool = True,
        n_neighbors: int = 50,
        temperature: float = 1.0,
        top_k: int = 50,
        verbose: bool = True,
        show_progress_per_step: bool = False
    ) -> dict:
        """Generate text with batched candidate evaluation."""
        context = prompt
        generated_tokens = []
        generation_log = []
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"BATCHED VELOCITY GENERATION")
            print(f"{'='*60}")
            print(f"Prompt: {prompt}")
            n_candidates = len(candidate_token_ids) if candidate_token_ids else len(self.valid_token_ids)
            print(f"Candidates per step: {n_candidates}")
            print(f"Batch size: {self.max_batch_size}")
            print(f"{'─'*60}")
        
        for step in range(max_tokens):
            result = self.predict_next_token(
                context,
                candidate_token_ids=candidate_token_ids,
                use_conditional=use_conditional,
                n_neighbors=n_neighbors,
                temperature=temperature,
                top_k=top_k,
                show_progress=show_progress_per_step
            )
            
            if 'error' in result:
                if verbose:
                    print(f"Step {step+1}: ERROR - {result['error']}")
                break
            
            token = result['token']
            prob = result['probability']
            
            generated_tokens.append(token)
            generation_log.append(result)
            context = context + token
            
            if verbose:
                top3 = result['top_candidates'][:3]
                top3_str = ", ".join([f"'{t['token']}':{t['probability']:.2f}" for t in top3])
                print(f"Step {step+1:2d}: '{token}' (p={prob:.3f}) | {top3_str}")
            
            if token in ['</s>', '<|endoftext|>', '<|end|>', '\n\n', '[SEP]']:
                break
        
        generated_text = ''.join(generated_tokens)
        
        if verbose:
            print(f"{'─'*60}")
            print(f"Result: {prompt}{generated_text}")
            print(f"{'='*60}")
        
        return {
            'prompt': prompt,
            'generated_text': generated_text,
            'full_text': prompt + generated_text,
            'tokens': generated_tokens,
            'log': generation_log
        }
    
    def save(self, path: str):
        """Save model."""
        data = {
            'v_mean': self.v_mean,
            'v_std': self.v_std,
            'training_x': self.training_x,
            'training_v': self.training_v,
            'model_name': self.model_name
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        print(f"Saved to {path}")
    
    def load(self, path: str):
        """Load model."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.v_mean = data['v_mean']
        self.v_std = data['v_std']
        self.training_x = data.get('training_x')
        self.training_v = data.get('training_v')
        self._build_knn_index()
        print(f"Loaded from {path}")
        return self


#%% Multi-threaded version for CPU-bound operations
class ThreadedVelocityPredictor(BatchedVelocityPredictor):
    """
    Extended version with multi-threading for CPU operations.
    
    Useful when:
    - Tokenization is the bottleneck
    - Post-processing scores
    - Running on CPU
    """
    
    def __init__(
        self,
        model_name: str = "nvidia/llama-nemotron-embed-vl-1b-v2",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        max_batch_size: int = 64,
        n_threads: int = 4
    ):
        super().__init__(model_name, device, max_batch_size)
        self.n_threads = n_threads
        print(f"Threads: {n_threads}")
    
    def _tokenize_batch_threaded(
        self,
        texts: List[str]
    ) -> List[dict]:
        """Tokenize texts using multiple threads."""
        
        def tokenize_chunk(chunk_texts):
            return [
                self.tokenizer(
                    t,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512
                )
                for t in chunk_texts
            ]
        
        # Split into chunks
        chunk_size = (len(texts) + self.n_threads - 1) // self.n_threads
        chunks = [
            texts[i:i + chunk_size]
            for i in range(0, len(texts), chunk_size)
        ]
        
        # Process in parallel
        with ThreadPoolExecutor(max_workers=self.n_threads) as executor:
            results = list(executor.map(tokenize_chunk, chunks))
        
        # Flatten
        return [item for sublist in results for item in sublist]


#%% Benchmark utilities
def benchmark_speed(
    predictor: BatchedVelocityPredictor,
    context: str = "The cat sat on",
    n_candidates: int = 1000,
    n_runs: int = 3
):
    """Benchmark scoring speed."""
    import time
    
    # Get subset of candidates
    candidate_ids = predictor.valid_token_ids[:n_candidates]
    
    print(f"\n{'='*60}")
    print(f"BENCHMARK: {n_candidates} candidates, {n_runs} runs")
    print(f"Batch size: {predictor.max_batch_size}")
    print(f"Device: {predictor.device}")
    print(f"{'='*60}")
    
    times = []
    for run in range(n_runs):
        start = time.time()
        results = predictor.score_candidates_batched(
            context,
            candidate_token_ids=candidate_ids,
            show_progress=False
        )
        elapsed = time.time() - start
        times.append(elapsed)
        print(f"Run {run+1}: {elapsed:.2f}s ({n_candidates/elapsed:.0f} candidates/sec)")
    
    avg_time = np.mean(times)
    print(f"\nAverage: {avg_time:.2f}s ({n_candidates/avg_time:.0f} candidates/sec)")
    
    # Estimate full vocabulary time
    full_vocab_time = avg_time * (len(predictor.valid_token_ids) / n_candidates)
    print(f"Estimated full vocab ({len(predictor.valid_token_ids)} tokens): {full_vocab_time:.1f}s per step")
    
    return times


def compare_batch_sizes(
    predictor: BatchedVelocityPredictor,
    context: str = "The cat sat on",
    n_candidates: int = 2000,
    batch_sizes: List[int] = [8, 16, 32, 64, 128, 256]
):
    """Find optimal batch size for your GPU."""
    import time
    
    candidate_ids = predictor.valid_token_ids[:n_candidates]
    
    print(f"\n{'='*60}")
    print(f"BATCH SIZE COMPARISON: {n_candidates} candidates")
    print(f"{'='*60}")
    
    results = []
    
    for batch_size in batch_sizes:
        predictor.max_batch_size = batch_size
        
        try:
            # Warm up
            _ = predictor.score_candidates_batched(
                context,
                candidate_token_ids=candidate_ids[:100],
                show_progress=False
            )
            
            # Timed run
            start = time.time()
            _ = predictor.score_candidates_batched(
                context,
                candidate_token_ids=candidate_ids,
                show_progress=False
            )
            elapsed = time.time() - start
            
            rate = n_candidates / elapsed
            results.append((batch_size, elapsed, rate))
            print(f"Batch {batch_size:3d}: {elapsed:.2f}s ({rate:.0f} candidates/sec)")
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"Batch {batch_size:3d}: OOM")
                torch.cuda.empty_cache()
            else:
                raise
    
    # Find best
    if results:
        best = max(results, key=lambda x: x[2])
        print(f"\nOptimal batch size: {best[0]} ({best[2]:.0f} candidates/sec)")
        predictor.max_batch_size = best[0]
    
    return results


#%% Utility functions
def get_common_token_ids(
    predictor: BatchedVelocityPredictor,
    texts: List[str],
    top_k: int = 1000
) -> List[int]:
    """Extract most common tokens from corpus."""
    from collections import Counter
    
    token_counts = Counter()
    for text in texts:
        inputs = predictor.tokenizer(text, return_tensors="pt")
        token_ids = inputs["input_ids"][0].tolist()
        token_counts.update(token_ids)
    
    most_common = token_counts.most_common(top_k)
    common_ids = [tid for tid, _ in most_common]
    common_ids = [tid for tid in common_ids if tid in predictor.valid_token_ids]
    
    print(f"Selected {len(common_ids)} common tokens")
    return common_ids


#%% Main
if __name__ == "__main__":
    # Training texts
    training_texts = [
        """The quick brown fox jumps over the lazy dog. This sentence contains 
        every letter of the alphabet and is commonly used for testing.""",
        
        """Machine learning has transformed the field of artificial intelligence.
        Deep neural networks can now perform tasks that were once thought impossible.""",
        
        """The cat sat on the mat. The dog played in the yard. Birds sang in the trees.
        Nature provides endless inspiration for poets and artists alike.""",
        
        """Physics is the study of matter and energy. From the smallest particles
        to the largest galaxies, physicists seek to understand the universe.""",
        
        """Language is a remarkable human ability. We can express complex thoughts
        and emotions through combinations of sounds and symbols.""",
        
        """The sun rises in the east and sets in the west. This daily cycle has
        guided human civilization for thousands of years.""",
        
        """Mathematics is the language of science. Numbers and equations help us
        describe patterns and relationships in the natural world.""",
        
        """Music has the power to move us emotionally. From classical symphonies
        to modern pop songs, melody and rhythm speak to our souls.""",
    ]
    
    # Initialize batched predictor
    print("=" * 60)
    print("BATCHED VELOCITY PREDICTOR")
    print("=" * 60)
    
    predictor = BatchedVelocityPredictor(
        model_name="nvidia/llama-nemotron-embed-vl-1b-v2",
        device="cuda" if torch.cuda.is_available() else "cpu",
        max_batch_size=32  # Adjust based on GPU memory
    )
    
    # Learn velocity distribution
    predictor.learn_velocity_distribution(training_texts)
    
    # Find optimal batch size
    print("\n" + "=" * 60)
    print("FINDING OPTIMAL BATCH SIZE")
    print("=" * 60)
    compare_batch_sizes(predictor, n_candidates=2000)
    
    # Benchmark
    print("\n" + "=" * 60)
    print("BENCHMARKING")
    print("=" * 60)
    benchmark_speed(predictor, n_candidates=2000, n_runs=3)
    
    # Get common tokens
    common_ids = get_common_token_ids(predictor, training_texts, top_k=1000)
    
    # Generate with common tokens (fast)
    print("\n" + "=" * 60)
    print("GENERATION (Common Tokens)")
    print("=" * 60)
    
    result = predictor.generate(
        "The cat sat on",
        max_tokens=10,
        candidate_token_ids=common_ids,
        temperature=0.7,
        verbose=True
    )
    
    # Generate with full vocabulary (slower but complete)
    print("\n" + "=" * 60)
    print("GENERATION (Full Vocabulary)")
    print("=" * 60)
    
    result = predictor.generate(
        "The meaning of life",
        max_tokens=5,
        candidate_token_ids=None,  # All valid tokens
        temperature=0.5,
        verbose=True,
        show_progress_per_step=True
    )
    
    # Save
    predictor.save("batched_velocity_predictor.pkl")
    
    print("\nDone!")