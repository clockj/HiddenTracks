#%% Check velocity stability when adding new tokens
# Compare v(t) in old context vs v(t) in new context

import torch
from transformers import AutoModel, AutoTokenizer, AutoConfig
import numpy as np
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt
from tqdm import tqdm


class VelocityStabilityChecker:
    """
    Check if velocities stay similar when new tokens are added.
    
    Key question: 
        v(t) computed from "The cat sat" 
        vs 
        v(t) computed from "The cat sat on"
        
        Are they similar?
    """
    
    def __init__(
        self,
        model_name: str = "nvidia/llama-nemotron-embed-vl-1b-v2",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.device = device
        self.model_name = model_name
        
        print(f"Loading model: {model_name}")
        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        ).to(device)
        self.model.eval()
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    
    def get_embeddings(self, text: str) -> Tuple[np.ndarray, List[str]]:
        """Get embeddings for text."""
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        
        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)
        
        embeddings = outputs.hidden_states[-1][0].float().cpu().numpy()
        
        # Remove special tokens
        start_idx = 0
        end_idx = len(tokens)
        
        if tokens[0] in ['[CLS]', '<s>', '<|begin_of_text|>']:
            start_idx = 1
        if tokens[-1] in ['[SEP]', '</s>', '<|end_of_text|>']:
            end_idx = -1
        
        embeddings = embeddings[start_idx:end_idx]
        tokens = tokens[start_idx:end_idx]
        
        return embeddings, tokens
    
    def get_velocities(self, text: str) -> Tuple[np.ndarray, List[str]]:
        """Get velocities v(t) = x(t+1) - x(t)."""
        x, tokens = self.get_embeddings(text)
        
        if len(x) < 2:
            return np.array([]), tokens
        
        v = np.diff(x, axis=0)  # v[t] = x[t+1] - x[t]
        
        # v[i] corresponds to transition from token[i] to token[i+1]
        return v, tokens
    
    def compare_context_change(
        self,
        base_text: str,
        added_token: str,
        verbose: bool = True
    ) -> dict:
        """
        Compare x and v before and after adding a token.
        
        Example:
            base_text = "The cat sat"
            added_token = " on"
            
        We compare:
            - x from "The cat sat" vs x from "The cat sat on" (first n positions)
            - v from "The cat sat" vs v from "The cat sat on" (first n-1 velocities)
        """
        # Get embeddings and velocities BEFORE adding token
        x_before, tokens_before = self.get_embeddings(base_text)
        v_before, _ = self.get_velocities(base_text)
        
        # Get embeddings and velocities AFTER adding token
        new_text = base_text + added_token
        x_after, tokens_after = self.get_embeddings(new_text)
        v_after, _ = self.get_velocities(new_text)
        
        n_before = len(x_before)
        n_v_before = len(v_before)
        
        # Compare positions (first n_before positions)
        x_before_compare = x_before
        x_after_compare = x_after[:n_before]
        
        x_diff = x_after_compare - x_before_compare
        x_abs_diff = np.abs(x_diff)
        
        # Compare velocities (first n_v_before velocities)
        if n_v_before > 0:
            v_before_compare = v_before
            v_after_compare = v_after[:n_v_before]
            
            v_diff = v_after_compare - v_before_compare
            v_abs_diff = np.abs(v_diff)
        else:
            v_diff = np.array([])
            v_abs_diff = np.array([])
        
        # Compute statistics
        result = {
            'base_text': base_text,
            'added_token': added_token,
            'new_text': new_text,
            'tokens_before': tokens_before,
            'tokens_after': tokens_after,
            'n_positions': n_before,
            'n_velocities': n_v_before,
            
            # Position changes
            'x_diff': x_diff,
            'x_max_diff': float(x_abs_diff.max()) if x_abs_diff.size > 0 else 0,
            'x_mean_diff': float(x_abs_diff.mean()) if x_abs_diff.size > 0 else 0,
            'x_per_position_max': x_abs_diff.max(axis=1) if x_abs_diff.size > 0 else np.array([]),
            'x_per_position_mean': x_abs_diff.mean(axis=1) if x_abs_diff.size > 0 else np.array([]),
            
            # Velocity changes
            'v_diff': v_diff,
            'v_max_diff': float(v_abs_diff.max()) if v_abs_diff.size > 0 else 0,
            'v_mean_diff': float(v_abs_diff.mean()) if v_abs_diff.size > 0 else 0,
            'v_per_position_max': v_abs_diff.max(axis=1) if v_abs_diff.size > 0 else np.array([]),
            'v_per_position_mean': v_abs_diff.mean(axis=1) if v_abs_diff.size > 0 else np.array([]),
            
            # Relative changes (normalized by magnitude)
            'x_magnitudes': np.linalg.norm(x_before, axis=1),
            'v_magnitudes': np.linalg.norm(v_before, axis=1) if n_v_before > 0 else np.array([]),
        }
        
        # Compute relative differences
        if result['x_magnitudes'].size > 0:
            x_diff_norms = np.linalg.norm(x_diff, axis=1)
            result['x_relative_diff'] = x_diff_norms / (result['x_magnitudes'] + 1e-8)

            x_cos_sims = []
            for i in range(len(x_before_compare)):
                x1 = x_before_compare[i]
                x2 = x_after_compare[i]
                x_cos_sim = np.dot(x1, x2) / (np.linalg.norm(x1) * np.linalg.norm(x2) + 1e-8)
                x_cos_sims.append(x_cos_sim)
            result['x_cosine_similarity'] = np.array(x_cos_sims)
        
        if result['v_magnitudes'].size > 0 and v_diff.size > 0:
            v_diff_norms = np.linalg.norm(v_diff, axis=1)
            result['v_relative_diff'] = v_diff_norms / (result['v_magnitudes'] + 1e-8)
        
        # Cosine similarity (direction preservation)
        if v_diff.size > 0:
            cos_sims = []
            for i in range(len(v_before)):
                v1 = v_before[i]
                v2 = v_after[i]
                cos_sim = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
                cos_sims.append(cos_sim)
            result['v_cosine_similarity'] = np.array(cos_sims)
        
        if verbose:
            self._print_comparison(result)
        
        return result
    
    def _print_comparison(self, result: dict):
        """Print comparison results."""
        print(f"\n{'='*70}")
        print(f"CONTEXT CHANGE ANALYSIS")
        print(f"{'='*70}")
        print(f"Base:  '{result['base_text']}'")
        print(f"Added: '{result['added_token']}'")
        print(f"New:   '{result['new_text']}'")
        print(f"Positions: {result['n_positions']}, Velocities: {result['n_velocities']}")
        
        print(f"\n{'─'*70}")
        print(f"POSITION (x) CHANGES:")
        print(f"{'─'*70}")
        print(f"  Max |Δx|:  {result['x_max_diff']:.6f}")
        print(f"  Mean |Δx|: {result['x_mean_diff']:.6f}")

        if 'x_cosine_similarity' in result:
            print(f"  Position Direction (cosine similarity):")
            for i, cos_sim in enumerate(result['x_cosine_similarity']):
                token = result['tokens_before'][i]
                status = "✓" if cos_sim > 0.999 else "⚠" if cos_sim > 0.99 else "✗"
                print(f"    {i}: '{token}' -> cos={cos_sim:.4f} {status}")
        
        if 'x_relative_diff' in result:
            print(f"  Relative |Δx|/|x|:")
            for i, (rel_diff, token) in enumerate(zip(result['x_relative_diff'], result['tokens_before'])):
                status = "✓" if rel_diff < 0.01 else "⚠" if rel_diff < 0.1 else "✗"
                print(f"    {i}: '{token}' -> {rel_diff:.4f} ({rel_diff*100:.2f}%) {status}")
        
        print(f"\n{'─'*70}")
        print(f"VELOCITY (v) CHANGES:")
        print(f"{'─'*70}")
        print(f"  Max |Δv|:  {result['v_max_diff']:.6f}")
        print(f"  Mean |Δv|: {result['v_mean_diff']:.6f}")
        
        if 'v_relative_diff' in result:
            print(f"  Relative |Δv|/|v|:")
            for i, rel_diff in enumerate(result['v_relative_diff']):
                token_from = result['tokens_before'][i]
                token_to = result['tokens_before'][i+1] if i+1 < len(result['tokens_before']) else "?"
                status = "✓" if rel_diff < 0.01 else "⚠" if rel_diff < 0.1 else "✗"
                print(f"    {i}: '{token_from}'->'{token_to}' -> {rel_diff:.4f} ({rel_diff*100:.2f}%) {status}")
        
        if 'v_cosine_similarity' in result:
            print(f"\n  Velocity Direction (cosine similarity):")
            for i, cos_sim in enumerate(result['v_cosine_similarity']):
                token_from = result['tokens_before'][i]
                token_to = result['tokens_before'][i+1] if i+1 < len(result['tokens_before']) else "?"
                status = "✓" if cos_sim > 0.99 else "⚠" if cos_sim > 0.9 else "✗"
                print(f"    {i}: '{token_from}'->'{token_to}' -> cos={cos_sim:.4f} {status}")
        
        # Summary
        print(f"\n{'─'*70}")
        print(f"SUMMARY:")
        print(f"{'─'*70}")
        
        x_stable = result['x_max_diff'] < 0.01
        v_stable = result['v_max_diff'] < 0.01
        
        if x_stable and v_stable:
            print(f"  ✅ CAUSAL MODEL: Both x and v are stable")
        elif v_stable and not x_stable:
            print(f"  ⚠️  SEMI-STABLE: v is stable but x changes")
            print(f"     This is interesting - velocity field is consistent!")
        elif 'v_cosine_similarity' in result and np.mean(result['v_cosine_similarity']) > 0.9:
            print(f"  ⚠️  DIRECTION STABLE: v direction preserved, magnitude changes")
            print(f"     Mean cosine similarity: {np.mean(result['v_cosine_similarity']):.4f}")
        else:
            print(f"  ❌ NON-CAUSAL: Both x and v change significantly")
    
    def comprehensive_test(
        self,
        test_cases: Optional[List[Tuple[str, str]]] = None,
        verbose: bool = True
    ) -> dict:
        """Run comprehensive stability tests."""
        if test_cases is None:
            test_cases = [
                ("The cat sat", " on"),
                ("The cat sat", " down"),
                ("The cat sat on the", " mat"),
                ("The cat sat on the", " floor"),
                ("Machine learning", " is"),
                ("Machine learning", " has"),
                ("The meaning of", " life"),
                ("The meaning of", " love"),
                ("Hello", " world"),
                ("Hello", " there"),
            ]
        
        print("\n" + "=" * 70)
        print("COMPREHENSIVE VELOCITY STABILITY TEST")
        print("=" * 70)
        
        all_results = []
        
        for base_text, added_token in test_cases:
            result = self.compare_context_change(base_text, added_token, verbose=verbose)
            all_results.append(result)
        
        # Aggregate statistics
        x_max_diffs = [r['x_max_diff'] for r in all_results]
        v_max_diffs = [r['v_max_diff'] for r in all_results]
        
        all_v_relative = []
        all_v_cosine = []
        for r in all_results:
            if 'v_relative_diff' in r:
                all_v_relative.extend(r['v_relative_diff'].tolist())
            if 'v_cosine_similarity' in r:
                all_v_cosine.extend(r['v_cosine_similarity'].tolist())
        
        print("\n" + "=" * 70)
        print("AGGREGATE STATISTICS")
        print("=" * 70)
        
        print(f"\nPosition (x) stability:")
        print(f"  Max |Δx| across all tests: {max(x_max_diffs):.6f}")
        print(f"  Mean of max |Δx|: {np.mean(x_max_diffs):.6f}")
        
        print(f"\nVelocity (v) stability:")
        print(f"  Max |Δv| across all tests: {max(v_max_diffs):.6f}")
        print(f"  Mean of max |Δv|: {np.mean(v_max_diffs):.6f}")
        
        if all_v_relative:
            print(f"\nVelocity relative change |Δv|/|v|:")
            print(f"  Mean: {np.mean(all_v_relative):.4f} ({np.mean(all_v_relative)*100:.2f}%)")
            print(f"  Median: {np.median(all_v_relative):.4f}")
            print(f"  Max: {np.max(all_v_relative):.4f}")
            print(f"  % under 1%: {100*np.mean(np.array(all_v_relative) < 0.01):.1f}%")
            print(f"  % under 10%: {100*np.mean(np.array(all_v_relative) < 0.1):.1f}%")
        
        if all_v_cosine:
            print(f"\nVelocity direction (cosine similarity):")
            print(f"  Mean: {np.mean(all_v_cosine):.4f}")
            print(f"  Median: {np.median(all_v_cosine):.4f}")
            print(f"  Min: {np.min(all_v_cosine):.4f}")
            print(f"  % > 0.99: {100*np.mean(np.array(all_v_cosine) > 0.99):.1f}%")
            print(f"  % > 0.9: {100*np.mean(np.array(all_v_cosine) > 0.9):.1f}%")
        
        return {
            'results': all_results,
            'x_max_diffs': x_max_diffs,
            'v_max_diffs': v_max_diffs,
            'v_relative_all': all_v_relative,
            'v_cosine_all': all_v_cosine
        }
    
    def test_sequential_growth(
        self,
        base_text: str,
        tokens_to_add: List[str],
        verbose: bool = True
    ) -> dict:
        """
        Test stability as we sequentially add tokens.
        
        Example:
            base_text = "The"
            tokens_to_add = [" cat", " sat", " on", " the", " mat"]
            
        Tracks how x and v change at each step.
        """
        print(f"\n{'='*70}")
        print(f"SEQUENTIAL GROWTH TEST")
        print(f"{'='*70}")
        print(f"Base: '{base_text}'")
        print(f"Adding: {tokens_to_add}")
        
        current_text = base_text
        history = []
        
        for i, token in enumerate(tokens_to_add):
            print(f"\n{'─'*70}")
            print(f"Step {i+1}: Adding '{token}'")
            
            result = self.compare_context_change(current_text, token, verbose=verbose)
            history.append(result)
            
            current_text = current_text + token
        
        # Visualize
        self._visualize_sequential_growth(history)
        
        return {
            'history': history,
            'final_text': current_text
        }
    
    def _visualize_sequential_growth(self, history: List[dict]):
        """Visualize sequential growth results."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        steps = range(1, len(history) + 1)
        
        # 1. Max x difference per step
        ax = axes[0, 0]
        x_max_diffs = [h['x_max_diff'] for h in history]
        ax.bar(steps, x_max_diffs, color='blue', alpha=0.7)
        ax.axhline(0.01, color='g', linestyle='--', label='1% threshold')
        ax.set_xlabel('Step')
        ax.set_ylabel('Max |Δx|')
        ax.set_title('Position Change per Step')
        ax.legend()
        
        # 2. Max v difference per step
        ax = axes[0, 1]
        v_max_diffs = [h['v_max_diff'] for h in history]
        ax.bar(steps, v_max_diffs, color='orange', alpha=0.7)
        ax.axhline(0.01, color='g', linestyle='--', label='1% threshold')
        ax.set_xlabel('Step')
        ax.set_ylabel('Max |Δv|')
        ax.set_title('Velocity Change per Step')
        ax.legend()
        
        # 3. Per-position x relative diff (heatmap)
        ax = axes[1, 0]
        
        # Build matrix
        max_positions = max(len(h['x_relative_diff']) for h in history if 'x_relative_diff' in h)
        x_rel_matrix = np.full((len(history), max_positions), np.nan)
        
        for i, h in enumerate(history):
            if 'x_relative_diff' in h:
                n = len(h['x_relative_diff'])
                x_rel_matrix[i, :n] = h['x_relative_diff']
        
        im = ax.imshow(x_rel_matrix, aspect='auto', cmap='Reds', vmin=0, vmax=0.1)
        ax.set_xlabel('Position')
        ax.set_ylabel('Step')
        ax.set_title('Relative Position Change |Δx|/|x|')
        plt.colorbar(im, ax=ax)
        
        # 4. Per-position v cosine similarity (heatmap)
        ax = axes[1, 1]
        
        max_v_positions = max(len(h.get('v_cosine_similarity', [])) for h in history)
        if max_v_positions > 0:
            v_cos_matrix = np.full((len(history), max_v_positions), np.nan)
            
            for i, h in enumerate(history):
                if 'v_cosine_similarity' in h:
                    n = len(h['v_cosine_similarity'])
                    v_cos_matrix[i, :n] = h['v_cosine_similarity']
            
            im = ax.imshow(v_cos_matrix, aspect='auto', cmap='RdYlGn', vmin=0.8, vmax=1.0)
            ax.set_xlabel('Position')
            ax.set_ylabel('Step')
            ax.set_title('Velocity Direction Preservation (cosine sim)')
            plt.colorbar(im, ax=ax)
        
        plt.tight_layout()
        plt.savefig('velocity_stability.png', dpi=150)
        plt.show()
    
    def compare_multiple_futures(
        self,
        base_text: str,
        candidate_tokens: List[str],
        verbose: bool = True
    ) -> dict:
        """
        Compare how different next tokens affect previous velocities.
        
        This helps understand: Do different continuations preserve
        the velocity field similarly?
        """
        print(f"\n{'='*70}")
        print(f"MULTIPLE FUTURES COMPARISON")
        print(f"{'='*70}")
        print(f"Base: '{base_text}'")
        print(f"Candidates: {candidate_tokens}")
        
        # Get base trajectory
        x_base, tokens_base = self.get_embeddings(base_text)
        v_base, _ = self.get_velocities(base_text)
        
        results = []
        
        for token in candidate_tokens:
            result = self.compare_context_change(base_text, token, verbose=False)
            result['candidate'] = token
            results.append(result)
        
        # Compare across candidates
        print(f"\n{'─'*70}")
        print(f"COMPARISON ACROSS CANDIDATES")
        print(f"{'─'*70}")
        
        print(f"\n{'Token':<15} {'Max|Δx|':>10} {'Max|Δv|':>10} {'MeanCosSim':>12}")
        print("-" * 50)
        
        for r in results:
            cos_sim_mean = np.mean(r.get('v_cosine_similarity', [0]))
            print(f"{r['candidate']:<15} {r['x_max_diff']:>10.4f} {r['v_max_diff']:>10.4f} {cos_sim_mean:>12.4f}")
        
        # Analyze variance across candidates
        x_diffs = [r['x_max_diff'] for r in results]
        v_diffs = [r['v_max_diff'] for r in results]
        
        print(f"\nVariance across candidates:")
        print(f"  x diff variance: {np.var(x_diffs):.6f}")
        print(f"  v diff variance: {np.var(v_diffs):.6f}")
        
        # Are velocity changes consistent regardless of which token we add?
        if np.var(v_diffs) < 0.0001:
            print(f"  ✅ Velocity changes are consistent across candidates!")
        else:
            print(f"  ⚠️  Velocity changes vary by candidate")
        
        # Visualize
        self._visualize_multiple_futures(base_text, results)
        
        return {
            'base_text': base_text,
            'results': results,
            'x_base': x_base,
            'v_base': v_base
        }
    
    def _visualize_multiple_futures(self, base_text: str, results: List[dict]):
        """Visualize multiple futures comparison."""
        n_candidates = len(results)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        candidates = [r['candidate'] for r in results]
        
        # 1. Max |Δx| per candidate
        ax = axes[0]
        x_diffs = [r['x_max_diff'] for r in results]
        ax.bar(range(n_candidates), x_diffs, color='blue', alpha=0.7)
        ax.set_xticks(range(n_candidates))
        ax.set_xticklabels(candidates, rotation=45, ha='right')
        ax.set_ylabel('Max |Δx|')
        ax.set_title('Position Change by Candidate')
        ax.axhline(np.mean(x_diffs), color='r', linestyle='--', label=f'Mean={np.mean(x_diffs):.4f}')
        ax.legend()
        
        # 2. Max |Δv| per candidate
        ax = axes[1]
        v_diffs = [r['v_max_diff'] for r in results]
        ax.bar(range(n_candidates), v_diffs, color='orange', alpha=0.7)
        ax.set_xticks(range(n_candidates))
        ax.set_xticklabels(candidates, rotation=45, ha='right')
        ax.set_ylabel('Max |Δv|')
        ax.set_title('Velocity Change by Candidate')
        ax.axhline(np.mean(v_diffs), color='r', linestyle='--', label=f'Mean={np.mean(v_diffs):.4f}')
        ax.legend()
        
        # 3. Mean cosine similarity per candidate
        ax = axes[2]
        cos_sims = [np.mean(r.get('v_cosine_similarity', [0])) for r in results]
        ax.bar(range(n_candidates), cos_sims, color='green', alpha=0.7)
        ax.set_xticks(range(n_candidates))
        ax.set_xticklabels(candidates, rotation=45, ha='right')
        ax.set_ylabel('Mean Cosine Similarity')
        ax.set_title('Velocity Direction Preservation')
        ax.axhline(0.9, color='r', linestyle='--', label='0.9 threshold')
        ax.set_ylim(0.5, 1.0)
        ax.legend()
        
        plt.suptitle(f"Stability comparison for '{base_text}' + [candidates]")
        plt.tight_layout()
        plt.savefig('multiple_futures.png', dpi=150)
        plt.show()


#%% Detailed position-by-position analysis
def analyze_position_pattern(checker: VelocityStabilityChecker, base_text: str, added_token: str):
    """
    Analyze which positions change most and if there's a pattern.
    
    Hypothesis: Maybe only the LAST few positions change significantly?
    """
    result = checker.compare_context_change(base_text, added_token, verbose=False)
    
    print(f"\n{'='*70}")
    print(f"POSITION-BY-POSITION ANALYSIS")
    print(f"{'='*70}")
    print(f"'{base_text}' + '{added_token}'")
    
    if 'x_relative_diff' not in result:
        print("Not enough positions to analyze")
        return
    
    x_rel = result['x_relative_diff']
    tokens = result['tokens_before']
    n = len(x_rel)
    
    print(f"\nPosition analysis (relative change |Δx|/|x|):")
    print(f"{'Pos':<5} {'Token':<15} {'RelDiff':<10} {'FromEnd':<10} {'Bar'}")
    print("-" * 60)
    
    for i, (rel_diff, token) in enumerate(zip(x_rel, tokens)):
        from_end = n - i
        bar = "█" * int(min(rel_diff * 100, 50))
        print(f"{i:<5} {token:<15} {rel_diff:.4f}     {from_end:<10} {bar}")
    
    # Check pattern: do last positions change more?
    if n > 3:
        first_half_mean = np.mean(x_rel[:n//2])
        second_half_mean = np.mean(x_rel[n//2:])
        last_3_mean = np.mean(x_rel[-3:]) if n >= 3 else x_rel[-1]
        
        print(f"\nPattern analysis:")
        print(f"  First half mean:  {first_half_mean:.4f}")
        print(f"  Second half mean: {second_half_mean:.4f}")
        print(f"  Last 3 mean:      {last_3_mean:.4f}")
        
        if last_3_mean > 2 * first_half_mean:
            print(f"  → Last positions change MORE (expected for bidirectional)")
        elif last_3_mean < first_half_mean:
            print(f"  → Last positions change LESS (unexpected)")
        else:
            print(f"  → Uniform change across positions")
    
    # Same for velocities
    if 'v_relative_diff' in result and len(result['v_relative_diff']) > 0:
        v_rel = result['v_relative_diff']
        print(f"\nVelocity analysis (relative change |Δv|/|v|):")
        for i, rel_diff in enumerate(v_rel):
            bar = "█" * int(min(rel_diff * 100, 50))
            print(f"  v[{i}]: {rel_diff:.4f} {bar}")


#%% Main
if __name__ == "__main__":
    print("=" * 70)
    print("VELOCITY STABILITY CHECKER")
    print("=" * 70)
    
    checker = VelocityStabilityChecker(
        model_name="nvidia/llama-nemotron-embed-vl-1b-v2",
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    # Single comparison
    print("\n" + "=" * 70)
    print("SINGLE COMPARISON TEST")
    print("=" * 70)
    checker.compare_context_change("The cat sat on the", " mat")
    
    # Position pattern analysis
    print("\n" + "=" * 70)
    print("POSITION PATTERN ANALYSIS")
    print("=" * 70)
    analyze_position_pattern(checker, "The cat sat on the", " mat")
    
    # Comprehensive test
    print("\n" + "=" * 70)
    print("COMPREHENSIVE TEST")
    print("=" * 70)
    checker.comprehensive_test(verbose=False)
    
    # Sequential growth
    print("\n" + "=" * 70)
    print("SEQUENTIAL GROWTH TEST")
    print("=" * 70)
    checker.test_sequential_growth(
        "The",
        [" cat", " sat", " on", " the", " mat"]
    )
    
    # Multiple futures
    print("\n" + "=" * 70)
    print("MULTIPLE FUTURES TEST")
    print("=" * 70)
    checker.compare_multiple_futures(
        "The cat sat on the",
        [" mat", " floor", " couch", " bed", " table", " ground"]
    )
    
    print("\nDone!")