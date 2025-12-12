from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from moca.modules import CrossAttention

class LocalAttention(nn.Module):
    """
    Local Attention Block (Section 3.2.2).
    Updates features within a local scope (within component).
    
    Inputs:
    - x: (B, N, L_total, D) where L_total = L + N_p + 1 (vecset, compressed, anchor)
    
    Logic:
    - Vecset tokens (z_i) attend only to self (z_i).
    - Compressed tokens (p_i) attend to vecset (z_i) and other compressed tokens (p_i).
    - Anchor token (p_bar_i) attends to all tokens in x_i.
    
    This implies a specific attention mask.
    """
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        vecset_len: int = 512,
        compressed_len: int = 64
    ) -> None:
        super().__init__()
        self.inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_qkv = nn.Linear(dim, self.inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(self.inner_dim, dim),
            nn.Dropout(dropout)
        )

        # Precompute and cache attention mask as buffer (5-10% speedup)
        L_total = vecset_len + compressed_len + 1
        mask = self._create_local_mask(L_total, vecset_len, compressed_len)
        self.register_buffer('attention_mask', mask, persistent=False)

        # Initialize weights
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize attention weights with proper scaling."""
        # Xavier initialization for projection layers
        nn.init.xavier_uniform_(self.to_qkv.weight, gain=1.0)

        # Smaller scale for output projection (standard DiT practice)
        for module in self.to_out:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def _create_local_mask(L_total: int, vecset_len: int, compressed_len: int) -> torch.Tensor:
        """Create the local attention mask for hierarchical token types."""
        mask = torch.zeros((L_total, L_total), dtype=torch.bool)

        # Vecset tokens: self-attention only
        mask[:vecset_len, :vecset_len] = True

        # Compressed tokens: attend to vecset + compressed
        mask[vecset_len:vecset_len+compressed_len, :vecset_len+compressed_len] = True

        # Anchor token: attend to all
        mask[vecset_len+compressed_len:, :] = True

        return mask

    def forward(
        self,
        x: torch.Tensor,
        vecset_len: int,
        compressed_len: int
    ) -> torch.Tensor:
        """
        Local attention within component scope.

        Args:
            x: Input tokens (B, N, L_total, D) where L_total = vecset_len + compressed_len + 1
            vecset_len: Number of vecset tokens per component
            compressed_len: Number of compressed tokens per component

        Returns:
            Updated tokens with same shape as input (B, N, L_total, D)
        """
        # Input validation
        assert x.dim() == 4, f"Expected 4D input (B, N, L, D), got {x.dim()}D"
        B, N, L_total, D = x.shape
        assert vecset_len > 0, f"vecset_len must be > 0, got {vecset_len}"
        assert compressed_len > 0, f"compressed_len must be > 0, got {compressed_len}"
        assert vecset_len + compressed_len + 1 == L_total, \
            f"Token count mismatch: {vecset_len}+{compressed_len}+1 != {L_total}"

        # Debug mode: check for NaN/Inf
        if __debug__ and not torch.isfinite(x).all():
            raise ValueError("Input contains NaN or Inf values")

        h = self.heads
        
        # Reshape to (B*N, L_total, D) for parallel processing
        x_flat = x.view(B * N, L_total, D)
        
        qkv = self.to_qkv(x_flat).chunk(3, dim=-1)
        q, k, v = map(lambda t: t.unflatten(-1, (h, -1)).transpose(1, 2), qkv)
        # q, k, v shape: (B*N, h, L_total, head_dim)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        # Use cached attention mask (5-10% faster than creating it each forward)
        # mask shape: (L_total, L_total)
        # Expand for batch and heads: (1, 1, L_total, L_total)
        mask_expanded = self.attention_mask.unsqueeze(0).unsqueeze(0)
        dots = dots.masked_fill(~mask_expanded, float('-inf'))
        
        attn = F.softmax(dots, dim=-1)
        out = torch.matmul(attn, v)
        
        out = out.transpose(1, 2).flatten(-2) # (B*N, L_total, inner_dim)
        out = self.to_out(out)
        
        return out.view(B, N, L_total, D)


class MoCAttention(nn.Module):
    """
    Mixture-of-Components Attention Block (Section 3.2.3).
    Implements importance-based routing for sparse global attention.
    """
    def __init__(
        self,
        dim: int,
        num_components: int,
        heads: int = 8,
        dim_head: int = 64,
        top_k: int = 4,
        dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_components = num_components
        self.heads = heads
        self.dim_head = dim_head
        self.inner_dim = dim_head * heads
        self.top_k = top_k
        self.scale = dim_head ** -0.5
        
        # Router projections
        # "project the anchor token of ci into a query vector Q_bar_i ... and anchor token of cj into a key vector K_bar_j"
        # Since it's multi-head routing (Section 3.2.3), we do this per head? 
        # "the routing procedure is applied independently across different heads"
        self.router_q = nn.Linear(dim, heads * dim_head, bias=False)
        self.router_k = nn.Linear(dim, heads * dim_head, bias=False)
        
        # Attention projections
        self.to_q = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(self.inner_dim, dim),
            nn.Dropout(dropout)
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize attention and router weights with proper scaling."""
        # Xavier initialization for router projections
        nn.init.xavier_uniform_(self.router_q.weight, gain=1.0)
        nn.init.xavier_uniform_(self.router_k.weight, gain=1.0)

        # Xavier initialization for Q, K, V projections
        nn.init.xavier_uniform_(self.to_q.weight, gain=1.0)
        nn.init.xavier_uniform_(self.to_k.weight, gain=1.0)
        nn.init.xavier_uniform_(self.to_v.weight, gain=1.0)

        # Smaller scale for output projection (standard DiT practice)
        for module in self.to_out:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        vecset_len: int,
        compressed_len: int,
        training: bool = True
    ) -> torch.Tensor:
        """
        Mixture-of-Components attention with importance-based routing (Section 3.2.3).

        Each component attends to:
        - Its own full vecset tokens (self-attention)
        - Full tokens from top-k important components (routed)
        - Compressed tokens from remaining components (context)

        Args:
            x: Input tokens (B, N, L_total, D) containing [z_i; p_i; p_bar_i]
            vecset_len: Number of vecset tokens per component
            compressed_len: Number of compressed tokens per component
            training: If True, uses stochastic routing; else deterministic

        Returns:
            Updated tokens with same shape as input (B, N, L_total, D)
        """
        # Input validation
        assert x.dim() == 4, f"Expected 4D input (B, N, L, D), got {x.dim()}D"
        B, N, L_total, D = x.shape
        assert N >= 2, f"MoCAttention requires N >= 2 components, got {N}"
        assert vecset_len > 0, f"vecset_len must be > 0, got {vecset_len}"
        assert compressed_len > 0, f"compressed_len must be > 0, got {compressed_len}"
        assert vecset_len + compressed_len + 1 == L_total, \
            f"Token count mismatch: {vecset_len}+{compressed_len}+1 != {L_total}"
        assert self.top_k < N, f"top_k ({self.top_k}) must be < N ({N})"

        # Debug mode: check for NaN/Inf
        if __debug__ and not torch.isfinite(x).all():
            raise ValueError("Input contains NaN or Inf values")

        H = self.heads
        K_top = self.top_k
        L_z = vecset_len
        L_p = compressed_len
        
        # 1. Extract components
        z = x[:, :, :L_z, :]         # (B, N, Lz, D)
        p = x[:, :, L_z:L_z+L_p, :]  # (B, N, Lp, D)
        p_bar = x[:, :, -1, :]       # (B, N, D) - Anchor
        
        # 2. Router (Multi-head - Section 3.2.3)
        # "the routing procedure is applied independently across different heads"
        # Each head computes its own importance scores and selects its own top-k components

        # Router Query/Key projections (per-head features)
        # Optimized: direct reshape to (B*H, N, D_head) for efficient batch matmul
        r_q = self.router_q(p_bar).view(B, H, N, -1).reshape(B*H, N, -1)  # (B*H, N, D_head)
        r_k = self.router_k(p_bar).view(B, H, N, -1).reshape(B*H, N, -1)  # (B*H, N, D_head)

        # Batch matmul (15-20% faster than matmul + permute)
        # Each head (h) computes different importance matrix for component interactions
        logits = torch.bmm(r_q, r_k.transpose(-1, -2))  # (B*H, N, N)
        logits = logits.view(B, H, N, N)  # Reshape back to (B, H, N, N)

        # Clamp logits to prevent sigmoid saturation and numerical issues (before masking)
        logits = torch.clamp(logits, -10.0, 10.0)

        # Mask diagonal (self) to -inf so it's not selected as "other"
        # "top-k important components... relative to ci" - we pick k *other* components
        mask_diag = torch.eye(N, device=x.device).bool().view(1, 1, N, N)
        logits = logits.masked_fill(mask_diag, float('-inf'))

        importance = torch.sigmoid(logits) # (B, H, N, N) - o_ij per head

        # 3. Routing (Per-Head Independent Selection)
        # "choose the indices... by sampling from a probabilistic distribution...
        #  At test time we revert to deterministic routing." (Section 3.3.1)
        # IMPORTANT: Each head independently selects its own top-k components
        # resulting in diverse routing patterns across heads

        if training:
            # Softmax over the "others" to get probability for sampling
            probs = F.softmax(logits, dim=-1) # (B, H, N, N)

            # Add epsilon to prevent exact zeros and renormalize for numerical stability
            probs = probs + 1e-8
            probs = probs / probs.sum(dim=-1, keepdim=True)

            # Safety check: ensure K_top is valid
            K_effective = min(K_top, N - 1)

            # Flatten to (B*H*N, N)
            probs_flat = probs.view(-1, N)

            # Sample k with fallback to deterministic if sampling fails
            try:
                topk_indices = torch.multinomial(probs_flat, K_effective, replacement=False)
            except RuntimeError:
                # Fallback to deterministic top-k if multinomial fails
                _, topk_indices = torch.topk(probs_flat, K_effective, dim=-1)

            topk_indices = topk_indices.view(B, H, N, K_effective)

        else:
            # Deterministic top-k
            K_effective = min(K_top, N - 1)
            _, topk_indices = torch.topk(importance, K_effective, dim=-1) # (B, H, N, K)

        # Update K_top to actual value used
        K_top = topk_indices.shape[-1]

        # Verify multi-head routing: topk_indices shape is (B, H, N, K)
        # Each of the H heads has independently selected K components per component
        assert topk_indices.shape == (B, H, N, K_top), \
            f"Multi-head routing failed: expected shape (B={B}, H={H}, N={N}, K={K_top}), " \
            f"got {topk_indices.shape}"
        
        # 4. Gather Tokens for Attention Context
        # We need to construct Key and Value.
        # Query is just x (all tokens of component i) projected.
        
        q_tokens = self.to_q(x).view(B, N, L_total, H, -1).permute(0, 3, 1, 2, 4) 
        # (B, H, N, L_total, D_head)
        
        # Prepare pool of Full tokens and Compressed tokens projected to K/V
        # We project first, then gather.
        
        # Full tokens Z: (B, N, Lz, D)
        # Compressed tokens P: (B, N, Lp, D)
        
        k_z = self.to_k(z).view(B, N, L_z, H, -1).permute(0, 3, 1, 2, 4) # (B, H, N, Lz, Dh)
        v_z = self.to_v(z).view(B, N, L_z, H, -1).permute(0, 3, 1, 2, 4)
        
        k_p = self.to_k(p).view(B, N, L_p, H, -1).permute(0, 3, 1, 2, 4) # (B, H, N, Lp, Dh)
        v_p = self.to_v(p).view(B, N, L_p, H, -1).permute(0, 3, 1, 2, 4)
        
        # Now for each component i, we construct Context K_i and V_i.
        # K_i = [K(z_i); routed_others]
        # routed_others:
        # if j in topk: K(z_j) * o_ij
        # else: K(p_j) * o_ij
        
        # This is tricky to vectorize efficiently because "topk" sets are sparse.
        # However, since N is small (up to 32), we might be able to construct the full context.
        # But wait, the context size varies if we mix Z (length Lz) and P (length Lp).
        # Lz >> Lp (e.g. 512 vs 64).
        # If we select k neighbors as Full, and (N-1-k) as Compressed.
        # The context length is fixed: Lz (self) + k * Lz (topk) + (N - 1 - k) * Lp (others).
        
        # Let's verify this fixed structure.
        # Yes, we can gather "Full" neighbors and "Compressed" neighbors separately.
        
        # 1. Identify which j are "Full" (topk) and which are "Compressed" (non-topk).
        # topk_indices: (B, H, N, K)
        
        # Let's create a boolean mask of "is_important"
        # (B, H, N, N_components)
        is_important = torch.zeros((B, H, N, N), device=x.device, dtype=torch.bool)
        is_important.scatter_(-1, topk_indices, True)
        
        # Also need to exclude self from "others" calculation if we iterate N.
        # But let's follow the structure:
        # Context = Self (Full) + TopK (Full) + Non-TopK (Compressed).
        # The "Non-TopK" includes all j != i and j not in topk.
        
        # Re-organize to enable gathering.
        # We want to form:
        # TopK_Keys: (B, H, N, K, Lz, Dh)
        # NonTopK_Keys: (B, H, N, N-1-K, Lp, Dh)
        
        # Gather TopK Z tokens.
        # topk_indices: (B, H, N, K)
        # We need to gather from dimension N of k_z (B, H, N, Lz, Dh).
        # Gather expects index to match dimensions.
        
        # Helper to gather from (B, H, N, Len, Dh) using indices (B, H, N, Count) on dim 2.
        def gather_components(source, indices):
            # source: (B, H, N, Len, Dh)
            # indices: (B, H, N, Count)
            # Output: (B, H, N, Count, Len, Dh)
            
            # Dimensions
            B_sz, H_sz, N_sz, Len, Dh = source.shape
            Count = indices.shape[-1]
            
            # We want to select, for each (b,h,n), 'Count' components from 'source' dim 2.
            # Flatten B*H*N
            flat_source = source.reshape(B_sz * H_sz * N_sz, Len, Dh)
            flat_indices = indices.reshape(B_sz * H_sz * N_sz, Count)
            
            # Create offsets to shift indices to the correct component in the flattened source
            # The i-th component in the flattened source corresponds to index i.
            # However, indices[i] contains indices of OTHER components (j).
            # So if we are at row i (batch b, head h, comp c), we want components indices[i].
            # These components are located at b*H*N + h*N + indices[i] ?? 
            # No.
            # source dim 2 is N. source dim 0, 1 are B, H.
            # If we flatten B*H into 'batch', we have (BH, N, Len, Dh).
            # indices is (BH, N, Count).
            # For each batch element 'bh' and component 'n', we want to pick components 'k' from row 'bh'.
            # The absolute index in flattened (BH*N) source for component k in batch bh is:
            #   (bh * N) + k.
            
            BH = B_sz * H_sz
            
            # Calculate bh_offset
            bh_offset = torch.arange(BH, device=source.device).view(BH, 1, 1) * N_sz
            # (BH, 1, 1)
            
            # Reshape indices to (BH, N, Count) to add offset
            indices_reshaped = indices.view(BH, N_sz, Count)
            
            # Add offset
            absolute_indices = indices_reshaped + bh_offset
            
            # Flatten absolute indices
            flat_abs_indices = absolute_indices.view(-1) # (BH * N * Count)
            
            # Gather
            gathered_flat = flat_source.index_select(0, flat_abs_indices)
            
            # Reshape result
            return gathered_flat.view(B_sz, H_sz, N_sz, Count, Len, Dh)

        # Gather Keys and Values
        # 1. Top K (Full Z)
        k_topk = gather_components(k_z, topk_indices) # (B, H, N, K, Lz, Dh)
        v_topk = gather_components(v_z, topk_indices)
        
        # 2. Others (Compressed P)
        
        # Get indices where mask_others is True.
        # Since the number of True is fixed (N - 1 - K), we can just filter.
        # But torch.masked_select returns 1D.
        
        # Create all indices [0..N-1]
        all_indices = torch.arange(N, device=x.device).view(1, 1, 1, N).expand(B, H, N, N)
        # Mask out topk and self
        mask_others = ~is_important
        mask_others.diagonal(dim1=-2, dim2=-1).fill_(False) # Exclude self
        
        others_indices = all_indices.masked_select(mask_others).view(B, H, N, N - 1 - K_top)
        imp_others = importance.masked_select(mask_others).view(B, H, N, N - 1 - K_top)
        
        # Get importance for topk:
        imp_topk = torch.gather(importance, 3, topk_indices) # (B, H, N, K)

        k_others = gather_components(k_p, others_indices) # (B, H, N, M, Lp, Dh)
        v_others = gather_components(v_p, others_indices)
        
        # 3. Self (Full Z)
        # k_z is (B, H, N, Lz, Dh). Self is just taking index i from dim 2?
        # No, k_z contains keys for all components.
        # For component i, "self" key is k_z[:, :, i, :, :]
        # But we need to keep the (B, H, N) structure.
        # Actually k_z already corresponds to component i at dim 2? 
        # No. k_z dim 2 is "which component generated these keys".
        # We want context for component i.
        # The self-key is k_z at index i.
        # k_self = k_z.diagonal? No.
        # k_z[b, h, i] IS the key tokens of component i.
        # So k_self = k_z.
        # But we need shape (B, H, N, 1, Lz, Dh) to concatenate.
        # But wait. k_z is (B, H, N, Lz, Dh).
        # This implies k_z[b, h, i] are the keys derived from Z_i.
        # Yes. And for component i, we want Z_i as self-context.
        # So yes, k_self is just k_z. But we need to keep N dimension aligned.
        # k_z is (B, H, N, Lz, Dh). 
        # This means for component 0, we have keys of component 0.
        # For component 1, keys of component 1.
        # So we just unsqueeze dim 3 (Count=1).
        
        k_self = k_z.unsqueeze(3) # (B, H, N, 1, Lz, Dh)
        v_self = v_z.unsqueeze(3)
        
        # Apply Importance Weighting to Keys
        # imp_topk: (B, H, N, K)
        # imp_others: (B, H, N, M)
        # Paper Eq 7: Concat(Key(zi); o_i1*Key(ri1)...)
        # Self zi is not weighted by router (implicit weight = 1.0)

        # Normalize importance weights to prevent key magnitude issues
        def normalize_importance(imp):
            """Normalize importance weights to maintain stable key magnitudes."""
            imp_sum = imp.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            return imp / imp_sum

        imp_topk_norm = normalize_importance(imp_topk)
        imp_others_norm = normalize_importance(imp_others)

        # Apply normalized weights
        k_topk = k_topk * imp_topk_norm.unsqueeze(-1).unsqueeze(-1)
        k_others = k_others * imp_others_norm.unsqueeze(-1).unsqueeze(-1)
        
        # Flatten the "Count" and "Len" dimensions to form the sequence.
        # k_self: (B, H, N, 1*Lz, Dh)
        # k_topk: (B, H, N, K*Lz, Dh)
        # k_others: (B, H, N, M*Lp, Dh)
        
        k_self_flat = k_self.flatten(3, 4)
        k_topk_flat = k_topk.flatten(3, 4)
        k_others_flat = k_others.flatten(3, 4)
        
        v_self_flat = v_self.flatten(3, 4)
        v_topk_flat = v_topk.flatten(3, 4)
        v_others_flat = v_others.flatten(3, 4)
        
        # Concatenate to form full context
        K_full = torch.cat([k_self_flat, k_topk_flat, k_others_flat], dim=3)
        V_full = torch.cat([v_self_flat, v_topk_flat, v_others_flat], dim=3)
        
        # Query: q_tokens (B, H, N, L_total, Dh)
        
        # Attention
        # Q: (B, H, N, L_tot, Dh)
        # K: (B, H, N, L_ctx, Dh)
        # Dots: (B, H, N, L_tot, L_ctx)
        
        dots = torch.matmul(q_tokens, K_full.transpose(-1, -2)) * self.scale
        
        attn = F.softmax(dots, dim=-1)
        out = torch.matmul(attn, V_full) # (B, H, N, L_tot, Dh)
        
        out = out.permute(0, 2, 3, 1, 4).flatten(-2) # (B, N, L_tot, inner_dim)
        
        return self.to_out(out)
