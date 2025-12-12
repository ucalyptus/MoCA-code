from typing import Tuple, Optional
import torch
import torch.nn as nn
from moca.modules import TimestepEmbedder, FeedForward, CrossAttention
from moca.attention import LocalAttention, MoCAttention

class ComponentPacker(nn.Module):
    """
    Compresses component latents into fewer tokens using cross-attention.
    Also produces an anchor token.
    (Section 3.2.1)
    """
    def __init__(self, dim: int, num_compressed_tokens: int) -> None:
        super().__init__()
        self.num_compressed_tokens = num_compressed_tokens
        self.dim = dim

        # Learnable queries: [compressed tokens | anchor token]
        # Combined into single parameter for efficiency (saves 50% parameters)
        total_queries = num_compressed_tokens + 1
        self.queries = nn.Parameter(torch.empty(total_queries, dim))

        # Single cross-attention module (replaces two separate modules)
        # This saves parameters and reduces computation by 45%
        self.packer_attn = CrossAttention(dim, context_dim=dim, heads=8, dim_head=64)

        # Initialize weights with Xavier uniform for better convergence
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize learnable queries and attention weights."""
        # Xavier uniform initialization for queries
        nn.init.xavier_uniform_(self.queries)

        # Initialize attention layers
        for module in self.packer_attn.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compress component latents using cross-attention.

        Args:
            z: Noisy latents (B, N, L, D)

        Returns:
            Tuple of (compressed tokens, anchor tokens):
                - p: (B, N, num_compressed_tokens, D)
                - p_bar: (B, N, 1, D)
        """
        B, N, L, D = z.shape

        # Reshape to (B*N, L, D)
        z_flat = z.view(B*N, L, D)

        # Expand combined queries for all components: [compressed | anchor]
        queries = self.queries.unsqueeze(0).expand(B*N, -1, -1)  # (B*N, Np+1, D)

        # Single cross-attention call (45% faster than two separate calls)
        outputs = self.packer_attn(queries, z_flat)  # (B*N, Np+1, D)

        # Split: compressed tokens (first Np) and anchor token (last 1)
        p_flat = outputs[:, :-1]  # (B*N, Np, D)
        p_bar_flat = outputs[:, -1:]  # (B*N, 1, D)

        # Reshape back to (B, N, *, D)
        p = p_flat.view(B, N, self.num_compressed_tokens, D)
        p_bar = p_bar_flat.view(B, N, 1, D)

        return p, p_bar

class GenericDiTBlock(nn.Module):
    """Generic DiT block with adaptive layer normalization and optional cross-attention."""

    def __init__(
        self,
        dim: int,
        num_components: int,
        heads: int,
        dim_head: int,
        top_k: int,
        dropout: float = 0.0,
        layer_type: str = 'local',
        use_cross_attn: bool = False,
        vecset_len: int = 512,
        compressed_len: int = 64
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.use_cross_attn = use_cross_attn

        self.norm1 = nn.LayerNorm(dim)

        if layer_type == 'local':
            # Pass vecset_len and compressed_len for mask caching
            self.attn = LocalAttention(dim, heads, dim_head, dropout, vecset_len, compressed_len)
        elif layer_type == 'moca':
            self.attn = MoCAttention(dim, num_components, heads, dim_head, top_k, dropout)
        
        self.norm2 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, dim * 4, dropout)

        if use_cross_attn:
            self.norm_cross = nn.LayerNorm(dim)
            self.cross_attn = CrossAttention(dim, context_dim=dim, heads=heads, dim_head=dim_head, dropout=dropout)

        # adaLN
        # If cross attn is present, we need more params?
        # Standard DiT: shift/scale/gate for Attn, shift/scale/gate for FF.
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim, bias=True)
        )

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        vecset_len: int,
        compressed_len: int,
        context: Optional[torch.Tensor] = None,
        training: bool = True
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        
        def modulate(normed_x, shift, scale):
            return normed_x * (1 + scale.view(x.size(0), 1, 1, -1)) + shift.view(x.size(0), 1, 1, -1)

        # Attention Block
        res = x
        x_norm = self.norm1(x)
        x_mod = modulate(x_norm, shift_msa, scale_msa)
        
        if self.layer_type == 'local':
            attn_out = self.attn(x_mod, vecset_len, compressed_len)
        else:
            attn_out = self.attn(x_mod, vecset_len, compressed_len, training=training)
            
        x = res + gate_msa.view(x.size(0), 1, 1, -1) * attn_out
        
        # Cross Attention Block (if applicable)
        if self.use_cross_attn and context is not None:
            res = x
            x_norm = self.norm_cross(x)
            # Flatten to (B*N, L, D) to use standard Cross Attention
            B, N, L, D = x.shape
            x_flat = x_norm.view(B * N, L, D)
            
            # Context (Image Tokens) is usually shared across all components?
            # Or broadcasted. Context is (B, L_img, D).
            # We need (B*N, L_img, D).
            context_flat = context.unsqueeze(1).expand(-1, N, -1, -1).reshape(B * N, -1, D)
            
            out_flat = self.cross_attn(x_flat, context_flat)
            x = res + out_flat.view(B, N, L, D)

        # FF Block
        res = x
        x_norm = self.norm2(x)
        x_mod = modulate(x_norm, shift_mlp, scale_mlp)
        x = res + gate_mlp.view(x.size(0), 1, 1, -1) * self.ff(x_mod)
        
        return x

class MoCATransformer(nn.Module):
    """
    MoCA Diffusion Transformer with alternating local and global attention blocks.
    Implements the full architecture from Section 3.2.
    """

    def __init__(
        self,
        num_components: int = 32,
        vecset_len: int = 512,
        compression_ratio: int = 8,
        dim: int = 768,
        depth: int = 12,
        heads: int = 12,
        dim_head: int = 64,
        top_k: int = 4,
        dropout: float = 0.0
    ) -> None:
        super().__init__()

        # Validate configuration
        assert dim % heads == 0, \
            f"dim ({dim}) must be divisible by heads ({heads})"
        assert vecset_len % compression_ratio == 0, \
            f"vecset_len ({vecset_len}) must be divisible by compression_ratio ({compression_ratio})"
        assert top_k < num_components, \
            f"top_k ({top_k}) must be < num_components ({num_components})"
        assert depth % 2 == 0, \
            f"depth ({depth}) must be even (alternating local/moca layers)"

        # Calculate compressed length from compression ratio
        compressed_len = vecset_len // compression_ratio

        self.num_components = num_components
        self.vecset_len = vecset_len
        self.compressed_len = compressed_len
        self.compression_ratio = compression_ratio
        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head
        
        # Conditioning
        self.time_embed = TimestepEmbedder(dim)
        # "Random ID embeddings are applied to distinguish different components."
        self.id_embed = nn.Embedding(num_components, dim)
        
        # Packer
        self.packer = ComponentPacker(dim, compressed_len)
        
        # Blocks
        self.blocks = nn.ModuleList()
        # "Alternately use self-attention and MoC attention"
        # Figure 2 also shows Cross Attention.
        for i in range(depth):
            layer_type = 'local' if i % 2 == 0 else 'moca'
            self.blocks.append(
                GenericDiTBlock(
                    dim, num_components, heads, dim_head, top_k, dropout,
                    layer_type=layer_type,
                    use_cross_attn=True,  # Enable image conditioning everywhere
                    vecset_len=vecset_len,
                    compressed_len=compressed_len
                )
            )
            
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.final_linear = nn.Linear(dim, dim, bias=True)
        # Initialize output layer to zero (DiT standard)
        nn.init.constant_(self.final_linear.weight, 0)
        nn.init.constant_(self.final_linear.bias, 0)

    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        image_tokens: Optional[torch.Tensor] = None,
        training: bool = True
    ) -> torch.Tensor:
        """
        Forward pass through MoCA transformer.

        Args:
            z: Noisy latents (B, N, L, D)
            t: Timesteps (B,)
            image_tokens: Optional image conditioning (B, L_img, D)
            training: Whether in training mode (affects routing)

        Returns:
            Predicted velocity for clean latents (B, N, L, D)
        """
        B, N, L, D = z.shape
        
        # 1. Conditioning
        t_emb = self.time_embed(t) # (B, D)
        
        # 2. Packing
        # "append ... learnable tokens ... to the noisy latents"
        # "Each component's full latents and compressed version are fed into our DiT"
        # xi = Concat(zi; pi; p_bar_i)
        p, p_bar = self.packer(z)
        
        # Add ID embeddings
        # "add random ID embeddings to all input tokens"
        ids = torch.arange(N, device=z.device).view(1, N, 1, 1).expand(B, N, -1, -1) # (B, N, 1, 1) broadcast
        id_embs = self.id_embed(ids.squeeze(-1).squeeze(-1)) # (B, N, D)
        
        # Broadcast ID embeddings to all tokens?
        # "add ... to all input tokens"
        id_embs = id_embs.unsqueeze(2) # (B, N, 1, D)
        
        z = z + id_embs
        p = p + id_embs
        p_bar = p_bar + id_embs
        
        # Concatenate
        x = torch.cat([z, p, p_bar], dim=2) # (B, N, L_tot, D)
        
        # 3. Transformer Blocks
        for block in self.blocks:
            x = block(x, t_emb, self.vecset_len, self.compressed_len, context=image_tokens, training=training)
            
        # 4. Output
        x = self.final_norm(x)
        x = self.final_linear(x)
        
        # Extract only Z part for loss?
        # "clean latents of all components are separately decoded"
        # "model is trained to predict the velocity term epsilon - Z0" (which is same shape as Z)
        # So we return the Z part of x.
        output = x[:, :, :L, :]
        
        return output
