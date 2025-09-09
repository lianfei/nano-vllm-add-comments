"""
Flash Attention implementation for Apple devices (CPU/MPS)
Compatible replacement for flash-attn library functions
"""

import torch
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Union
import warnings

def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor, 
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),  # -1 means infinite context window
    softcap: float = 0.0,  # 0.0 means deactivated
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    block_table: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Flash Attention implementation for variable length sequences
    
    Args:
        q: Query tensor [total_q, num_heads, head_dim]
        k: Key tensor [total_k, num_heads, head_dim] 
        v: Value tensor [total_k, num_heads, head_dim]
        cu_seqlens_q: Cumulative sequence lengths for queries [batch_size + 1]
        cu_seqlens_k: Cumulative sequence lengths for keys [batch_size + 1]
        max_seqlen_q: Maximum query sequence length
        max_seqlen_k: Maximum key sequence length
        dropout_p: Dropout probability
        softmax_scale: Scaling factor for attention scores
        causal: Whether to apply causal masking
        window_size: Local attention window size (left, right), -1 means infinite
        softcap: Soft capping value for attention scores (0.0 = disabled)
        alibi_slopes: ALiBi slopes for positional bias
        deterministic: Whether to use deterministic computation
        return_attn_probs: Whether to return attention probabilities
        block_table: Block table for paged attention (not implemented)
        
    Returns:
        Output tensor [total_q, num_heads, head_dim] or tuple with attention probs
    """
    # Handle warnings for unimplemented features
    if block_table is not None:
        warnings.warn("block_table (paged attention) not implemented in this CPU version")
    
    batch_size = cu_seqlens_q.shape[0] - 1
    num_heads = q.shape[1]
    head_dim = q.shape[2]
    
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)
    
    # Initialize output tensor
    output = torch.zeros_like(q)
    attn_probs = None
    S_dmask = None
    
    if return_attn_probs:
        attn_probs = torch.zeros(q.shape[0], num_heads, max_seqlen_k, device=q.device, dtype=q.dtype)
        S_dmask = torch.zeros(q.shape[0], num_heads, max_seqlen_q, max_seqlen_k, device=q.device, dtype=torch.bool)
    
    # Process each batch
    for i in range(batch_size):
        start_q = cu_seqlens_q[i]
        end_q = cu_seqlens_q[i + 1]
        start_k = cu_seqlens_k[i] 
        end_k = cu_seqlens_k[i + 1]
        
        q_i = q[start_q:end_q]  # [seq_len_q, num_heads, head_dim]
        k_i = k[start_k:end_k]  # [seq_len_k, num_heads, head_dim]
        v_i = v[start_k:end_k]  # [seq_len_k, num_heads, head_dim]
        
        seq_len_q = q_i.shape[0]
        seq_len_k = k_i.shape[0]
        
        # Reshape for batch matrix multiplication
        q_i = q_i.transpose(0, 1)  # [num_heads, seq_len_q, head_dim]
        k_i = k_i.transpose(0, 1)  # [num_heads, seq_len_k, head_dim]
        v_i = v_i.transpose(0, 1)  # [num_heads, seq_len_k, head_dim]
        
        # Compute attention scores
        scores = torch.matmul(q_i, k_i.transpose(-2, -1)) * softmax_scale
        
        # Apply soft capping if enabled
        if softcap > 0.0:
            scores = torch.tanh(scores / softcap) * softcap
        
        # Apply ALiBi if provided
        if alibi_slopes is not None:
            # Create position indices
            pos_q = torch.arange(seq_len_q, device=q.device).unsqueeze(0).unsqueeze(-1)
            pos_k = torch.arange(seq_len_k, device=q.device).unsqueeze(0).unsqueeze(0)
            # Ensure alibi_slopes has the right shape [num_heads]
            if alibi_slopes.shape[0] != num_heads:
                alibi_slopes = alibi_slopes[:num_heads] if alibi_slopes.shape[0] > num_heads else torch.cat([alibi_slopes, torch.zeros(num_heads - alibi_slopes.shape[0], device=q.device)])
            alibi_bias = alibi_slopes.unsqueeze(-1).unsqueeze(-1) * (pos_q - pos_k)
            scores = scores + alibi_bias
        
        # Apply causal masking
        if causal:
            causal_mask = torch.triu(torch.ones(seq_len_q, seq_len_k, device=q.device), 
                                   diagonal=1).bool()
            scores.masked_fill_(causal_mask, float('-inf'))
        
        # Apply window masking
        if window_size[0] > 0 or window_size[1] > 0:
            left_window, right_window = window_size
            if left_window > 0:
                for j in range(seq_len_q):
                    start_k_pos = max(0, j - left_window)
                    end_k_pos = min(seq_len_k, j + right_window + 1)
                    scores[:, j, :start_k_pos] = float('-inf')
                    scores[:, j, end_k_pos:] = float('-inf')
        
        # Create attention mask for S_dmask
        if return_attn_probs:
            # Create mask indicating which positions are valid (not masked out)
            valid_mask = torch.ones(seq_len_q, seq_len_k, device=q.device, dtype=torch.bool)
            
            # Apply causal masking to the mask
            if causal:
                causal_mask = torch.triu(torch.ones(seq_len_q, seq_len_k, device=q.device), diagonal=1).bool()
                valid_mask = valid_mask & ~causal_mask
            
            # Apply window masking to the mask
            if window_size[0] > 0 or window_size[1] > 0:
                left_window, right_window = window_size
                if left_window > 0:
                    for j in range(seq_len_q):
                        start_k_pos = max(0, j - left_window)
                        end_k_pos = min(seq_len_k, j + right_window + 1)
                        valid_mask[j, :start_k_pos] = False
                        valid_mask[j, end_k_pos:] = False
            
            # Store the mask
            S_dmask[start_q:end_q, :, :seq_len_q, :seq_len_k] = valid_mask.unsqueeze(0).expand(num_heads, -1, -1)
        
        # Apply softmax
        attn_weights = F.softmax(scores, dim=-1)
        
        # Apply dropout
        if dropout_p > 0.0:
            attn_weights = F.dropout(attn_weights, p=dropout_p, training=not deterministic)
        
        # Compute output
        out_i = torch.matmul(attn_weights, v_i)  # [num_heads, seq_len_q, head_dim]
        out_i = out_i.transpose(0, 1)  # [seq_len_q, num_heads, head_dim]
        
        output[start_q:end_q] = out_i
        
        if return_attn_probs:
            attn_probs[start_q:end_q, :, :seq_len_k] = attn_weights.transpose(0, 1)
    
    return output if not return_attn_probs else (output, attn_probs, S_dmask)


def flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    rotary_cos: Optional[torch.Tensor] = None,
    rotary_sin: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[Union[int, torch.Tensor]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),  # -1 means infinite context window
    softcap: float = 0.0,  # 0.0 means deactivated
    rotary_interleaved: bool = True,
    alibi_slopes: Optional[torch.Tensor] = None,
    num_splits: int = 0,
    return_softmax_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Flash Attention with KV cache for efficient inference
    
    Args:
        q: Query tensor [batch_size, num_heads, seq_len, head_dim]
        k_cache: Key cache tensor [batch_size, num_heads, cache_len, head_dim]
        v_cache: Value cache tensor [batch_size, num_heads, cache_len, head_dim]
        k: New key tensor [batch_size, num_heads, seq_len, head_dim]
        v: New value tensor [batch_size, num_heads, seq_len, head_dim]
        rotary_cos: Rotary embedding cosine values
        rotary_sin: Rotary embedding sine values
        cache_seqlens: Current cache lengths [batch_size] or single int
        cache_batch_idx: Batch indices for cache lookup
        cache_leftpad: Left padding for cache sequences
        block_table: Block table for paged attention (not implemented)
        softmax_scale: Scaling factor for attention scores
        causal: Whether to apply causal masking
        window_size: Local attention window size (left, right), -1 means infinite
        softcap: Soft capping value for attention scores (0.0 = disabled)
        rotary_interleaved: Whether to use interleaved rotary embeddings
        alibi_slopes: ALiBi slopes for positional bias
        num_splits: Number of splits for parallel processing (not implemented)
        return_softmax_lse: Whether to return softmax log-sum-exp values
        
    Returns:
        Output tensor [batch_size, num_heads, seq_len, head_dim] or tuple with additional outputs
    """
    # Handle warnings for unimplemented features
    if num_splits > 0:
        warnings.warn("num_splits not implemented in this CPU version")
    if block_table is not None:
        warnings.warn("block_table (paged attention) not implemented in this CPU version")
    if cache_batch_idx is not None:
        warnings.warn("cache_batch_idx not implemented in this CPU version")
    if cache_leftpad is not None:
        warnings.warn("cache_leftpad not implemented in this CPU version")
    
    batch_size, num_heads, seq_len, head_dim = q.shape
    
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)
    
    # Handle cache_seqlens - can be int or tensor
    if isinstance(cache_seqlens, int):
        cache_lens = torch.full((batch_size,), cache_seqlens, device=q.device)
    elif cache_seqlens is not None:
        cache_lens = cache_seqlens
    else:
        cache_lens = torch.zeros(batch_size, device=q.device)
    
    # Initialize output tensor
    output = torch.zeros_like(q)
    attn_probs = None
    softmax_lse = None
    
    if return_softmax_lse:
        softmax_lse = torch.zeros(batch_size, num_heads, seq_len, device=q.device, dtype=q.dtype)
    
    # Process each batch
    for i in range(batch_size):
        cache_len = cache_lens[i].item()
        
        # Get cached and new keys/values
        k_cached = k_cache[i, :, :cache_len, :]  # [num_heads, cache_len, head_dim]
        v_cached = v_cache[i, :, :cache_len, :]  # [num_heads, cache_len, head_dim]
        k_new = k[i] if k is not None else torch.zeros_like(q[i])  # [num_heads, seq_len, head_dim]
        v_new = v[i] if v is not None else torch.zeros_like(q[i])  # [num_heads, seq_len, head_dim]
        
        # Concatenate cached and new keys/values
        k_full = torch.cat([k_cached, k_new], dim=1)  # [num_heads, cache_len + seq_len, head_dim]
        v_full = torch.cat([v_cached, v_new], dim=1)  # [num_heads, cache_len + seq_len, head_dim]
        
        # Update cache
        k_cache[i, :, :cache_len + seq_len, :] = k_full
        v_cache[i, :, :cache_len + seq_len, :] = v_full
        
        q_i = q[i]  # [num_heads, seq_len, head_dim]
        total_len = cache_len + seq_len
        
        # Apply rotary embeddings if provided
        if rotary_cos is not None and rotary_sin is not None:
            q_i, k_full = apply_rotary_embeddings_interleaved(q_i, k_full, rotary_cos, rotary_sin, 
                                                             cache_len, rotary_interleaved)
        
        # Compute attention scores
        scores = torch.matmul(q_i, k_full.transpose(-2, -1)) * softmax_scale
        
        # Apply soft capping if enabled
        if softcap > 0.0:
            scores = torch.tanh(scores / softcap) * softcap
        
        # Apply ALiBi if provided
        if alibi_slopes is not None:
            pos_q = torch.arange(seq_len, device=q.device).unsqueeze(0).unsqueeze(-1)
            pos_k = torch.arange(total_len, device=q.device).unsqueeze(0).unsqueeze(0)
            # Ensure alibi_slopes has the right shape [num_heads]
            if alibi_slopes.shape[0] != num_heads:
                alibi_slopes = alibi_slopes[:num_heads] if alibi_slopes.shape[0] > num_heads else torch.cat([alibi_slopes, torch.zeros(num_heads - alibi_slopes.shape[0], device=q.device)])
            alibi_bias = alibi_slopes.unsqueeze(-1).unsqueeze(-1) * (pos_q - pos_k)
            scores = scores + alibi_bias
        
        # Apply causal masking
        if causal:
            causal_mask = torch.triu(torch.ones(seq_len, total_len, device=q.device), 
                                   diagonal=1).bool()
            scores.masked_fill_(causal_mask, float('-inf'))
        
        # Apply window masking
        if window_size[0] > 0 or window_size[1] > 0:
            left_window, right_window = window_size
            if left_window > 0:
                for j in range(seq_len):
                    start_k_pos = max(0, j - left_window)
                    end_k_pos = min(total_len, j + right_window + 1)
                    scores[:, j, :start_k_pos] = float('-inf')
                    scores[:, j, end_k_pos:] = float('-inf')
        
        # Apply softmax and compute LSE if needed
        if return_softmax_lse:
            attn_weights, lse = softmax_with_lse(scores, dim=-1)
            softmax_lse[i] = lse
        else:
            attn_weights = F.softmax(scores, dim=-1)
        
        # Compute output
        out_i = torch.matmul(attn_weights, v_full)  # [num_heads, seq_len, head_dim]
        output[i] = out_i
    
    # Return appropriate outputs
    return (output, softmax_lse) if return_softmax_lse else output


def apply_rotary_embeddings_interleaved(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cache_len: int,
    interleaved: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary position embeddings to query and key tensors with interleaved option
    """
    seq_len = q.shape[1]
    total_len = k.shape[1]
    
    # Get the relevant cos/sin values
    cos_q = cos[cache_len:cache_len + seq_len]  # [seq_len, head_dim]
    sin_q = sin[cache_len:cache_len + seq_len]  # [seq_len, head_dim]
    cos_k = cos[:total_len]  # [total_len, head_dim]
    sin_k = sin[:total_len]  # [total_len, head_dim]
    
    if interleaved:
        # Interleaved rotary embeddings (RoPE)
        q_rotated = apply_rotary_emb(q, cos_q, sin_q)
        k_rotated = apply_rotary_emb(k, cos_k, sin_k)
    else:
        # Non-interleaved rotary embeddings
        q_rotated = apply_rotary_emb_non_interleaved(q, cos_q, sin_q)
        k_rotated = apply_rotary_emb_non_interleaved(k, cos_k, sin_k)
    
    return q_rotated, k_rotated


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Apply interleaved rotary embeddings
    """
    x1, x2 = x.chunk(2, dim=-1)
    cos = cos.unsqueeze(0)  # [1, seq_len, rotary_dim]
    sin = sin.unsqueeze(0)  # [1, seq_len, rotary_dim]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def apply_rotary_emb_non_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """
    Apply non-interleaved rotary embeddings
    """
    cos = cos.unsqueeze(0)  # [1, seq_len, rotary_dim]
    sin = sin.unsqueeze(0)  # [1, seq_len, rotary_dim]
    # For non-interleaved, we need to match the dimensions
    if cos.shape[-1] != x.shape[-1]:
        # Pad cos and sin to match x dimensions
        pad_size = x.shape[-1] - cos.shape[-1]
        cos = F.pad(cos, (0, pad_size))
        sin = F.pad(sin, (0, pad_size))
    return x * cos + rotate_half(x) * sin


def softmax_with_lse(x: torch.Tensor, dim: int = -1) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute softmax with log-sum-exp values for numerical stability
    """
    lse = torch.logsumexp(x, dim=dim, keepdim=True)
    exp_x = torch.exp(x - lse)
    return exp_x, lse.squeeze(dim)


def apply_rotary_embeddings(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cache_len: int,
    rotary_ndims: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary position embeddings to query and key tensors
    """
    seq_len = q.shape[1]
    total_len = k.shape[1]
    
    # Get the relevant cos/sin values
    cos_q = cos[cache_len:cache_len + seq_len]  # [seq_len, rotary_ndims]
    sin_q = sin[cache_len:cache_len + seq_len]  # [seq_len, rotary_ndims]
    cos_k = cos[:total_len]  # [total_len, rotary_ndims]
    sin_k = sin[:total_len]  # [total_len, rotary_ndims]
    
    # Apply rotary embeddings to queries
    q_rot = q[..., :rotary_ndims]
    q_pass = q[..., rotary_ndims:]
    q_rot_emb = q_rot * cos_q.unsqueeze(0) + rotate_half(q_rot) * sin_q.unsqueeze(0)
    q_rotated = torch.cat([q_rot_emb, q_pass], dim=-1)
    
    # Apply rotary embeddings to keys
    k_rot = k[..., :rotary_ndims]
    k_pass = k[..., rotary_ndims:]
    k_rot_emb = k_rot * cos_k.unsqueeze(0) + rotate_half(k_rot) * sin_k.unsqueeze(0)
    k_rotated = torch.cat([k_rot_emb, k_pass], dim=-1)
    
    return q_rotated, k_rotated


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotate half the hidden dims of the input tensor
    """
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


# Example usage and testing
if __name__ == "__main__":
    # Test flash_attn_varlen_func
    batch_size = 2
    num_heads = 8
    head_dim = 64
    seq_lens = [10, 15]
    
    total_q = sum(seq_lens)
    total_k = sum(seq_lens)
    
    q = torch.randn(total_q, num_heads, head_dim)
    k = torch.randn(total_k, num_heads, head_dim)
    v = torch.randn(total_k, num_heads, head_dim)
    
    cu_seqlens_q = torch.tensor([0, seq_lens[0], total_q])
    cu_seqlens_k = torch.tensor([0, seq_lens[0], total_k])
    
    output = flash_attn_varlen_func(
        q, k, v, cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q=max(seq_lens), max_seqlen_k=max(seq_lens),
        causal=True
    )
    
    print(f"Output shape: {output.shape}")
    print("Flash attention implementation completed successfully!")
