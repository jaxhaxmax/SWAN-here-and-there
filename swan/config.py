from dataclasses import dataclass


@dataclass
class SWANConfig:
    """Configuration for SWAN (arXiv:2511.18936) KV-cache compression."""

    keep_ratio: float = 0.5
    buffer_size: int = 64
    prune_keys: bool = True
    prune_values: bool = True
    enabled: bool = True

    def k_active(self, head_dim: int) -> int:
        if not self.enabled or self.keep_ratio >= 1.0:
            return head_dim
        return max(1, min(head_dim, int(round(self.keep_ratio * head_dim))))

    def sparse_memory_ratio(self, head_dim: int, bits: int = 16) -> float:
        """Per-token KV memory ratio vs dense fp16 for pruned historical tokens (SWAN Eq. 1).

        For 16-bit values + 8-bit indices (CSR): (3 * k_active + 2) / (2 * head_dim).
        For 8-bit values + 8-bit indices (CSR):  (2 * k_active + 2) / (2 * head_dim).
        """
        k = self.k_active(head_dim)
        if k >= head_dim:
            return 1.0
        bytes_per_val = 2 if bits == 16 else 1
        m_sparse = k * (bytes_per_val + 1) + 2
        m_dense = head_dim * 2
        return m_sparse / m_dense

    def effective_memory_ratio(self, seq_len: int, head_dim: int, bits: int = 16) -> float:
        """Total KV-cache memory ratio at sequence length `seq_len` including dense buffer `b`."""
        if seq_len <= self.buffer_size or not self.enabled or self.keep_ratio >= 1.0:
            return 1.0
        n_sparse = seq_len - self.buffer_size
        sparse_r = self.sparse_memory_ratio(head_dim, bits=bits)
        return (self.buffer_size + n_sparse * sparse_r) / seq_len

    def flop_breakeven_len(self, head_dim: int) -> float:
        """Sequence length L where SWAN attention FLOPs beat dense attention (SWAN Eq. 2)."""
        k = self.k_active(head_dim)
        if k >= head_dim:
            return float("inf")
        return (head_dim**2) / (head_dim - k) + self.buffer_size
