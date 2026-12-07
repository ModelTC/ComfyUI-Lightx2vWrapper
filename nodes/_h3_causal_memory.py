"""Bound temporary attention storage in ComfyUI's single-GPU H3 runner."""

from lightx2v.models.networks.minimax_h3_causal.clean.kv_cache import MiniMaxH3CleanKVCache
from lightx2v.models.schedulers.minimax_h3_causal.clean_scheduler import MiniMaxH3CleanScheduler


class ComfyH3KVCache(MiniMaxH3CleanKVCache):
    def get_attention_qkv(self, qkv, block_idx, **kwargs):
        # The returned views own the scratch tensors until attention consumes
        # them. Let the CUDA allocator reuse that storage for the next layer.
        # Native KV history lives separately in _buffers and _chunk_storage.
        try:
            return super().get_attention_qkv(qkv, block_idx, **kwargs)
        finally:
            self._workspaces[block_idx] = None


class ComfyH3Scheduler(MiniMaxH3CleanScheduler):
    def prepare(self, *args, **kwargs):
        super().prepare(*args, **kwargs)
        # Upstream has just built the geometry; no layer has stored any KV yet.
        self.cache = ComfyH3KVCache(num_blocks=self.config["num_layers"], plan=self.plan)
