import torch, torch.nn as nn, torch_npu
# iter-bsh: BSH 布局做 causal（diff=0，免 transpose，免 transpose_resolve kernel）。
class ModelNew(nn.Module):
    def __init__(self, num_heads=8, head_size=64, scale=None, num_kv_heads=8):
        super().__init__(); self.num_heads=num_heads; self.head_size=head_size
        self.scale=scale or 1.0/(head_size**0.5); self.num_kv_heads=num_kv_heads
        self._mask=None; self._mask_n=0
    def forward(self, query, key, value):
        T=query.shape[0]; HD=self.num_heads*self.head_size
        q=query.view(1,T,HD); k=key.view(1,T,HD); v=value.view(1,T,HD)
        if self._mask is None or self._mask_n!=T or self._mask.device!=q.device:
            self._mask=~torch.tril(torch.ones(T,T,dtype=torch.bool,device=q.device)); self._mask_n=T
        out=torch_npu.npu_fusion_attention(q,k,v,head_num=self.num_heads,input_layout="BSH",
                                           scale=self.scale,atten_mask=self._mask,keep_prob=1.0)[0]
        return out.view(T,HD)
def get_inputs():
    return [torch.randn(83,8,64,dtype=torch.float16,device="npu") for _ in range(3)]
def get_init_inputs(): return [8,64,None,8]
