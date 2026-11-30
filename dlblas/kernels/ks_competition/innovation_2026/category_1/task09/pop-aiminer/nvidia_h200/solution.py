import math, torch, torch.nn as nn
import triton
import triton.language as tl

def random_rotation_matrices(n, device, dtype):
    u1=torch.rand(n,device=device,dtype=dtype); u2=torch.rand(n,device=device,dtype=dtype); u3=torch.rand(n,device=device,dtype=dtype)
    q1=torch.sqrt(1-u1)*torch.sin(2*math.pi*u2); q2=torch.sqrt(1-u1)*torch.cos(2*math.pi*u2)
    q3=torch.sqrt(u1)*torch.sin(2*math.pi*u3); q4=torch.sqrt(u1)*torch.cos(2*math.pi*u3)
    x,y,z,w=q1,q2,q3,q4; xx,yy,zz=x*x,y*y,z*z; xy,xz,yz=x*y,x*z,y*z; wx,wy,wz=w*x,w*y,w*z
    return torch.stack([1-2*(yy+zz),2*(xy-wz),2*(xz+wy),2*(xy+wz),1-2*(xx+zz),2*(yz-wx),2*(xz-wy),2*(yz+wx),1-2*(xx+yy)],dim=-1).reshape(n,3,3)

def rot_vec_mul(r,t):
    x,y,z=torch.unbind(t,dim=-1)
    return torch.stack([r[...,0,0]*x+r[...,0,1]*y+r[...,0,2]*z,
                        r[...,1,0]*x+r[...,1,1]*y+r[...,1,2]*z,
                        r[...,2,0]*x+r[...,2,1]*y+r[...,2,2]*z],dim=-1)

@triton.jit
def _rot_trans_kernel(
    y_ptr, x_ptr, R_ptr, T_ptr, mask_ptr,
    n_atom, n_sample,
    stride_y_s, stride_y_n, stride_y_c,
    stride_x_n, stride_x_c,
    stride_R_s, stride_R_r, stride_R_c,
    stride_T_s, stride_T_c,
    HAS_MASK: tl.constexpr,
    BLOCK_ATOMS: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BLOCK_ATOMS + tl.arange(0, BLOCK_ATOMS)
    tl.multiple_of(offs_n, BLOCK_ATOMS)
    tl.max_contiguous(offs_n, BLOCK_ATOMS)
    in_bounds = offs_n < n_atom

    # Base pointers
    base_x = x_ptr + offs_n * stride_x_n
    base_y = y_ptr + pid_s * stride_y_s + offs_n * stride_y_n

    # Precompute component pointers to reduce address arithmetic
    xp0 = base_x + 0 * stride_x_c
    xp1 = base_x + 1 * stride_x_c
    xp2 = base_x + 2 * stride_x_c
    y0_ptr = base_y + 0 * stride_y_c
    y1_ptr = base_y + 1 * stride_y_c
    y2_ptr = base_y + 2 * stride_y_c

    # Load rotation matrix and translation for this sample; keep cached in L1
    base_R = R_ptr + pid_s * stride_R_s
    r00 = tl.load(base_R + 0 * stride_R_r + 0 * stride_R_c, cache_modifier=".ca")
    r01 = tl.load(base_R + 0 * stride_R_r + 1 * stride_R_c, cache_modifier=".ca")
    r02 = tl.load(base_R + 0 * stride_R_r + 2 * stride_R_c, cache_modifier=".ca")
    r10 = tl.load(base_R + 1 * stride_R_r + 0 * stride_R_c, cache_modifier=".ca")
    r11 = tl.load(base_R + 1 * stride_R_r + 1 * stride_R_c, cache_modifier=".ca")
    r12 = tl.load(base_R + 1 * stride_R_r + 2 * stride_R_c, cache_modifier=".ca")
    r20 = tl.load(base_R + 2 * stride_R_r + 0 * stride_R_c, cache_modifier=".ca")
    r21 = tl.load(base_R + 2 * stride_R_r + 1 * stride_R_c, cache_modifier=".ca")
    r22 = tl.load(base_R + 2 * stride_R_r + 2 * stride_R_c, cache_modifier=".ca")

    base_T = T_ptr + pid_s * stride_T_s
    t0 = tl.load(base_T + 0 * stride_T_c, cache_modifier=".ca")
    t1 = tl.load(base_T + 1 * stride_T_c, cache_modifier=".ca")
    t2 = tl.load(base_T + 2 * stride_T_c, cache_modifier=".ca")

    # Optional mask
    if HAS_MASK:
        m = tl.load(mask_ptr + offs_n, mask=in_bounds, other=0.0, cache_modifier=".cg")

    # Accumulate y = R * x + T with FMAs; stream x loads
    y0 = t0
    y1 = t1
    y2 = t2

    x0 = tl.load(xp0, mask=in_bounds, other=0.0, cache_modifier=".cg")
    y0 = tl.math.fma(x0, r00, y0)
    y1 = tl.math.fma(x0, r10, y1)
    y2 = tl.math.fma(x0, r20, y2)

    x1 = tl.load(xp1, mask=in_bounds, other=0.0, cache_modifier=".cg")
    y0 = tl.math.fma(x1, r01, y0)
    y1 = tl.math.fma(x1, r11, y1)
    y2 = tl.math.fma(x1, r21, y2)

    x2 = tl.load(xp2, mask=in_bounds, other=0.0, cache_modifier=".cg")
    y0 = tl.math.fma(x2, r02, y0)
    y1 = tl.math.fma(x2, r12, y1)
    y2 = tl.math.fma(x2, r22, y2)

    if HAS_MASK:
        y0 = y0 * m
        y1 = y1 * m
        y2 = y2 * m

    # Store results
    tl.store(y0_ptr, y0, mask=in_bounds)
    tl.store(y1_ptr, y1, mask=in_bounds)
    tl.store(y2_ptr, y2, mask=in_bounds)

def _triton_rot_trans(x_centered, R, T, mask=None):
    # Expect float32 on CUDA for Triton path; otherwise fallback to PyTorch path
    if x_centered.device.type != "cuda" or x_centered.dtype != torch.float32 or R.dtype != torch.float32 or T.dtype != torch.float32:
        x = x_centered.unsqueeze(0).expand(R.shape[0], -1, -1).contiguous()
        y = rot_vec_mul(R[:, None, :, :].expand(-1, x.shape[1], -1, -1), x) + T[:, None, :]
        if mask is not None:
            y = y * mask.to(dtype=x_centered.dtype)[None, :, None]
        return y

    x_centered = x_centered.contiguous()

    N = x_centered.shape[0]
    S = R.shape[0]
    y = torch.empty((S, N, 3), device=x_centered.device, dtype=x_centered.dtype)

    has_mask = mask is not None
    if has_mask:
        m = mask.to(dtype=x_centered.dtype).contiguous()
    else:
        m = torch.empty(1, device=x_centered.device, dtype=x_centered.dtype)

    # Strides (in elements)
    stride_y_s, stride_y_n, stride_y_c = y.stride(0), y.stride(1), y.stride(2)
    stride_x_n, stride_x_c = x_centered.stride(0), x_centered.stride(1)
    stride_R_s, stride_R_r, stride_R_c = R.stride(0), R.stride(1), R.stride(2)
    stride_T_s, stride_T_c = T.stride(0), T.stride(1)

    BLOCK_ATOMS = 128
    grid = (S, triton.cdiv(N, BLOCK_ATOMS))
    _rot_trans_kernel[grid](
        y, x_centered, R, T, m,
        N, S,
        stride_y_s, stride_y_n, stride_y_c,
        stride_x_n, stride_x_c,
        stride_R_s, stride_R_r, stride_R_c,
        stride_T_s, stride_T_c,
        HAS_MASK=has_mask,
        BLOCK_ATOMS=BLOCK_ATOMS,
        num_warps=8,
        num_stages=3,
    )
    return y

def centre_random_augmentation(x_input_coords, n_sample=1, s_trans=1.0, centre_only=False, mask=None, eps=1e-12):
    device=x_input_coords.device; dtype=x_input_coords.dtype
    if mask is None:
        center=x_input_coords.mean(dim=-2,keepdim=True)
    else:
        m=mask.to(dtype=dtype).unsqueeze(-1)
        center=(x_input_coords*m).sum(dim=-2,keepdim=True)/(m.sum(dim=-2,keepdim=True)+eps)
    x_centered = x_input_coords - center
    if centre_only:
        return x_centered.unsqueeze(0).expand(n_sample, -1, -1).contiguous()
    R=random_rotation_matrices(n_sample,device=device,dtype=dtype)
    T=s_trans*torch.randn(n_sample,3,device=device,dtype=dtype)
    out = _triton_rot_trans(x_centered, R, T, mask=mask)
    return out

class ModelNew(nn.Module):
    def __init__(self, n_sample=1, s_trans=1.0, centre_only=False):
        super().__init__(); self.n_sample=n_sample; self.s_trans=s_trans; self.centre_only=centre_only
    def forward(self, x_input_coords, mask=None):
        return centre_random_augmentation(x_input_coords,n_sample=self.n_sample,s_trans=self.s_trans,centre_only=self.centre_only,mask=mask)

N_ATOM=256; N_SAMPLE=4; S_TRANS=1.0; CENTRE_ONLY=False
def get_inputs():
    torch.manual_seed(42); return [torch.randn(N_ATOM,3,device="cuda"), torch.ones(N_ATOM,device="cuda",dtype=torch.float32)]
def get_init_inputs(): return [N_SAMPLE,S_TRANS,CENTRE_ONLY]