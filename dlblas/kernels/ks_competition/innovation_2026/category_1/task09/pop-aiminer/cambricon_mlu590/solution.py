import math, torch, torch.nn as nn
import triton
import triton.language as tl

def random_rotation_matrices(n, device, dtype):
    u1=torch.rand(n,device=device,dtype=dtype); u2=torch.rand(n,device=device,dtype=dtype); u3=torch.rand(n,device=device,dtype=dtype)
    q1=torch.sqrt(1-u1)*torch.sin(2*math.pi*u2); q2=torch.sqrt(1- u1)*torch.cos(2*math.pi*u2)
    q3=torch.sqrt(u1)*torch.sin(2*math.pi*u3); q4=torch.sqrt(u1)*torch.cos(2*math.pi*u3)
    x,y,z,w=q1,q2,q3,q4; xx,yy,zz=x*x,y*y,z*z; xy,xz,yz=x*y,x*z,y*z; wx,wy,wz=w*x,w*y,w*z
    return torch.stack([1-2*(yy+zz),2*(xy-wz),2*(xz+wy),2*(xy+wz),1-2*(xx+zz),2*(yz-wx),2*(xz-wy),2*(yz+wx),1-2*(xx+yy)],dim=-1).reshape(n,3,3)

def rot_vec_mul(r,t):
    x,y,z=torch.unbind(t,dim=-1)
    return torch.stack([r[...,0,0]*x+r[...,0,1]*y+r[...,0,2]*z,r[...,1,0]*x+r[...,1,1]*y+r[...,1,2]*z,r[...,2,0]*x+r[...,2,1]*y+r[...,2,2]*z],dim=-1)

@triton.jit
def _center_expand_kernel(
    coord_ptr, center_ptr, out_ptr,
    N,
    stride_c0, stride_c1,
    stride_o0, stride_o1, stride_o2,
    BLOCK_N: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    in_bounds = offs < N

    cols = tl.arange(0, 3)
    # load center as a 3-vector
    C = tl.load(center_ptr + cols)

    # vectorized load of coordinates [BLOCK_N, 3]
    x_ptrs = coord_ptr + offs[:, None] * stride_c0 + cols[None, :] * stride_c1
    xyz = tl.load(x_ptrs, mask=in_bounds[:, None], other=0.0)
    # subtract center (broadcast subtract)
    xyz = xyz - C[None, :]

    # vectorized store to output
    o_ptrs = out_ptr + pid_s * stride_o0 + offs[:, None] * stride_o1 + cols[None, :] * stride_o2
    tl.store(o_ptrs, xyz, mask=in_bounds[:, None])

@triton.jit
def _apply_rot_trans_kernel(
    coord_ptr, center_ptr, R_ptr, T_ptr, mask_ptr, out_ptr,
    N,
    stride_c0, stride_c1,
    stride_R0, stride_R1, stride_R2,
    stride_T0, stride_T1,
    stride_o0, stride_o1, stride_o2,
    HAS_MASK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    in_bounds = offs < N

    # Load center components as scalars
    c0 = tl.load(center_ptr + 0)
    c1 = tl.load(center_ptr + 1)
    c2 = tl.load(center_ptr + 2)

    # Load rotation matrix R[pid_s, :, :] as scalars
    R_base = R_ptr + pid_s * stride_R0
    R00 = tl.load(R_base + 0 * stride_R1 + 0 * stride_R2)
    R01 = tl.load(R_base + 0 * stride_R1 + 1 * stride_R2)
    R02 = tl.load(R_base + 0 * stride_R1 + 2 * stride_R2)
    R10 = tl.load(R_base + 1 * stride_R1 + 0 * stride_R2)
    R11 = tl.load(R_base + 1 * stride_R1 + 1 * stride_R2)
    R12 = tl.load(R_base + 1 * stride_R1 + 2 * stride_R2)
    R20 = tl.load(R_base + 2 * stride_R1 + 0 * stride_R2)
    R21 = tl.load(R_base + 2 * stride_R1 + 1 * stride_R2)
    R22 = tl.load(R_base + 2 * stride_R1 + 2 * stride_R2)

    # Load translation vector T[pid_s, :]
    T_base = T_ptr + pid_s * stride_T0
    Tx = tl.load(T_base + 0 * stride_T1)
    Ty = tl.load(T_base + 1 * stride_T1)
    Tz = tl.load(T_base + 2 * stride_T1)

    # Precompute bias: B = T - R @ center (per-sample, amortized across elements)
    rcx = tl.fma(R02, c2, tl.fma(R01, c1, R00 * c0))
    rcy = tl.fma(R12, c2, tl.fma(R11, c1, R10 * c0))
    rcz = tl.fma(R22, c2, tl.fma(R21, c1, R20 * c0))
    Bx = Tx - rcx
    By = Ty - rcy
    Bz = Tz - rcz

    # Load input coords (no per-element center subtraction needed due to bias)
    base_in = coord_ptr + offs * stride_c0
    x0 = tl.load(base_in + 0 * stride_c1, mask=in_bounds, other=0.0)
    x1 = tl.load(base_in + 1 * stride_c1, mask=in_bounds, other=0.0)
    x2 = tl.load(base_in + 2 * stride_c1, mask=in_bounds, other=0.0)

    # Rotate and add bias using FMA chains
    rx = tl.fma(R02, x2, tl.fma(R01, x1, tl.fma(R00, x0, Bx)))
    ry = tl.fma(R12, x2, tl.fma(R11, x1, tl.fma(R10, x0, By)))
    rz = tl.fma(R22, x2, tl.fma(R21, x1, tl.fma(R20, x0, Bz)))

    if HAS_MASK:
        m = tl.load(mask_ptr + offs, mask=in_bounds, other=0.0)
        rx = rx * m
        ry = ry * m
        rz = rz * m

    base_out = out_ptr + pid_s * stride_o0 + offs * stride_o1
    tl.store(base_out + 0 * stride_o2, rx, mask=in_bounds)
    tl.store(base_out + 1 * stride_o2, ry, mask=in_bounds)
    tl.store(base_out + 2 * stride_o2, rz, mask=in_bounds)

def centre_random_augmentation(x_input_coords, n_sample=1, s_trans=1.0, centre_only=False, mask=None, eps=1e-12):
    device=x_input_coords.device; dtype=x_input_coords.dtype
    # compute center (masked or unmasked) exactly as reference
    if mask is None:
        center = x_input_coords.mean(dim=-2, keepdim=True)
    else:
        m = mask.to(dtype=dtype).unsqueeze(-1)
        center = (x_input_coords * m).sum(dim=-2, keepdim=True) / (m.sum(dim=-2, keepdim=True) + eps)

    N = x_input_coords.shape[-2]
    BLOCK_N = 256

    if centre_only:
        # expand centered coords to (n_sample, N, 3) using Triton
        out = torch.empty((n_sample, N, 3), device=device, dtype=dtype)
        center_vec = center.reshape(-1).contiguous()  # (3,)
        grid = (n_sample, triton.cdiv(N, BLOCK_N))
        _center_expand_kernel[grid](
            x_input_coords, center_vec, out,
            N,
            x_input_coords.stride(0), x_input_coords.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_N=BLOCK_N,
            num_warps=4,
            num_stages=2,
        )
        return out

    # random rotation and translation (keep RNG behavior identical)
    R = random_rotation_matrices(n_sample, device=device, dtype=dtype)
    T = s_trans * torch.randn(n_sample, 3, device=device, dtype=dtype)

    out = torch.empty((n_sample, N, 3), device=device, dtype=dtype)
    center_vec = center.reshape(-1).contiguous()  # (3,)

    if mask is not None:
        mask_vec = mask.to(dtype=dtype).contiguous()
        has_mask = True
    else:
        # dummy tensor; won't be read when has_mask=False
        mask_vec = torch.empty(1, device=device, dtype=dtype)
        has_mask = False

    grid = (n_sample, triton.cdiv(N, BLOCK_N))
    _apply_rot_trans_kernel[grid](
        x_input_coords, center_vec, R, T, mask_vec, out,
        N,
        x_input_coords.stride(0), x_input_coords.stride(1),
        R.stride(0), R.stride(1), R.stride(2),
        T.stride(0), T.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        HAS_MASK=has_mask,
        BLOCK_N=BLOCK_N,
        num_warps=4,
        num_stages=4,
    )
    return out

class ModelNew(nn.Module):
    def __init__(self, n_sample=1, s_trans=1.0, centre_only=False):
        super().__init__(); self.n_sample=n_sample; self.s_trans=s_trans; self.centre_only=centre_only
    def forward(self, x_input_coords, mask=None):
        return centre_random_augmentation(x_input_coords,n_sample=self.n_sample,s_trans=self.s_trans,centre_only=self.centre_only,mask=mask)

N_ATOM=256; N_SAMPLE=4; S_TRANS=1.0; CENTRE_ONLY=False
def get_inputs():
    torch.manual_seed(42); return [torch.randn(N_ATOM,3), torch.ones(N_ATOM,dtype=torch.float32)]
def get_init_inputs(): return [N_SAMPLE,S_TRANS,CENTRE_ONLY]