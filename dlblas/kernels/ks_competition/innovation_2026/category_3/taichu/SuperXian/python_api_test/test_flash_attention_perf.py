#!/usr/bin/env python3
"""
FlashAttention 性能测试脚本

测量 Prefill（TTFT）和 Decode（TPOT）两个阶段中 flash_attn_varlen_func 的速度。

测试配置（4组）:
  用例  bs  输入长度  输出长度  Number
  T1    1   16K       200      5
  T2    1   32K       200      5
  T3    1   64K       200      5
  T4    1   100K      200      5

注意: 本脚本只测 flash_attn_varlen_func 本身的耗时，
      TTFT ≈ prefill flash_attn 耗时（不含 KV cache 写入等）
      TPOT ≈ decode flash_attn 单步耗时（不含采样、调度等）
"""

import math
import time
import torch
import sys
sys.path.insert(0, "/root/teco-ops-SuperXian")
import api.tecoops as tecoops
# import api.tecoops


# ============================================================
# 全局参数
# ============================================================
NUM_HEADS = 16          # Q 的 head 数
NUM_KV_HEADS = 8        # K/V 的 head 数（GQA 4:1）
HEAD_SIZE = 64         # 每个 head 的维度
BLOCK_SIZE = 32         # PagedAttention 的 block 大小
CAUSAL = True           # 是否 causal attention
DTYPE = torch.float16
DEVICE = 'sdaa'

# 四组测试用例
TEST_CONFIGS = [
    ("T1", 16 * 1024,  200, 5),
    # ("T2", 32 * 1024,  200, 5),
    # ("T3", 64 * 1024,  200, 5),
    # ("T4", 100 * 1024, 200, 5),
]


def cdiv(x, y):
    """向上取整除法"""
    return (x + y - 1) // y


def make_block_table(num_blocks, batch_size=1, max_blocks=None):
    """生成连续的 block table: [batch_size, block_table_dim]"""
    if max_blocks is None:
        max_blocks = num_blocks
    bt = torch.arange(num_blocks, dtype=torch.int32).repeat(batch_size, 1)
    # 补齐到 max_blocks 列（用 0 填充，实际不会被用到）
    if bt.size(1) < max_blocks:
        pad = torch.zeros(batch_size, max_blocks - bt.size(1), dtype=torch.int32)
        bt = torch.cat([bt, pad], dim=1)
    return bt.contiguous()


# ============================================================
# Prefill 测速
# ============================================================

def run_prefill(input_len, num_runs, num_warmup=2):
    """
    测量 prefill 阶段 flash_attn_varlen_func 的耗时。
    
    Prefill 中 q_len == k_len == input_len（全量计算）。
    返回平均耗时 (ms)。
    """
    batch_size = 1
    num_blocks = cdiv(input_len, BLOCK_SIZE)

    # 分配输入
    q = torch.randn(input_len, NUM_HEADS, HEAD_SIZE, dtype=DTYPE, device=DEVICE)
    k_cache = torch.randn(num_blocks, NUM_KV_HEADS, BLOCK_SIZE, HEAD_SIZE, dtype=DTYPE, device=DEVICE)
    v_cache = torch.randn(num_blocks, NUM_KV_HEADS, BLOCK_SIZE, HEAD_SIZE, dtype=DTYPE, device=DEVICE)
    block_table = make_block_table(num_blocks, batch_size).to(DEVICE)
    cu_seqlens_q = torch.tensor([0, input_len], dtype=torch.int32, device=DEVICE)
    seqused_k = torch.tensor([input_len], dtype=torch.int32, device=DEVICE)
    out = torch.empty_like(q)
    softmax_scale = 1.0 / math.sqrt(HEAD_SIZE)
    window_size = torch.Tensor()  # unused

    # 预热
    for _ in range(num_warmup):
        tecoops.flash_attn_varlen_func(
            q, k_cache, v_cache,
            input_len, cu_seqlens_q, input_len,
            torch.Tensor(), seqused_k,
            softmax_scale, CAUSAL,
            window_size, block_table, False, out,
        )

    # 正式计时
    if DEVICE == 'sdaa':
        torch.sdaa.synchronize()
    start = time.perf_counter()
    for _ in range(num_runs):
        tecoops.flash_attn_varlen_func(
            q, k_cache, v_cache,
            input_len, cu_seqlens_q, input_len,
            torch.Tensor(), seqused_k,
            softmax_scale, CAUSAL,
            window_size, block_table, False, out,
        )
    if DEVICE == 'sdaa':
        torch.sdaa.synchronize()
    elapsed = (time.perf_counter() - start) / num_runs

    return elapsed * 1000  # ms


# ============================================================
# Decode 测速
# ============================================================

def run_decode(input_len, num_decode_steps, num_runs, num_warmup=1):
    """
    测量 decode 阶段逐 token 的 flash_attn_varlen_func 耗时。
    
    模拟完整的 decode 过程: 从 k_len = input_len 开始，
    每步 k_len += 1（新增一个 KV token），共 num_decode_steps 步。
    
    返回平均单步耗时 (ms) 和标准差 (ms)。
    """
    batch_size = 1
    # 需要最够的 cache block 容纳 input_len + num_decode_steps 个 token
    total_kv = input_len + num_decode_steps
    num_blocks = cdiv(total_kv, BLOCK_SIZE)
    block_table_dim = cdiv(total_kv, BLOCK_SIZE)

    # 分配输入（q 为单 token）
    q = torch.randn(1, NUM_HEADS, HEAD_SIZE, dtype=DTYPE, device=DEVICE)
    k_cache = torch.randn(num_blocks, NUM_KV_HEADS, BLOCK_SIZE, HEAD_SIZE, dtype=DTYPE, device=DEVICE)
    v_cache = torch.randn(num_blocks, NUM_KV_HEADS, BLOCK_SIZE, HEAD_SIZE, dtype=DTYPE, device=DEVICE)
    block_table = make_block_table(num_blocks, batch_size, max_blocks=block_table_dim).to(DEVICE)
    window_size = torch.Tensor()
    softmax_scale = 1.0 / math.sqrt(HEAD_SIZE)

    # 预热（取中间状态）
    mid_len = input_len + num_decode_steps // 2
    mid_blocks = cdiv(mid_len, BLOCK_SIZE)
    bt_mid = make_block_table(mid_blocks, batch_size, max_blocks=block_table_dim).to(DEVICE)
    cu_mid = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
    seq_mid = torch.tensor([mid_len], dtype=torch.int32, device=DEVICE)
    out_warm = torch.empty_like(q)
    for _ in range(num_warmup):
        tecoops.flash_attn_varlen_func(
            q, k_cache, v_cache,
            1, cu_mid, mid_len,
            torch.Tensor(), seq_mid,
            softmax_scale, CAUSAL,
            window_size, bt_mid, False, out_warm,
        )

    # 正式计时：跑完整的 num_decode_steps 步 decode
    # 每步 k_len 递增，模拟 KV cache 逐渐填满
    step_times = []
    for _ in range(num_runs):
        for step in range(num_decode_steps):
            cur_k_len = input_len + step
            cur_blocks = cdiv(cur_k_len, BLOCK_SIZE)
            bt_step = make_block_table(cur_blocks, batch_size, max_blocks=block_table_dim).to(DEVICE)
            cu_step = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
            seq_step = torch.tensor([cur_k_len], dtype=torch.int32, device=DEVICE)
            out_step = torch.empty_like(q)

            if DEVICE == 'sdaa':
                torch.sdaa.synchronize()
            t0 = time.perf_counter()

            tecoops.flash_attn_varlen_func(
                q, k_cache, v_cache,
                1, cu_step, cur_k_len,
                torch.Tensor(), seq_step,
                softmax_scale, CAUSAL,
                window_size, bt_step, False, out_step,
            )

            if DEVICE == 'sdaa':
                torch.sdaa.synchronize()
            t1 = time.perf_counter()
            step_times.append((t1 - t0) * 1000)  # ms

    # 计算统计量
    import statistics
    avg = statistics.mean(step_times)
    stdev = statistics.stdev(step_times) if len(step_times) > 1 else 0.0
    return avg, stdev


# ============================================================
# 主入口
# ============================================================

def main():
    print("=" * 80)
    print("FlashAttention 性能测试")
    print("=" * 80)
    print(f"模型参数: num_heads={NUM_HEADS}, num_kv_heads={NUM_KV_HEADS}, "
          f"head_size={HEAD_SIZE}, block_size={BLOCK_SIZE}")
    print()

    for name, input_len, output_len, num_runs in TEST_CONFIGS:
        print("-" * 70)
        print(f"[{name}] 输入={input_len/1024:.0f}K, 输出={output_len}, "
              f"重复={num_runs} 次")
        print("-" * 70)

        # ---- Prefill 测速 ----
        t_prefill = run_prefill(input_len, num_runs)
        print(f"  Prefill: {t_prefill:.3f} ms  "
              f"(TTFT 中 flash_attn 部分)")

        # ---- Decode 测速 ----
        t_decode_avg, t_decode_std = run_decode(input_len, output_len, num_runs)
        print(f"  Decode : {t_decode_avg:.3f} ms/step ± {t_decode_std:.3f}  "
              f"(TPOT 中 flash_attn 部分)")

        # 总 decode 时间估算
        total_decode = t_decode_avg * output_len
        print(f"  Total  : Prefill={t_prefill:.1f}ms, "
              f"Decode={total_decode:.1f}ms ({output_len} steps)")

        print()

    print("=" * 80)
    print("测试完成")
    print("=" * 80)


if __name__ == "__main__":
    main()