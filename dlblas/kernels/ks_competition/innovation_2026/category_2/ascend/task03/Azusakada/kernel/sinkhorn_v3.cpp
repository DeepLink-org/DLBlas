#include "kernel_operator.h"
using namespace AscendC;
constexpr int32_t TOTAL_MATS = 1024;
constexpr int32_t CORE_NUM = 16;
constexpr int32_t B = TOTAL_MATS / CORE_NUM;   // 64 mats/core
constexpr int32_t ELEMS = B * 16;              // 1024 compact floats/core
constexpr int32_t ROWS = B * 4;                // 256 rows (4-float) per section
constexpr int32_t SEC = ROWS * 8;              // 2048 floats (4 valid + 4 pad per row)
constexpr float EPS = 1e-6f;

class KernelSinkhornV3 {
public:
 __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, TPipe* pipeIn) {
  pipe = pipeIn;
  auto off = (GetBlockIdx() % CORE_NUM) * ELEMS;
  xGm.SetGlobalBuffer((__gm__ float*)x + off, ELEMS);
  yGm.SetGlobalBuffer((__gm__ float*)y + off, ELEMS);
  pipe->InitBuffer(inQ, 1, ELEMS * sizeof(float));
  pipe->InitBuffer(secQ, 1, SEC * sizeof(float));
  pipe->InitBuffer(rsQ, 1, SEC * sizeof(float));
  pipe->InitBuffer(rs1Q, 1, ROWS * 64 * sizeof(float));
  pipe->InitBuffer(rbQ, 1, SEC * sizeof(float));
  pipe->InitBuffer(colrbQ, 1, SEC * sizeof(float));
 }
 __aicore__ inline void RowSums(const LocalTensor<float>& sec, const LocalTensor<float>& rs) {
  BlockReduceSum(rs, sec, 255, 8, 1, 0, 1);
  BlockReduceSum(rs[255 * 8], sec[255 * 8], 1, 8, 1, 0, 1);
 }
 __aicore__ inline void RowBroadcast(const LocalTensor<float>& rs, const LocalTensor<float>& rs1,
                                     const LocalTensor<float>& rb) {
  Brcb(rs1, rs, 255, BrcbRepeatParams());
  Brcb(rs1[255 * 64], rs[255 * 8], 1, BrcbRepeatParams());
  PipeBarrier<PIPE_ALL>();
  DataCopy(rb, rs1, DataCopyParams(256, 1, 7, 0));
  PipeBarrier<PIPE_ALL>();
 }
 __aicore__ inline void RowNormalize(const LocalTensor<float>& sec, const LocalTensor<float>& rs,
                                     const LocalTensor<float>& rs1, const LocalTensor<float>& rb,
                                     bool addEps) {
  RowSums(sec, rs);
  PipeBarrier<PIPE_V>();
  if (addEps) Adds(rs, rs, EPS, SEC);
  PipeBarrier<PIPE_V>();
  RowBroadcast(rs, rs1, rb);
  PipeBarrier<PIPE_V>();
  Div(sec, sec, rb, SEC);
  PipeBarrier<PIPE_V>();
 }
 __aicore__ inline void ColNormalize(const LocalTensor<float>& sec, const LocalTensor<float>& colrb) {
  Duplicate(colrb, 1.0f, SEC);
  PipeBarrier<PIPE_V>();
  constexpr uint64_t colMask = 4;
  constexpr uint8_t colRepeat = B;
  const BinaryRepeatParams colAdd(1, 1, 1, 4, 4, 4);
  const UnaryRepeatParams colCopy(1, 1, 4, 4);
  Add(colrb, sec, sec[8], colMask, colRepeat, colAdd);
  PipeBarrier<PIPE_V>();
  Add(colrb, colrb, sec[16], colMask, colRepeat, colAdd);
  PipeBarrier<PIPE_V>();
  Add(colrb, colrb, sec[24], colMask, colRepeat, colAdd);
  PipeBarrier<PIPE_V>();
  Adds(colrb[8], colrb, 0.0f, colMask, colRepeat, colCopy);
  Adds(colrb[16], colrb, 0.0f, colMask, colRepeat, colCopy);
  Adds(colrb[24], colrb, 0.0f, colMask, colRepeat, colCopy);
  PipeBarrier<PIPE_V>();
  Div(sec, sec, colrb, SEC);
  PipeBarrier<PIPE_V>();
 }
 __aicore__ inline void Process() {
  auto in = inQ.AllocTensor<float>();
  auto sec = secQ.AllocTensor<float>();
  auto rs = rsQ.AllocTensor<float>();
  auto rs1 = rs1Q.AllocTensor<float>();
  auto rb = rbQ.AllocTensor<float>();
  auto colrb = colrbQ.AllocTensor<float>();

  DataCopy(in, xGm, ELEMS);
  PipeBarrier<PIPE_ALL>();
  Exp(in, in, ELEMS);
  PipeBarrier<PIPE_ALL>();

  Duplicate(sec, 0.0f, SEC);
  for (int m = 0; m < B; ++m) {
   int b = m * 16, p = m * 32;
   float v0=in.GetValue(b), v1=in.GetValue(b+1), v2=in.GetValue(b+2), v3=in.GetValue(b+3);
   float v4=in.GetValue(b+4), v5=in.GetValue(b+5), v6=in.GetValue(b+6), v7=in.GetValue(b+7);
   float v8=in.GetValue(b+8), v9=in.GetValue(b+9), v10=in.GetValue(b+10), v11=in.GetValue(b+11);
   float v12=in.GetValue(b+12), v13=in.GetValue(b+13), v14=in.GetValue(b+14), v15=in.GetValue(b+15);
   sec.SetValue(p+0, v0); sec.SetValue(p+1, v1); sec.SetValue(p+2, v2); sec.SetValue(p+3, v3);
   sec.SetValue(p+8, v4); sec.SetValue(p+9, v5); sec.SetValue(p+10, v6); sec.SetValue(p+11, v7);
   sec.SetValue(p+16, v8); sec.SetValue(p+17, v9); sec.SetValue(p+18, v10); sec.SetValue(p+19, v11);
   sec.SetValue(p+24, v12); sec.SetValue(p+25, v13); sec.SetValue(p+26, v14); sec.SetValue(p+27, v15);
  }
  PipeBarrier<PIPE_ALL>();

  // softmax: divide by row sums (no eps), then add eps
  RowNormalize(sec, rs, rs1, rb, false);
  Adds(sec, sec, EPS, SEC);
  PipeBarrier<PIPE_V>();

  // initial column normalize
  ColNormalize(sec, colrb);

  for (int it = 0; it < 9; ++it) {
   RowNormalize(sec, rs, rs1, rb, true);
   ColNormalize(sec, colrb);
  }

  // unpack sec (row orientation) to compact
  PipeBarrier<PIPE_ALL>();
  auto offsets = rs.template ReinterpretCast<int32_t>();
  auto offsetTmp = rb.template ReinterpretCast<int32_t>();
  CreateVecIndex(offsets, (int32_t)0, ELEMS);
  PipeBarrier<PIPE_V>();
  ShiftRight(offsetTmp, offsets, (int32_t)2, ELEMS);
  ShiftLeft(offsets, offsets, (int32_t)2, ELEMS);
  PipeBarrier<PIPE_V>();
  ShiftLeft(offsetTmp, offsetTmp, (int32_t)4, ELEMS);
  PipeBarrier<PIPE_V>();
  Add(offsets, offsets, offsetTmp, ELEMS);
  PipeBarrier<PIPE_V>();
  Gather(in, sec, offsets.template ReinterpretCast<uint32_t>(), 0, ELEMS);
  PipeBarrier<PIPE_ALL>();
  DataCopy(yGm, in, ELEMS);
 }
private:
 TPipe* pipe;
 TQue<QuePosition::VECIN, 1> inQ;
 TQue<QuePosition::VECCALC, 1> secQ, rsQ, rs1Q, rbQ, colrbQ;
 GlobalTensor<float> xGm, yGm;
};
extern "C" __global__ __aicore__ void sinkhorn_v3(GM_ADDR x, GM_ADDR y) {
 TPipe pipe;
 KernelSinkhornV3 op; op.Init(x, y, &pipe); op.Process();
}
#ifndef __CCE_KT_TEST__
extern "C" void sinkhorn_v3_do(uint32_t blockDim, void* l2ctrl, void* stream, uint8_t* x, uint8_t* y) {
 sinkhorn_v3<<<blockDim, l2ctrl, stream>>>(x, y);
}
#endif
