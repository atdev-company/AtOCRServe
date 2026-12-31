// int8 products in the exact line's vision tower (approximate, off by default). Same sequence as vit_body in vit.cu; every product can stay in bf16.
// mode bits: 1 = qkv, 2 = fc1 (inputs behind a norm: k_nq, norm + quantise in one pass), 4 = proj, 8 = fc2 (inputs that need the maximum of the whole row first: k_dq), 16 = int8 queries and keys in the attention (qk8.h, needs 1). Weights: recipe of i8_recipe.py.
#include "vit.cu"
#include "ln8.h"
#include "qk8.h"
struct Vit8Args {   // gb: (norm weight, bias) / c; uc: (scale, bias) per output column; cs, b_: scale, bias per output column; ic: 1 / c of the inputs of proj and fc2; A, B int8 inputs, RA, RB row scales
  int mode, pad; const float2 *gb1[12], *gb2[12]; const uint4 *w_qkv[12], *w_proj[12], *w_fc1[12], *w_fc2[12]; const float4 *uc_qkv[12], *uc_fc1[12]; const float *cs_proj[12], *cs_fc2[12], *ic_proj[12], *ic_fc2[12]; uint4 *A, *B; float2 *RA, *RB;
  const float *qk[12], *sh[12]; float2* SQ; Att8Fn att8;   // mode 16: constants [24][64] and scale per key head [12] of every layer, scales of the queries, attention kernel
};
extern "C" int vit8_args_size() { return sizeof(Vit8Args); }
extern "C" int vit8_run(const VitArgs* a, const Vit8Args* q, int avar, AttnFn attn, cudaStream_t s) {
  constexpr int WM = 2, WN = 2, TH = 128; const int M = a->M, md = q->mode, rev = !(q->pad & 1), rl = rev ? M - 1 : -1; auto G = [&](int N, int MR = 4) { return (M + WM * MR - 1) / (WM * MR) * ((N + 7) / 8); }; const int mr = tall(M, WM, 6); int r;
  VitArgs b = *a; b.last = b.first; if (a->first == 0) { b.first = b.last = 0; if ((r = vit_body<2, 2>(&b, avar, attn, s))) return r; }   // patch embedding
  auto nq = [&](const float2* gb) { k_nq<48, true><<<(M + 1) / 2, 256, 0, s>>>(a->x, a->st, gb, q->A, q->RA, M, rev); };
  for (int l = a->first; l < a->last; l++) { DBG_(l, 0);
    if (md & 1) { nq(q->gb1[l]); DBG_(l, 1);
      if (md & 16) g_qk8<<<(M + 7) / 8 * 18, TH, 0, s>>>(q->A, q->w_qkv[l], q->uc_qkv[l], q->RA, M, a->q, a->kv, q->SQ, a->rope, q->qk[l]); else g_ln8<4, 2, 2, 24, 0><<<G(144), TH, 0, s>>>(q->A, q->w_qkv[l], q->uc_qkv[l], q->RA, M, 144, a->q, a->kv, a->rope, nullptr, 18, M); }
    else g_ln<4, WM, WN, 48, 0><<<G(144), TH, 0, s>>>(a->x, a->w_qkv[l], a->uc_qkv[l], a->st, M, 144, a->q, a->kv, a->rope, 18);
    if (md & 16) { DBG_(l, 2); if ((r = att8_(q->att8, avar >> 8, a->q, q->SQ, a->kv, q->sh[l], a->bias, a->o, a->jobs, a->njobs, M, a->bad, s))) return r; }
    else attn(avar, a->q, a->kv, a->bias, a->o, a->jobs, a->njobs, M, M, 12, a->pad_ ? 0.f : 0.125f, a->bad, s);
    DBG_(l, 3);
    if (md & 4) { k_dq<48><<<M, 256, 0, s>>>(a->o, q->ic_proj[l], q->B, q->RB, rl); DBG_(l, 4); g_res8d<4, WM, WN, 24><<<G(48), TH, 0, s>>>(q->B, q->w_proj[l], q->cs_proj[l], q->RB, a->x, a->st, M, 48, 6, a->b_proj[l]); }
    else g_res<4, WM, WN, 48, NCW, true><<<G(48), TH, 0, s>>>(a->o, a->w_proj[l], a->b_proj[l], a->x, a->x, a->st, M, 48, 6, 0);
    DBG_(l, 5);
    if (md & 2) { nq(q->gb2[l]); DBG_(l, 6); g_ln8<4, 2, 2, 24, 2><<<G(192), TH, 0, s>>>(q->A, q->w_fc1[l], q->uc_fc1[l], q->RA, M, 192, a->f, nullptr, nullptr, nullptr, 24, M); }
    else g_ln<4, WM, WN, 48, 1><<<G(192), TH, 0, s>>>(a->x, a->w_fc1[l], a->uc_fc1[l], a->st, M, 192, a->f, nullptr, nullptr, 24);
    DBG_(l, 7);
    if (md & 8) { k_dq<192><<<M, 256, 0, s>>>(a->f, q->ic_fc2[l], q->B, q->RB, rl); DBG_(l, 8);
      if (mr == 5) g_res8d<5, WM, WN, 96><<<G(48, 5), TH, 0, s>>>(q->B, q->w_fc2[l], q->cs_fc2[l], q->RB, a->x, a->st, M, 48, 6, a->b_fc2[l]); else g_res8d<4, WM, WN, 96><<<G(48), TH, 0, s>>>(q->B, q->w_fc2[l], q->cs_fc2[l], q->RB, a->x, a->st, M, 48, 6, a->b_fc2[l]); }
    else if (mr == 5) g_res<5, WM, WN, 192, NCW, true><<<G(48, 5), TH, 0, s>>>(a->f, a->w_fc2[l], a->b_fc2[l], a->x, a->x, a->st, M, 48, 6, 0); else g_res<4, WM, WN, 192, NCW, true><<<G(48), TH, 0, s>>>(a->f, a->w_fc2[l], a->b_fc2[l], a->x, a->x, a->st, M, 48, 6, 0);
    DBG_(l, 9);
    if ((r = cudaGetLastError())) return r; }
  if (a->last == 12) { b = *a; b.first = 12; return vit_body<2, 2>(&b, avar, attn, s); }   // merger
  return cudaGetLastError();
}
