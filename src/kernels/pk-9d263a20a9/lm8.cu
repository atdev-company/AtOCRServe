// int8 products for the text model of the exact line (option, off by default: NativeLM.set_int8). Same layer sequence, same epilogues, same GDN and attention kernels as lm.cu; only the constant-weight products change:
// inputs int8 with one scale per row (maximum over the row after dividing by a constant per input channel), weights int8 with one scale per output channel (recipe: i8_recipe.py).
// mode: 1 = in_proj and gate + up (their norm kernel k_nq sees whole rows), 2 = out_proj, 4 = down_proj (one more pass over their input, k_dq, because the epilogue in front of them does not know the row maximum)
#include "lm.cu"
#include "lmq.h"
namespace q8n {
#include "gdn5q.h"
}
struct Lm8Args {
  int mode, pad;   // pad bit 0: quantisation passes from the first row on (default: last rows first)
  const float2 *gb1[24], *gb2[24]; const uint4 *w_in[24], *w_o[24], *w_up[24], *w_dn[24]; const float *cs_in[24], *cs_o[24], *cs_up[24], *cs_dn[24], *ic_o[24]; uint4 *A, *B; float2 *RA, *RB;   // gb: (norm weight / c, 0); ic_o: 1 / c of the inputs of out; A, B: int8 inputs
};
extern "C" int lm8_args_size() { return sizeof(Lm8Args); }
extern "C" int lm8_run(const LmArgs* a, const Lm8Args* q, void (*hook)(int), cudaStream_t s) {
  constexpr int WM = 2, WN = 2, MT = 4, NT = 4, TH = 128; const int M = a->M; auto gn = [](int N) { return (N + WN * NT - 1) / (WN * NT); }; auto GB = [&](int N, int MR = 4) { return (M + WM * MR - 1) / (WM * MR) * gn(N); };
  static bool once = false; if (!once) { once = true; cudaFuncSetAttribute(gdn5<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Gdn5Sh)); cudaFuncSetAttribute(gqa3<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, 6 * 16384 + 32768); }
  if (a->pages > MAXP || a->gvar != 5 || a->sg || a->njs || a->nbm) return -2;                                       // whole pages, or a continuation; no constant block, segments or skipped rows
  if (a->first == 0 && (a->feat || a->S0)) k_embed<<<M, 256, 0, s>>>(a->emap, (const uint32_t*)a->feat, a->emb, a->x, a->st);
  int NF = 0; for (int l = 0; l < 25; l++) if (a->slot[l] >= 0) NF++; const int mr = tall(M, WM, gn(64)); const int rev = !(q->pad & 1), rl = rev ? M - 1 : -1; const bool q1 = q->mode & 1, q2 = q->mode & 2, q4 = q->mode & 4;
  auto feat = [&](int l) { if (a->rows && a->slot[l] >= 0) k_rows<<<(a->nrows + 7) / 8, 256, 0, s>>>((const uint32_t*)a->x, a->rows, a->nrows, a->slot[l], NF, a->D, a->st, l == 24 ? a->fnorm : nullptr); };
  auto nq = [&](const float2* gb) { k_nq<64, false><<<(M + 1) / 2, 256, 0, s>>>(a->x, a->st, gb, q->A, q->RA, M, rev); };
  for (int l = a->first; l < a->last; l++) { if (hook) hook(l); feat(l); DBG_(l, 0); if (q1) nq(q->gb1[l]); DBG_(l, 1);
    if (l % 4 != 3) { const size_t gi = l - l / 4, so = gi * a->pages * 16 * 16384, co = gi * a->pages * 6144 * 3; const float* S0 = a->S0 ? a->S0 + so : nullptr; const __nv_bfloat16* C0 = a->C0 ? (const __nv_bfloat16*)a->C0 + co : nullptr;
      const In5 in = {a->cw[l], a->hs, a->ks, a->ps, a->RB, a->RS, a->NQ}; const q8n::In5 i8 = {a->cw[l], a->hs, a->ks, a->ps, a->RB, a->RS, a->NQ};
      if (q1) q8n::in5<64, true><<<(M + 7) / 8 * 65, 128, 0, s>>>(q->A, q->w_in[l], q->RA, M, a->raw, i8, 65, 0, 0, q->cs_in[l]); else in5<64><<<(M + 7) / 8 * 65, 128, 0, s>>>(a->x, a->w_in[l], a->st, M, a->raw, in, 65, 0, 0);
      if (a->nf) fix5<<<a->nf * 16, 96, 0, s>>>(a->jf, in, C0, nullptr, a->raw);
      gdn5<false><<<a->njg, 384, sizeof(Gdn5Sh), s>>>(a->raw, a->jg, a->ad[l], a->gn[l], a->NQ, a->o, a->S + so, S0, nullptr, nullptr, nullptr); conv5<<<a->njc5, 192, 0, s>>>((const uint32_t*)a->RS, a->jc5, (__nv_bfloat16*)a->C + co, C0);
    } else { const int ai = l / 4;
      if (a->pkv) for (int p = 0; p < a->pages; p++) if (a->n0[p]) { const PfxKV& f = a->pfx[p][ai]; const int NP = (a->n0[p] + 15) / 16;
        if (f.KS) k_kvin<int8_t><<<2 * NP, 256, 0, s>>>((const int8_t*)f.K, (const int8_t*)f.V, f.KS, f.VS, a->ST, a->SU, a->n0[p], NP, a->pkv, a->MP, a->pt0[p]);
        else k_kvin<__nv_bfloat16><<<2 * NP, 256, 0, s>>>((const __nv_bfloat16*)f.K, (const __nv_bfloat16*)f.V, nullptr, nullptr, a->ST, a->SU, a->n0[p], NP, a->pkv, a->MP, a->pt0[p]); }
      if (q1) g_rms8<4, 2, 4, 32, 2><<<(M + 7) / 8 * 20, 256, 0, s>>>(q->A, q->w_in[l], q->RA, M, 320, a->q, a->kv, a->g, a->rope, a->nw[l], 20, 0, M, q->cs_in[l], nullptr);
      else g_rms<4, 2, 4, 64, 2><<<(M + 7) / 8 * 20, 256, 0, s>>>(a->x, a->w_in[l], a->st, M, 320, a->q, a->kv, a->g, a->rope, a->nw[l], 20, 0, 0, M);
      ATT(a->nja)(a->q, a->kv, a->g, a->o, a->ja, a->segs, M, a->off, a->bad, a->pkv, a->MP, nullptr, 0);
      k_kv<<<2 * M, 256, 0, s>>>(a->kv, a->K + (size_t)ai * 2 * M * 16 * 128, (__nv_bfloat16*)a->V + (size_t)ai * 2 * M * 16 * 256, M);
      if (a->K8) { const size_t r = (size_t)ai * M * 16 * 2; k_kv8<<<2 * M, 256, 0, s>>>(a->kv, a->K8 + r * 256, a->V8 + r * 256, a->KS + r, a->VS + r, M); } }
    DBG_(l, 3); if (q2) { k_dq<128><<<M, 256, 0, s>>>(a->o, q->ic_o[l], q->B, q->RB, rl); DBG_(l, 4);
      if (mr == 5) g_res8d<5, WM, WN, 64><<<GB(64, 5), TH, 0, s>>>(q->B, q->w_o[l], q->cs_o[l], q->RB, a->x, a->st, M, 64, gn(64)); else g_res8d<4, WM, WN, 64><<<GB(64), TH, 0, s>>>(q->B, q->w_o[l], q->cs_o[l], q->RB, a->x, a->st, M, 64, gn(64)); }
    else if (mr == 5) g_res<5, WM, WN, 128, NCW, false><<<GB(64, 5), TH, 0, s>>>(a->o, a->w_o[l], nullptr, a->x, a->x, a->st, M, 64, gn(64), 0); else g_res<4, WM, WN, 128, NCW, false><<<GB(64), TH, 0, s>>>(a->o, a->w_o[l], nullptr, a->x, a->x, a->st, M, 64, gn(64), 0);
    DBG_(l, 5); if (q1) { nq(q->gb2[l]); DBG_(l, 6); g_rms8<MT, WM, WN, 32, 1><<<GB(448), TH, 0, s>>>(q->A, q->w_up[l], q->RA, M, 448, a->u, nullptr, nullptr, nullptr, nullptr, gn(448), 0, M, q->cs_up[l], nullptr); }
    else g_rms<MT, WM, WN, 64, 1><<<GB(448), TH, 0, s>>>(a->x, a->w_up[l], a->st, M, 448, a->u, nullptr, nullptr, nullptr, nullptr, gn(448), 0, 0, M);
    DBG_(l, 7); if (q4) { k_dq<224><<<M, 256, 0, s>>>(a->u, nullptr, q->B, q->RB, rl); DBG_(l, 8);                                              // 1 / c of down's input is part of the scales of up_proj (cs_up), so mode 4 needs mode 1
      if (mr == 5) g_res8d<5, WM, WN, 112><<<GB(64, 5), TH, 0, s>>>(q->B, q->w_dn[l], q->cs_dn[l], q->RB, a->x, a->st, M, 64, gn(64)); else g_res8d<4, WM, WN, 112><<<GB(64), TH, 0, s>>>(q->B, q->w_dn[l], q->cs_dn[l], q->RB, a->x, a->st, M, 64, gn(64)); }
    else if (mr == 5) g_res<5, WM, WN, 224, NCW, false><<<GB(64, 5), TH, 0, s>>>(a->u, a->w_dn[l], nullptr, a->x, a->x, a->st, M, 64, gn(64), 0); else g_res<4, WM, WN, 224, NCW, false><<<GB(64), TH, 0, s>>>(a->u, a->w_dn[l], nullptr, a->x, a->x, a->st, M, 64, gn(64), 0);
    DBG_(l, 9);
  }
  if (a->last == 24) { feat(24); if (a->want_argmax) { constexpr int NV = 248320 / 16; g_argmax<MT, WM, WN, 64><<<GB(NV), TH, 0, s>>>(a->x, a->w_head, a->st, M, NV, gn(NV), a->PV, a->PI); k_amax<<<M * 16, 256, 0, s>>>(a->PV, a->PI, NV / 4, a->amax); } }
  if (hook) hook(a->last); return cudaGetLastError();
}
