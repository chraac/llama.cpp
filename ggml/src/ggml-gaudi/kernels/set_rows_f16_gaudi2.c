// set_rows_f16_gaudi2.c — KV-cache write, f32 rows -> f16 cache (P1b).
//
//   src : {NC, nr}    f32   rows to store (k_cur / v_cur after rope)
//   idx : {nr}        i64   destination row per source row
//   dst : {NC, n_kv}  f16   the cache (a ggml view of it: dst == the cache VA)
//
// dst[i, idx[t]] = src[i, t] for every column.
//
// The cache is not the same type as the source: llama.cpp writes f32
// activations into an f16 cache and the CPU path converts on store, so this
// kernel converts with the TPC's round-to-nearest-even f32->f16.
//
// 128 columns per work point, because that is the shape the conversion wants:
// a VLM holds 64 f32 or 128 f16, `convert_float128_to_half128` takes the pair
// of 64-lane f32 vectors that fill one 128-lane f16 store, and the store
// itself is 128 elements wide. A row whose width is not a 128 multiple stores
// only its low lanes (the short store is predicated, so a tail never spills
// into the next cache row).
//
// idx is i64 (llama-kv-cache.cpp passes I64 indices). The low 32 bits of the
// i64 are the row — n_kv < 2^31 and indices are non-negative — so the index
// tensor is described as a 4-byte-element view and row t is element 2t
// (little-endian, which is the only byte order the TPC sees).
//
// P1a: dst is host-resident under `-nkvo 1` (the CPU buft holds the cache);
// the dispatcher pins it into the device MMU and the descriptor carries the
// driver's VA, so this store goes over PCIe into the same memory the CPU
// attention tower then reads. That is the whole point of P1b: the write stops
// being a CPU op between two device segments.
//
// Index space: dim0 = 128-column chunks (the partitioned axis, one chunk per
// work point), dim1 = source rows.

#include "sync_gaudi2.h"

void main(tensor src, tensor idx, tensor dst, tensor mailbox, tensor dep_idx, tensor word)
{
    sync_wait(mailbox, dep_idx);  // S11: deps ready

    const int5 start = get_index_space_offset();
    const int5 end   = get_index_space_size() + start;

    const int NC = get_dim_size(dst, 0);

    for (int t = start[1]; t < end[1]; ++t)
    {
        const int row = s_i32_ld_g(gen_addr((int5) {2 * t, 0, 0, 0, 0}, idx));

        for (int c = start[0] * 128; c < end[0] * 128; c += 128)
        {
            const int5 c0 = {c, t, 0, 0, 0};
            const int5 c1 = {c + 64, t, 0, 0, 0};

            // a load past the row end pads with 0 and is never stored
            const float128 pair = {v_f32_ld_tnsr_b(c0, src), v_f32_ld_tnsr_b(c1, src)};
            const half128  h    = convert_float128_to_half128(pair, SW_RHNE | SW_LINEAR);

            const int5 q    = {c, row, 0, 0, 0};
            const int  left = NC - c;
            if (left >= 128)
            {
                v_f16_st_tnsr(q, dst, h);
            }
            else
            {
                v_f16_st_tnsr_partial(q, dst, h, left - 1, 0);
            }
        }
    }

    sync_publish(word);  // S11: announce this partition
}
