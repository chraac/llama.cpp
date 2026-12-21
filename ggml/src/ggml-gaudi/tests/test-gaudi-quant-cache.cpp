// tests/test-gaudi-quant-cache.cpp — host-side pin for the D6 quant-cache
// soundness fixes (no env reads, no device, no card).
//
// The bug this guards: the cross-split D6 cache keyed only on the activation
// tensor object pointer and (k, n_tok, affine), and invalidated only exact
// producer dst pointers. test-backend-ops reuses a fixed ggml context / tensor
// addresses across cases and writes graph-input leaves through the buffer
// vtable, which never reached the cache. The state machine now snapshots the
// activation (root, buffer, ranges, type, extents, strides, view offset, epoch)
// and each of the four plane byte ranges (including x_q_blk), invalidates by
// root/range on writes and frees, and validates launcher scratch-handout
// generations.
//
// All cases drive the pure header state machine directly; the fake launcher
// exercises the base-class scratch-range tracker.

#include "gaudi-quant-cache.h"
#include "ggml.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>

namespace {

using namespace ggml::gaudi;

class fake_launcher : public launcher {
  public:
    int launch(const gaudi_launch_desc &) override { return 0; }
    int synchronize() override { return 0; }
};

struct tensor_ctx {
    ggml_context * ctx = nullptr;
    tensor_ctx() {
        ggml_init_params p = {
            /* .mem_size   = */ ggml_tensor_overhead() * 64 + 4096,
            /* .mem_base   = */ nullptr,
            /* .no_alloc   = */ true,
        };
        ctx = ggml_init(p);
    }
    ~tensor_ctx() {
        if (ctx != nullptr) {
            ggml_free(ctx);
        }
    }
    ggml_tensor * make(int64_t k, int64_t n_tok, uint64_t addr) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n_tok);
        t->data         = (void *) (uintptr_t) addr;
        t->buffer       = nullptr;
        return t;
    }
};

constexpr uint64_t kActAddr = 0x10000000ull;
constexpr uint64_t kQAddr   = 0x20000000ull;
constexpr uint64_t kDAddr   = 0x30000000ull;
constexpr uint64_t kSAddr   = 0x40000000ull;
constexpr uint64_t kBlkAddr = 0x50000000ull;
constexpr uint64_t kX16Addr = 0x60000000ull;

constexpr uint32_t kK    = 64;
constexpr uint32_t kNtok = 1;
constexpr size_t   kQBytes   = (size_t) kK * kNtok;        // 64
constexpr size_t   kDBytes   = (size_t) (kK / 32) * kNtok * sizeof(float);  // 8
constexpr size_t   kBlkBytes = (size_t) (kK / 32) * 1024 * kNtok;          // 2048
constexpr size_t   kX16Bytes = (size_t) kK * kNtok * 2;    // 128

quant_cache_entry make_entry(fake_launcher * l, uint64_t xq = kQAddr, uint64_t xd = kDAddr, uint64_t xs = 0,
                             uint64_t blk = 0) {
    if (l != nullptr) {
        l->note_scratch_handout(xq, kQBytes);
        l->note_scratch_handout(xd, kDBytes);
        if (xs != 0) {
            l->note_scratch_handout(xs, kDBytes);
        }
    }
    quant_cache_entry e;
    e.x_q     = quant_make_plane(xq, kQBytes, l);
    e.x_d     = quant_make_plane(xd, kDBytes, l);
    e.x_s     = xs != 0 ? quant_make_plane(xs, kDBytes, l) : quant_plane{};
    e.x_q_blk = blk != 0 ? quant_make_arena_plane(blk, kBlkBytes) : quant_plane{};
    return e;
}

void store(quant_cache_state & st, const ggml_tensor * x, const quant_cache_entry & e, bool across_splits = true) {
    const uint64_t dev_addr  = (uint64_t) (uintptr_t) x->data;
    const uint64_t dev_bytes = (uint64_t) ggml_nbytes(x);
    st.store(x, kK, kNtok, false, e, dev_addr, dev_bytes, across_splits);
}

bool lookup(quant_cache_state & st, const ggml_tensor * x, const launcher * l, quant_cache_entry * out = nullptr) {
    const uint64_t dev_addr  = (uint64_t) (uintptr_t) x->data;
    const uint64_t dev_bytes = (uint64_t) ggml_nbytes(x);
    return st.lookup(x, kK, kNtok, false, dev_addr, dev_bytes, l, out);
}

// h1421: the 16-bit cast plane (plane kind cast16) helpers.
quant_cache_entry make_cast16_entry(fake_launcher * l, uint64_t x16 = kX16Addr, uint32_t k = kK) {
    const size_t bytes = (size_t) k * kNtok * 2;
    if (l != nullptr && x16 != 0) {
        l->note_scratch_handout(x16, bytes);
    }
    quant_cache_entry e;
    e.x16 = x16 != 0 ? quant_make_plane(x16, bytes, l) : quant_plane{};
    return e;
}

void store_kind(quant_cache_state & st, const ggml_tensor * x, uint32_t k, uint32_t n_tok,
                const quant_cache_entry & e, quant_plane_kind kind, bool across_splits = true) {
    const uint64_t dev_addr  = (uint64_t) (uintptr_t) x->data;
    const uint64_t dev_bytes = (uint64_t) ggml_nbytes(x);
    st.store(x, k, n_tok, false, e, dev_addr, dev_bytes, across_splits, kind);
}

bool lookup_cast16(quant_cache_state & st, const ggml_tensor * x, uint32_t k, const launcher * l,
                   quant_cache_entry * out = nullptr) {
    const uint64_t dev_addr  = (uint64_t) (uintptr_t) x->data;
    const uint64_t dev_bytes = (uint64_t) ggml_nbytes(x);
    return st.lookup(x, k, kNtok, false, dev_addr, dev_bytes, l, out, quant_plane_kind::cast16);
}

quant_write_event write_event(const ggml_tensor * t, uint64_t begin, uint64_t end) {
    quant_write_event ev;
    ev.tensor = t;
    ev.raw    = quant_byte_range{ begin, end };
    if (t != nullptr && t->buffer == nullptr) {
        ev.dev = ev.raw;  // unit tensors carry no buffer; treat pointer space as device
    }
    return ev;
}

}  // namespace

TEST(GaudiQuantCache, StoreThenLookupHits) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    store(st, x, make_entry(&l));
    quant_cache_entry out;
    ASSERT_TRUE(lookup(st, x, &l, &out));
    EXPECT_EQ(out.x_q.va(), kQAddr);
    EXPECT_EQ(out.x_d.va(), kDAddr);
    EXPECT_EQ(st.entry_count(), 1u);
}

TEST(GaudiQuantCache, SetTensorWriteInvalidates) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    ggml_tensor *     y = tc.make(kK, kNtok, kActAddr + 0x1000);
    fake_launcher     l;
    quant_cache_state st;
    store(st, x, make_entry(&l));
    ASSERT_TRUE(lookup(st, x, &l));
    // a write to a different tensor outside x's range leaves the record live
    st.invalidate_write(write_event(y, kActAddr + 0x1000, kActAddr + 0x1010));
    EXPECT_TRUE(lookup(st, x, &l));
    // a range-only write (no tensor identity) covering part of x invalidates it
    quant_write_event bare;
    bare.raw = quant_byte_range{ kActAddr + 16, kActAddr + 32 };
    bare.dev = bare.raw;
    st.invalidate_write(bare);
    EXPECT_FALSE(lookup(st, x, &l));
    EXPECT_EQ(st.entry_count(), 0u);
}

TEST(GaudiQuantCache, SameAddressDifferentLayoutMisses) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    store(st, x, make_entry(&l));
    ASSERT_TRUE(lookup(st, x, &l));
    x->nb[1] += 64;  // same address/type object, different layout
    EXPECT_FALSE(lookup(st, x, &l));
    EXPECT_EQ(st.entry_count(), 0u);
}

TEST(GaudiQuantCache, ViewOfDstInvalidated) {
    tensor_ctx        tc;
    ggml_tensor *     root = tc.make(kK, 2, kActAddr);
    ggml_tensor *     view = ggml_view_2d(tc.ctx, root, kK, 1, root->nb[1], 0);
    fake_launcher     l;
    quant_cache_state st;
    store(st, root, make_entry(&l));
    ASSERT_TRUE(lookup(st, root, &l));
    // writing through a view of the cached base invalidates by root/range
    st.invalidate_write(write_event(view, (uint64_t) (uintptr_t) view->data, (uint64_t) (uintptr_t) view->data + 32));
    EXPECT_FALSE(lookup(st, root, &l));
}

TEST(GaudiQuantCache, BaseWriteInvalidatesViewRecord) {
    tensor_ctx        tc;
    ggml_tensor *     root = tc.make(kK, 2, kActAddr);
    ggml_tensor *     view = ggml_view_2d(tc.ctx, root, kK, 1, root->nb[1], 0);
    fake_launcher     l;
    quant_cache_state st;
    store(st, view, make_entry(&l));
    ASSERT_TRUE(lookup(st, view, &l));
    // writing the base tensor overlaps the cached view's range and shares root
    st.invalidate_write(write_event(root, kActAddr, kActAddr + (uint64_t) ggml_nbytes(root)));
    EXPECT_FALSE(lookup(st, view, &l));
}

TEST(GaudiQuantCache, FreeBufferClearsAndBumpsEpoch) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    store(st, x, make_entry(&l));
    const uint64_t e0 = st.epoch();
    st.invalidate_buffer(nullptr, quant_byte_range{ kActAddr, kActAddr + 4096 }, quant_byte_range{}, /*free_epoch*/ true);
    EXPECT_GT(st.epoch(), e0);
    EXPECT_FALSE(lookup(st, x, &l));
    EXPECT_EQ(st.entry_count(), 0u);
}

TEST(GaudiQuantCache, RangeOverlapAliasEvictsIncludingXqBlk) {
    tensor_ctx        tc;
    ggml_tensor *     xa = tc.make(kK, kNtok, kActAddr);
    // distinct activation address for the second tensor
    ggml_tensor *     xb = tc.make(kK, kNtok, kActAddr + 0x10000);
    fake_launcher     l;
    quant_cache_state st;
    // A has x_q_blk at kBlkAddr .. kBlkAddr + 2048
    store(st, xa, make_entry(&l, kQAddr, kDAddr, 0, kBlkAddr));
    ASSERT_TRUE(lookup(st, xa, &l));
    // B's x_d starts inside A's x_q_blk range (overlap, not equal VA)
    const uint64_t bd = kBlkAddr + 0x100;
    store(st, xb, make_entry(&l, kQAddr + 0x8000, bd, 0, 0));
    EXPECT_FALSE(lookup(st, xa, &l));
    ASSERT_TRUE(lookup(st, xb, &l));
}

TEST(GaudiQuantCache, NaturalQuantizerKeepsPackedPlane) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    store(st, x, make_entry(&l, kQAddr, kDAddr, 0, kBlkAddr));
    store(st, x, make_entry(&l, kQAddr, kDAddr, 0, 0));  // x_q_blk empty
    quant_cache_entry out;
    ASSERT_TRUE(lookup(st, x, &l, &out));
    EXPECT_EQ(out.x_q_blk.va(), kBlkAddr);
}

TEST(GaudiQuantCache, ScratchHandoutReuseInvalidates) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    store(st, x, make_entry(&l));
    ASSERT_TRUE(lookup(st, x, &l));
    // unrelated scratch handout does not touch the cached ranges
    l.note_scratch_handout(0x70000000ull, 4096);
    EXPECT_TRUE(lookup(st, x, &l));
    // a second handout of x_q's range bumps its generation -> miss
    l.note_scratch_handout(kQAddr, kQBytes);
    EXPECT_FALSE(lookup(st, x, &l));
}

TEST(GaudiQuantCache, GraphEntryKeepsCrossSplitRecordsAndResetsFuse) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    store(st, x, make_entry(&l));
    st.fuse_note(x, kK, kNtok, false);
    ASSERT_TRUE(st.fuse_would_hit(x, kK, kNtok, false));
    st.graph_entry(/*across_splits*/ true);
    EXPECT_FALSE(st.fuse_would_hit(x, kK, kNtok, false));
    EXPECT_TRUE(lookup(st, x, &l));  // cross-split record survives
    const uint64_t e1 = st.epoch();
    st.graph_entry(/*across_splits*/ false);
    EXPECT_GT(st.epoch(), e1);
    EXPECT_FALSE(lookup(st, x, &l));
}

TEST(GaudiQuantCache, ClearBumpsEpochAndMisses) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    store(st, x, make_entry(&l));
    const uint64_t e0 = st.epoch();
    st.clear_and_bump();
    EXPECT_GT(st.epoch(), e0);
    EXPECT_FALSE(lookup(st, x, &l));
}

TEST(GaudiQuantCache, RangeOverlapsPlanesIncludesPackedPlane) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    store(st, x, make_entry(&l, kQAddr, kDAddr, 0, kBlkAddr));
    EXPECT_TRUE(st.range_overlaps_planes(x, kK, kNtok, false, kQAddr + 16, kQAddr + 32));
    EXPECT_TRUE(st.range_overlaps_planes(x, kK, kNtok, false, kBlkAddr + 1024, kBlkAddr + 1032));
    EXPECT_FALSE(st.range_overlaps_planes(x, kK, kNtok, false, kQAddr + 0x1000, kQAddr + 0x2000));
}

TEST(GaudiQuantCache, Cast16SameTensorSameKHits) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    store_kind(st, x, kK, kNtok, make_cast16_entry(&l), quant_plane_kind::cast16);
    quant_cache_entry out;
    ASSERT_TRUE(lookup_cast16(st, x, kK, &l, &out));
    EXPECT_EQ(out.x16.va(), kX16Addr);
    EXPECT_EQ(st.entry_count(), 1u);
    // the quantized kind has no record on this tensor
    EXPECT_FALSE(lookup(st, x, &l));
}

TEST(GaudiQuantCache, Cast16DifferentTensorMisses) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    ggml_tensor *     y = tc.make(kK, kNtok, kActAddr + 0x10000);
    fake_launcher     l;
    quant_cache_state st;
    store_kind(st, x, kK, kNtok, make_cast16_entry(&l), quant_plane_kind::cast16);
    ASSERT_TRUE(lookup_cast16(st, x, kK, &l));
    EXPECT_FALSE(lookup_cast16(st, y, kK, &l));
    EXPECT_EQ(st.entry_count(), 1u);
}

TEST(GaudiQuantCache, Cast16DifferentKMissesAndStaysSeparate) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK * 2, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    const uint64_t    addr2 = kX16Addr + 0x10000;
    store_kind(st, x, kK * 2, kNtok, make_cast16_entry(&l, addr2, kK * 2), quant_plane_kind::cast16);
    EXPECT_FALSE(lookup_cast16(st, x, kK, &l));
    quant_cache_entry out;
    ASSERT_TRUE(lookup_cast16(st, x, kK * 2, &l, &out));
    EXPECT_EQ(out.x16.va(), addr2);
    EXPECT_EQ(st.entry_count(), 1u);
}

TEST(GaudiQuantCache, QuantAndCast16RecordsStaySeparate) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    store(st, x, make_entry(&l));
    store_kind(st, x, kK, kNtok, make_cast16_entry(&l), quant_plane_kind::cast16);
    EXPECT_EQ(st.entry_count(), 2u);
    quant_cache_entry out;
    ASSERT_TRUE(lookup(st, x, &l, &out));
    EXPECT_EQ(out.x_q.va(), kQAddr);
    EXPECT_EQ(out.x16.va(), 0ull);
    quant_cache_entry out16;
    ASSERT_TRUE(lookup_cast16(st, x, kK, &l, &out16));
    EXPECT_EQ(out16.x16.va(), kX16Addr);
    EXPECT_FALSE(out16.x_q.range.valid());
    // storing the cast16 record again must not drop the quantized one
    store_kind(st, x, kK, kNtok, make_cast16_entry(&l), quant_plane_kind::cast16);
    EXPECT_EQ(st.entry_count(), 2u);
    EXPECT_TRUE(lookup(st, x, &l));
    EXPECT_TRUE(lookup_cast16(st, x, kK, &l));
}

TEST(GaudiQuantCache, Cast16ChangedSnapshotMisses) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    store_kind(st, x, kK, kNtok, make_cast16_entry(&l), quant_plane_kind::cast16);
    ASSERT_TRUE(lookup_cast16(st, x, kK, &l));
    x->nb[1] += 64;  // view layout changed after the store
    EXPECT_FALSE(lookup_cast16(st, x, kK, &l));
    EXPECT_EQ(st.entry_count(), 0u);
}

TEST(GaudiQuantCache, Cast16ChangedDevRangeMisses) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    store_kind(st, x, kK, kNtok, make_cast16_entry(&l), quant_plane_kind::cast16);
    ASSERT_TRUE(lookup_cast16(st, x, kK, &l));
    quant_cache_entry out;
    EXPECT_FALSE(st.lookup(x, kK, kNtok, false, kActAddr + 0x20, (uint64_t) ggml_nbytes(x), &l, &out,
                           quant_plane_kind::cast16));
    EXPECT_EQ(st.entry_count(), 0u);
}

TEST(GaudiQuantCache, Cast16GraphEntryResetDrops) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    store_kind(st, x, kK, kNtok, make_cast16_entry(&l), quant_plane_kind::cast16);
    const uint64_t e0 = st.epoch();
    st.graph_entry(/*across_splits*/ true);  // same-epoch record survives the split
    EXPECT_TRUE(lookup_cast16(st, x, kK, &l));
    st.graph_entry(/*across_splits*/ false);  // stale epoch + drop
    EXPECT_GT(st.epoch(), e0);
    EXPECT_FALSE(lookup_cast16(st, x, kK, &l));
    EXPECT_EQ(st.entry_count(), 0u);
}

TEST(GaudiQuantCache, Cast16ScratchHandoutReuseInvalidates) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    store_kind(st, x, kK, kNtok, make_cast16_entry(&l), quant_plane_kind::cast16);
    ASSERT_TRUE(lookup_cast16(st, x, kK, &l));
    l.note_scratch_handout(0x70000000ull, 4096);  // unrelated range
    EXPECT_TRUE(lookup_cast16(st, x, kK, &l));
    l.note_scratch_handout(kX16Addr, kX16Bytes);  // reuses the cast plane range
    EXPECT_FALSE(lookup_cast16(st, x, kK, &l));
    EXPECT_EQ(st.entry_count(), 0u);
}

TEST(GaudiQuantCache, Cast16AliasEvictsOtherRecord) {
    tensor_ctx        tc;
    ggml_tensor *     xa = tc.make(kK, kNtok, kActAddr);
    ggml_tensor *     xb = tc.make(kK, kNtok, kActAddr + 0x10000);
    fake_launcher     l;
    quant_cache_state st;
    store_kind(st, xa, kK, kNtok, make_cast16_entry(&l, kX16Addr), quant_plane_kind::cast16);
    ASSERT_TRUE(lookup_cast16(st, xa, kK, &l));
    // xb's x16 overlaps xa's range without sharing its start VA
    store_kind(st, xb, kK, kNtok, make_cast16_entry(&l, kX16Addr + 64), quant_plane_kind::cast16);
    EXPECT_FALSE(lookup_cast16(st, xa, kK, &l));
    ASSERT_TRUE(lookup_cast16(st, xb, kK, &l));
}

TEST(GaudiQuantCache, RangeOverlapsPlanesIncludesCast16) {
    tensor_ctx        tc;
    ggml_tensor *     x = tc.make(kK, kNtok, kActAddr);
    fake_launcher     l;
    quant_cache_state st;
    store_kind(st, x, kK, kNtok, make_cast16_entry(&l), quant_plane_kind::cast16);
    EXPECT_TRUE(st.range_overlaps_planes(x, kK, kNtok, false, kX16Addr + 16, kX16Addr + 32,
                                         quant_plane_kind::cast16));
    EXPECT_FALSE(st.range_overlaps_planes(x, kK, kNtok, false, kX16Addr + 0x1000, kX16Addr + 0x2000,
                                          quant_plane_kind::cast16));
}

TEST(GaudiQuantCache, ClearAndBumpDropsCast16AndQuant) {
    tensor_ctx        tc;
    ggml_tensor *     xa = tc.make(kK, kNtok, kActAddr);
    ggml_tensor *     xb = tc.make(kK, kNtok, kActAddr + 0x10000);
    fake_launcher     l;
    quant_cache_state st;
    store(st, xa, make_entry(&l));
    store_kind(st, xb, kK, kNtok, make_cast16_entry(&l), quant_plane_kind::cast16);
    EXPECT_EQ(st.entry_count(), 2u);
    const uint64_t e0 = st.epoch();
    st.clear_and_bump();
    EXPECT_GT(st.epoch(), e0);
    EXPECT_FALSE(lookup(st, xa, &l));
    EXPECT_FALSE(lookup_cast16(st, xb, kK, &l));
    EXPECT_EQ(st.entry_count(), 0u);
}
