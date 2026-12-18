#include "CppUnitTestFramework.hpp"
#include "kvflash_fused_mass_ref.h"
#include "common/batching/kv_slot_residency.h"
#include "common/kvflash_paged_transfer_cuda.h"
#include "common/batching/batch_slot_manager.h"
#include "common/kvflash_pager.h"
#include "common/kvflash_think_rewind.h"
#include "ggml-cpu.h"
#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
#include "common/gpu_runtime_compat.h"
#include "ggml-cuda.h"
#endif

#include <cmath>
#include <cstring>
#include <set>
#include <vector>
#include <stdexcept>
#define TEST_ASSERT(x) do { if (!(x)) throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": " #x); } while (false)


using namespace luce::common;

namespace {
struct KvSlotResidencyFixture {};
}  // namespace

TEST_CASE(KvSlotResidencyFixture, test_ten_64k_agents_admit_into_160k_pool_bounded) {
    // 163,840 tokens = 10,240 blocks of 16 tokens; 10 slots x 16,384 resident cap.
    PagedKvPool pool(/*physical_block_count=*/10240, /*max_sequences=*/10, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/131072);
    sm.set_max_resident_tokens(16384);

    std::vector<int32_t> prompt(65536, 42);
    SamplerCfg sampler;
    for (int i = 0; i < 10; ++i) {
        auto ar = sm.admit((uint64_t)(i + 1), prompt, sampler);
        TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    }
    TEST_ASSERT(pool.active_sequence_count() == 10);
}

TEST_CASE(KvSlotResidencyFixture, test_evict_recall_dense_block_table_and_shared_pin) {
    // Small pool: 160 blocks = 2,560 tokens, 2 slots, per-slot budget = 1,024 tokens (16 chunks of 64).
    PagedKvPool pool(/*physical_block_count=*/160, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/8192);
    sm.set_max_resident_tokens(1024);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 1024;
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 128;  // 2 pinned preamble chunks
    cfg.recall_chunks = 4;              // 2 units of 2 chunks
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    // Admit slot 0 with a 1,536-token (24-chunk) prompt (> 16-chunk budget).
    std::vector<int32_t> prompt(1536, 7);
    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/128);
    TEST_ASSERT(res.pinned_chunks(s0) == 2);

    // Prefill in 256-token chunks up to r_pos = 1408 (22 sealed chunks).
    std::string err;
    for (int pos = 0; pos < 1408;) {
        const int step = std::min(256, 1408 - pos);
        TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
        auto ch = sm.append_prefill(s0, step);
        TEST_ASSERT(ch.ok);
        res.on_tokens_written(s0, pos, pos + step);
        pos += step;
    }
    TEST_ASSERT(res.resident_chunks(s0) <= 16);
    TEST_ASSERT(res.is_chunk_resident(s0, 0));
    TEST_ASSERT(res.is_chunk_resident(s0, 1));
    TEST_ASSERT(res.stats(s0).evictions >= 6);

    // Pin the first 2 chunks in PagedKvPool (#1079 style) and verify eviction skips them.
    std::vector<uint32_t> pinned;
    TEST_ASSERT(pool.pin_prefix_blocks(sm.slot(s0).handle, 8, pinned) == PagedKvStatus::Ok);

    // Evict chunk 10 & 11 explicitly (already evicted if LRU, or guarantee via extra prefill) and score unit 5 (chunks 10,11) highest.
    // Candidate floor is kvflash_recall_first_chunk(2) == 10; tail window is [16..22).
    std::vector<float> scores(22, 0.1f);
    scores[10] = 9.0f;
    scores[11] = 9.0f;
    std::vector<int> picked;
    TEST_ASSERT(res.apply_recall(s0, /*r_pos=*/1408, /*prompt_end=*/1536, scores, /*unit=*/2, &picked, err));
    TEST_ASSERT(!picked.empty());
    TEST_ASSERT(picked[0] == 5);
    TEST_ASSERT(res.is_chunk_resident(s0, 10));
    TEST_ASSERT(res.is_chunk_resident(s0, 11));

    // Dense active block table has zero evicted (-1) holes and strictly <= budget tokens.
    std::vector<int32_t> active;
    int res_toks = 0, prefix_res = 0;
    TEST_ASSERT(res.build_active_block_table(s0, 1408, active, res_toks, prefix_res, 1408));
    TEST_ASSERT(res_toks <= 1024);
    TEST_ASSERT(res_toks == prefix_res);
    TEST_ASSERT((int)active.size() * 16 == res_toks);
    for (int32_t pb : active) { TEST_ASSERT(pb >= 0 && pb < 160); }

    // Finish prefill + decode 1 token, then verify Think-Rewind back to r_pos=1408.
    TEST_ASSERT(res.ensure_capacity(s0, 1408, 128, err));
    auto tail = sm.append_prefill(s0, 128);
    TEST_ASSERT(tail.ok);
    res.on_tokens_written(s0, 1408, 1536);
    sm.commit_prefill(s0);
    TEST_ASSERT(res.truncate(s0, 1408));
    TEST_ASSERT(sm.rewind_to_prefill(s0, 1408));
    TEST_ASSERT(sm.is_prefilling(s0));
    TEST_ASSERT(sm.slot(s0).cur_pos == 1408);

    pool.unpin_prefix_blocks(pinned);
    res.clear(s0);
    sm.retire(s0);
    TEST_ASSERT(pool.free_block_count() == 160);
}

TEST_CASE(KvSlotResidencyFixture, test_cow_snapshot_capture_and_bounded_restore) {
    PagedKvPool pool(/*physical_block_count=*/160, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/8192);
    sm.set_max_resident_tokens(1024);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 1024;
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 128;
    cfg.recall_chunks = 4;
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    // Slot 0 prefills 1,420 tokens (> 1,024 budget, unaligned tail!).
    std::vector<int32_t> p1(1420, 7);
    auto ar0 = sm.admit(1, p1, SamplerCfg{});
    TEST_ASSERT(ar0.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar0.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/128);
    std::string err;
    for (int pos = 0; pos < 1420;) {
        const int step = std::min(256, 1420 - pos);
        TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
        auto ch = sm.append_prefill(s0, step);
        TEST_ASSERT(ch.ok);
        res.on_tokens_written(s0, pos, pos + step);
        pos += step;
    }

    KvSlotResidency::Snapshot snap;
    TEST_ASSERT(res.capture_snapshot(s0, 1420, snap, err));
    TEST_ASSERT(snap.valid());
    TEST_ASSERT(snap.tokens == 1420);
    TEST_ASSERT((int)snap.chunks.size() == 23);

    // Retire slot 0 and restore into slot 1 for a 1,548-token follow-up turn!
    res.clear(s0);
    sm.retire(s0);
    std::vector<int32_t> p2(1548, 7);
    auto ar1 = sm.admit(2, p2, SamplerCfg{});
    TEST_ASSERT(ar1.status == BatchEngine::AdmitResult::Status::admitted);
    const int s1 = ar1.slot;
    std::vector<uint8_t> blk_mask, chk_mask;
    res.build_restore_resident_mask(snap, 128, blk_mask, chk_mask);
    std::vector<uint32_t> block_table;
    TEST_ASSERT(sm.seed_evicted_prefix(s1, 1420, blk_mask, block_table));
    TEST_ASSERT(res.restore_snapshot(s1, sm.slot(s1).handle, snap, 128, chk_mask, block_table, err));
    TEST_ASSERT(res.resident_chunks(s1) <= 16);
    TEST_ASSERT(sm.slot(s1).cur_pos == 1420);

    // Append remaining 128 tokens and verify dense active block table is valid & bounded.
    TEST_ASSERT(res.ensure_capacity(s1, 1420, 128, err));
    auto tail = sm.append_prefill(s1, 128);
    TEST_ASSERT(tail.ok);
    res.on_tokens_written(s1, 1420, 1548);
    std::vector<int32_t> active;
    int res_toks = 0, pre_toks = 0;
    TEST_ASSERT(res.build_active_block_table(s1, 1548, active, res_toks, pre_toks, 1420));
    TEST_ASSERT(res_toks <= 1024);
    TEST_ASSERT(res_toks - pre_toks == 128);

    res.clear(s1);
    sm.retire(s1);
    TEST_ASSERT(pool.free_block_count() == 160);
}

TEST_CASE(KvSlotResidencyFixture, test_dynamic_pin_reserve_and_low_chunk_recall) {
    // 1) Dynamic pin_reserve_chunks charges only actually pinned preamble chunks,
    //    not the full 4096-token ceiling (zero tail waste).
    {
        PagedKvPool pool(/*physical_block_count=*/2048, /*max_sequences=*/2, /*block_size=*/16);
        BatchSlotManager sm(pool, /*max_ctx=*/32768);
        sm.set_max_resident_tokens(16384);

        KvSlotResidency::Config cfg;
        cfg.per_slot_tokens = 16384;
        cfg.chunk_tokens = 64;
        cfg.preamble_reserve_tokens = 4096;  // 64-chunk ceiling
        cfg.recall_chunks = 60;
        cfg.tail_window_chunks = 4;
        KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

        std::vector<int32_t> p(2048, 3);
        auto a0 = sm.admit(1, p, SamplerCfg{});
        auto a1 = sm.admit(2, p, SamplerCfg{});
        TEST_ASSERT(a0.status == BatchEngine::AdmitResult::Status::admitted);
        TEST_ASSERT(a1.status == BatchEngine::AdmitResult::Status::admitted);
        res.init_slot(a0.slot, sm.slot(a0.slot).handle, /*preamble_tokens=*/1595);
        res.init_slot(a1.slot, sm.slot(a1.slot).handle, /*preamble_tokens=*/0);
        TEST_ASSERT(res.pinned_chunks(a0.slot) == 25);
        TEST_ASSERT(res.effective_pin_reserve_chunks(a0.slot) == 25);
        TEST_ASSERT(res.pinned_chunks(a1.slot) == 0);
        TEST_ASSERT(res.effective_pin_reserve_chunks(a1.slot) == 0);
        res.clear(a0.slot);
        res.clear(a1.slot);
        sm.retire(a0.slot);
        sm.retire(a1.slot);
    }

    // 2) Close the [64, 640) dead zone: with pinned_chunks < 10 and unit < 10,
    //    chunks [pinned_chunks..9] are eligible for recall instead of unrecallable.
    {
        PagedKvPool pool(/*physical_block_count=*/160, /*max_sequences=*/2, /*block_size=*/16);
        BatchSlotManager sm(pool, /*max_ctx=*/8192);
        sm.set_max_resident_tokens(1024);

        KvSlotResidency::Config cfg;
        cfg.per_slot_tokens = 1024;
        cfg.chunk_tokens = 64;
        cfg.preamble_reserve_tokens = 256;  // 4-chunk cap, only 2 chunks actually pinned
        cfg.recall_chunks = 4;
        cfg.tail_window_chunks = 2;
        KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

        std::vector<int32_t> prompt(1536, 7);
        auto ar = sm.admit(10, prompt, SamplerCfg{});
        TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
        const int s0 = ar.slot;
        res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/128);
        TEST_ASSERT(res.pinned_chunks(s0) == 2);
        TEST_ASSERT(res.effective_pin_reserve_chunks(s0) == 2);

        std::string err;
        for (int pos = 0; pos < 1408;) {
            const int step = std::min(256, 1408 - pos);
            TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
            auto ch = sm.append_prefill(s0, step);
            TEST_ASSERT(ch.ok);
            res.on_tokens_written(s0, pos, pos + step);
            pos += step;
        }
        TEST_ASSERT(!res.is_chunk_resident(s0, 2));
        TEST_ASSERT(!res.is_chunk_resident(s0, 3));

        // Score unit 1 (chunks 2, 3 — inside old [64, 640) dead zone) highest.
        std::vector<float> scores(22, 0.1f);
        scores[2] = 9.0f;
        scores[3] = 9.0f;
        std::vector<int> picked;
        TEST_ASSERT(res.apply_recall(s0, /*r_pos=*/1408, /*prompt_end=*/1536, scores, /*unit=*/2, &picked, err));
        TEST_ASSERT(!picked.empty());
        TEST_ASSERT(picked[0] == 1);
        TEST_ASSERT(res.is_chunk_resident(s0, 2));
        TEST_ASSERT(res.is_chunk_resident(s0, 3));

        res.clear(s0);
        sm.retire(s0);
        TEST_ASSERT(pool.free_block_count() == 160);
    }
}

TEST_CASE(KvSlotResidencyFixture, test_post_prefill_mode4_recall_at_prompt_end) {
    // Post-prefill recall (r_pos == prompt_end, Graffioh Mode 4 Fix #2):
    // single-pass prefill exceeds budget, then apply_recall(slot, end, end, ...)
    // recalls the highest-scoring evicted chunks into the resident pool before decode.
    PagedKvPool pool(/*physical_block_count=*/160, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/8192);
    sm.set_max_resident_tokens(1024);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 1024;  // 16 chunks
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 256;
    cfg.recall_chunks = 4;       // 2 units of 2 chunks
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    std::vector<int32_t> prompt(1408, 11);  // 22 sealed chunks (> 16 budget)
    auto ar = sm.admit(3, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/128);  // 2 pinned chunks
    std::string err;
    for (int pos = 0; pos < 1408;) {
        const int step = std::min(256, 1408 - pos);
        TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
        auto ch = sm.append_prefill(s0, step);
        TEST_ASSERT(ch.ok);
        res.on_tokens_written(s0, pos, pos + step);
        pos += step;
    }
    TEST_ASSERT(!res.is_chunk_resident(s0, 4));
    TEST_ASSERT(!res.is_chunk_resident(s0, 5));

    // Score evicted unit 2 (chunks 4, 5) highest and apply post-prefill recall at prompt_end.
    std::vector<float> scores(22, 0.1f);
    scores[4] = scores[5] = 25.0f;
    std::vector<int> picked;
    TEST_ASSERT(res.apply_recall(s0, /*r_pos=*/1408, /*prompt_end=*/1408, scores, /*unit=*/2, &picked, err));
    TEST_ASSERT(!picked.empty());
    TEST_ASSERT(picked[0] == 2);
    TEST_ASSERT(res.is_chunk_resident(s0, 4));
    TEST_ASSERT(res.is_chunk_resident(s0, 5));
    TEST_ASSERT(res.resident_chunks(s0) <= 16);

    res.clear(s0);
    sm.retire(s0);
    TEST_ASSERT(pool.free_block_count() == 160);
}

TEST_CASE(KvSlotResidencyFixture, test_think_rewind_unit_evicted_and_truncate_union_recall) {
    PagedKvPool pool(/*physical_block_count=*/200, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/8192);
    sm.set_max_resident_tokens(1536);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 1536;  // 24 chunks
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 640;  // 10 chunks
    cfg.recall_chunks = 4;       // 2 units of 2 chunks
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    // 36 chunks = 2304 tokens; R = 2176 (34 sealed chunks), suffix [2176..2304).
    std::vector<int32_t> prompt(2304, 17);
    auto ar = sm.admit(9, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/640);  // 10 pinned chunks (0..9)
    std::string err;

    // Prefill [0..R)
    const int r_pos = 2176;
    for (int pos = 0; pos < r_pos;) {
        const int step = std::min(256, r_pos - pos);
        TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
        auto ch = sm.append_prefill(s0, step);
        TEST_ASSERT(ch.ok);
        res.on_tokens_written(s0, pos, pos + step);
        pos += step;
    }

    // Mode 5 initial recall at R picks units 5 and 6 (chunks 10..13).
    std::vector<float> m5_scores(34, 0.1f);
    m5_scores[10] = m5_scores[11] = 20.0f;
    m5_scores[12] = m5_scores[13] = 19.0f;
    std::vector<int> m5_picked;
    TEST_ASSERT(res.apply_recall(s0, r_pos, 2304, m5_scores, /*unit=*/2, &m5_picked, err));
    TEST_ASSERT(m5_picked.size() == 2);
    TEST_ASSERT(!res.is_unit_evicted(s0, m5_picked[0], 2));
    TEST_ASSERT(res.is_unit_evicted(s0, 7, 2));  // chunks 14,15 evicted

    // Suffix prefill [R..2304)
    TEST_ASSERT(res.ensure_capacity(s0, r_pos, 128, err));
    auto suf = sm.append_prefill(s0, 128);
    TEST_ASSERT(suf.ok);
    res.on_tokens_written(s0, r_pos, 2304);

    // Push 4 buffered <think> preamble tokens in prefill phase.
    for (int k = 0; k < 4; ++k) {
        TEST_ASSERT(sm.push_prefill_token(s0, 100 + k));
        TEST_ASSERT(res.ensure_capacity(s0, 2304 + k, 1, err));
        auto tk = sm.append_prefill(s0, 1);
        TEST_ASSERT(tk.ok);
        res.on_tokens_written(s0, 2304 + k, 2304 + k + 1);
    }
    TEST_ASSERT(sm.slot(s0).cur_pos == 2308);
    TEST_ASSERT(sm.slot(s0).prompt_len == 2308);

    // Exact-mass scores rank evicted unit 7 (chunks 14,15) #1 -> triggers union rewind.
    std::vector<float> m4_scores(34, 0.1f);
    m4_scores[14] = m4_scores[15] = 50.0f;
    const int eff_pin = res.effective_pin_reserve_chunks(s0);
    const KvFlashRecallGate gate = kvflash_recall_gate(
        /*turn_found=*/true, r_pos, 2304, 64,
        res.budget_chunks(), eff_pin, cfg.recall_chunks);
    TEST_ASSERT(gate.skip == KvFlashRecallSkip::None);
    KvFlashRecallIn rin;
    rin.n_pool_blocks = res.budget_chunks();
    rin.cur_chunk = r_pos / 64;
    rin.recall_chunks = cfg.recall_chunks;
    rin.unit = 2;
    rin.reserve = gate.reserve;
    rin.pin_reserve_chunks = eff_pin;
    rin.pinned_chunks = res.pinned_chunks(s0);

    const auto trp = kvflash_think_rewind_plan(
        m5_picked, m4_scores, rin, 34, /*is_early_eos=*/false, KvFlashThinkRewindCfg{},
        [&](int u) { return res.is_unit_evicted(s0, u, 2); });
    TEST_ASSERT(trp.should_rewind);
    TEST_ASSERT(trp.keep_m5 == 1);

    // Rewind to R, apply union scores, and re-prefill [R..2304).
    TEST_ASSERT(res.truncate(s0, r_pos));
    TEST_ASSERT(sm.rewind_to_prefill(s0, r_pos));
    TEST_ASSERT(sm.slot(s0).cur_pos == r_pos);
    TEST_ASSERT(sm.slot(s0).prompt_len == 2304);
    TEST_ASSERT(sm.slot(s0).sample_history.size() == 2304);

    std::vector<int> union_picked;
    TEST_ASSERT(res.apply_recall(s0, r_pos, 2304, trp.union_scores, /*unit=*/2, &union_picked, err));
    TEST_ASSERT(!res.is_unit_evicted(s0, 7, 2));  // evicted unit 7 is now resident!
    TEST_ASSERT(res.ensure_capacity(s0, r_pos, 128, err));
    auto resuf = sm.append_prefill(s0, 128);
    TEST_ASSERT(resuf.ok);
    res.on_tokens_written(s0, r_pos, 2304);
    TEST_ASSERT(sm.slot(s0).cur_pos == 2304);
    TEST_ASSERT(res.resident_chunks(s0) <= 24);

    res.clear(s0);
    sm.retire(s0);
    TEST_ASSERT(pool.free_block_count() == 200);

    // Non-64-aligned rewind boundary protection (both R % 16 == 0 and R % 16 != 0):
    // protecting chunk r_pos / 64 prevents Pass-1 eviction from creating pre-R holes.
    for (int rem : {16, 37}) {
        auto ar = sm.admit(99, prompt, SamplerCfg{});
        TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
        const int s = ar.slot;
        res.init_slot(s, sm.slot(s).handle, 0);
        const int r_unaligned = 15 * 64 + rem;  // chunk 15 partial (16 or 37 tokens)
        int pos = 0;
        while (pos < r_unaligned) {
            const int step = std::min(128, r_unaligned - pos);
            TEST_ASSERT(res.ensure_capacity(s, pos, step, err));
            TEST_ASSERT(sm.append_prefill(s, step).ok);
            res.on_tokens_written(s, pos, pos + step);
            pos += step;
        }
        const int prot_chunk = r_unaligned / 64;
        // Advance far enough past r_unaligned to force heavy eviction (> 24 chunks resident).
        while (pos < 2304) {
            const int step = std::min(128, 2304 - pos);
            TEST_ASSERT(res.ensure_capacity(s, pos, step, err, -1, prot_chunk));
            TEST_ASSERT(sm.append_prefill(s, step).ok);
            res.on_tokens_written(s, pos, pos + step);
            pos += step;
        }
        TEST_ASSERT(res.is_chunk_resident(s, prot_chunk));
        TEST_ASSERT(res.truncate(s, r_unaligned));
        std::vector<int32_t> blocks;
        int rt = 0, pt = 0;
        TEST_ASSERT(res.build_active_block_table(s, r_unaligned, blocks, rt, pt));
        res.clear(s);
        sm.retire(s);
    }
    TEST_ASSERT(pool.free_block_count() == 200);
}

TEST_CASE(KvSlotResidencyFixture, test_prefill_output_committed_tokens_protocol) {
    BatchEngine::StepPlan plan;
    plan.prefills.push_back({0, 1});

    BatchEngine::StepResult ok_res;
    BatchEngine::PrefillOutput po;
    po.slot = 0;
    po.status = BatchEngine::PrefillOutput::Status::completed;
    po.committed_tokens = {10, 11, 12};
    po.token = 13;
    ok_res.prefills.push_back(po);
    TEST_ASSERT(validate_step_result(plan, ok_res, 2).empty());

    BatchEngine::StepResult bad_adv;
    BatchEngine::PrefillOutput pa;
    pa.slot = 0;
    pa.status = BatchEngine::PrefillOutput::Status::advanced;
    pa.committed_tokens = {10};
    bad_adv.prefills.push_back(pa);
    TEST_ASSERT(!validate_step_result(plan, bad_adv, 2).empty());

    BatchEngine::StepResult bad_neg;
    BatchEngine::PrefillOutput pn;
    pn.slot = 0;
    pn.status = BatchEngine::PrefillOutput::Status::completed;
    pn.committed_tokens = {10, -1};
    pn.token = 13;
    bad_neg.prefills.push_back(pn);
    TEST_ASSERT(!validate_step_result(plan, bad_neg, 2).empty());
}

TEST_CASE(KvSlotResidencyFixture, test_prefix_pin_aba_restores_privately) {
    // Pool of 96 blocks (1,536 tokens), 2 slots, per-slot budget 768 tokens (12 chunks).
    PagedKvPool pool(/*physical_block_count=*/96, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/4096);
    sm.set_max_resident_tokens(768);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 768;
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 64;  // only chunk 0 pinned
    cfg.recall_chunks = 4;             // 2 units of 2 chunks
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    // Seed slot 0 with a 256-token (4-chunk, 16-block) shared prefix pinned in pool.
    std::vector<int32_t> p_seed(256, 5);
    auto a_seed = sm.admit(1, p_seed, SamplerCfg{});
    TEST_ASSERT(a_seed.status == BatchEngine::AdmitResult::Status::admitted);
    TEST_ASSERT(sm.append_prefill(a_seed.slot, 256).ok);
    std::vector<uint32_t> orig_pinned;
    TEST_ASSERT(pool.pin_prefix_blocks(sm.slot(a_seed.slot).handle, 16, orig_pinned) == PagedKvStatus::Ok);
    sm.retire(a_seed.slot);

    // Admit slot 0 sharing orig_pinned blocks, then grow past budget so chunk 2 & 3 evict.
    std::vector<int32_t> p0(1024, 5);
    auto a0 = sm.admit(2, p0, SamplerCfg{}, /*shared_prefix_blocks=*/16);
    TEST_ASSERT(a0.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = a0.slot;
    TEST_ASSERT(sm.seed_shared_prefix(s0, orig_pinned.data(), 16, 256).ok);
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/64,
                  /*shared_tokens=*/256);

    std::string err;
    for (int pos = 256; pos < 960;) {
        const int step = std::min(128, 960 - pos);
        TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
        TEST_ASSERT(sm.append_prefill(s0, step).ok);
        res.on_tokens_written(s0, pos, pos + step);
        pos += step;
    }
    TEST_ASSERT(!res.is_chunk_resident(s0, 2));
    TEST_ASSERT(!res.is_chunk_resident(s0, 3));

    // Unpin original prefix and have a DIFFERENT request allocate & pin those
    // recycled block IDs (ABA setup).
    pool.unpin_prefix_blocks(orig_pinned);
    std::vector<int32_t> p_other(256, 99);
    auto a1 = sm.admit(3, p_other, SamplerCfg{});
    TEST_ASSERT(a1.status == BatchEngine::AdmitResult::Status::admitted);
    TEST_ASSERT(sm.append_prefill(a1.slot, 256).ok);
    std::vector<uint32_t> foreign_pinned;
    TEST_ASSERT(pool.pin_prefix_blocks(sm.slot(a1.slot).handle, 16, foreign_pinned) == PagedKvStatus::Ok);

    // Recall chunks 2 & 3 on slot 0: must restore PRIVATELY (never reattach foreign_pinned).
    std::vector<float> scores(15, 0.1f);
    scores[2] = scores[3] = 99.0f;
    std::vector<int> picked;
    TEST_ASSERT(res.apply_recall(s0, /*r_pos=*/960, /*prompt_end=*/1024, scores, /*unit=*/2, &picked, err));
    TEST_ASSERT(res.is_chunk_resident(s0, 2));
    TEST_ASSERT(res.is_chunk_resident(s0, 3));

    PagedKvSequenceSnapshot snap0;
    TEST_ASSERT(pool.sequence(sm.slot(s0).handle, snap0) == PagedKvStatus::Ok);
    for (int lb = 8; lb < 16; ++lb) {
        const uint32_t pb = snap0.block_table[(size_t)lb];
        TEST_ASSERT(pb != PagedKvPool::kEvictedBlock);
        for (uint32_t fpb : foreign_pinned) {
            TEST_ASSERT(pb != fpb);
        }
    }

    pool.unpin_prefix_blocks(foreign_pinned);
    res.clear(s0);
    sm.retire(s0);
    sm.retire(a1.slot);
    TEST_ASSERT(pool.free_block_count() == 96);
}

TEST_CASE(KvSlotResidencyFixture, test_evict_for_recompute_uses_bounded_resident_cap) {
    // Pool holds 1,536 tokens (96 blocks), max_ctx is 4,096, resident cap is 1,024.
    // A 2,048-token sequence exceeds pool_tokens but fits max_resident_tokens,
    // so evict_for_recompute must succeed under bounded KVFlash residency.
    PagedKvPool pool(/*physical_block_count=*/96, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/4096);
    sm.set_max_resident_tokens(1024);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 1024;
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 64;
    cfg.recall_chunks = 4;
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    std::vector<int32_t> prompt(2048, 13);
    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/64);

    std::string err;
    for (int pos = 0; pos < 2048;) {
        const int step = std::min(256, 2048 - pos);
        TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
        TEST_ASSERT(sm.append_prefill(s0, step).ok);
        res.on_tokens_written(s0, pos, pos + step);
        pos += step;
    }
    sm.commit_prefill(s0);
    TEST_ASSERT(sm.evict_for_recompute(s0, /*pending_token=*/42));
    res.clear(s0);
    TEST_ASSERT(sm.slot(s0).recomputing());
    TEST_ASSERT(sm.resume_recompute(s0));

    sm.retire(s0);
    TEST_ASSERT(pool.free_block_count() == 96);
}

TEST_CASE(KvSlotResidencyFixture, test_detach_and_rebind_tensors_lifecycle) {
    PagedKvPool pool(/*physical_block_count=*/64, /*max_sequences=*/2, /*block_size=*/16);
    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 512;
    cfg.chunk_tokens = 64;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);
    TEST_ASSERT(res.detach_tensors());
    res.rebind_tensors(/*backend=*/nullptr, /*tensors=*/{});
    TEST_ASSERT(res.host_bytes_used() == 0);
}

TEST_CASE(KvSlotResidencyFixture, test_user_first_short_prompt_survives_long_decode) {
    // Regression for Terminus-2 user-first prompts (no system role):
    // a 905-token opening user prompt must stay pinned across long decode
    // well past per_slot_tokens.
    PagedKvPool pool(/*physical_block_count=*/256, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/8192);
    sm.set_max_resident_tokens(2048);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 2048;         // 32 chunks
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 1024; // 16 chunks
    cfg.recall_chunks = 4;
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    constexpr int32_t kImStart = 100, kSys = 101, kUser = 102, kAsst = 103;
    std::vector<int32_t> prompt(905, 7);
    prompt[0] = kImStart;
    prompt[1] = kUser;
    prompt[900] = kImStart;
    prompt[901] = kAsst;

    const int preamble_end = kvflash_preamble_end(prompt, kImStart, kSys, kUser);
    TEST_ASSERT(preamble_end == 900);

    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, preamble_end);
    TEST_ASSERT(res.pinned_chunks(s0) == 15);  // ceil(900 / 64)

    std::string err;
    TEST_ASSERT(res.ensure_capacity(s0, 0, 905, err));
    TEST_ASSERT(sm.append_prefill(s0, 905).ok);
    res.on_tokens_written(s0, 0, 905);
    sm.commit_prefill(s0);

    // Decode 3,000 tokens (well past the 2,048-token budget).
    for (int i = 0; i < 3000; ++i) {
        const int pos = sm.slot(s0).cur_pos;
        TEST_ASSERT(res.ensure_capacity(s0, pos, 1, err));
        auto app = sm.append_token(s0, 42);
        TEST_ASSERT(app.ok);
        res.on_tokens_written(s0, app.position, app.position + 1);
        sm.commit_step(s0);
    }

    // All 15 chunks covering the opening user prompt must still be resident.
    for (int c = 0; c < 15; ++c) {
        TEST_ASSERT(res.is_chunk_resident(s0, c));
    }
    TEST_ASSERT(res.resident_chunks(s0) <= res.budget_chunks());

    res.clear(s0);
    sm.retire(s0);
    TEST_ASSERT(pool.free_block_count() == 256);
}

TEST_CASE(KvSlotResidencyFixture, test_recalled_chunks_survive_long_decode_and_snapshot_restore) {
    // Regression for inverted decode eviction priority:
    // Mode-5 / TF-Rewind sets has_score=true on all sealed chunks, but only
    // explicitly picked units are marked `recalled`. Long decode must evict
    // ordinary (!recalled) stale/thinking chunks BEFORE sacrificing recalled
    // chunks, and Snapshot capture/restore must preserve `recalled` priority.
    PagedKvPool pool(/*physical_block_count=*/256, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/8192);
    sm.set_max_resident_tokens(1024);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 1024;        // 16 chunks
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 128; // 2 chunks pinned
    cfg.recall_chunks = 4;             // 2 units of 2 chunks
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    std::vector<int32_t> prompt(1536, 11);  // 24 chunks
    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/128);

    std::string err;
    for (int pos = 0; pos < 1408;) {
        const int step = std::min(128, 1408 - pos);
        TEST_ASSERT(res.ensure_capacity(s0, pos, step, err));
        TEST_ASSERT(sm.append_prefill(s0, step).ok);
        res.on_tokens_written(s0, pos, pos + step);
        pos += step;
    }

    // Mode 5 / TF-Rewind recall at r_pos=1408 (22 sealed chunks):
    // unit 2 (chunks 4,5) and unit 4 (chunks 8,9) win recall; all 22 chunks
    // get has_score=true (including non-picked window chunks).
    std::vector<float> scores(22, 0.1f);
    scores[4] = scores[5] = 50.0f;
    scores[8] = scores[9] = 40.0f;
    std::vector<int> picked;
    TEST_ASSERT(res.apply_recall(s0, /*r_pos=*/1408, /*prompt_end=*/1536,
                                 scores, /*unit=*/2, &picked, err));
    TEST_ASSERT(picked.size() == 2);
    TEST_ASSERT(res.is_chunk_resident(s0, 4));
    TEST_ASSERT(res.is_chunk_resident(s0, 5));
    TEST_ASSERT(res.is_chunk_resident(s0, 8));
    TEST_ASSERT(res.is_chunk_resident(s0, 9));

    // Finish remaining prefill [1408, 1536).
    TEST_ASSERT(res.ensure_capacity(s0, 1408, 128, err));
    TEST_ASSERT(sm.append_prefill(s0, 128).ok);
    res.on_tokens_written(s0, 1408, 1536);
    sm.commit_prefill(s0);

    // Decode 2,048 tokens (32 new chunks — 2x the full 16-chunk budget!).
    for (int i = 0; i < 2048; ++i) {
        const int pos = sm.slot(s0).cur_pos;
        const bool expected_evict = res.would_evict(s0, pos, 1);
        const uint64_t ev_before = res.stats(s0).evictions;
        TEST_ASSERT(res.ensure_capacity(s0, pos, 1, err));
        TEST_ASSERT((res.stats(s0).evictions > ev_before) == expected_evict);
        auto app = sm.append_token(s0, 77);
        TEST_ASSERT(app.ok);
        res.on_tokens_written(s0, app.position, app.position + 1);
        sm.commit_step(s0);
    }

    // Both pinned chunks (0,1) AND all 4 recalled chunks (4,5,8,9) must survive,
    // while stale prompt/thinking chunks rolled out.
    TEST_ASSERT(res.is_chunk_resident(s0, 0));
    TEST_ASSERT(res.is_chunk_resident(s0, 1));
    TEST_ASSERT(res.is_chunk_resident(s0, 4));
    TEST_ASSERT(res.is_chunk_resident(s0, 5));
    TEST_ASSERT(res.is_chunk_resident(s0, 8));
    TEST_ASSERT(res.is_chunk_resident(s0, 9));
    TEST_ASSERT(!res.is_chunk_resident(s0, 24));  // oldest generated chunk evicted
    TEST_ASSERT(!res.is_chunk_resident(s0, 30));  // older generated thinking chunk evicted

    // Snapshot capture + restore into slot 1 must preserve `recalled` chunks
    // and keep protecting them across further decode.
    KvSlotResidency::Snapshot snap;
    const int snap_tokens = sm.slot(s0).cur_pos;
    TEST_ASSERT(res.capture_snapshot(s0, snap_tokens, snap, err));
    TEST_ASSERT(snap.recalled.size() == snap.chunks.size());
    TEST_ASSERT(snap.recalled[4] == 1 && snap.recalled[5] == 1);
    TEST_ASSERT(snap.recalled[8] == 1 && snap.recalled[9] == 1);
    TEST_ASSERT(snap.recalled[24] == 0);

    std::vector<uint8_t> blk_mask, chk_mask;
    res.build_restore_resident_mask(snap, /*preamble_tokens=*/128, blk_mask, chk_mask);
    TEST_ASSERT(chk_mask[4] == 1 && chk_mask[5] == 1);
    TEST_ASSERT(chk_mask[8] == 1 && chk_mask[9] == 1);

    std::vector<int32_t> prompt2((size_t)snap_tokens + 64, 11);
    auto ar1 = sm.admit(2, prompt2, SamplerCfg{});
    TEST_ASSERT(ar1.status == BatchEngine::AdmitResult::Status::admitted);
    const int s1 = ar1.slot;
    std::vector<uint32_t> bt1;
    TEST_ASSERT(sm.seed_evicted_prefix(s1, snap_tokens, blk_mask, bt1));
    TEST_ASSERT(res.restore_snapshot(s1, sm.slot(s1).handle, snap, 128, chk_mask, bt1, err));
    TEST_ASSERT(res.ensure_capacity(s1, snap_tokens, 64, err));
    TEST_ASSERT(sm.append_prefill(s1, 64).ok);
    res.on_tokens_written(s1, snap_tokens, snap_tokens + 64);
    sm.commit_prefill(s1);

    for (int i = 0; i < 1024; ++i) {
        const int pos = sm.slot(s1).cur_pos;
        TEST_ASSERT(res.ensure_capacity(s1, pos, 1, err));
        auto app = sm.append_token(s1, 88);
        TEST_ASSERT(app.ok);
        res.on_tokens_written(s1, app.position, app.position + 1);
        sm.commit_step(s1);
    }
    TEST_ASSERT(res.is_chunk_resident(s1, 4));
    TEST_ASSERT(res.is_chunk_resident(s1, 5));
    TEST_ASSERT(res.is_chunk_resident(s1, 8));
    TEST_ASSERT(res.is_chunk_resident(s1, 9));

    res.clear(s0);
    res.clear(s1);
    sm.retire(s0);
    sm.retire(s1);
    TEST_ASSERT(pool.free_block_count() == 256);
}

TEST_CASE(KvSlotResidencyFixture, test_prompt_survives_long_think_decode) {
    PagedKvPool pool(/*physical_block_count=*/256, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/8192);
    sm.set_max_resident_tokens(1024);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 1024;
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 128;
    cfg.recall_chunks = 4;
    cfg.tail_window_chunks = 2;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    // Case A: short prompt < budget/2 -> 100% of prompt survives 2x-budget decode.
    {
        std::vector<int32_t> prompt(320, 5);
        auto ar = sm.admit(1, prompt, SamplerCfg{});
        TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
        const int s0 = ar.slot;
        res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/128);
        std::string err;
        TEST_ASSERT(res.ensure_capacity(s0, 0, 320, err));
        TEST_ASSERT(sm.append_prefill(s0, 320).ok);
        res.on_tokens_written(s0, 0, 320);
        sm.commit_prefill(s0);

        for (int i = 0; i < 1600; ++i) {
            const int pos = sm.slot(s0).cur_pos;
            TEST_ASSERT(res.ensure_capacity(s0, pos, 1, err, /*decode_start_pos=*/320));
            auto app = sm.append_token(s0, 77);
            TEST_ASSERT(app.ok);
            res.on_tokens_written(s0, app.position, app.position + 1);
            sm.commit_step(s0);
        }
        for (int c = 0; c < 5; ++c) TEST_ASSERT(res.is_chunk_resident(s0, c));
        TEST_ASSERT(!res.is_chunk_resident(s0, 5));
        TEST_ASSERT(!res.is_chunk_resident(s0, 8));
        res.clear(s0);
        sm.retire(s0);
    }

    // Case B: near-budget prompt -> pinned preamble + newest ~50% prompt + 50% <think> survive.
    {
        std::vector<int32_t> prompt(960, 9);
        auto ar = sm.admit(2, prompt, SamplerCfg{});
        TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
        const int s1 = ar.slot;
        res.init_slot(s1, sm.slot(s1).handle, /*preamble_tokens=*/128);
        std::string err;
        TEST_ASSERT(res.ensure_capacity(s1, 0, 960, err));
        TEST_ASSERT(sm.append_prefill(s1, 960).ok);
        res.on_tokens_written(s1, 0, 960);
        sm.commit_prefill(s1);

        for (int i = 0; i < 1600; ++i) {
            const int pos = sm.slot(s1).cur_pos;
            TEST_ASSERT(res.ensure_capacity(s1, pos, 1, err, /*decode_start_pos=*/960));
            auto app = sm.append_token(s1, 88);
            TEST_ASSERT(app.ok);
            res.on_tokens_written(s1, app.position, app.position + 1);
            sm.commit_step(s1);
        }
        TEST_ASSERT(res.is_chunk_resident(s1, 0));
        TEST_ASSERT(res.is_chunk_resident(s1, 1));
        for (int c = 9; c < 15; ++c) TEST_ASSERT(res.is_chunk_resident(s1, c));
        TEST_ASSERT(!res.is_chunk_resident(s1, 15));
        TEST_ASSERT(!res.is_chunk_resident(s1, 20));
        res.clear(s1);
        sm.retire(s1);
    }

    TEST_ASSERT(pool.free_block_count() == 256);
}

// Regression test (Astra P1 #12): serial KvFlashPager enforces the same Tier-0
// long-<think> scratchpad cap as concurrent KvSlotResidency.
TEST_CASE(KvSlotResidencyFixture, test_serial_kvflash_pager_prompt_survives_long_think_decode) {
    KvFlashConfig pc;
    pc.chunk_tokens = 64;
    pc.pool_tokens = 1024;       // 16 chunks
    pc.sink_chunks = 1;
    pc.tail_window_chunks = 2;

    KvFlashPager pager;
    TEST_ASSERT(pager.attach(pc, {}, {}));
    // Pin first 2 chunks (128 tokens) as preamble, then prefill 320-token prompt (chunks 0..4).
    pager.pin_range(0, 128);
    for (int p = 0; p < 320; ++p) TEST_ASSERT(pager.slot_for(p) >= 0);

    // Begin decode at pos 320 -> generate 1,600 tokens (25 chunks > pool).
    pager.set_decode_start(320);
    for (int p = 320; p < 1920; ++p) TEST_ASSERT(pager.slot_for(p) >= 0);

    // 100% of the 320-token prompt (chunks 0..4) must survive in exact residency!
    for (int c = 0; c < 5; ++c) TEST_ASSERT(pager.is_resident(c));
    // Early generated scratchpad chunks (5..8) were evicted instead of prompt chunks.
    TEST_ASSERT(!pager.is_resident(5));
    TEST_ASSERT(!pager.is_resident(8));

    // Reset clears decode_start_pos_.
    pager.reset();
    TEST_ASSERT(pager.decode_start() == -1);
}

// Regression test (P0-A): snapshot_host_reserve_bytes keeps dedicated host RAM
// headroom for live-slot evictions so prefix-cache snapshot captures cannot
// starve active concurrent slots.
TEST_CASE(KvSlotResidencyFixture, test_snapshot_host_reserve_protects_live_evictions) {
    ggml_backend_t be = ggml_backend_cpu_init();
    TEST_ASSERT(be != nullptr);

    const int bs = 16, ct = 64, n_phys = 64;
    PagedKvPool pool((uint32_t)n_phys, /*max_sequences=*/2, (uint32_t)bs);
    BatchSlotManager sm(pool, /*max_ctx=*/4096);
    sm.set_max_resident_tokens(512);  // 8 chunks

    ggml_init_params ip{ggml_tensor_overhead() * 4, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tk = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, (int64_t)n_phys * bs);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    TEST_ASSERT(buf != nullptr);

    const size_t blk_bytes = (size_t)bs * 4 * sizeof(float);  // 256 B/block -> 1024 B/chunk
    const size_t chunk_bytes = blk_bytes * (size_t)(ct / bs);
    std::vector<PagedKvTensor> planes = {{tk, 0, blk_bytes}};

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 512;        // 8 chunks
    cfg.chunk_tokens = ct;
    cfg.preamble_reserve_tokens = 64; // 1 chunk
    cfg.recall_chunks = 2;
    cfg.tail_window_chunks = 2;
    cfg.max_host_bytes = 10 * chunk_bytes;
    cfg.snapshot_host_reserve_bytes = 4 * chunk_bytes;  // snapshot cap = 6 chunks

    KvSlotResidency res(pool, be, planes, cfg);
    std::vector<int32_t> prompt(1024, 7);
    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/64);

    // Prefill 12 chunks (768 tokens) -> 4 chunks evicted to host (4 * chunk_bytes).
    std::string err;
    for (int pos = 0; pos < 768; pos += ct) {
        TEST_ASSERT(res.ensure_capacity(s0, pos, ct, err));
        TEST_ASSERT(sm.append_prefill(s0, ct).ok);
        res.on_tokens_written(s0, pos, pos + ct);
    }
    TEST_ASSERT(res.host_bytes_used() == 4 * chunk_bytes);

    // Snapshot capture needs 8 more chunks (total 12 > snapshot cap 6) -> rejected
    // without touching the 4-chunk live-slot reserve.
    KvSlotResidency::Snapshot snap;
    TEST_ASSERT(!res.capture_snapshot(s0, 768, snap, err));
    TEST_ASSERT(err.find("budget exhausted") != std::string::npos);
    TEST_ASSERT(res.host_bytes_used() == 4 * chunk_bytes);

    // Live-slot evictions continue cleanly into the reserved 4-chunk headroom
    // (total 8 * chunk_bytes <= max_host_bytes 10 * chunk_bytes).
    for (int pos = 768; pos < 1024; pos += ct) {
        TEST_ASSERT(res.ensure_capacity(s0, pos, ct, err));
        TEST_ASSERT(sm.append_prefill(s0, ct).ok);
        res.on_tokens_written(s0, pos, pos + ct);
    }
    TEST_ASSERT(res.host_bytes_used() == 8 * chunk_bytes);

    res.clear(s0);
    sm.retire(s0);
    TEST_ASSERT(res.detach_tensors());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
}

#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
// Verify K2 GPU archive overflow streaming, physical-block quarantine, and
// K2-only sparse snapshot restore + batched GPU flat-Q8 -> K2 score parity.
TEST_CASE(KvSlotResidencyFixture, test_k2_overflow_safety_and_snapshot_restore_rehydration) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) SKIP("no CUDA/HIP device");

    const int L = 1, HK = 2, Hq = 8, D = 64, ct = 64, bs = 16;
    const int total_phys_blocks = 128;  // 2,048 tokens across pool
    PagedKvPool pool((uint32_t)total_phys_blocks, /*max_sequences=*/2, (uint32_t)bs);
    BatchSlotManager sm(pool, /*max_ctx=*/4096);
    sm.set_max_resident_tokens(512);    // 8 chunks resident cap

    ggml_init_params ip{ggml_tensor_overhead() * 16, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tk = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, (int64_t)total_phys_blocks * bs, HK);
    ggml_tensor * tv = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, D, (int64_t)total_phys_blocks * bs, HK);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    TEST_ASSERT(buf != nullptr);

    // Fill K/V tensors with deterministic Q8_0 data.
    std::vector<uint8_t> init_kv(ggml_nbytes(tk), 0);
    for (size_t i = 0; i < init_kv.size(); i += 34) {
        const uint16_t d_h = kvflash_fp32_to_fp16(0.02f);
        std::memcpy(&init_kv[i], &d_h, 2);
        for (int j = 0; j < 32 && i + 2 + j < init_kv.size(); ++j) {
            init_kv[i + 2 + j] = (uint8_t)(int8_t)((int)((i + j) % 127) - 63);
        }
    }
    ggml_backend_tensor_set(tk, init_kv.data(), 0, init_kv.size());
    ggml_backend_tensor_set(tv, init_kv.data(), 0, init_kv.size());

    const size_t blk_bytes = (size_t)bs * ggml_row_size(GGML_TYPE_Q8_0, D);
    std::vector<PagedKvTensor> planes;
    for (int h = 0; h < HK; ++h) {
        planes.push_back({tk, (size_t)h * tk->nb[2], blk_bytes});
    }
    for (int h = 0; h < HK; ++h) {
        planes.push_back({tv, (size_t)h * tv->nb[2], blk_bytes});
    }

    // Tight K2 device budget: fits only 3 archive slots + 1 dedicated overflow slot.
    const size_t k2_cb = kvflash_k2_chunk_bytes(L, HK, ct, D);
    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 512;       // 8 chunks
    cfg.chunk_tokens = ct;
    cfg.preamble_reserve_tokens = 64;
    cfg.recall_chunks = 2;
    cfg.tail_window_chunks = 2;
    cfg.max_k2_device_bytes = 4 * k2_cb + 512;

    KvSlotResidency res(pool, be, planes, cfg);
    res.configure_k2(L, HK, D);
    TEST_ASSERT(res.k2_ws_healthy());

    // Prefill 14 chunks (896 tokens) -> forces 6 evictions: 3 get K2 slots, 3 overflow to host.
    std::vector<int32_t> prompt(896, 11);
    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/64);
    std::string err;
    for (int pos = 0; pos < 896; pos += 64) {
        TEST_ASSERT(res.ensure_capacity(s0, pos, 64, err));
        TEST_ASSERT(sm.append_prefill(s0, 64).ok);
        res.on_tokens_written(s0, pos, pos + 64);
    }
    TEST_ASSERT(res.k2_slots_used() == 3);
    TEST_ASSERT(res.k2_device_bytes_allocated() >= 4 * k2_cb);

    // Score all 14 chunks on GPU (forces overflow streaming of the 3 unbacked evicted chunks).
    std::vector<float> q((size_t)L * Hq * D, 0.5f);
    std::vector<float> scores;
    TEST_ASSERT(res.score_exact_mass_gpu(s0, 14, L, Hq, HK, D, {q.data()}, scores, nullptr, &err));
    TEST_ASSERT(scores.size() == 14);
    TEST_ASSERT(res.k2_slots_used() == 3);
    res.clear(s0);
    sm.retire(s0);
    TEST_ASSERT(res.k2_slots_used() == 0);
    TEST_ASSERT(res.detach_tensors());

    // Physical-block quarantine: pin_physical_blocks must succeed even when an
    // earlier logical block is evicted and the final block is partial, and must
    // keep those pages out of the free pool across retire() until unpinned.
    {
        PagedKvPool qpool(/*physical_block_count=*/8, /*max_sequences=*/2, /*block_size=*/16);
        PagedKvSequenceHandle h{};
        TEST_ASSERT(qpool.acquire(101, h) == PagedKvStatus::Ok);
        auto app = qpool.append(h, 16 * 3 + 5);  // 3 full blocks + 1 partial block
        TEST_ASSERT(app.status == PagedKvStatus::Ok);
        TEST_ASSERT(qpool.evict_logical_blocks(h, 0, 1) == PagedKvStatus::Ok);
        PagedKvSequenceSnapshot seq_snap;
        TEST_ASSERT(qpool.sequence(h, seq_snap) == PagedKvStatus::Ok);
        TEST_ASSERT(seq_snap.block_table[0] == PagedKvPool::kEvictedBlock);
        const std::vector<uint32_t> phys = {seq_snap.block_table[1], seq_snap.block_table[2]};
        std::vector<uint32_t> dummy;
        TEST_ASSERT(qpool.pin_prefix_blocks(h, 3, dummy) == PagedKvStatus::InvalidArgument);
        TEST_ASSERT(qpool.pin_physical_blocks(phys) == PagedKvStatus::Ok);
        TEST_ASSERT(qpool.release(h) == PagedKvStatus::Ok);
        TEST_ASSERT(qpool.free_block_count() == 6);
        TEST_ASSERT(qpool.unpin_prefix_blocks(phys) == PagedKvStatus::Ok);
        TEST_ASSERT(qpool.free_block_count() == 8);
    }

    // Sparse snapshot restore + batched GPU flat-Q8 -> K2 cold-miss rehydration:
    // scores after restore must match pre-capture GPU-evicted TR64 chunk scores.
    {
        PagedKvPool k2pool(/*physical_block_count=*/64, /*max_sequences=*/2, /*block_size=*/16);
        BatchSlotManager k2sm(k2pool, /*max_ctx=*/2048);
        k2sm.set_max_resident_tokens(512);
        KvSlotResidency::Config k2cfg;
        k2cfg.per_slot_tokens = 512;
        k2cfg.chunk_tokens = 64;
        k2cfg.tail_window_chunks = 2;
        k2cfg.preamble_reserve_tokens = 64;
        k2cfg.max_k2_device_bytes = 64ULL << 20;
        KvSlotResidency k2res(k2pool, be, planes, k2cfg);
        k2res.configure_k2(L, HK, D);

        std::vector<int32_t> p(896, 5);
        std::vector<int32_t> next_prompt(960, 5);
        auto a0 = k2sm.admit(10, p, SamplerCfg{});
        TEST_ASSERT(a0.status == BatchEngine::AdmitResult::Status::admitted);
        const int sl0 = a0.slot;
        k2res.init_slot(sl0, k2sm.slot(sl0).handle, 64);
        int cur = 0;
        while (cur < 896) {
            const int step = std::min(64, 896 - cur);
            TEST_ASSERT(k2res.ensure_capacity(sl0, cur, step, err));
            TEST_ASSERT(k2sm.append_prefill(sl0, step).ok);
            k2res.on_tokens_written(sl0, cur, cur + step);
            cur += step;
        }
        TEST_ASSERT(k2res.k2_slots_used() > 0);
        std::vector<float> scores_before;
        TEST_ASSERT(k2res.score_exact_mass_gpu(sl0, 14, L, Hq, HK, D, {q.data()}, scores_before, nullptr, &err));
        TEST_ASSERT(scores_before.size() == 14);

        KvSlotResidency::Snapshot k2snap;
        TEST_ASSERT(k2res.capture_snapshot(sl0, 896, k2snap, err));
        k2res.clear(sl0);
        k2sm.retire(sl0);
        TEST_ASSERT(k2res.k2_slots_used() == 0);

        std::vector<uint8_t> bm, cm;
        k2res.build_restore_resident_mask(k2snap, 64, bm, cm);
        auto a1 = k2sm.admit(11, next_prompt, SamplerCfg{});
        TEST_ASSERT(a1.status == BatchEngine::AdmitResult::Status::admitted);
        const int sl1 = a1.slot;
        std::vector<uint32_t> bt;
        TEST_ASSERT(k2sm.seed_evicted_prefix(sl1, 896, bm, bt));
        TEST_ASSERT(k2res.restore_snapshot(sl1, k2sm.slot(sl1).handle, k2snap, 64, cm, bt, err));
        TEST_ASSERT(k2res.k2_slots_used() == 0);

        std::vector<float> scores_after;
        TEST_ASSERT(k2res.score_exact_mass_gpu(sl1, 14, L, Hq, HK, D, {q.data()}, scores_after, nullptr, &err));
        TEST_ASSERT(scores_after.size() == 14);
        TEST_ASSERT(k2res.k2_slots_used() > 0);
        for (int c = 0; c < 14; ++c) {
            TEST_ASSERT(std::fabs(scores_before[(size_t)c] - scores_after[(size_t)c]) <= 1e-5f);
        }
        k2res.clear(sl1);
        k2sm.retire(sl1);
        TEST_ASSERT(k2res.detach_tensors());
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
}

TEST_CASE(KvSlotResidencyFixture, test_gpu_coalesced_paged_transfer_parity_and_partial_tail) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) return;

    // Heterogeneous plane block_bytes: 4352 (16B-aligned), 2304 (16B-aligned),
    // 100 (4B-aligned), and 34 (2B-aligned) to cover all copy_block_bytes paths.
    constexpr int bpc = 4;
    constexpr int pool_blocks = 96;
    constexpr int n_chunks = 20;  // 80 blocks
    const size_t plane_bbs[4] = {4352, 2304, 100, 34};
    size_t chunk_bytes = 0;
    for (size_t bb : plane_bbs) chunk_bytes += bb * (size_t)bpc;

    ggml_init_params ip{ggml_tensor_overhead() * 16, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    std::vector<ggml_tensor *> tensors;
    for (size_t bb : plane_bbs) {
        tensors.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t)(bb * pool_blocks)));
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    TEST_ASSERT(buf != nullptr);

    // Fill every plane & physical block with deterministic unique bytes.
    std::vector<std::vector<uint8_t>> orig_planes(4);
    for (int p = 0; p < 4; ++p) {
        const size_t total = plane_bbs[p] * (size_t)pool_blocks;
        orig_planes[(size_t)p].resize(total);
        for (size_t i = 0; i < total; ++i) {
            orig_planes[(size_t)p][i] = (uint8_t)(((p + 1) * 53 + i * 17 + (i >> 8) * 31) & 0xFFu);
        }
        ggml_backend_tensor_set(tensors[(size_t)p], orig_planes[(size_t)p].data(), 0, total);
    }

    // Fragmented block table (stride 7 mod 80, all unique) + partial last chunk (2 of 4 blocks).
    std::vector<uint32_t> phys_d2h((size_t)n_chunks * (size_t)bpc, 0xFFFFFFFFu);
    std::vector<uint32_t> phys_h2d((size_t)n_chunks * (size_t)bpc, 0xFFFFFFFFu);
    for (int c = 0; c < n_chunks; ++c) {
        const int n_lb = (c == n_chunks - 1) ? 2 : bpc;
        for (int b = 0; b < n_lb; ++b) {
            const int idx = c * bpc + b;
            phys_d2h[(size_t)idx] = (uint32_t)((idx * 7) % 80);
            phys_h2d[(size_t)idx] = (uint32_t)(16 + ((idx * 11) % 80));
        }
    }

    std::vector<KvFlashPlaneDesc> descs;
    size_t coff = 0;
    for (int p = 0; p < 4; ++p) {
        descs.push_back({static_cast<uint8_t *>(tensors[(size_t)p]->data), plane_bbs[p], coff});
        coff += plane_bbs[p] * (size_t)bpc;
    }

    // Pre-fill host buffers with 0xCC sentinel so partial-tail zeroing is verified.
    std::vector<std::vector<uint8_t>> host_bufs((size_t)n_chunks, std::vector<uint8_t>(chunk_bytes, 0xCCu));
    std::vector<uint8_t *> host_ptrs((size_t)n_chunks);
    for (int c = 0; c < n_chunks; ++c) host_ptrs[(size_t)c] = host_bufs[(size_t)c].data();

    KvFlashFusedWs * ws = kvflash_fused_ws_new();
    TEST_ASSERT(ws != nullptr);
    bool unsupported = true;
    bool synced = false;
    std::string err;

    // 1) Coalesced GPU D2H gather
    ggml_backend_synchronize(be);
    TEST_ASSERT(kvflash_paged_transfer_gpu(
        ws, descs, bpc, chunk_bytes, phys_d2h.data(), host_ptrs.data(),
        n_chunks, /*is_d2h=*/true, &unsupported, &err, &synced));
    TEST_ASSERT(!unsupported);
    TEST_ASSERT(synced);

    for (int c = 0; c < n_chunks; ++c) {
        size_t off = 0;
        for (int p = 0; p < 4; ++p) {
            const size_t bb = plane_bbs[p];
            for (int b = 0; b < bpc; ++b) {
                const uint32_t pb = phys_d2h[(size_t)c * (size_t)bpc + (size_t)b];
                const uint8_t * got = host_bufs[(size_t)c].data() + off + (size_t)b * bb;
                if (pb == 0xFFFFFFFFu) {
                    for (size_t i = 0; i < bb; ++i) TEST_ASSERT(got[i] == 0u);
                } else {
                    const uint8_t * exp = orig_planes[(size_t)p].data() + (size_t)pb * bb;
                    TEST_ASSERT(std::memcmp(got, exp, bb) == 0);
                }
            }
            off += bb * (size_t)bpc;
        }
    }

    // 2) Wipe device pool to 0xA5 sentinel, then coalesced GPU H2D scatter into phys_h2d.
    std::vector<std::vector<uint8_t>> wiped(4);
    for (int p = 0; p < 4; ++p) {
        wiped[(size_t)p].assign(plane_bbs[p] * (size_t)pool_blocks, 0xA5u);
        ggml_backend_tensor_set(tensors[(size_t)p], wiped[(size_t)p].data(), 0, wiped[(size_t)p].size());
    }
    ggml_backend_synchronize(be);
    TEST_ASSERT(kvflash_paged_transfer_gpu(
        ws, descs, bpc, chunk_bytes, phys_h2d.data(), host_ptrs.data(),
        n_chunks, /*is_d2h=*/false, &unsupported, &err, &synced));
    TEST_ASSERT(!unsupported);
    TEST_ASSERT(synced);

    // Read back entire device pool and verify exact scatter + untouched sentinel blocks.
    std::vector<uint8_t> touched((size_t)pool_blocks, 0);
    for (int c = 0; c < n_chunks; ++c) {
        for (int b = 0; b < bpc; ++b) {
            const uint32_t dst_pb = phys_h2d[(size_t)c * (size_t)bpc + (size_t)b];
            if (dst_pb != 0xFFFFFFFFu) touched[dst_pb] = 1;
        }
    }
    for (int p = 0; p < 4; ++p) {
        const size_t bb = plane_bbs[p];
        std::vector<uint8_t> readback(bb * (size_t)pool_blocks, 0);
        ggml_backend_tensor_get(tensors[(size_t)p], readback.data(), 0, readback.size());
        for (int c = 0; c < n_chunks; ++c) {
            for (int b = 0; b < bpc; ++b) {
                const uint32_t src_pb = phys_d2h[(size_t)c * (size_t)bpc + (size_t)b];
                const uint32_t dst_pb = phys_h2d[(size_t)c * (size_t)bpc + (size_t)b];
                if (dst_pb == 0xFFFFFFFFu) continue;
                TEST_ASSERT(std::memcmp(
                    readback.data() + (size_t)dst_pb * bb,
                    orig_planes[(size_t)p].data() + (size_t)src_pb * bb, bb) == 0);
            }
        }
        for (int pb = 0; pb < pool_blocks; ++pb) {
            if (touched[(size_t)pb]) continue;
            for (size_t i = 0; i < bb; ++i) {
                TEST_ASSERT(readback[(size_t)pb * bb + i] == 0xA5u);
            }
        }
    }

    kvflash_fused_ws_free(ws);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    // 3) Multi-batch double-buffered pipeline (> 16 MiB total -> 2 slots, 3 batches).
    {
        constexpr int mb_planes = 8;
        constexpr int mb_bpc = 4;
        constexpr size_t mb_bb = 65536;  // 64 KiB/blk -> 2 MiB/chunk (8 chunks/16MiB slot)
        constexpr int mb_pool = 80;
        constexpr int mb_chunks = 19;    // 38 MiB -> 3 batches (8 + 8 + 3)
        constexpr size_t mb_cbytes = (size_t)mb_planes * (size_t)mb_bpc * mb_bb;

        ggml_init_params mip{ggml_tensor_overhead() * 16, nullptr, true};
        ggml_context * mctx = ggml_init(mip);
        std::vector<ggml_tensor *> mtensors;
        for (int p = 0; p < mb_planes; ++p) {
            mtensors.push_back(ggml_new_tensor_1d(mctx, GGML_TYPE_I8, (int64_t)(mb_bb * mb_pool)));
        }
        ggml_backend_buffer_t mbuf = ggml_backend_alloc_ctx_tensors(mctx, be);
        TEST_ASSERT(mbuf != nullptr);

        // Stamp unique 4-byte header + trailer in every (plane, block).
        std::vector<uint8_t> tmp(mb_bb * (size_t)mb_pool, 0);
        for (int p = 0; p < mb_planes; ++p) {
            for (int pb = 0; pb < mb_pool; ++pb) {
                uint32_t tag = (uint32_t)((p << 16) | pb);
                std::memcpy(tmp.data() + (size_t)pb * mb_bb, &tag, 4);
                uint32_t tail = tag ^ 0xA55A1234u;
                std::memcpy(tmp.data() + (size_t)(pb + 1) * mb_bb - 4, &tail, 4);
            }
            ggml_backend_tensor_set(mtensors[(size_t)p], tmp.data(), 0, tmp.size());
        }

        std::vector<KvFlashPlaneDesc> mdescs;
        for (int p = 0; p < mb_planes; ++p) {
            mdescs.push_back({static_cast<uint8_t *>(mtensors[(size_t)p]->data),
                              mb_bb, (size_t)p * (size_t)mb_bpc * mb_bb});
        }
        std::vector<uint32_t> mphys_src((size_t)mb_chunks * (size_t)mb_bpc);
        std::vector<uint32_t> mphys_dst((size_t)mb_chunks * (size_t)mb_bpc);
        for (int i = 0; i < mb_chunks * mb_bpc; ++i) {
            mphys_src[(size_t)i] = (uint32_t)((i * 9) % mb_pool);
            mphys_dst[(size_t)i] = (uint32_t)(((i * 13) + 3) % mb_pool);
        }
        std::vector<std::unique_ptr<uint8_t[]>> mbufs((size_t)mb_chunks);
        std::vector<uint8_t *> mptrs((size_t)mb_chunks);
        for (int c = 0; c < mb_chunks; ++c) {
            mbufs[(size_t)c].reset(new uint8_t[mb_cbytes]);
            mptrs[(size_t)c] = mbufs[(size_t)c].get();
        }
        KvFlashFusedWs * mws = kvflash_fused_ws_new();
        ggml_backend_synchronize(be);
        bool munsup = true, msynced = false;
        std::string merr;
        TEST_ASSERT(kvflash_paged_transfer_gpu(
            mws, mdescs, mb_bpc, mb_cbytes, mphys_src.data(), mptrs.data(),
            mb_chunks, /*is_d2h=*/true, &munsup, &merr, &msynced));
        TEST_ASSERT(!munsup && msynced);

        // Verify D2H tags across all 19 chunks (3 double-buffered batches)
        for (int c = 0; c < mb_chunks; ++c) {
            for (int p = 0; p < mb_planes; ++p) {
                for (int b = 0; b < mb_bpc; ++b) {
                    const uint32_t pb = mphys_src[(size_t)c * (size_t)mb_bpc + (size_t)b];
                    const uint32_t exp = (uint32_t)((p << 16) | pb);
                    const uint8_t * ptr = mptrs[(size_t)c] +
                        ((size_t)p * (size_t)mb_bpc + (size_t)b) * mb_bb;
                    uint32_t got_h = 0, got_t = 0;
                    std::memcpy(&got_h, ptr, 4);
                    std::memcpy(&got_t, ptr + mb_bb - 4, 4);
                    TEST_ASSERT(got_h == exp);
                    TEST_ASSERT(got_t == (exp ^ 0xA55A1234u));
                }
            }
        }

        // Wipe device and H2D scatter all 19 chunks back into mphys_dst
        std::fill(tmp.begin(), tmp.end(), 0);
        for (int p = 0; p < mb_planes; ++p) {
            ggml_backend_tensor_set(mtensors[(size_t)p], tmp.data(), 0, tmp.size());
        }
        ggml_backend_synchronize(be);
        TEST_ASSERT(kvflash_paged_transfer_gpu(
            mws, mdescs, mb_bpc, mb_cbytes, mphys_dst.data(), mptrs.data(),
            mb_chunks, /*is_d2h=*/false, &munsup, &merr, &msynced));
        TEST_ASSERT(!munsup && msynced);

        for (int p = 0; p < mb_planes; ++p) {
            ggml_backend_tensor_get(mtensors[(size_t)p], tmp.data(), 0, tmp.size());
            for (int c = 0; c < mb_chunks; ++c) {
                for (int b = 0; b < mb_bpc; ++b) {
                    const uint32_t spb = mphys_src[(size_t)c * (size_t)mb_bpc + (size_t)b];
                    const uint32_t dpb = mphys_dst[(size_t)c * (size_t)mb_bpc + (size_t)b];
                    const uint32_t exp = (uint32_t)((p << 16) | spb);
                    uint32_t got_h = 0, got_t = 0;
                    std::memcpy(&got_h, tmp.data() + (size_t)dpb * mb_bb, 4);
                    std::memcpy(&got_t, tmp.data() + (size_t)(dpb + 1) * mb_bb - 4, 4);
                    TEST_ASSERT(got_h == exp);
                    TEST_ASSERT(got_t == (exp ^ 0xA55A1234u));
                }
            }
        }
        kvflash_fused_ws_free(mws);
        ggml_backend_buffer_free(mbuf);
        ggml_free(mctx);
    }

    ggml_backend_free(be);
}
#endif

// LUCE_KVFLASH_MAX_HOST_MB: a zero or unparsable value must not switch the host cap off.
TEST_CASE(KvSlotResidencyFixture, test_host_cap_env_zero_or_garbage_falls_back_to_auto) {
    using luce::common::kvflash_host_cap_bytes;
    const size_t gib = 1ULL << 30;
    bool bad = false;
    TEST_ASSERT(kvflash_host_cap_bytes("2048", 100 * gib, &bad) == 2048ULL << 20 && !bad);
    TEST_ASSERT(kvflash_host_cap_bytes(nullptr, 100 * gib, &bad) == 64 * gib && !bad);   // min(75 GiB, 64 GiB)
    TEST_ASSERT(kvflash_host_cap_bytes("", 40 * gib, &bad) == 30 * gib && !bad);         // 3/4 of available
    for (const char * v : {"0", "abc", "-5", "12x"}) {
        bad = false;
        TEST_ASSERT(kvflash_host_cap_bytes(v, 40 * gib, &bad) == 30 * gib);              // falls back to auto
        TEST_ASSERT(bad);
    }
    TEST_ASSERT(kvflash_host_cap_bytes(nullptr, 0, &bad) == 0);                          // unknown memory: unlimited as before
}

#ifdef LUCE_HAVE_KVFLASH_FUSED_MASS
TEST_CASE(KvSlotResidencyFixture, test_halo_slab_pool_freelist_reuse_and_snapshot_lifetime) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) return;

    constexpr int bpc = 4;
    constexpr int pool_blocks = 256;
    constexpr size_t bb = 32768;  // 32 KiB/blk -> 256 KiB/chunk (2 planes x 4 bpc)
    constexpr size_t chunk_bytes = 2 * (size_t)bpc * bb;

    // Probe whether Halo zero-copy UMA host mapping is supported on this backend
    // (true on Strix Halo HIP UMA multi-GPU, false on discrete CUDA).
    const uint8_t * probe_dev = nullptr;
    uint8_t * probe_host = kvflash_halo_host_alloc(4096, &probe_dev);
    const bool halo_mapped_supported = (probe_host != nullptr && probe_dev != nullptr);
    if (probe_host) kvflash_halo_host_free(probe_host, 4096);

    // Direct HaloSlabPool state/reset invariant check.
    {
        KvSlotResidency::HaloSlabPool direct_pool;
        std::shared_ptr<KvSlotResidency::HaloSlabPool::Slab> s;
        size_t off = 0;
        uint64_t gen = 0;
        TEST_ASSERT(!direct_pool.alloc(0, chunk_bytes, s, off, gen));
        TEST_ASSERT(!direct_pool.alloc(chunk_bytes, 0, s, off, gen));
        TEST_ASSERT(direct_pool.allocated_bytes->load() == 0);
        if (halo_mapped_supported) {
            TEST_ASSERT(direct_pool.alloc(chunk_bytes, 4 * chunk_bytes, s, off, gen));
            TEST_ASSERT(s != nullptr && s->host_base != nullptr && s->dev_base != nullptr);
            TEST_ASSERT(direct_pool.allocated_bytes->load() == 4 * chunk_bytes);
            TEST_ASSERT(direct_pool.free_chunks.size() == 3);
            const uint64_t prev_gen = direct_pool.generation;
            direct_pool.reset(chunk_bytes);
            TEST_ASSERT(direct_pool.generation == prev_gen + 1);
            TEST_ASSERT(direct_pool.free_chunks.empty());
            s.reset();
            TEST_ASSERT(direct_pool.allocated_bytes->load() == 0);
        } else {
            TEST_ASSERT(!direct_pool.alloc(chunk_bytes, 4 * chunk_bytes, s, off, gen));
            TEST_ASSERT(direct_pool.allocated_bytes->load() == 0);
        }
    }

    ggml_init_params ip{ggml_tensor_overhead() * 8, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tk = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t)(bb * pool_blocks));
    ggml_tensor * tv = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t)(bb * pool_blocks));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    TEST_ASSERT(buf != nullptr);

    std::vector<uint8_t> k_init(bb * (size_t)pool_blocks);
    std::vector<uint8_t> v_init(bb * (size_t)pool_blocks);
    for (size_t i = 0; i < k_init.size(); ++i) {
        k_init[i] = (uint8_t)((i * 13 + 7) & 0xFFu);
        v_init[i] = (uint8_t)((i * 29 + 3) & 0xFFu);
    }
    ggml_backend_tensor_set(tk, k_init.data(), 0, k_init.size());
    ggml_backend_tensor_set(tv, v_init.data(), 0, v_init.size());

    std::vector<PagedKvTensor> planes{{tk, 0, bb}, {tv, 0, bb}};
    PagedKvPool pool(/*physical_block_count=*/pool_blocks, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/2048);
    sm.set_max_resident_tokens(256);

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 256;         // 4 resident chunks
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 64;  // 1 chunk
    cfg.tail_window_chunks = 1;
    cfg.force_halo_mapped = true;
    cfg.max_host_bytes = 16 * chunk_bytes;  // mapped_cap = 8 * chunk_bytes (exact fit for 8 evicted chunks)

    auto res = std::make_unique<KvSlotResidency>(pool, be, planes, cfg);
    std::set<const uint8_t *> first_ptrs;
    KvSlotResidency::Snapshot snap;
    std::vector<uint8_t> expected_c1;
    std::string err;

    // 3 rounds x 8 evictions = 24 cumulative chunk evictions inside an 8-chunk mapped_cap:
    // proves HaloSlabPool O(1) freelist reuse without exhausting mapped_cap on UMA, and
    // clean pageable fallback + Snapshot lifetime preservation across both CUDA and HIP.
    for (int round = 0; round < 3; ++round) {
        std::vector<int32_t> prompt(768, 10 + round);
        auto ar = sm.admit((uint64_t)(round + 1), prompt, SamplerCfg{});
        TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
        const int s0 = ar.slot;
        res->init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/64);

        for (int pos = 0; pos < 768; pos += 64) {
            TEST_ASSERT(res->ensure_capacity(s0, pos, 64, err));
            TEST_ASSERT(sm.append_prefill(s0, 64).ok);
            res->on_tokens_written(s0, pos, pos + 64);
        }
        for (int c = 1; c <= 8; ++c) {
            TEST_ASSERT(!res->is_chunk_resident(s0, c));
            TEST_ASSERT(res->host_chunk_data(s0, c) != nullptr);
        }

        if (halo_mapped_supported) {
            TEST_ASSERT(res->count_evicted_halo_chunks(s0) == 8);
            TEST_ASSERT(res->live_halo_mapped_bytes() == 8 * chunk_bytes);
            std::vector<const uint8_t *> ptrs;
            res->collect_evicted_halo_chunks(s0, ptrs);
            TEST_ASSERT(ptrs.size() == 8);
            if (round == 0) {
                first_ptrs.insert(ptrs.begin(), ptrs.end());
                TEST_ASSERT(first_ptrs.size() == 8);
            } else {
                for (const uint8_t * p : ptrs) {
                    TEST_ASSERT(first_ptrs.count(p) == 1);
                }
            }
        } else {
            TEST_ASSERT(res->count_evicted_halo_chunks(s0) == 0);
            TEST_ASSERT(res->live_halo_mapped_bytes() == 0);
        }

        if (round == 2) {
            TEST_ASSERT(res->capture_snapshot(s0, 768, snap, err));
            TEST_ASSERT(snap.valid());
            TEST_ASSERT(snap.chunks.size() == 12);
            TEST_ASSERT(snap.chunks[1] != nullptr);
            if (halo_mapped_supported) {
                TEST_ASSERT(snap.chunks[1]->halo_slab != nullptr);
                TEST_ASSERT(snap.chunks[1]->halo_host_ptr != nullptr);
                TEST_ASSERT(snap.chunks[1]->halo_dev_ptr != nullptr);
            }
            expected_c1.assign(snap.chunks[1]->data(), snap.chunks[1]->data() + chunk_bytes);
        }

        res->clear(s0);
        sm.retire(s0);
        if (round < 2 || !halo_mapped_supported) {
            TEST_ASSERT(res->live_halo_mapped_bytes() == 0);
        } else {
            TEST_ASSERT(res->live_halo_mapped_bytes() == 8 * chunk_bytes);
        }
    }

    // Snapshot outliving detach_tensors() and ~KvSlotResidency() must keep slab/host memory valid.
    TEST_ASSERT(res->detach_tensors());
    res.reset();
    if (halo_mapped_supported) {
        TEST_ASSERT(snap.chunks[1]->halo_slab != nullptr);
    }
    TEST_ASSERT(std::memcmp(snap.chunks[1]->data(), expected_c1.data(), chunk_bytes) == 0);
    snap = {};

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
}

TEST_CASE(KvSlotResidencyFixture, test_gpu_paged_transfer_pinned_cached_fence_and_rebind) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) return;

    // Part A: Multi-batch (> 16 MiB) kvflash_paged_transfer_gpu with mixed pinned/pageable
    // host_is_pinned flags, explicit target_dev, and GPU fence_stream (no host sync before call).
    {
        constexpr int n_planes = 4;
        constexpr int bpc = 4;
        constexpr size_t bb = 65536;  // 64 KiB/blk -> 1 MiB/chunk
        constexpr int pool_blocks = 128;
        constexpr int n_chunks = 20;  // 20 MiB -> spans 2 batches across 16 MiB slot
        constexpr size_t chunk_bytes = (size_t)n_planes * (size_t)bpc * bb;

        ggml_init_params ip{ggml_tensor_overhead() * 8, nullptr, true};
        ggml_context * ctx = ggml_init(ip);
        std::vector<ggml_tensor *> tensors;
        for (int p = 0; p < n_planes; ++p) {
            tensors.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t)(bb * pool_blocks)));
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        TEST_ASSERT(buf != nullptr);

        std::vector<std::vector<uint8_t>> orig_planes((size_t)n_planes);
        for (int p = 0; p < n_planes; ++p) {
            const size_t total = bb * (size_t)pool_blocks;
            orig_planes[(size_t)p].resize(total);
            for (size_t i = 0; i < total; ++i) {
                orig_planes[(size_t)p][i] = (uint8_t)(((p + 3) * 41 + i * 19 + (i >> 9) * 7) & 0xFFu);
            }
            ggml_backend_tensor_set_async(be, tensors[(size_t)p], orig_planes[(size_t)p].data(), 0, total);
        }

        std::vector<uint32_t> phys_d2h((size_t)n_chunks * (size_t)bpc);
        std::vector<uint32_t> phys_h2d((size_t)n_chunks * (size_t)bpc);
        for (int c = 0; c < n_chunks; ++c) {
            for (int b = 0; b < bpc; ++b) {
                const int idx = c * bpc + b;
                phys_d2h[(size_t)idx] = (uint32_t)((idx * 5) % 80);
                phys_h2d[(size_t)idx] = (uint32_t)(24 + ((idx * 3) % 80));
            }
        }

        std::vector<KvFlashPlaneDesc> descs;
        size_t coff = 0;
        for (int p = 0; p < n_planes; ++p) {
            descs.push_back({static_cast<uint8_t *>(tensors[(size_t)p]->data), bb, coff});
            coff += bb * (size_t)bpc;
        }

        struct PinnedGuard {
            std::vector<uint8_t *> ptrs;
            ~PinnedGuard() {
                for (uint8_t * p : ptrs) {
                    if (p) (void)cudaFreeHost(p);
                }
            }
        } pinned_guard;

        std::vector<std::vector<uint8_t>> pageable_bufs((size_t)n_chunks);
        std::vector<uint8_t *> host_ptrs((size_t)n_chunks, nullptr);
        std::vector<uint8_t> host_is_pinned((size_t)n_chunks, 0);
        int pinned_count = 0;
        for (int c = 0; c < n_chunks; ++c) {
            if (c % 2 == 0) {
                void * p = nullptr;
                if (cudaMallocHost(&p, chunk_bytes) == cudaSuccess && p != nullptr) {
                    uint8_t * up = static_cast<uint8_t *>(p);
                    pinned_guard.ptrs.push_back(up);
                    std::memset(up, 0xCCu, chunk_bytes);
                    host_ptrs[(size_t)c] = up;
                    host_is_pinned[(size_t)c] = 1;
                    ++pinned_count;
                    continue;
                }
                (void)cudaGetLastError();
            }
            pageable_bufs[(size_t)c].assign(chunk_bytes, 0xCCu);
            host_ptrs[(size_t)c] = pageable_bufs[(size_t)c].data();
            host_is_pinned[(size_t)c] = 0;
        }
        TEST_ASSERT(pinned_count == n_chunks / 2);

        KvFlashFusedWs * ws = kvflash_fused_ws_new();
        TEST_ASSERT(ws != nullptr);
        const int target_dev = ggml_backend_cuda_get_device_id(be);
        void * fence_stream = ggml_backend_cuda_enter_stream(be);
        TEST_ASSERT(fence_stream != nullptr);

        bool unsupported = true;
        bool synced = false;
        std::string err;
        // Direct D2H ordered behind async tensor_set_async via fence_stream (no host sync).
        TEST_ASSERT(kvflash_paged_transfer_gpu(
            ws, descs, bpc, chunk_bytes, phys_d2h.data(), host_ptrs.data(),
            n_chunks, /*is_d2h=*/true, &unsupported, &err, &synced,
            target_dev, fence_stream, host_is_pinned.data()));
        TEST_ASSERT(!unsupported);
        TEST_ASSERT(synced);

        for (int c = 0; c < n_chunks; ++c) {
            size_t off = 0;
            for (int p = 0; p < n_planes; ++p) {
                for (int b = 0; b < bpc; ++b) {
                    const uint32_t pb = phys_d2h[(size_t)c * (size_t)bpc + (size_t)b];
                    TEST_ASSERT(std::memcmp(
                        host_ptrs[(size_t)c] + off + (size_t)b * bb,
                        orig_planes[(size_t)p].data() + (size_t)pb * bb, bb) == 0);
                }
                off += bb * (size_t)bpc;
            }
        }

        // Async wipe followed immediately by fenced H2D scatter (no host sync between).
        std::vector<uint8_t> wiped(bb * (size_t)pool_blocks, 0xA5u);
        for (int p = 0; p < n_planes; ++p) {
            ggml_backend_tensor_set_async(be, tensors[(size_t)p], wiped.data(), 0, wiped.size());
        }
        TEST_ASSERT(kvflash_paged_transfer_gpu(
            ws, descs, bpc, chunk_bytes, phys_h2d.data(), host_ptrs.data(),
            n_chunks, /*is_d2h=*/false, &unsupported, &err, &synced,
            target_dev, fence_stream, host_is_pinned.data()));
        TEST_ASSERT(!unsupported);
        TEST_ASSERT(synced);

        std::vector<uint8_t> touched((size_t)pool_blocks, 0);
        for (uint32_t pb : phys_h2d) touched[pb] = 1;
        for (int p = 0; p < n_planes; ++p) {
            std::vector<uint8_t> readback(bb * (size_t)pool_blocks, 0);
            ggml_backend_tensor_get(tensors[(size_t)p], readback.data(), 0, readback.size());
            for (int c = 0; c < n_chunks; ++c) {
                for (int b = 0; b < bpc; ++b) {
                    const uint32_t src_pb = phys_d2h[(size_t)c * (size_t)bpc + (size_t)b];
                    const uint32_t dst_pb = phys_h2d[(size_t)c * (size_t)bpc + (size_t)b];
                    TEST_ASSERT(std::memcmp(
                        readback.data() + (size_t)dst_pb * bb,
                        orig_planes[(size_t)p].data() + (size_t)src_pb * bb, bb) == 0);
                }
            }
            for (int pb = 0; pb < pool_blocks; ++pb) {
                if (touched[(size_t)pb]) continue;
                for (size_t i = 0; i < bb; ++i) {
                    TEST_ASSERT(readback[(size_t)pb * bb + i] == 0xA5u);
                }
            }
        }

        kvflash_fused_ws_free(ws);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // Part B: KvSlotResidency::rebind_tensors() invalidates cached KvFlashPlaneDesc &
    // rebuilds for new device buffers with force_halo_mapped = true.
    {
        constexpr int bpc = 4;
        constexpr int pool_blocks = 96;
        constexpr size_t bb = 4096;

        ggml_init_params ip{ggml_tensor_overhead() * 12, nullptr, true};
        ggml_context * ctx1 = ggml_init(ip);
        ggml_tensor * k1 = ggml_new_tensor_1d(ctx1, GGML_TYPE_I8, (int64_t)(bb * pool_blocks));
        ggml_tensor * v1 = ggml_new_tensor_1d(ctx1, GGML_TYPE_I8, (int64_t)(bb * pool_blocks));
        ggml_backend_buffer_t buf1 = ggml_backend_alloc_ctx_tensors(ctx1, be);
        TEST_ASSERT(buf1 != nullptr);

        std::vector<uint8_t> zeros(bb * (size_t)pool_blocks, 0x11u);
        ggml_backend_tensor_set(k1, zeros.data(), 0, zeros.size());
        ggml_backend_tensor_set(v1, zeros.data(), 0, zeros.size());

        PagedKvPool pool(/*physical_block_count=*/pool_blocks, /*max_sequences=*/2, /*block_size=*/16);
        BatchSlotManager sm(pool, /*max_ctx=*/1024);
        sm.set_max_resident_tokens(512);

        KvSlotResidency::Config cfg;
        cfg.per_slot_tokens = 512;
        cfg.chunk_tokens = 64;
        cfg.preamble_reserve_tokens = 64;
        cfg.recall_chunks = 1;
        cfg.tail_window_chunks = 1;
        cfg.force_halo_mapped = true;

        KvSlotResidency res(pool, be, {{k1, 0, bb}, {v1, 0, bb}}, cfg);
        std::string err;
        {
            std::vector<int32_t> prompt(640, 1);
            auto ar = sm.admit(1, prompt, SamplerCfg{});
            TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
            const int s0 = ar.slot;
            res.init_slot(s0, sm.slot(s0).handle, 64);
            TEST_ASSERT(res.ensure_capacity(s0, 0, 512, err));
            TEST_ASSERT(sm.append_prefill(s0, 512).ok);
            res.on_tokens_written(s0, 0, 512);
            TEST_ASSERT(res.ensure_capacity(s0, 512, 128, err));
            TEST_ASSERT(sm.append_prefill(s0, 128).ok);
            res.on_tokens_written(s0, 512, 640);
            TEST_ASSERT(!res.is_chunk_resident(s0, 1));
            res.clear(s0);
            sm.retire(s0);
        }

        // Detach and rebind to completely new device buffers with distinct patterns.
        TEST_ASSERT(res.detach_tensors());
        ggml_backend_buffer_free(buf1);
        ggml_free(ctx1);

        ggml_context * ctx2 = ggml_init(ip);
        ggml_tensor * k2 = ggml_new_tensor_1d(ctx2, GGML_TYPE_I8, (int64_t)(bb * pool_blocks));
        ggml_tensor * v2 = ggml_new_tensor_1d(ctx2, GGML_TYPE_I8, (int64_t)(bb * pool_blocks));
        ggml_backend_buffer_t buf2 = ggml_backend_alloc_ctx_tensors(ctx2, be);
        TEST_ASSERT(buf2 != nullptr);

        std::vector<uint8_t> k2_pat(bb * (size_t)pool_blocks);
        std::vector<uint8_t> v2_pat(bb * (size_t)pool_blocks);
        for (size_t i = 0; i < k2_pat.size(); ++i) {
            k2_pat[i] = (uint8_t)((0x80u + i * 7) & 0xFFu);
            v2_pat[i] = (uint8_t)((0x40u + i * 11) & 0xFFu);
        }
        ggml_backend_tensor_set(k2, k2_pat.data(), 0, k2_pat.size());
        ggml_backend_tensor_set(v2, v2_pat.data(), 0, v2_pat.size());

        res.rebind_tensors(be, {{k2, 0, bb}, {v2, 0, bb}});

        std::vector<int32_t> prompt(640, 2);
        auto ar = sm.admit(2, prompt, SamplerCfg{});
        TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
        const int s0 = ar.slot;
        res.init_slot(s0, sm.slot(s0).handle, 64);

        // Record physical blocks for chunk 1 before eviction.
        TEST_ASSERT(res.ensure_capacity(s0, 0, 512, err));
        TEST_ASSERT(sm.append_prefill(s0, 512).ok);
        res.on_tokens_written(s0, 0, 512);
        PagedKvSequenceSnapshot snap;
        TEST_ASSERT(pool.sequence(sm.slot(s0).handle, snap) == PagedKvStatus::Ok);
        std::vector<uint32_t> c1_blocks(snap.block_table.begin() + bpc, snap.block_table.begin() + 2 * bpc);

        // Evict chunk 1 & 2 -> D2H must read from k2/v2 (rebuilt cached_planes_), not stale k1/v1.
        TEST_ASSERT(res.ensure_capacity(s0, 512, 128, err));
        TEST_ASSERT(sm.append_prefill(s0, 128).ok);
        res.on_tokens_written(s0, 512, 640);
        TEST_ASSERT(!res.is_chunk_resident(s0, 1));
        const uint8_t * h1 = res.host_chunk_data(s0, 1);
        TEST_ASSERT(h1 != nullptr);
        for (int b = 0; b < bpc; ++b) {
            const uint32_t pb = c1_blocks[(size_t)b];
            TEST_ASSERT(std::memcmp(h1 + (size_t)b * bb, k2_pat.data() + (size_t)pb * bb, bb) == 0);
            TEST_ASSERT(std::memcmp(h1 + (size_t)bpc * bb + (size_t)b * bb, v2_pat.data() + (size_t)pb * bb, bb) == 0);
        }

        // Recall chunk 1 -> H2D must write into k2/v2 cleanly.
        std::vector<float> scores(10, 0.0f);
        scores[1] = 100.0f;
        std::vector<int> picked;
        TEST_ASSERT(res.apply_recall(s0, 640, 640, scores, 1, &picked, err));
        TEST_ASSERT(!picked.empty() && picked[0] == 1);
        TEST_ASSERT(res.is_chunk_resident(s0, 1));
        TEST_ASSERT(pool.sequence(sm.slot(s0).handle, snap) == PagedKvStatus::Ok);
        for (int b = 0; b < bpc; ++b) {
            const uint32_t new_pb = snap.block_table[(size_t)bpc + (size_t)b];
            const uint32_t old_pb = c1_blocks[(size_t)b];
            std::vector<uint8_t> k_got(bb), v_got(bb);
            ggml_backend_tensor_get(k2, k_got.data(), (size_t)new_pb * bb, bb);
            ggml_backend_tensor_get(v2, v_got.data(), (size_t)new_pb * bb, bb);
            TEST_ASSERT(std::memcmp(k_got.data(), k2_pat.data() + (size_t)old_pb * bb, bb) == 0);
            TEST_ASSERT(std::memcmp(v_got.data(), v2_pat.data() + (size_t)old_pb * bb, bb) == 0);
        }

        res.clear(s0);
        sm.retire(s0);
        TEST_ASSERT(res.detach_tensors());
        ggml_backend_buffer_free(buf2);
        ggml_free(ctx2);
    }

    ggml_backend_free(be);
}

TEST_CASE(KvSlotResidencyFixture, test_kvflash_pager_serial_freelist_reuse_and_cleanup) {
    ggml_backend_t be = ggml_backend_cuda_init(0);
    if (!be) return;

    constexpr int n_layers = 2;
    constexpr int n_head_kv = 2;
    constexpr int head_dim = 64;
    constexpr int chunk_tokens = 64;
    constexpr int pool_tokens = 512;  // 8 chunks

    ggml_init_params ip{ggml_tensor_overhead() * 16, nullptr, true};
    ggml_context * ctx = ggml_init(ip);
    std::vector<ggml_tensor *> ks(n_layers), vs(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        ks[(size_t)l] = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, head_dim, pool_tokens, n_head_kv);
        vs[(size_t)l] = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, head_dim, pool_tokens, n_head_kv);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    TEST_ASSERT(buf != nullptr);

    KvFlashConfig pc;
    pc.chunk_tokens = chunk_tokens;
    pc.pool_tokens = pool_tokens;
    pc.sink_chunks = 1;
    pc.tail_window_chunks = 2;

    const size_t row_bytes = ks[0]->nb[1];
    const size_t seg_bytes = (size_t)chunk_tokens * row_bytes;
    const size_t chunk_bytes = (size_t)n_layers * 2 * (size_t)n_head_kv * seg_bytes;

    auto write_chunk_pattern = [&](KvFlashPager & pager, int c, uint8_t seed) {
        std::vector<uint8_t> seg(seg_bytes);
        int blk = -1;
        for (int t = 0; t < chunk_tokens; ++t) {
            const int row = pager.slot_for((int64_t)c * chunk_tokens + t);
            TEST_ASSERT(row >= 0);
            if (t == 0) blk = row / chunk_tokens;
        }
        for (int l = 0; l < n_layers; ++l) {
            for (int kv = 0; kv < 2; ++kv) {
                ggml_tensor * t = (kv == 0) ? ks[(size_t)l] : vs[(size_t)l];
                for (int h = 0; h < n_head_kv; ++h) {
                    const uint8_t val = (uint8_t)((seed + c * 17 + l * 5 + kv * 3 + h) & 0xFFu);
                    std::fill(seg.begin(), seg.end(), val);
                    const size_t off = (size_t)blk * chunk_tokens * t->nb[1] + (size_t)h * t->nb[2];
                    ggml_backend_tensor_set(t, seg.data(), off, seg_bytes);
                }
            }
        }
    };

    auto verify_chunk_pattern = [&](const KvFlashPager & pager, int c, uint8_t seed) {
        std::vector<uint8_t> got(chunk_bytes);
        pager.read_chunk(c, got.data());
        size_t off = 0;
        for (int l = 0; l < n_layers; ++l) {
            for (int kv = 0; kv < 2; ++kv) {
                for (int h = 0; h < n_head_kv; ++h) {
                    const uint8_t val = (uint8_t)((seed + c * 17 + l * 5 + kv * 3 + h) & 0xFFu);
                    for (size_t i = 0; i < seg_bytes; ++i) {
                        TEST_ASSERT(got[off + i] == val);
                    }
                    off += seg_bytes;
                }
            }
        }
    };

    {
        KvFlashPager pager;
        for (bool pinned : {true, false}) {
            pager.set_pinned_host_backing(pinned);
            TEST_ASSERT(pager.attach(pc, ks, vs));

            // Evict 8 chunks (16 chunks into 8-chunk pool), then truncate(6 * chunk_tokens)
            // which calls release_host_() on dropped evicted chunks (recycling to freelist).
            for (int c = 0; c < 16; ++c) write_chunk_pattern(pager, c, pinned ? 0x10u : 0x50u);
            pager.synchronize_paging();
            TEST_ASSERT(pager.stats().host_bytes == (int64_t)(8 * chunk_bytes));
            TEST_ASSERT(pager.stats().page_outs == 8);

            pager.truncate((int64_t)6 * chunk_tokens);
            TEST_ASSERT(pager.stats().host_bytes < (int64_t)(8 * chunk_bytes));

            // Now truncate(0) to recycle all remaining host buffers to freelist.
            pager.truncate(0);
            TEST_ASSERT(pager.stats().host_bytes == 0);

            // Re-evict 8 chunks -> pops all 8 recycled buffers from freelist.
            for (int c = 0; c < 16; ++c) write_chunk_pattern(pager, c, pinned ? 0x20u : 0x60u);
            pager.synchronize_paging();
            TEST_ASSERT(pager.stats().host_bytes == (int64_t)(8 * chunk_bytes));
            for (int c = 0; c < 16; ++c) verify_chunk_pattern(pager, c, pinned ? 0x20u : 0x60u);

            // reset() recycles remaining host buffers; next attach()/cleanup_() frees both freelists cleanly.
            pager.reset();
            TEST_ASSERT(pager.stats().host_bytes == 0);
        }
        TEST_ASSERT(pager.attach(pc, ks, vs));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(be);
}
#endif

TEST_CASE(KvSlotResidencyFixture, test_global_epoch_tracks_residency_mutations_only) {
    PagedKvPool pool(/*physical_block_count=*/96, /*max_sequences=*/2, /*block_size=*/16);
    BatchSlotManager sm(pool, /*max_ctx=*/1024);
    sm.set_max_resident_tokens(512);  // 8 chunks

    KvSlotResidency::Config cfg;
    cfg.per_slot_tokens = 512;
    cfg.chunk_tokens = 64;
    cfg.preamble_reserve_tokens = 64;
    cfg.recall_chunks = 1;
    cfg.tail_window_chunks = 1;
    KvSlotResidency res(pool, /*backend=*/nullptr, /*tensors=*/{}, cfg);

    uint64_t ep = res.global_epoch();
    TEST_ASSERT(ep >= 1);

    std::vector<int32_t> prompt(640, 3);
    auto ar = sm.admit(1, prompt, SamplerCfg{});
    TEST_ASSERT(ar.status == BatchEngine::AdmitResult::Status::admitted);
    const int s0 = ar.slot;

    // 1. init_slot increments global_epoch().
    res.init_slot(s0, sm.slot(s0).handle, /*preamble_tokens=*/64);
    TEST_ASSERT(res.global_epoch() > ep);
    ep = res.global_epoch();

    // 2. on_tokens_written increments when entering a new chunk (changed == true),
    //    and stays unchanged for subsequent writes within already-resident chunks.
    std::string err;
    TEST_ASSERT(res.ensure_capacity(s0, 0, 1, err));
    TEST_ASSERT(sm.append_prefill(s0, 1).ok);
    res.on_tokens_written(s0, 0, 1);
    TEST_ASSERT(res.global_epoch() > ep);
    ep = res.global_epoch();

    TEST_ASSERT(res.ensure_capacity(s0, 1, 63, err));
    TEST_ASSERT(sm.append_prefill(s0, 63).ok);
    res.on_tokens_written(s0, 1, 64);
    TEST_ASSERT(res.global_epoch() == ep);

    // No-op on_tokens_written (new_pos <= old_pos) leaves global_epoch() unchanged.
    res.on_tokens_written(s0, 64, 64);
    TEST_ASSERT(res.global_epoch() == ep);

    // Prefill up to resident budget (512 tokens = 8 chunks): chunks 1..7 become resident.
    TEST_ASSERT(res.ensure_capacity(s0, 64, 448, err));
    TEST_ASSERT(sm.append_prefill(s0, 448).ok);
    res.on_tokens_written(s0, 64, 512);
    TEST_ASSERT(res.global_epoch() > ep);
    ep = res.global_epoch();

    // 3. Read-only queries leave global_epoch() unchanged.
    TEST_ASSERT(res.is_chunk_resident(s0, 1));
    TEST_ASSERT(res.resident_chunks(s0) == 8);
    TEST_ASSERT(res.pinned_chunks(s0) == 1);
    TEST_ASSERT(res.total_chunks(s0) == 8);
    TEST_ASSERT(res.epoch(s0) >= 1);
    TEST_ASSERT(res.host_chunk_data(s0, 1) == nullptr);
    TEST_ASSERT(res.halo_chunk_dev_ptr(s0, 1) == nullptr);
    TEST_ASSERT(res.count_evicted_halo_chunks(s0) == 0);
    TEST_ASSERT(res.live_halo_mapped_bytes() == 0);
    std::vector<int> ev_idx;
    std::vector<const uint8_t *> ev_ptrs;
    res.collect_evicted_chunk_indices(s0, ev_idx);
    res.collect_evicted_halo_chunks(s0, ev_ptrs);
    std::vector<int32_t> active_blks;
    int res_toks = 0, prefix_res_toks = 0;
    TEST_ASSERT(res.build_active_block_table(s0, 512, active_blks, res_toks, prefix_res_toks));
    TEST_ASSERT(res.would_evict(s0, 512, 128));
    TEST_ASSERT(res.global_epoch() == ep);

    // 4. Eviction via ensure_capacity increments global_epoch().
    TEST_ASSERT(res.ensure_capacity(s0, 512, 128, err));
    TEST_ASSERT(!res.is_chunk_resident(s0, 1));
    TEST_ASSERT(res.global_epoch() > ep);
    ep = res.global_epoch();

    TEST_ASSERT(sm.append_prefill(s0, 128).ok);
    res.on_tokens_written(s0, 512, 640);
    TEST_ASSERT(res.global_epoch() > ep);
    ep = res.global_epoch();

    // Read-only queries with evicted chunks + capture_snapshot + build_restore_resident_mask.
    res.collect_evicted_chunk_indices(s0, ev_idx);
    TEST_ASSERT(!ev_idx.empty());
    KvSlotResidency::Snapshot snap;
    TEST_ASSERT(res.capture_snapshot(s0, 640, snap, err));
    std::vector<uint8_t> bm, cm;
    res.build_restore_resident_mask(snap, 64, bm, cm);
    TEST_ASSERT(res.global_epoch() == ep);

    // 5. Recall via apply_recall increments global_epoch().
    std::vector<float> scores(10, 0.0f);
    scores[1] = 100.0f;
    std::vector<int> picked;
    TEST_ASSERT(res.apply_recall(s0, 640, 640, scores, 1, &picked, err));
    TEST_ASSERT(!picked.empty() && picked[0] == 1);
    TEST_ASSERT(res.is_chunk_resident(s0, 1));
    TEST_ASSERT(res.global_epoch() > ep);
    ep = res.global_epoch();

    // 6. truncate increments global_epoch().
    TEST_ASSERT(res.truncate(s0, 384));
    TEST_ASSERT(res.global_epoch() > ep);
    ep = res.global_epoch();

    // 7. clear increments global_epoch().
    res.clear(s0);
    sm.retire(s0);
    TEST_ASSERT(res.global_epoch() > ep);
    ep = res.global_epoch();

    // 8. restore_snapshot increments global_epoch().
    std::vector<int32_t> prompt2(704, 3);
    auto ar1 = sm.admit(2, prompt2, SamplerCfg{});
    TEST_ASSERT(ar1.status == BatchEngine::AdmitResult::Status::admitted);
    const int s1 = ar1.slot;
    std::vector<uint32_t> bt1;
    TEST_ASSERT(sm.seed_evicted_prefix(s1, 640, bm, bt1));
    TEST_ASSERT(res.restore_snapshot(s1, sm.slot(s1).handle, snap, 64, cm, bt1, err));
    TEST_ASSERT(res.global_epoch() > ep);
    ep = res.global_epoch();

    res.clear(s1);
    sm.retire(s1);
    TEST_ASSERT(res.global_epoch() > ep);
    ep = res.global_epoch();

    // 9. rebind_tensors and detach_tensors increment global_epoch().
    res.rebind_tensors(nullptr, {});
    TEST_ASSERT(res.global_epoch() > ep);
    ep = res.global_epoch();

    TEST_ASSERT(res.detach_tensors());
    TEST_ASSERT(res.global_epoch() > ep);
}
