// unit tests of the MoE prefetch heuristics: budget, confidence selection and adaptive depth
// these are pure functions from llama-moe-cache.h, no model is loaded

#include "llama-moe-cache.h"

#include <cstdint>
#include <cstdio>
#include <vector>

static int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_failures++; \
    } \
} while (0)

static void test_budget() {
    moe_prefetch::budget b;
    b.configure(1000, 10000);

    b.begin_ubatch(0);
    CHECK(b.available() == 1000);
    CHECK(b.take(600) == 600);
    CHECK(b.available() == 400);
    // the ubatch cap is the second limit here
    CHECK(b.take(600) == 400);
    CHECK(b.take(1) == 0);

    // a new ubatch refills the ubatch budget: the per-second bucket still holds most of its bytes
    b.begin_ubatch(10);
    CHECK(b.available() == 1000);
    CHECK(b.take(500) == 500);
    CHECK(b.take(500) == 500);

    // the per-second bucket is the limit when many ubatches run in a short time: 2000 bytes were spent
    int64_t granted = 0;
    for (int i = 0; i < 100; ++i) {
        b.begin_ubatch(10);
        granted += b.take(1000);
    }
    CHECK(granted == 8100); // 10000 - 2000 spent + 100 earned, then the second bucket is empty
    CHECK(b.available() == 0);

    // one second later the bucket is full again
    b.begin_ubatch(1010);
    CHECK(b.available() == 1000);
    CHECK(b.take(1000) == 1000);

    // a negative ask grants nothing
    CHECK(b.take(-5) == 0);
}

static void test_pick_within_budget() {
    using moe_prefetch::candidate;

    {
        std::vector<candidate> c = {
            { 7, 0.1f, 100 },
            { 3, 0.9f, 100 },
            { 5, 0.5f, 100 },
        };
        size_t dropped = 0;
        int64_t dropped_bytes = 0;
        std::vector<int32_t> kept = moe_prefetch::pick_within_budget(c, 250, &dropped, &dropped_bytes);
        CHECK(kept.size() == 2);
        CHECK(kept[0] == 3); // highest confidence first
        CHECK(kept[1] == 5);
        CHECK(dropped == 1);
        CHECK(dropped_bytes == 100); // the least confident expert is dropped first
    }

    {
        // a candidate that does not fit is dropped, a later smaller one can still fit
        std::vector<candidate> c = {
            { 1, 0.9f, 1000 },
            { 2, 0.8f, 10 },
        };
        size_t dropped = 0;
        std::vector<int32_t> kept = moe_prefetch::pick_within_budget(c, 100, &dropped);
        CHECK(kept.size() == 1);
        CHECK(kept[0] == 2);
        CHECK(dropped == 1);
    }

    {
        // ties keep the input order, a zero budget keeps nothing
        std::vector<candidate> c = {
            { 4, 0.5f, 10 },
            { 2, 0.5f, 10 },
        };
        std::vector<int32_t> kept = moe_prefetch::pick_within_budget(c, 20);
        CHECK(kept.size() == 2);
        CHECK(kept[0] == 4);
        CHECK(kept[1] == 2);
        CHECK(moe_prefetch::pick_within_budget(c, 0).empty());
        CHECK(moe_prefetch::pick_within_budget({}, 100).empty());
    }
}

static void test_depth_control() {
    moe_prefetch::depth_control d;
    d.depth     = 2;
    d.max_depth = 4;

    // not enough evidence: the depth does not move
    d.record(8, 8);
    CHECK(d.update() == 2);
    CHECK(d.hit_rate() == 1.0f);

    // good predictions grow the depth up to the maximum
    for (int i = 0; i < moe_prefetch::depth_control::ring; ++i) {
        d.record(8, 7);
    }
    CHECK(d.hit_rate() > 0.8f);
    for (int i = 0; i < 5; ++i) {
        d.update();
    }
    CHECK(d.depth == 4);

    // bad predictions shrink it, but it never turns itself off completely: a disabled prefetch could not recover
    for (int i = 0; i < moe_prefetch::depth_control::ring; ++i) {
        d.record(8, 0);
    }
    for (int i = 0; i < 10; ++i) {
        d.update();
    }
    CHECK(d.depth == 1);
    CHECK(d.hit_rate() == 0.0f);

    // an empty ring reports a perfect rate, so a fresh controller never shrinks
    moe_prefetch::depth_control fresh;
    CHECK(fresh.hit_rate() == 1.0f);
    CHECK(fresh.update() == 0);
}

int main() {
    test_budget();
    test_pick_within_budget();
    test_depth_control();
    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("all MoE prefetch checks passed\n");
    return 0;
}
