#include "../engines/ampere_q4km/csrc/engine_contracts.hpp"
#include <cassert>
#include <cstdio>

int main() {
    // 1. MemoryBudgetContract hard cap enforcement
    bw_contract::MemoryBudgetContract mb;
    mb.cpu_threads = 28;
    mb.ram_cap_mb = 32768;
    mb.enforce_caps();
    assert(mb.cpu_threads == 8);
    assert(mb.ram_cap_mb == 10000);
    assert(mb.validate_residency(4200, 10240) == true);
    assert(mb.validate_residency(10241, 10240) == false);
    assert(mb.validate_residency(-1, 10240) == false);

    // 2. SpeculativeStateGuard committed vs draft isolation
    bw_contract::SpeculativeStateGuard sg;
    sg.reset(100);
    sg.advance_committed(5);
    assert(sg.committed_pos == 105);
    sg.begin_verify(105, 8);
    assert(sg.in_verify_epoch == true);
    sg.abort_verify();
    assert(sg.committed_pos == 105);
    assert(sg.in_verify_epoch == false);
    sg.begin_verify(105, 6);
    sg.commit_verify(4);
    assert(sg.committed_pos == 109);
    assert(sg.in_verify_epoch == false);

        // 3. ConfidenceVerifyPolicy (Wave 108) selection, latency sensitivity & bounded calibration
    bw_contract::ConfidenceVerifyPolicy cp;
    cp.reset();
    float low_p[7]  = {0.20f, 0.20f, 0.20f, 0.20f, 0.20f, 0.20f, 0.20f};
    float high_p[7] = {0.98f, 0.98f, 0.98f, 0.98f, 0.98f, 0.98f, 0.98f};
    float mid_p[7]  = {0.95f, 0.95f, 0.90f, 0.85f, 0.25f, 0.20f, 0.15f};
    assert(cp.select_verify_width(low_p) == 2);
    assert(cp.select_verify_width(high_p) == 8);
    assert(cp.select_verify_width(mid_p) == 4 || cp.select_verify_width(mid_p) == 6);
    float ea4 = cp.expected_accepted(high_p, 4);
    float ea8 = cp.expected_accepted(high_p, 8);
    assert(ea8 > ea4 && ea4 > 3.5f);
    // Repeated overconfidence drives gamma up within [0.50, 3.00]
    for (int i = 0; i < 60; ++i) cp.observe_step(8, 1, 35.0f, mid_p);
    assert(cp.gamma > 1.50f && cp.gamma <= 3.00f);
    // Repeated full acceptance drives gamma back down within bounds
    for (int i = 0; i < 120; ++i) cp.observe_step(8, 8, 30.0f, mid_p);
    assert(cp.gamma >= 0.50f && cp.gamma < 1.15f);
    // Monotonic latency invariant preserved
    assert(cp.lat_ms[0] < cp.lat_ms[1] && cp.lat_ms[1] < cp.lat_ms[2] && cp.lat_ms[2] < cp.lat_ms[3]);

    // 4. ColdSchedulePolicy (Wave 109) heterogeneous 8P+4E LPT & pipelined tile work-stealing
    bw_contract::ColdSchedulePolicy cs;
    assert(cs.use_pipelined_tiles(12, 12) == true);
    assert(cs.use_pipelined_tiles(24, 12) == true);
    assert(cs.use_pipelined_tiles(6, 12) == true);
    assert(cs.use_pipelined_tiles(12, 1) == false);
    assert(cs.use_pipelined_tiles(0, 12) == false);
    struct DummyGroup { int id; int count; };
    DummyGroup dg[4] = {{0, 1}, {1, 3}, {2, 2}, {3, 3}};
    cs.order_groups(dg, 4);
    assert(dg[0].id == 1 && dg[0].count == 3);
    assert(dg[1].id == 3 && dg[1].count == 3);
    assert(dg[2].id == 2 && dg[2].count == 2);
    assert(dg[3].id == 0 && dg[3].count == 1);
    cs.enabled = false;
    assert(cs.use_pipelined_tiles(12, 12) == false);
    assert(cs.use_pipelined_tiles(11, 12) == true);
    DummyGroup dg2[2] = {{0, 1}, {1, 4}};
    cs.order_groups(dg2, 2);
    assert(dg2[0].id == 0 && dg2[1].id == 1); // unchanged when disabled

    printf("test_contracts.cpp: ALL PASS\n");
    return 0;
}
