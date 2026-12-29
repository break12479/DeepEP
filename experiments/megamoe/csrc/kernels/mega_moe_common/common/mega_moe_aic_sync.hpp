// Copyright (c) 2026, Lu Lu
// Hardened AIC->AIV GM flag publication and GM data barrier helpers for Ascend 950 (URMA/common view).

#ifndef MEGA_MOE_AIC_SYNC_HPP
#define MEGA_MOE_AIC_SYNC_HPP

#include <cstdint>
#include "kernel_operator.h"

namespace MegaMoeSync {

__aicore__ inline void GmDataBarrier()
{
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
#endif
}

// On Ascend 950PR (Ascend950PR_958d), bare AIC ST_DEV.b32 (WriteGmByPassDCache)
// can silently drop scalar GM flag writes while AIV ST_DEV.b32 does not.
// Publish single-writer AIC->AIV GM flags through synchronous round-trip
// ATOM.CAS.u32 + DSB_DDR with a ReadGmBypassDCache readback guard.
__aicore__ inline void PublishAicGmFlag(__gm__ int32_t* addr, int32_t value, int32_t expectedHint,
                                        bool useCas = true)
{
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
    if (!useCas) {
        (void)expectedHint;
        AscendC::WriteGmByPassDCache(addr, value);
        return;
    }
    const uint32_t target = static_cast<uint32_t>(value);
    auto* uaddr = reinterpret_cast<__gm__ uint32_t*>(addr);
    uint32_t expected = static_cast<uint32_t>(expectedHint);
    for (;;) {
        uint32_t observed = AscendC::AtomicCas(uaddr, expected, target);
        while (observed != expected) {
            expected = observed;
            observed = AscendC::AtomicCas(uaddr, expected, target);
        }
        AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
        const uint32_t readback = static_cast<uint32_t>(AscendC::ReadGmByPassDCache(addr));
        if (readback == target) {
            break;
        }
        expected = readback;
    }
#else
    (void)expectedHint;
    (void)useCas;
    AscendC::WriteGmByPassDCache(addr, value);
#endif
}

__aicore__ inline void PublishAicGmFlag(__gm__ int32_t* addr, int32_t value, bool useCas = true)
{
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202))
    if (!useCas) {
        AscendC::WriteGmByPassDCache(addr, value);
        return;
    }
    PublishAicGmFlag(addr, value, AscendC::ReadGmByPassDCache(addr), true);
#else
    (void)useCas;
    AscendC::WriteGmByPassDCache(addr, value);
#endif
}

}  // namespace MegaMoeSync

#endif  // MEGA_MOE_AIC_SYNC_HPP
