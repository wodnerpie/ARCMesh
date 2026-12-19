#pragma once

// Opt-in PTI View copy tracer for T036 hidden-copy evidence (compiled only with
// -DARCMESH_PTI_TRACE; the default build does not include or link PTI).
//
// Buffer discipline (per the PTI quickstart / sdk view_handler): each
// bufferRequested gets its OWN allocation; in bufferCompleted the SAME buffer
// and valid_bytes are passed to ptiViewGetNextRecord on every call — the handler
// advances the record internally — until it returns PTI_STATUS_END_OF_BUFFER.
// The buffer is always freed, even when zero bytes were used. The stats mutex is
// NEVER held across ptiFlushAllViews/ptiViewDisable (those deliver records
// synchronously through bufferCompleted, which needs the mutex).
//
// Evidence discipline: a non-SUCCESS, non-END_OF_BUFFER status, an unknown record
// kind, or a host-involving memcpy type (H2D/H2H/H2M/H2S/D2H/M2H/M2S, judged by
// _memcpy_type since MEMORY=0 is ambiguous) in a host-silent phase is an EVIDENCE
// FAILURE. Only D2D is counted as device-internal copy; M2M/M2D/D2M/shared are
// ambiguous and go to "other" — they are not treated as safe D2D in steady.
// No driver-internal migration is claimed.

#include <pti/pti_view.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <string>
#include <vector>

namespace arcmesh::probe {

class PtiCopyTracer {
public:
    struct Stats {
        std::uint64_t h2dRecords = 0, h2dBytes = 0;
        std::uint64_t d2hRecords = 0, d2hBytes = 0;
        std::uint64_t d2dRecords = 0, d2dBytes = 0;   // D2D only; reorders etc.
        std::uint64_t otherRecords = 0, otherBytes = 0; // ambiguous M2M/M2D/D2M/shared
        std::uint64_t failures = 0;                    // bad status/unknown/host-involving in silent phase
    };

    PtiCopyTracer()
    {
        active_ = this;
        if (ptiViewSetCallbacks(&bufferRequested, &bufferCompleted) != PTI_SUCCESS ||
            ptiViewEnable(PTI_VIEW_DEVICE_GPU_MEM_COPY) != PTI_SUCCESS) {
            enabled_ = false;
            active_ = nullptr;
            return;
        }
        enabled_ = true;
    }

    ~PtiCopyTracer()
    {
        // No mutex held here: flush delivers records through bufferCompleted.
        if (enabled_) {
            ptiFlushAllViews();
            ptiViewDisable(PTI_VIEW_DEVICE_GPU_MEM_COPY);
        }
        active_ = nullptr;
    }

    PtiCopyTracer(const PtiCopyTracer&) = delete;
    PtiCopyTracer& operator=(const PtiCopyTracer&) = delete;

    [[nodiscard]] bool enabled() const { return enabled_; }

    // Flushes WITHOUT holding the stats mutex (flush re-enters via the callback).
    void flush()
    {
        if (enabled_) {
            ptiFlushAllViews();
        }
    }

    // Begin a named sampling phase. hostSilent=true: any host-involving copy or
    // failure in this phase is an evidence failure. Locks only to append, never
    // across flush. The flush happens BEFORE the phase switch: ptiFlushAllViews
    // delivers synchronously (upstream DeliverBuffer-then-wait), so every record
    // issued so far is attributed to the still-active previous phase, never to
    // the phase that is just starting.
    void beginPhase(const char* name, bool hostSilent)
    {
        flush();
        const std::lock_guard lock(mutex_);
        phases_.push_back({name, hostSilent, Stats{}});
    }

    [[nodiscard]] Stats total() const
    {
        const std::lock_guard lock(mutex_);
        Stats s;
        for (const auto& phase : phases_) {
            s.h2dRecords += phase.stats.h2dRecords;
            s.h2dBytes += phase.stats.h2dBytes;
            s.d2hRecords += phase.stats.d2hRecords;
            s.d2hBytes += phase.stats.d2hBytes;
            s.d2dRecords += phase.stats.d2dRecords;
            s.d2dBytes += phase.stats.d2dBytes;
            s.otherRecords += phase.stats.otherRecords;
            s.otherBytes += phase.stats.otherBytes;
            s.failures += phase.stats.failures;
        }
        return s;
    }

    // Snapshot phases under the lock, flush OUTSIDE the lock, then print.
    void print(const char* label)
    {
        std::vector<Phase> snapshot;
        {
            const std::lock_guard lock(mutex_);
            snapshot = phases_;
        }
        flush();
        {
            const std::lock_guard lock(mutex_);
            snapshot = phases_;
        }
        std::cout << label << ":";
        for (const auto& phase : snapshot) {
            std::cout << " [" << phase.name
                      << " h2d=" << phase.stats.h2dRecords << "/" << phase.stats.h2dBytes << "B"
                      << " d2h=" << phase.stats.d2hRecords << "/" << phase.stats.d2hBytes << "B"
                      << " d2d=" << phase.stats.d2dRecords << "/" << phase.stats.d2dBytes << "B"
                      << " other=" << phase.stats.otherRecords
                      << " failures=" << phase.stats.failures << "]";
        }
        std::cout << '\n';
        std::cout.flush(); // buckets must land in the captured log even on abrupt exit
    }

private:
    struct Phase {
        std::string name;
        bool hostSilent;
        Stats stats;
    };

    static void bufferRequested(std::uint8_t** buffer, std::size_t* size)
    {
        // OWN allocation per request; freed in bufferCompleted even for zero used.
        constexpr std::size_t kBufferSize = 1u << 20;
        *buffer = static_cast<std::uint8_t*>(std::malloc(kBufferSize));
        *size = *buffer != nullptr ? kBufferSize : 0;
    }

    static void bufferCompleted(std::uint8_t* buffer, std::size_t sizeInBytes, std::size_t usedBytes)
    {
        if (active_ != nullptr && buffer != nullptr) {
            // Intel sample pattern: same buffer + valid_bytes every call; the
            // handler advances the record itself; END_OF_BUFFER terminates.
            pti_view_record_base* record = nullptr;
            pti_result status = PTI_SUCCESS;
            while (status == PTI_SUCCESS) {
                status = ptiViewGetNextRecord(buffer, usedBytes, &record);
                if (status == PTI_STATUS_END_OF_BUFFER) {
                    break;
                }
                if (status != PTI_SUCCESS || record == nullptr) {
                    active_->recordFailure();
                    break;
                }
                if (record->_view_kind == PTI_VIEW_DEVICE_GPU_MEM_COPY) {
                    active_->recordCopy(
                        *reinterpret_cast<const pti_view_record_memory_copy*>(record));
                } else {
                    active_->recordFailure(); // unknown kind: evidence failure
                }
            }
            (void)sizeInBytes;
        }
        std::free(buffer); // always freed, even when usedBytes == 0
    }

    static bool hostInvolving(pti_view_memcpy_type type)
    {
        switch (type) {
        case PTI_VIEW_MEMCPY_TYPE_H2D:
        case PTI_VIEW_MEMCPY_TYPE_H2H:
        case PTI_VIEW_MEMCPY_TYPE_H2M:
        case PTI_VIEW_MEMCPY_TYPE_H2S:
        case PTI_VIEW_MEMCPY_TYPE_D2H:
        case PTI_VIEW_MEMCPY_TYPE_M2H:
        case PTI_VIEW_MEMCPY_TYPE_M2S:
            return true;
        default:
            return false;
        }
    }

    void recordCopy(const pti_view_record_memory_copy& record)
    {
        const std::lock_guard lock(mutex_);
        if (phases_.empty()) {
            return;
        }
        Phase& phase = phases_.back();
        if (hostInvolving(record._memcpy_type)) {
            if (phase.hostSilent) {
                phase.stats.failures += 1;
            } else if (record._memcpy_type == PTI_VIEW_MEMCPY_TYPE_H2D) {
                phase.stats.h2dRecords += 1;
                phase.stats.h2dBytes += record._bytes;
            } else if (record._memcpy_type == PTI_VIEW_MEMCPY_TYPE_D2H) {
                phase.stats.d2hRecords += 1;
                phase.stats.d2hBytes += record._bytes;
            } else {
                phase.stats.otherRecords += 1;
                phase.stats.otherBytes += record._bytes;
            }
            return;
        }
        if (record._memcpy_type == PTI_VIEW_MEMCPY_TYPE_D2D) {
            phase.stats.d2dRecords += 1;
            phase.stats.d2dBytes += record._bytes;
        } else {
            // M2M/M2D/D2M/shared: ambiguous, NOT counted as safe D2D.
            phase.stats.otherRecords += 1;
            phase.stats.otherBytes += record._bytes;
        }
    }

    void recordFailure()
    {
        const std::lock_guard lock(mutex_);
        if (!phases_.empty()) {
            phases_.back().stats.failures += 1;
        }
    }

    bool enabled_ = false;
    mutable std::mutex mutex_;
    std::vector<Phase> phases_;
    static inline PtiCopyTracer* active_ = nullptr;
};

} // namespace arcmesh::probe
