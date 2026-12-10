// Real-time deployment helpers (Linux): keep the processing thread off busy CPUs and ahead of
// other processes, so OS scheduling never adds a 10+ ms stall to a frame. Each step degrades
// gracefully: when it is not permitted, the status says why and how to grant it.
//
// Order matters (plate_headless does this):
//   1. pinToCpus() before any thread exists: the OpenCV pool and camera SDK threads created later
//      inherit the CPU set.
//   2. Warm up, open the camera, then setRealtimePriority() for the processing thread.
//   3. Optionally lockMemory() once the working set is allocated.
#pragma once

#include <string>
#include <vector>

namespace autoaim {

struct RealtimeStatus {
    bool ok = false;
    std::string message;
};

// "2,3" or "2-5,7" -> CPU ids. False on a syntax error or an empty list.
bool parseCpuList(const std::string& text, std::vector<int>& cpus);

// Pins the calling thread, and every thread it creates afterwards, to `cpus`. No privileges
// needed. Best combined with keeping other processes off those CPUs (isolcpus= or systemd
// CPUAffinity=), otherwise they still share the cores.
RealtimeStatus pinToCpus(const std::vector<int>& cpus);

// SCHED_FIFO at `priority` (1-99) for the calling thread. Threads it creates later inherit it.
// Needs CAP_SYS_NICE or an RLIMIT_RTPRIO >= priority.
RealtimeStatus setRealtimePriority(int priority);

// Applies a scheduling policy to every other thread of this process that exists right now (found
// in /proc/self/task). Threads inherit the policy of the thread that creates them, so the OpenCV
// worker pool started during the warm-up runs at normal priority, and the real-time processing
// thread would then wait on normal-priority workers in the parallel fallback search. Call this
// after the pool exists and before other libraries (camera SDK) start threads that should keep
// normal priority. SCHED_FIFO / SCHED_RR need the same permission as setRealtimePriority().
RealtimeStatus setOtherThreadsPolicy(int policy, int priority);

// Locks every page currently mapped (mlockall(MCL_CURRENT)) so the steady state never waits for
// a page to be swapped in. Note: this also makes whole thread stacks and libraries resident, so
// the resident set grows well beyond the ~28 MB working set.
RealtimeStatus lockMemory();

}  // namespace autoaim
