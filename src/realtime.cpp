#include "autoaim/realtime.hpp"

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

#include <dirent.h>
#include <sys/syscall.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace autoaim {
namespace {

bool parseInt(const std::string& s, int& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (errno != 0 || end != s.c_str() + s.size() || v < 0 || v > 100000) return false;
    out = static_cast<int>(v);
    return true;
}

std::string trim(const std::string& s) {
    const auto b = s.find_first_not_of(" \t");
    if (b == std::string::npos) return "";
    return s.substr(b, s.find_last_not_of(" \t") - b + 1);
}

std::string joinCpus(const std::vector<int>& cpus) {
    std::string out;
    for (std::size_t i = 0; i < cpus.size(); ++i) out += (i ? "," : "") + std::to_string(cpus[i]);
    return out;
}

std::string limitText(rlim_t v) { return v == RLIM_INFINITY ? "unlimited" : std::to_string(v); }

// "VmLck:   123456 kB" -> "123456 kB", empty when absent.
std::string procStatus(const char* key) {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line))
        if (line.rfind(key, 0) == 0) return trim(line.substr(std::strlen(key)));
    return "";
}

}  // namespace

bool parseCpuList(const std::string& text, std::vector<int>& cpus) {
    cpus.clear();
    std::stringstream ss(text);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        tok = trim(tok);
        const auto dash = tok.find('-');
        int a = 0, b = 0;
        if (dash == std::string::npos) {
            if (!parseInt(tok, a)) return false;
            b = a;
        } else if (!parseInt(trim(tok.substr(0, dash)), a) || !parseInt(trim(tok.substr(dash + 1)), b) || a > b) {
            return false;
        }
        for (int c = a; c <= b; ++c) cpus.push_back(c);
    }
    return !cpus.empty();
}

RealtimeStatus pinToCpus(const std::vector<int>& cpus) {
    if (cpus.empty()) return {true, "CPU affinity: not set (all CPUs)"};
    const long n_cpu = sysconf(_SC_NPROCESSORS_CONF);
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cpus) {
        if (c < 0 || c >= CPU_SETSIZE || c >= n_cpu)
            return {false, "CPU affinity: CPU " + std::to_string(c) + " does not exist (this machine has " +
                               std::to_string(n_cpu) + " CPUs: 0-" + std::to_string(n_cpu - 1) + ")"};
        CPU_SET(c, &set);
    }
    const int r = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    if (r != 0) return {false, std::string("CPU affinity: failed (") + std::strerror(r) + ")"};
    return {true, "CPU affinity: pinned to CPUs " + joinCpus(cpus)};
}

RealtimeStatus setRealtimePriority(int priority) {
    sched_param sp{};
    sp.sched_priority = priority;
    const int r = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
    if (r == 0) return {true, "SCHED_FIFO priority " + std::to_string(priority) + " on the processing thread"};
    rlimit rl{};
    getrlimit(RLIMIT_RTPRIO, &rl);
    return {false, "SCHED_FIFO priority " + std::to_string(priority) + ": not permitted (" + std::strerror(r) +
                       ", RLIMIT_RTPRIO=" + limitText(rl.rlim_cur) +
                       "); still running at normal priority. Grant it with "
                       "'sudo setcap cap_sys_nice,cap_ipc_lock=ep <this binary>' or an "
                       "'<user> - rtprio 90' line in /etc/security/limits.conf (then log in again)"};
}

RealtimeStatus setOtherThreadsPolicy(int policy, int priority) {
    const long self = syscall(SYS_gettid);
    DIR* dir = opendir("/proc/self/task");
    if (!dir) return {false, "thread policy: cannot list /proc/self/task"};
    int changed = 0, failed = 0, first_err = 0;
    while (const dirent* e = readdir(dir)) {
        if (e->d_name[0] == '.') continue;
        const long tid = std::strtol(e->d_name, nullptr, 10);
        if (tid <= 0 || tid == self) continue;
        sched_param sp{};
        sp.sched_priority = priority;
        if (sched_setscheduler(static_cast<pid_t>(tid), policy, &sp) == 0) {
            ++changed;
        } else {
            if (!first_err) first_err = errno;
            ++failed;
        }
    }
    closedir(dir);
    const std::string what = policy == SCHED_FIFO ? "SCHED_FIFO priority " + std::to_string(priority)
                                                  : "policy " + std::to_string(policy);
    if (failed == 0)
        return {true, what + " on " + std::to_string(changed) + " worker thread(s) (OpenCV/TBB pool)"};
    return {false, what + " on worker threads: " + std::to_string(failed) + " failed (" +
                       std::strerror(first_err) + "), " + std::to_string(changed) + " changed"};
}

RealtimeStatus lockMemory() {
    if (mlockall(MCL_CURRENT) == 0)
        return {true, "memory locked: VmLck " + procStatus("VmLck:") + ", VmRSS " + procStatus("VmRSS:")};
    const int err = errno;
    rlimit rl{};
    getrlimit(RLIMIT_MEMLOCK, &rl);
    return {false, std::string("memory lock: failed (") + std::strerror(err) + ", RLIMIT_MEMLOCK=" +
                       limitText(rl.rlim_cur) + " bytes); grant it with cap_ipc_lock (see setcap above) "
                       "or a higher 'memlock' limit"};
}

}  // namespace autoaim
