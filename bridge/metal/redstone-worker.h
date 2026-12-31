// SPDX-License-Identifier: GPL-3.0-or-later
// Out-of-process arm64 ANE worker for AMD Redstone using strictly public macOS IPC:
//   - mach_ports_register / mach_ports_lookup + mach_msg for IOSurface Mach port handoff
//   - IOSurfaceCreateMachPort / IOSurfaceLookupFromMachPort (zero-copy)
//   - unlinked 4 KB mmap(MAP_SHARED) command page + socketpair(AF_UNIX, SOCK_STREAM) wakeup/EOF
// Parent process never links or loads CoreML.framework; killing the worker reclaims 100% of
// its Core ML / E5RT / ANE memory immediately.
#pragma once
#include <IOSurface/IOSurface.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_init.h>
#include <mutex>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

namespace rsworker {

enum Cmd : uint32_t {
    CMD_NONE = 0,
    CMD_OPEN = 1,
    CMD_RUN_FIRST = 2,
    CMD_RUN_SECOND = 3,
    CMD_CLOSE = 4,
    CMD_PING = 5,
    CMD_HANG_TEST = 6,
};

enum { SURFACES = 4, CALL_TIMEOUT_MS = 250, OPEN_TIMEOUT_MS = 30000 };

struct ShmPage {
    std::atomic<uint32_t> seq;
    std::atomic<uint32_t> ack;
    uint32_t cmd;
    uint32_t width;
    uint32_t height;
    uint32_t untested;
    uint32_t status;
    uint32_t surface_w[SURFACES];
    uint32_t surface_h[SURFACES];
    uint32_t worker_mb_x10;
    char folder[512];
    char why[400];
};
static_assert(sizeof(ShmPage) <= 4096, "command page fits in one 4 KB page");

struct SurfaceMsg {
    mach_msg_header_t hdr;
    mach_msg_body_t body;
    mach_msg_port_descriptor_t desc[SURFACES];
};
struct SurfaceRecvMsg {
    SurfaceMsg msg;
    mach_msg_trailer_t trailer;
};

inline double phys_footprint_mb()
{
    task_vm_info_data_t info = {};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
        return 0.0;
    return double(info.phys_footprint) / 1e6;
}

inline bool write_byte(int fd, uint8_t b)
{
    for (;;) {
        ssize_t n = write(fd, &b, 1);
        if (n == 1) return true;
        if (n < 0 && errno == EINTR) continue;
        return false;
    }
}

inline bool read_byte_timeout(int fd, int timeout_ms, uint8_t &out)
{
    pollfd pfd = { fd, POLLIN, 0 };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        auto left = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) return false;
        int rc = poll(&pfd, 1, int(left));
        if (rc < 0 && errno == EINTR) continue;
        if (rc <= 0 || !(pfd.revents & POLLIN)) return false;
        ssize_t n = read(fd, &out, 1);
        if (n == 1) return true;
        if (n < 0 && errno == EINTR) continue;
        return false;
    }
}

// ---- Host-side proxy (no CoreML linkage) ----
class Client {
public:
    Client() = default;
    Client(const Client &) = delete;
    Client &operator=(const Client &) = delete;
    ~Client() { close_worker(); }

    bool open(const char *worker_bin, const char *folder, unsigned w, unsigned h, bool untested, std::string &why,
              bool synthetic_mode = false)
    {
#ifndef __arm64__
        (void)worker_bin; (void)folder; (void)w; (void)h; (void)untested; (void)synthetic_mode;
        why = "out-of-process ANE worker requires arm64";
        return false;
#else
        if (pid > 0) { why = "worker is already open"; return false; }
        if (!worker_bin || !worker_bin[0]) { why = "missing worker binary path"; return false; }

        static std::mutex spawn_lock;
        std::lock_guard<std::mutex> guard(spawn_lock);

        kern_return_t kr = mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &recv_port);
        if (kr != KERN_SUCCESS) { why = "mach_port_allocate failed"; return false; }
        kr = mach_port_insert_right(mach_task_self(), recv_port, recv_port, MACH_MSG_TYPE_MAKE_SEND);
        if (kr != KERN_SUCCESS) { cleanup_ipc(); why = "mach_port_insert_right failed"; return false; }
        mach_port_t reg[1] = { recv_port };
        kr = mach_ports_register(mach_task_self(), reg, 1);
        if (kr != KERN_SUCCESS) { cleanup_ipc(); why = "mach_ports_register failed"; return false; }

        int sv[2] = { -1, -1 };
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) { cleanup_ipc(); why = "socketpair failed"; return false; }
        sock_fd = sv[0];
        fcntl(sv[0], F_SETFD, FD_CLOEXEC);
        fcntl(sv[1], F_SETFD, 0);

        char tmpl[] = "/tmp/rs-ane-XXXXXX";
        shm_fd = mkstemp(tmpl);
        if (shm_fd < 0) { close(sv[1]); cleanup_ipc(); why = "mkstemp failed"; return false; }
        unlink(tmpl);
        if (ftruncate(shm_fd, 4096) != 0) { close(sv[1]); cleanup_ipc(); why = "ftruncate failed"; return false; }
        fcntl(shm_fd, F_SETFD, 0);
        shm = static_cast<ShmPage *>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0));
        if (shm == MAP_FAILED) { shm = nullptr; close(sv[1]); cleanup_ipc(); why = "mmap failed"; return false; }
        memset(static_cast<void *>(shm), 0, 4096);
        shm->seq.store(0, std::memory_order_relaxed);
        shm->ack.store(0, std::memory_order_relaxed);

        char fd0[16], fd1[16];
        snprintf(fd0, sizeof fd0, "%d", sv[1]);
        snprintf(fd1, sizeof fd1, "%d", shm_fd);
        char *child_argv[] = {
            const_cast<char *>(worker_bin),
            const_cast<char *>(synthetic_mode ? "--worker-synthetic" : "--worker"),
            fd0, fd1, nullptr
        };
        int rc = posix_spawn(&pid, worker_bin, nullptr, nullptr, child_argv, environ);
        close(sv[1]);
        if (rc != 0) { pid = -1; cleanup_ipc(); why = "posix_spawn worker failed"; return false; }

        shm->cmd = CMD_OPEN;
        shm->width = w;
        shm->height = h;
        shm->untested = untested ? 1u : 0u;
        snprintf(shm->folder, sizeof shm->folder, "%s", folder ? folder : "");
        if (!send_and_wait(OPEN_TIMEOUT_MS, why)) {
            kill_worker();
            return false;
        }
        if (!shm->status) {
            why = shm->why[0] ? shm->why : "worker refused open";
            kill_worker();
            return false;
        }
        SurfaceRecvMsg rmsg = {};
        kr = mach_msg(&rmsg.msg.hdr, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, sizeof(rmsg), recv_port, 5000, MACH_PORT_NULL);
        if (kr != KERN_SUCCESS || rmsg.msg.body.msgh_descriptor_count != SURFACES) {
            why = "failed to receive IOSurface Mach ports from worker";
            kill_worker();
            return false;
        }
        for (int i = 0; i < SURFACES; i++) {
            surfaces[i] = IOSurfaceLookupFromMachPort(rmsg.msg.desc[i].name);
            mach_port_deallocate(mach_task_self(), rmsg.msg.desc[i].name);
            sw[i] = shm->surface_w[i];
            sh[i] = shm->surface_h[i];
            if (!surfaces[i]) {
                why = "IOSurfaceLookupFromMachPort failed";
                kill_worker();
                return false;
            }
        }
        open_ok = true;
        return true;
#endif
    }

    explicit operator bool() const { return open_ok && pid > 0; }
    pid_t worker_pid() const { return pid; }
    double last_worker_mb() const { return shm ? double(shm->worker_mb_x10) / 10.0 : 0.0; }

    IOSurfaceRef surface(int which, unsigned &w, unsigned &h) const
    {
        if (which < 0 || which >= SURFACES) { w = h = 0; return nullptr; }
        w = sw[which];
        h = sh[which];
        return surfaces[which];
    }

    bool first(std::string &why, int timeout_ms = CALL_TIMEOUT_MS) { return run_cmd(CMD_RUN_FIRST, timeout_ms, why); }
    bool second(std::string &why, int timeout_ms = CALL_TIMEOUT_MS) { return run_cmd(CMD_RUN_SECOND, timeout_ms, why); }
    bool ping(std::string &why, int timeout_ms = CALL_TIMEOUT_MS) { return run_cmd(CMD_PING, timeout_ms, why); }
    bool trigger_hang_test(std::string &why, int timeout_ms = CALL_TIMEOUT_MS) { return run_cmd(CMD_HANG_TEST, timeout_ms, why); }

    void close_worker()
    {
        if (pid > 0 && shm && sock_fd >= 0) {
            shm->cmd = CMD_CLOSE;
            uint32_t s = shm->seq.load(std::memory_order_relaxed) + 1;
            shm->seq.store(s, std::memory_order_release);
            write_byte(sock_fd, 1);
            uint8_t dummy = 0;
            read_byte_timeout(sock_fd, 150, dummy);
        }
        kill_worker();
    }

    void kill_worker()
    {
        open_ok = false;
        for (int i = 0; i < SURFACES; i++) {
            if (surfaces[i]) { CFRelease(surfaces[i]); surfaces[i] = nullptr; }
            sw[i] = sh[i] = 0;
        }
        if (pid > 0) {
            int st = 0;
            if (waitpid(pid, &st, WNOHANG) == 0) {
                kill(pid, SIGKILL);
                waitpid(pid, &st, 0);
            }
            pid = -1;
        }
        cleanup_ipc();
    }

private:
    bool run_cmd(uint32_t cmd, int timeout_ms, std::string &why)
    {
        if (!*this) { why = "worker is not running"; return false; }
        shm->cmd = cmd;
        if (!send_and_wait(timeout_ms, why)) {
            kill_worker();
            return false;
        }
        if (!shm->status) {
            why = shm->why[0] ? shm->why : "worker error";
            return false;
        }
        return true;
    }

    bool send_and_wait(int timeout_ms, std::string &why)
    {
        const uint32_t s = shm->seq.load(std::memory_order_relaxed) + 1;
        shm->status = 0;
        shm->why[0] = '\0';
        shm->seq.store(s, std::memory_order_release);
        if (!write_byte(sock_fd, 1)) { why = "worker socket closed"; return false; }
        uint8_t ack_b = 0;
        if (!read_byte_timeout(sock_fd, timeout_ms, ack_b)) { why = "worker timed out or died"; return false; }
        if (shm->ack.load(std::memory_order_acquire) != s) { why = "worker ack mismatch"; return false; }
        return true;
    }

    void cleanup_ipc()
    {
        if (shm) { munmap(shm, 4096); shm = nullptr; }
        if (shm_fd >= 0) { close(shm_fd); shm_fd = -1; }
        if (sock_fd >= 0) { close(sock_fd); sock_fd = -1; }
        if (recv_port != MACH_PORT_NULL) {
            mach_port_mod_refs(mach_task_self(), recv_port, MACH_PORT_RIGHT_RECEIVE, -1);
            mach_port_deallocate(mach_task_self(), recv_port);
            recv_port = MACH_PORT_NULL;
        }
    }

    pid_t pid = -1;
    int sock_fd = -1;
    int shm_fd = -1;
    mach_port_t recv_port = MACH_PORT_NULL;
    ShmPage *shm = nullptr;
    IOSurfaceRef surfaces[SURFACES] = {};
    unsigned sw[SURFACES] = {}, sh[SURFACES] = {};
    bool open_ok = false;
};

} // namespace rsworker

#ifdef REDSTONE_WORKER
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include "redstone-neural.h"

static bool send_surface_ports(mach_port_t parent_port, IOSurfaceRef surfs[rsworker::SURFACES])
{
    rsworker::SurfaceMsg msg = {};
    msg.hdr.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, 0) | MACH_MSGH_BITS_COMPLEX;
    msg.hdr.msgh_size = sizeof(msg);
    msg.hdr.msgh_remote_port = parent_port;
    msg.hdr.msgh_id = 0x5253414E;
    msg.body.msgh_descriptor_count = rsworker::SURFACES;
    for (int i = 0; i < rsworker::SURFACES; i++) {
        mach_port_t sp = IOSurfaceCreateMachPort(surfs[i]);
        if (sp == MACH_PORT_NULL) return false;
        msg.desc[i].name = sp;
        msg.desc[i].disposition = MACH_MSG_TYPE_MOVE_SEND;
        msg.desc[i].type = MACH_MSG_PORT_DESCRIPTOR;
    }
    return mach_msg(&msg.hdr, MACH_SEND_MSG, sizeof(msg), 0, MACH_PORT_NULL, MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL) == KERN_SUCCESS;
}

int main(int argc, char **argv)
{
    using namespace rsworker;
    if (argc != 4 || (strcmp(argv[1], "--worker") && strcmp(argv[1], "--worker-synthetic"))) {
        fprintf(stderr, "usage: %s --worker|--worker-synthetic SOCK_FD SHM_FD\n", argv[0]);
        return 2;
    }
    const bool synthetic = !strcmp(argv[1], "--worker-synthetic");
    const int sock_fd = atoi(argv[2]);
    const int shm_fd = atoi(argv[3]);

    mach_port_array_t ports = nullptr;
    mach_msg_type_number_t count = 0;
    if (mach_ports_lookup(mach_task_self(), &ports, &count) != KERN_SUCCESS || count < 1 || ports[0] == MACH_PORT_NULL) {
        fprintf(stderr, "redstone-ane-worker: mach_ports_lookup failed\n");
        return 3;
    }
    mach_port_t parent_port = ports[0];
    auto *shm = static_cast<ShmPage *>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0));
    if (shm == MAP_FAILED) return 4;

    std::unique_ptr<rsneural::Networks> nets;
    IOSurfaceRef synth[SURFACES] = {};

    for (;;) {
        uint8_t wake = 0;
        ssize_t rn = read(sock_fd, &wake, 1);
        if (rn <= 0) break; // parent closed socket -> exit cleanly
        const uint32_t s = shm->seq.load(std::memory_order_acquire);
        shm->status = 0;
        shm->why[0] = '\0';
        std::string err;

        if (shm->cmd == CMD_OPEN) {
            if (synthetic) {
                bool ok = true;
                for (int i = 0; i < SURFACES && ok; i++) {
                    NSDictionary *props = @{
                        (id)kIOSurfaceWidth: @64,
                        (id)kIOSurfaceHeight: @64,
                        (id)kIOSurfaceBytesPerElement: @2,
                        (id)kIOSurfacePixelFormat: @(kCVPixelFormatType_OneComponent16Half),
                    };
                    synth[i] = IOSurfaceCreate((__bridge CFDictionaryRef)props);
                    shm->surface_w[i] = 64;
                    shm->surface_h[i] = 64;
                    if (!synth[i]) ok = false;
                }
                if (ok && send_surface_ports(parent_port, synth)) shm->status = 1;
                else snprintf(shm->why, sizeof shm->why, "synthetic surface creation or handoff failed");
            } else {
                @autoreleasepool {
                    nets = std::make_unique<rsneural::Networks>();
                    NSString *folder = @(shm->folder);
                    if ((shm->untested || rsneural::proven(folder, err)) && nets->open(folder, shm->width, shm->height, err)) {
                        IOSurfaceRef out_surfs[SURFACES] = {
                            nets->in(rsneural::Look).surface(),
                            nets->way().surface(),
                            nets->in(rsneural::Blend).surface(),
                            nets->out(rsneural::Blend).surface(),
                        };
                        const rsneural::Field *fs[SURFACES] = {
                            &nets->in(rsneural::Look), &nets->way(), &nets->in(rsneural::Blend), &nets->out(rsneural::Blend)
                        };
                        for (int i = 0; i < SURFACES; i++) {
                            shm->surface_w[i] = fs[i]->shape.width;
                            shm->surface_h[i] = fs[i]->shape.channels * fs[i]->shape.height;
                        }
                        if (send_surface_ports(parent_port, out_surfs)) shm->status = 1;
                        else snprintf(shm->why, sizeof shm->why, "surface Mach port handoff failed");
                    } else {
                        nets.reset();
                        snprintf(shm->why, sizeof shm->why, "%s", err.c_str());
                    }
                }
            }
            shm->worker_mb_x10 = uint32_t(phys_footprint_mb() * 10.0);
        } else if (shm->cmd == CMD_RUN_FIRST) {
            if (synthetic) {
                IOSurfaceLock(synth[0], kIOSurfaceLockReadOnly, nullptr);
                IOSurfaceLock(synth[1], 0, nullptr);
                ((uint16_t *)IOSurfaceGetBaseAddress(synth[1]))[0] = ((const uint16_t *)IOSurfaceGetBaseAddress(synth[0]))[0] ^ 0x1234;
                IOSurfaceUnlock(synth[1], 0, nullptr);
                IOSurfaceUnlock(synth[0], kIOSurfaceLockReadOnly, nullptr);
                shm->status = 1;
            } else if (nets && nets->first(err)) {
                shm->status = 1;
            } else {
                snprintf(shm->why, sizeof shm->why, "%s", err.empty() ? "not open" : err.c_str());
            }
            shm->worker_mb_x10 = uint32_t(phys_footprint_mb() * 10.0);
        } else if (shm->cmd == CMD_RUN_SECOND) {
            if (synthetic) {
                shm->status = 1;
            } else if (nets && nets->second(err)) {
                shm->status = 1;
            } else {
                snprintf(shm->why, sizeof shm->why, "%s", err.empty() ? "not open" : err.c_str());
            }
            shm->worker_mb_x10 = uint32_t(phys_footprint_mb() * 10.0);
        } else if (shm->cmd == CMD_PING) {
            shm->status = 1;
            shm->worker_mb_x10 = uint32_t(phys_footprint_mb() * 10.0);
        } else if (shm->cmd == CMD_HANG_TEST) {
            sleep(5);
            shm->status = 1;
        } else if (shm->cmd == CMD_CLOSE) {
            shm->status = 1;
            shm->ack.store(s, std::memory_order_release);
            write_byte(sock_fd, 1);
            break;
        }
        shm->ack.store(s, std::memory_order_release);
        if (!write_byte(sock_fd, 1)) break;
    }

    for (int i = 0; i < SURFACES; i++) if (synth[i]) CFRelease(synth[i]);
    return 0;
}
#endif
