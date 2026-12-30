#pragma once

// Zero-Copy AF_UNIX Shared-Memory Payload Transport (memfd_create + F_ADD_SEALS + SCM_RIGHTS)
//
// Large HTTP bodies (images, multi-image batches, audio/video frames, 100K-1M token prompts,
// up to 512 MiB) are received by sybila_gateway directly into a kernel memfd, sealed immutable
// (F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_SEAL), and passed by 4-byte file
// descriptor over AF_UNIX via SCM_RIGHTS. sybila_server mmaps the exact same physical pages
// read-only (0 userspace copies, 0 extra RAM, 0 SIGBUS risk from truncation).

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>

#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#ifndef MSG_CMSG_CLOEXEC
#define MSG_CMSG_CLOEXEC 0
#endif
#ifndef MFD_CLOEXEC
#define MFD_CLOEXEC 0x0001U
#endif
#ifndef MFD_ALLOW_SEALING
#define MFD_ALLOW_SEALING 0x0002U
#endif
#ifndef F_ADD_SEALS
#define F_ADD_SEALS 1033
#endif
#ifndef F_GET_SEALS
#define F_GET_SEALS 1034
#endif
#ifndef F_SEAL_SEAL
#define F_SEAL_SEAL 0x0001
#endif
#ifndef F_SEAL_SHRINK
#define F_SEAL_SHRINK 0x0002
#endif
#ifndef F_SEAL_GROW
#define F_SEAL_GROW 0x0004
#endif
#ifndef F_SEAL_WRITE
#define F_SEAL_WRITE 0x0008
#endif

namespace sybila::ipc {

inline int create_memfd_raw(const char* name, unsigned int flags) noexcept {
#if defined(__linux__)
    return static_cast<int>(::syscall(SYS_memfd_create, name, flags));
#else
    (void)name;
    (void)flags;
    errno = ENOSYS;
    return -1;
#endif
}

class ShmBuffer {
public:
    ShmBuffer() = default;
    ~ShmBuffer() { reset(); }

    ShmBuffer(const ShmBuffer&) = delete;
    ShmBuffer& operator=(const ShmBuffer&) = delete;

    ShmBuffer(ShmBuffer&& o) noexcept
        : fd_(o.fd_), map_(o.map_), size_(o.size_), writable_(o.writable_), sealed_(o.sealed_)
    {
        o.fd_ = -1;
        o.map_ = nullptr;
        o.size_ = 0;
        o.writable_ = false;
        o.sealed_ = false;
    }

    ShmBuffer& operator=(ShmBuffer&& o) noexcept {
        if (this != &o) {
            reset();
            fd_       = o.fd_;
            map_      = o.map_;
            size_     = o.size_;
            writable_ = o.writable_;
            sealed_   = o.sealed_;
            o.fd_       = -1;
            o.map_      = nullptr;
            o.size_     = 0;
            o.writable_ = false;
            o.sealed_   = false;
        }
        return *this;
    }

    void reset() noexcept {
        if (map_ && size_ > 0) {
            (void)::munmap(map_, size_);
        }
        if (fd_ >= 0) {
            (void)::close(fd_);
        }
        fd_       = -1;
        map_      = nullptr;
        size_     = 0;
        writable_ = false;
        sealed_   = false;
    }

    // Allocate a writable anonymous memfd of `size` bytes and mmap it PROT_READ|PROT_WRITE.
    bool create_writable(size_t size, const char* name = "sybila_body") noexcept {
        reset();
        if (size == 0 || size > static_cast<size_t>(std::numeric_limits<off_t>::max())) return false;
        int fd = create_memfd_raw(name, MFD_CLOEXEC | MFD_ALLOW_SEALING);
        if (fd < 0) return false;
        if (::ftruncate(fd, static_cast<off_t>(size)) != 0) {
            ::close(fd);
            return false;
        }
        void* p = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd);
            return false;
        }
        fd_       = fd;
        map_      = p;
        size_     = size;
        writable_ = true;
        sealed_   = false;
        return true;
    }

    // Unmap writable view -> seal immutable (SHRINK|GROW|WRITE|SEAL) -> remap read-only!
    // Note: Linux requires no writable MAP_SHARED mapping to exist before F_SEAL_WRITE.
    bool seal_readonly() noexcept {
        if (fd_ < 0 || size_ == 0) return false;
        if (sealed_ && !writable_ && map_ != nullptr) return true;

        if (map_) {
            (void)::munmap(map_, size_);
            map_ = nullptr;
            writable_ = false;
        }
        const int seals = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_SEAL;
        if (::fcntl(fd_, F_ADD_SEALS, seals) != 0) {
            reset();
            return false;
        }
        void* ro = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
        if (ro == MAP_FAILED) {
            reset();
            return false;
        }
        map_    = ro;
        sealed_ = true;
        return true;
    }

    // Adopt an fd received via SCM_RIGHTS: validate regular file, size, and F_SEAL_SHRINK
    // (guarantees zero SIGBUS risk), then mmap PROT_READ. Always takes ownership of `fd`.
    bool adopt_readonly_fd(int fd, size_t expected_size, size_t max_bytes, std::string* err = nullptr) {
        reset();
        if (fd < 0) {
            if (err) *err = "Missing SCM_RIGHTS body fd";
            return false;
        }
        if (expected_size == 0 || expected_size > max_bytes) {
            ::close(fd);
            if (err) *err = "SCM_RIGHTS body size out of range";
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
            ::close(fd);
            if (err) *err = "SCM_RIGHTS body fd is not a regular memfd";
            return false;
        }
        if (st.st_size < 0 || static_cast<size_t>(st.st_size) < expected_size) {
            ::close(fd);
            if (err) *err = "SCM_RIGHTS body fd smaller than declared size";
            return false;
        }
        const int req_seals = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE | F_SEAL_SEAL;
        const int seals = ::fcntl(fd, F_GET_SEALS);
        if (seals < 0 || (seals & req_seals) != req_seals) {
            ::close(fd);
            if (err) *err = "SCM_RIGHTS body fd missing immutable seals (SHRINK|GROW|WRITE|SEAL)";
            return false;
        }
        void* ro = ::mmap(nullptr, expected_size, PROT_READ, MAP_SHARED, fd, 0);
        if (ro == MAP_FAILED) {
            ::close(fd);
            if (err) *err = "mmap(PROT_READ) failed for SCM_RIGHTS body fd";
            return false;
        }
        fd_       = fd;
        map_      = ro;
        size_     = expected_size;
        writable_ = false;
        sealed_   = true;
        return true;
    }

    bool valid() const noexcept { return fd_ >= 0 && map_ != nullptr && size_ > 0; }
    bool is_sealed() const noexcept { return sealed_; }
    int fd() const noexcept { return fd_; }
    size_t size() const noexcept { return size_; }
    char* mutable_data() noexcept { return writable_ ? static_cast<char*>(map_) : nullptr; }
    const char* data() const noexcept { return static_cast<const char*>(map_); }
    std::string_view view() const noexcept {
        return valid() ? std::string_view(static_cast<const char*>(map_), size_) : std::string_view{};
    }

private:
    int    fd_       = -1;
    void*  map_      = nullptr;
    size_t size_     = 0;
    bool   writable_ = false;
    bool   sealed_   = false;
};

// Send `data[0..len)` over an AF_UNIX socket, attaching `pass_fd` via SCM_RIGHTS on the
// first transmitted byte. Handles EINTR / EAGAIN / partial writes cleanly.
inline bool send_all_with_fd(
    int sock_fd,
    const char* data,
    size_t len,
    int pass_fd,
    const std::atomic<bool>* shutdown_flag = nullptr,
    int timeout_ms = 300000)
{
    if (len == 0 || pass_fd < 0) return false;

    union {
        char buf[CMSG_SPACE(sizeof(int))];
        struct cmsghdr align;
    } ctrl{};

    size_t sent = 0;
    bool fd_sent = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    while (sent < len) {
        if (shutdown_flag && shutdown_flag->load(std::memory_order_acquire)) return false;
        ssize_t n = 0;
        if (!fd_sent) {
            struct iovec iov{};
            iov.iov_base = const_cast<char*>(data + sent);
            iov.iov_len  = len - sent;

            struct msghdr msg{};
            msg.msg_iov        = &iov;
            msg.msg_iovlen     = 1;
            msg.msg_control    = ctrl.buf;
            msg.msg_controllen = sizeof(ctrl.buf);
            std::memset(ctrl.buf, 0, sizeof(ctrl.buf));

            struct cmsghdr* cm = CMSG_FIRSTHDR(&msg);
            cm->cmsg_level = SOL_SOCKET;
            cm->cmsg_type  = SCM_RIGHTS;
            cm->cmsg_len   = CMSG_LEN(sizeof(int));
            std::memcpy(CMSG_DATA(cm), &pass_fd, sizeof(int));

            n = ::sendmsg(sock_fd, &msg, MSG_NOSIGNAL);
            if (n > 0) fd_sent = true;
        } else {
            n = ::send(sock_fd, data + sent, len - sent, MSG_NOSIGNAL);
        }

        if (n > 0) {
            sent += static_cast<size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return false;
            const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            struct pollfd pfd{sock_fd, POLLOUT, 0};
            int pr = ::poll(&pfd, 1, static_cast<int>(std::min<int64_t>(500, std::max<int64_t>(1, rem_ms))));
            if (pr < 0 && errno != EINTR) return false;
            continue;
        }
        return false;
    }
    return fd_sent;
}

// Receive up to `max_bytes - buf.size()` bytes into `buf` via recvmsg(MSG_CMSG_CLOEXEC),
// capturing at most one SCM_RIGHTS fd into `out_fd` and immediately closing any extra fds.
inline bool recv_more_with_fd(
    int sock_fd,
    std::string& buf,
    size_t max_bytes,
    int& out_fd,
    const std::atomic<bool>* shutdown_flag = nullptr,
    int timeout_ms = 300000)
{
    if (buf.size() >= max_bytes) return false;
    char tmp[8192];
    const size_t to_read = std::min(sizeof(tmp), max_bytes - buf.size());
    union {
        char buf[CMSG_SPACE(sizeof(int) * 8)];
        struct cmsghdr align;
    } ctrl{};

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    while (true) {
        if (shutdown_flag && shutdown_flag->load(std::memory_order_acquire)) return false;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        struct pollfd pfd{sock_fd, POLLIN, 0};
        int pr = ::poll(&pfd, 1, static_cast<int>(std::min<int64_t>(500, std::max<int64_t>(1, rem_ms))));
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }

        struct iovec iov{};
        iov.iov_base = tmp;
        iov.iov_len  = to_read;
        struct msghdr msg{};
        msg.msg_iov        = &iov;
        msg.msg_iovlen     = 1;
        msg.msg_control    = ctrl.buf;
        msg.msg_controllen = sizeof(ctrl.buf);

        ssize_t n = ::recvmsg(sock_fd, &msg, MSG_CMSG_CLOEXEC);
        if (n > 0) {
            const bool ctrunc = (msg.msg_flags & MSG_CTRUNC) != 0;
            for (struct cmsghdr* cm = CMSG_FIRSTHDR(&msg); cm != nullptr; cm = CMSG_NXTHDR(&msg, cm)) {
                if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
                    const size_t data_len = (cm->cmsg_len >= CMSG_LEN(0))
                        ? static_cast<size_t>(cm->cmsg_len - CMSG_LEN(0))
                        : 0;
                    const size_t nfds = data_len / sizeof(int);
                    const unsigned char* base = CMSG_DATA(cm);
                    for (size_t k = 0; k < nfds; ++k) {
                        int rfd = -1;
                        std::memcpy(&rfd, base + k * sizeof(int), sizeof(int));
                        if (rfd >= 0) {
                            if (!ctrunc && out_fd < 0) out_fd = rfd;
                            else (void)::close(rfd); // never leak extra or truncated fds
                        }
                    }
                }
            }
            if (ctrunc) return false; // reject truncated ancillary control messages
            buf.append(tmp, static_cast<size_t>(n));
            return true;
        }
        if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        return false;
    }
}

} // namespace sybila::ipc
