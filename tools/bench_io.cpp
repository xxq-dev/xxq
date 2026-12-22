// P0 disk microbenchmark: O_DIRECT random reads with io_uring at configurable QD and block sizes.
// Usage: bench_io <path> <file_mb> <block_kb> <qd> <seconds> [create]
// If "create" is given (or file missing), allocate file with posix_fallocate.
#include <liburing.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <vector>
#include <random>
#include <algorithm>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s path file_mb block_kb qd seconds [create]\n", argv[0]); return 2; }
    const char* path = argv[1];
    long file_mb = atol(argv[2]);
    int block_kb = atoi(argv[3]);
    int qd = atoi(argv[4]);
    double secs = atof(argv[5]);
    bool create = (argc > 6 && strcmp(argv[6], "create") == 0);
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0 && create) {
        fd = open(path, O_RDWR | O_CREAT | O_DIRECT, 0644);
        if (fd < 0) { perror("open create"); return 1; }
        if (posix_fallocate(fd, 0, (off_t)file_mb << 20) != 0) { perror("fallocate"); return 1; }
        close(fd);
        fd = open(path, O_RDONLY | O_DIRECT);
    }
    if (fd < 0) { perror("open"); return 1; }
    struct stat st; fstat(fd, &st);
    size_t fsz = (size_t)st.st_size;
    size_t block = (size_t)block_kb << 10;
    size_t nblocks = fsz / block;
    if (nblocks == 0) { fprintf(stderr, "file too small\n"); return 1; }

    struct io_uring ring;
    if (io_uring_queue_init(qd, &ring, 0) < 0) { perror("io_uring_queue_init"); return 1; }
    std::vector<void*> bufs(qd);
    for (int i = 0; i < qd; ++i) {
        if (posix_memalign(&bufs[i], 4096, block) != 0) { fprintf(stderr, "alloc fail\n"); return 1; }
        memset(bufs[i], 0, block);
    }
    std::mt19937_64 rng(12345);
    std::vector<__u64> offs(qd);
    auto submit_one = [&](int slot) {
        offs[slot] = (rng() % nblocks) * (size_t)block;
        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        if (!sqe) return false;
        io_uring_prep_read(sqe, fd, bufs[slot], block, offs[slot]);
        sqe->user_data = slot;
        return true;
    };
    int inflight = 0;
    for (int i = 0; i < qd; ++i) if (submit_one(i)) inflight++;
    io_uring_submit(&ring);

    uint64_t ops = 0, bytes = 0;
    double t0 = now();
    while (now() - t0 < secs) {
        struct io_uring_cqe* cqe = nullptr;
        int r = io_uring_wait_cqe(&ring, &cqe);
        if (r < 0) { perror("wait_cqe"); break; }
        int slot = (int)cqe->user_data;
        if (cqe->res >= 0) { ops++; bytes += (uint64_t)cqe->res; }
        io_uring_cqe_seen(&ring, cqe);
        if (submit_one(slot)) { io_uring_submit(&ring); }
    }
    double dt = now() - t0;
    io_uring_queue_exit(&ring);
    for (void* p : bufs) free(p);
    close(fd);
    printf("io_direct block=%dKiB qd=%d time=%.2fs: %.0f IOPS, %.1f MB/s (read)\n",
           block_kb, qd, dt, ops / dt, (bytes / dt) / 1e6);
    return 0;
}
