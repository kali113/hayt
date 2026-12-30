// Part of Hayt's ARM64 Metal bridge (read-ahead.h); included by bridge-resources.h.
#pragma once
// 34: macOS does not read ahead in an open file any more. For a file read slowly in order it fetches up to some 200 MB at
// once; on a slow drive every other read waits seconds behind that. `F_RDAHEAD` marks the open file, which Wine's server,
// this process and every duplicate of the descriptor share, so it is set once and holds for all later reads.
//   `handle`: the Win32 handle; `name`: the file's own name (UTF-8), for a host without Wine's handles, where the open
//   read-only files of this process with that name are marked. `ok`: how many were marked.
// Adapted from earlier GPL-3.0-or-later projects (see NOTICE).
#include <strings.h>
#include <sys/param.h>
struct read_ahead_args { u64 handle, name, ok; };
static u64 read_ahead_off_by_name(const char *name)
{
    char path[MAXPATHLEN];
    u64 marked = 0;
    const int most = getdtablesize() < 4096 ? getdtablesize() : 4096;
    for (int fd = 0; fd < most; fd++) {
        const int flags = fcntl(fd, F_GETFL);
        if (flags < 0 || (flags & O_ACCMODE) != O_RDONLY || fcntl(fd, F_GETPATH, path) != 0) continue;
        const char *last = strrchr(path, '/');
        if (strcasecmp(last ? last + 1 : path, name) == 0 && fcntl(fd, F_RDAHEAD, 0) == 0) marked++;
    }
    return marked;
}
static NTSTATUS read_ahead_off(void *p)
{
    struct read_ahead_args *a = p;
    a->ok = 0;
    typedef NTSTATUS (*handle_to_fd)(void *, unsigned, int *, unsigned *);
    handle_to_fd to_fd = (handle_to_fd)dlsym(RTLD_DEFAULT, "wine_server_handle_to_fd");
    if (!to_fd) {
        if (a->name) a->ok = read_ahead_off_by_name((const char *)(uintptr_t)a->name);
        return 0;
    }
    int fd = -1; // a duplicate of Wine's, ours to close
    if (to_fd((void *)(uintptr_t)a->handle, 1 /* FILE_READ_DATA */, &fd, NULL) != 0 || fd < 0) return 0;
    a->ok = fcntl(fd, F_RDAHEAD, 0) == 0;
    close(fd);
    return 0;
}
