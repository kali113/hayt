#include <stdint.h>
#include <stddef.h>

struct win_sa_in {
    uint16_t sin_family;
    uint16_t sin_port;
    uint32_t sin_addr;
    uint8_t sin_zero[8];
};

struct win_fd_set {
    uint32_t count, pad;
    uint64_t arr[64];
};

struct win_tv { int32_t sec, usec; };

__declspec(dllimport) int32_t WSAStartup(uint16_t, void *);
__declspec(dllimport) int32_t WSAGetLastError(void);
__declspec(dllimport) uint16_t htons(uint16_t);
__declspec(dllimport) uint32_t inet_addr(const char *);
__declspec(dllimport) int32_t gethostname(char *, int32_t);
__declspec(dllimport) void *gethostbyname(const char *);
__declspec(dllimport) uint64_t socket(int32_t, int32_t, int32_t);
__declspec(dllimport) int32_t bind(uint64_t, const void *, int32_t);
__declspec(dllimport) int32_t listen(uint64_t, int32_t);
__declspec(dllimport) uint64_t accept(uint64_t, void *, int32_t *);
__declspec(dllimport) int32_t connect(uint64_t, const void *, int32_t);
__declspec(dllimport) int32_t closesocket(uint64_t);
__declspec(dllimport) int32_t shutdown(uint64_t, int32_t);
__declspec(dllimport) int32_t send(uint64_t, const void *, int32_t, int32_t);
__declspec(dllimport) int32_t sendto(uint64_t, const void *, int32_t, int32_t, const void *, int32_t);
__declspec(dllimport) int32_t recv(uint64_t, void *, int32_t, int32_t);
__declspec(dllimport) int32_t recvfrom(uint64_t, void *, int32_t, int32_t, void *, int32_t *);
__declspec(dllimport) int32_t getsockname(uint64_t, void *, int32_t *);
__declspec(dllimport) int32_t getsockopt(uint64_t, int32_t, int32_t, void *, int32_t *);
__declspec(dllimport) int32_t setsockopt(uint64_t, int32_t, int32_t, const void *, int32_t);
__declspec(dllimport) int32_t ioctlsocket(uint64_t, uint32_t, uint32_t *);
__declspec(dllimport) int32_t select(int32_t, struct win_fd_set *, struct win_fd_set *, struct win_fd_set *, const struct win_tv *);
__declspec(dllimport) int32_t __WSAFDIsSet(uint64_t, const struct win_fd_set *);

#define CHECK(cond, code) do { if (!(cond)) return (code); } while (0)

uint64_t _start(void) {
    uint8_t wsadata[512] = {0};
    CHECK(WSAStartup(0x0202, wsadata) == 0, 10);
    char host[128] = {0};
    CHECK(gethostname(host, 128) == 0 && host[0] != 0, 11);
    CHECK(gethostbyname("offline.invalid") == NULL && WSAGetLastError() == 11001, 12);
    CHECK(htons(0x1234) == 0x3412, 13);
    uint32_t loop = inet_addr("127.0.0.1");
    CHECK(loop == 0x0100007fU, 14);

    /* Real UDP loopback roundtrip */
    uint64_t s1 = socket(2, 2, 0);
    uint64_t s2 = socket(2, 2, 0);
    CHECK(s1 != ~0ULL && s2 != ~0ULL, 20);
    struct win_sa_in addr = { 2, 0, loop, {0} };
    CHECK(bind(s1, &addr, sizeof(addr)) == 0, 21);
    int32_t alen = sizeof(addr);
    CHECK(getsockname(s1, &addr, &alen) == 0 && addr.sin_port != 0, 22);
    CHECK(sendto(s2, "PING", 4, 0, &addr, sizeof(addr)) == 4, 23);

    struct win_fd_set rset = { 1, 0, { s1 } };
    struct win_tv tv = { 1, 0 };
    CHECK(select(0, &rset, NULL, NULL, &tv) == 1 && __WSAFDIsSet(s1, &rset) == 1, 24);
    char buf[16] = {0};
    struct win_sa_in from = {0};
    int32_t flen = sizeof(from);
    CHECK(recvfrom(s1, buf, 16, 0, &from, &flen) == 4 && buf[0] == 'P' && buf[3] == 'G', 25);
    CHECK(closesocket(s1) == 0 && closesocket(s2) == 0, 26);

    /* Real TCP loopback roundtrip */
    uint64_t srv = socket(2, 1, 0);
    uint64_t cli = socket(2, 1, 0);
    int32_t one = 1, got = 0, glen = sizeof(got);
    CHECK(setsockopt(srv, 0xffff, 0x0004, &one, sizeof(one)) == 0, 30);
    CHECK(getsockopt(srv, 0xffff, 0x0004, &got, &glen) == 0, 31);
    struct win_sa_in ta = { 2, 0, loop, {0} };
    CHECK(bind(srv, &ta, sizeof(ta)) == 0 && listen(srv, 1) == 0, 32);
    alen = sizeof(ta);
    CHECK(getsockname(srv, &ta, &alen) == 0, 33);
    CHECK(connect(cli, &ta, sizeof(ta)) == 0, 34);
    uint64_t conn = accept(srv, &from, &flen);
    CHECK(conn != ~0ULL, 35);
    CHECK(send(cli, "OK", 2, 0) == 2 && recv(conn, buf, 16, 0) == 2 && buf[0] == 'O' && buf[1] == 'K', 36);
    uint32_t nb = 0;
    CHECK(ioctlsocket(cli, 0x8004667eU, &nb) == 0, 37);
    CHECK(shutdown(cli, 2) == 0, 38);
    CHECK(closesocket(conn) == 0 && closesocket(cli) == 0 && closesocket(srv) == 0, 39);
    return 0;
}
