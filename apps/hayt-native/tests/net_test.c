#include <stdint.h>
#include <stddef.h>

struct win_sa_in {
    uint16_t sin_family;
    uint16_t sin_port;
    uint32_t sin_addr;
    uint8_t sin_zero[8];
};

struct win_sa_in6 {
    uint16_t family;
    uint16_t port;
    uint32_t flow;
    uint8_t addr[16];
    uint32_t scope;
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

/* A title reaches loopback only, as on a console with no network cable. The addresses refused here are reserved
 * for documentation, multicast or broadcast; the harness also runs this with everything but loopback denied. */
#define UNREACH 10051
#define ADDRNOTAVAIL 10049
#define INVAL 10022
static struct win_sa_in v4(uint8_t a, uint8_t b, uint8_t c, uint8_t d, uint16_t port) {
    struct win_sa_in s = { 2, htons(port), (uint32_t)a | (uint32_t)b << 8 | (uint32_t)c << 16 | (uint32_t)d << 24, {0} };
    return s;
}

uint64_t _start(void) {
    uint8_t wsadata[512] = {0};
    CHECK(WSAStartup(0x0202, wsadata) == 0, 10);

    static const uint8_t away4[][4] = { {192, 0, 2, 1}, {224, 0, 0, 1}, {255, 255, 255, 255}, {0, 0, 0, 0} };
    for (int i = 0; i < 4; i++) {
        struct win_sa_in to = v4(away4[i][0], away4[i][1], away4[i][2], away4[i][3], 9);
        uint64_t tcp = socket(2, 1, 6), udp = socket(2, 2, 17);
        CHECK(connect(tcp, &to, sizeof to) == -1 && WSAGetLastError() == UNREACH, 20 + i);
        CHECK(sendto(udp, "x", 1, 0, &to, sizeof to) == -1 && WSAGetLastError() == UNREACH, 30 + i);
        CHECK(connect(udp, &to, sizeof to) == -1 && WSAGetLastError() == UNREACH, 40 + i);
        closesocket(tcp);
        closesocket(udp);
    }

    /* 2001:db8::1 and ::ffff:192.0.2.1 */
    struct win_sa_in6 far6 = { 23, htons(9), 0, {0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1}, 0 };
    struct win_sa_in6 mapped = { 23, htons(9), 0, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 192, 0, 2, 1}, 0 };
    uint64_t tcp6 = socket(23, 1, 6), udp6 = socket(23, 2, 17);
    CHECK(connect(tcp6, &far6, sizeof far6) == -1 && WSAGetLastError() == UNREACH, 50);
    CHECK(sendto(udp6, "x", 1, 0, &far6, sizeof far6) == -1 && WSAGetLastError() == UNREACH, 51);
    CHECK(sendto(udp6, "x", 1, 0, &mapped, sizeof mapped) == -1 && WSAGetLastError() == UNREACH, 52);
    closesocket(tcp6);
    closesocket(udp6);

    /* Listening needs a bind, and a bind to every interface is one to loopback. */
    uint64_t srv = socket(2, 1, 6);
    CHECK(listen(srv, 1) == -1 && WSAGetLastError() == INVAL, 60);
    struct win_sa_in any = v4(0, 0, 0, 0, 0), name;
    int32_t len = sizeof name;
    CHECK(bind(srv, &any, sizeof any) == 0 && getsockname(srv, &name, &len) == 0, 61);
    CHECK(name.sin_addr == 0x0100007f, 62);
    CHECK(listen(srv, 1) == 0, 63);
    uint64_t cli = socket(2, 1, 6);
    CHECK(connect(cli, &name, sizeof name) == 0, 64);
    closesocket(cli);
    closesocket(srv);

    uint64_t srv6 = socket(23, 1, 6);
    struct win_sa_in6 any6 = { 23, 0, 0, {0}, 0 }, name6;
    int32_t len6 = sizeof name6;
    CHECK(bind(srv6, &any6, sizeof any6) == 0 && getsockname(srv6, &name6, &len6) == 0, 65);
    CHECK(name6.addr[15] == 1 && name6.addr[0] == 0, 66);
    CHECK(bind(socket(2, 1, 6), &(struct win_sa_in){ 2, 0, 0x010200c0 /* 192.0.2.1 */, {0} }, 16) == -1
              && WSAGetLastError() == ADDRNOTAVAIL, 67);
    closesocket(srv6);

    /* UDP to loopback still goes out. */
    uint64_t in = socket(2, 2, 17), out = socket(2, 2, 17);
    struct win_sa_in here = v4(127, 0, 0, 1, 0);
    len = sizeof here;
    CHECK(bind(in, &here, sizeof here) == 0 && getsockname(in, &here, &len) == 0, 70);
    char buf[4];
    CHECK(sendto(out, "ok", 2, 0, &here, sizeof here) == 2, 71);
    CHECK(recvfrom(in, buf, 4, 0, &name, &len) == 2 && buf[0] == 'o', 72);
    return 0;
}
