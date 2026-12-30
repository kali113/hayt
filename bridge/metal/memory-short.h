// Contains parts of HybridMac by bobaknabe, https://github.com/TheHandsomeShr3k/HybridMac
//
// The log says when the Mac's memory does not do for all that is open, and that slows the title down: macOS then unpacks all
// the time what it has just compressed. On a Mac with 16 GB the same title ran at 11.8 or at 7.0 pictures a second for it,
// and whoever saw only that took the new version for a slower one. From 2,000 MB a second on it counts: in five hours of
// play with enough memory no second had that. All Apple families; it reads macOS's counters once a second, no more.
// Changed for Hayt from earlier GPL-3.0-or-later projects (see NOTICE).
#define SHORT_MB_A_SECOND 2000.0
enum { SHORT_SECONDS = 60, SHORT_PART = 20 };       // worth a line from so many seconds on, and one second of so many
struct memory_short { double seconds, all, say_at; };

// `mb` were unpacked in the last `seconds`. 1: it is time for a line, the next one comes when it is twice as long.
static int memory_short_look(struct memory_short *m, double mb, double seconds)
{
    if (!(seconds > 0) || seconds > 5) return 0;    // a pause, no play
    m->all += seconds;
    if (mb < SHORT_MB_A_SECOND * seconds) return 0;
    m->seconds += seconds;
    if (m->say_at == 0) m->say_at = SHORT_SECONDS;
    if (m->seconds < m->say_at || m->seconds * SHORT_PART < m->all) return 0;
    m->say_at = 2 * m->seconds;
    return 1;
}

#ifndef SLOW_NOTE_TEST
// Once for every picture of the title's, from its present, one thread at a time.
static void memory_short_present(void)
{
    static struct memory_short state;
    static u64 last;
    static uint64_t before;
    static double packed_first = -1, swapped_first;
    const u64 now = now_ns();
    if (now - last < 1000000000ull) return;
    vm_statistics64_data_t vm;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    static mach_port_t host;
    if (!host) host = mach_host_self();
    if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &n) != KERN_SUCCESS) { last = now; return; }
    const double page = (double)vm_kernel_page_size, seconds = (double)(now - last) / 1e9;
    const double mb = (double)(vm.decompressions - before) * page / 1048576.0;
    const int first = last == 0;
    last = now;
    before = vm.decompressions;
    if (first) {
        struct xsw_usage swap = {0};
        size_t size = sizeof(swap);
        sysctlbyname("vm.swapusage", &swap, &size, NULL, 0);
        packed_first = (double)vm.compressor_page_count * page / 1073741824.0;
        swapped_first = (double)swap.xsu_used / 1073741824.0;
        return;
    }
    if (!memory_short_look(&state, mb, seconds)) return;
    fprintf(stderr, "hayt_metal: this Mac's memory is too full for all that is open: macOS had to unpack memory all the time in %.0f of "
                    "%.0f s, which slows the title down. At its first picture %.1f GB were compressed and %.1f GB on the disk. "
                    "Quit other apps, the browser first\n", state.seconds, state.all, packed_first, swapped_first);
}
#endif
