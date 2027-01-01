// Contains code from WinMac by sahib453 and the WinMac contributors, https://github.com/sahib453/WinMac
//
// Which step of a lost submission the GPU stood still in. All Apple families, Metal 4 command path.
//
// The trail (mtl4-queue-recovery.h) names the last programs of a submission that hung, not where in it the time went. So
// for a minute after a GPU error every encoder gets a time mark ahead of it and one behind it (the counter heaps of
// HAYT_METAL_GPU_TIMES), and submissions that are lost meanwhile say in the log which encoders the GPU came out of and
// which took longest. A run without an error has no marks and is what it was. A mark waits for the work ahead of it, so
// that minute is slower (by how much is not measured), and after STEP_MARKS_SAID reports there are no marks any more.
// Adapted from earlier GPL-3.0-or-later projects (see NOTICE).

enum { STEP_MARKS_SAID = 10, STEP_MARKS_LONGEST = 4 };
#define STEP_MARKS_NS 60000000000ull        // how long after an error
struct step_marks_watch { _Atomic uint64_t errors, until; };

// At `now` ns there have been `errors` errors: whether the next submission gets marks.
static int step_marks_due(struct step_marks_watch *w, uint64_t errors, uint64_t now)
{
    if (!errors) return 0;
    if (atomic_exchange_explicit(&w->errors, errors, memory_order_relaxed) != errors)
        atomic_store_explicit(&w->until, now + STEP_MARKS_NS, memory_order_relaxed);
    return now < atomic_load_explicit(&w->until, memory_order_relaxed);
}

struct step_marks {
    int ended;                              // the steps with a mark behind them
    int first;                              // the first one without; -1: all have one
    int longest[STEP_MARKS_LONGEST];        // the steps that took longest, the longest first; -1: no more
    double ms[STEP_MARKS_LONGEST];
};

static int step_mark_there(uint64_t t) { return t && t != ~0ull; }

// `t`: two marks for each of `n` steps. A step that hangs is broken off, and what follows it passes in no time: so the
// longest one is as telling as the first without an end.
static void step_marks_read(struct step_marks *m, const uint64_t *t, int n, double ns_per_tick)
{
    *m = (struct step_marks){ .first = -1 };
    for (int k = 0; k < STEP_MARKS_LONGEST; k++) m->longest[k] = -1;
    for (int i = 0; i < n; i++) {
        const uint64_t a = t[2 * i], b = t[2 * i + 1];
        if (!step_mark_there(b)) {
            if (m->first < 0) m->first = i;
            continue;
        }
        m->ended++;
        if (!step_mark_there(a) || b <= a) continue;
        const double ms = (double)(b - a) * ns_per_tick / 1e6;
        int k = STEP_MARKS_LONGEST;
        while (k && (m->longest[k - 1] < 0 || m->ms[k - 1] < ms)) k--;
        if (k == STEP_MARKS_LONGEST) continue;
        for (int j = STEP_MARKS_LONGEST - 1; j > k; j--) {
            m->longest[j] = m->longest[j - 1];
            m->ms[j] = m->ms[j - 1];
        }
        m->longest[k] = i;
        m->ms[k] = ms;
    }
}

#ifndef STEP_MARKS_TEST
static _Atomic int step_marks_said;
static int step_marks_on(void)
{
    static struct step_marks_watch watch;
    const u64 errors = atomic_load_explicit(&mtl4_fault_logged, memory_order_relaxed);
    return errors && atomic_load_explicit(&step_marks_said, memory_order_relaxed) < STEP_MARKS_SAID
        && step_marks_due(&watch, errors, now_ns());
}

static void step_marks_line(const char *what, int i, const struct gt_rec *r, double ms)
{
    fprintf(stderr, "hayt_metal:   %s step %d: %s %ux%u, %u calls, %u programs, first %#llx last %#llx, groups %ux%ux%u, %.2f ms\n",
            what, i, r->kind == 0 ? "compute" : "render", r->w, r->h, r->calls, r->pipes,
            (unsigned long long)r->pipe, (unsigned long long)r->last_pipe, r->gx, r->gy, r->gz, ms);
}

// Submission or part `serial` ended with `err`, and `heap` holds the marks of its `n` steps.
static void step_marks_say(id heap, const struct gt_rec *rec, int n, const char *where, u64 serial, NSError *err) API_AVAILABLE(macos(26.0))
{
    // 5: it was given up for the error of another one.
    if (!heap || !rec || n <= 0 || mtl4_iogpu_err_code(err, 0) == 5) return;
    if (atomic_fetch_add(&step_marks_said, 1) >= STEP_MARKS_SAID) return;
    NSData *data = [(id<MTL4CounterHeap>)heap resolveCounterRange:NSMakeRange(0, (NSUInteger)(2 * n))];
    const uint64_t freq = [device queryTimestampFrequency];
    if (!data || data.length < (NSUInteger)(16 * n) || !freq) {
        fprintf(stderr, "hayt_metal: steps of the lost %s %llu: no marks\n", where, serial);
        return;
    }
    struct step_marks m;
    step_marks_read(&m, (const uint64_t *)data.bytes, n, 1e9 / (double)freq);
    fprintf(stderr, "hayt_metal: steps of the lost %s %llu: the GPU came out of %d of %d\n", where, serial, m.ended, n);
    if (m.first >= 0) step_marks_line("no end of", m.first, &rec[m.first], 0.0);
    for (int k = 0; k < STEP_MARKS_LONGEST && m.longest[k] >= 0; k++)
        step_marks_line("long", m.longest[k], &rec[m.longest[k]], m.ms[k]);
}
#endif
