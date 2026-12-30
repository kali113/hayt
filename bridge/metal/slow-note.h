// Contains parts of HybridMac by bobaknabe, https://github.com/TheHandsomeShr3k/HybridMac
//
// Some Macs keep the GPU at a quarter of its clock for the rest of a session once it had an error: in logs of two Macs of
// Apple family 9 (M3), 21 and 24 pictures a second became 7 and 8, and nothing on the screen said why. An M4 was as fast as
// before after some seconds. Nothing in here can turn the clock up again, macOS does that, but the next session is a fast
// one as far as anybody knows. So two lines stand over the picture for a while then. All Apple families: it says something
// only where it has happened. They are a layer of their own over the title's, so no command and no shader changes.
// Changed for Hayt from earlier GPL-3.0-or-later projects (see NOTICE).

// It has happened when five pictures in a row, 1.5 s of them together, took the GPU 100 ms or more each and three times as
// long as the middle of the 32 before them.
enum { SLOW_BEFORE = 32, SLOW_ENOUGH = 16, SLOW_ROW = 5 };
#define SLOW_MS 100.0
#define SLOW_TOGETHER_MS 1500.0
#define SLOW_SMALL_MS 10.0                          // less is a menu or a loading screen, and the way into the title no slowness
#define SLOW_AFTER_ERROR_NS 60000000000ull          // pictures that get slow so long after an error are slow because of it
struct slow_watch { float before[SLOW_BEFORE]; uint32_t n, row; double took; int open; };

// A picture took the GPU `ms`. 1: the pictures have just become slow.
static int slow_watch_picture(struct slow_watch *w, double ms)
{
    if (ms >= SLOW_MS && w->n >= SLOW_ENOUGH) {
        float a[SLOW_BEFORE];
        const uint32_t n = w->n < SLOW_BEFORE ? w->n : SLOW_BEFORE;
        for (uint32_t i = 0, k; i < n; i++) {
            for (k = i; k && a[k - 1] > w->before[i]; k--) a[k] = a[k - 1];
            a[k] = w->before[i];
        }
        if (ms >= 3.0 * a[n / 2]) {
            w->row++;
            w->took += ms;
            if (w->open || w->row < SLOW_ROW || w->took < SLOW_TOGETHER_MS) return 0;
            return w->open = 1;
        }
    }
    if (ms >= SLOW_SMALL_MS) w->before[w->n++ % SLOW_BEFORE] = (float)ms;
    w->row = 0;
    w->took = 0;
    w->open = 0;
    return 0;
}

#ifndef SLOW_NOTE_TEST
static CALayer *slow_note_box;                      // on the main thread
static void slow_note_show_main(void)
{
    if (!layer) return;
    const CGSize window = layer.bounds.size;
    if (window.width < 200 || window.height < 150) return;
    NSScreen *const screen = disp_window_for_layer_main().screen;
    const CGFloat letters = fmax(14, round(window.height / 46)), edge = round(letters * .8);
    NSMutableParagraphStyle *const middle = [NSMutableParagraphStyle new];
    middle.alignment = NSTextAlignmentCenter;
    NSAttributedString *const words = [[NSAttributedString alloc]
        initWithString:@"The GPU had an error, and macOS has kept it slow since then.\nSave, quit the game and start it again."
            attributes:@{ NSFontAttributeName : [NSFont systemFontOfSize:letters weight:NSFontWeightSemibold],
                          NSForegroundColorAttributeName : NSColor.whiteColor, NSParagraphStyleAttributeName : middle }];
    const CGRect need = [words boundingRectWithSize:CGSizeMake(fmin(window.width * .8, letters * 38), window.height / 2)
                                            options:NSStringDrawingUsesLineFragmentOrigin];
    const CGSize in = CGSizeMake(ceil(need.size.width) + 2, ceil(need.size.height) + 2);
    const CGSize box = CGSizeMake(in.width + 2 * edge, in.height + 2 * edge);
    // Below a MacBook's camera, in the middle.
    const CGFloat top = (screen ? screen.safeAreaInsets.top : 0) + edge;
    const CGFloat y = layer.contentsAreFlipped ? top : window.height - top - box.height;
    const CGFloat scale = screen ? screen.backingScaleFactor : 2;
    CATextLayer *const line = [CATextLayer layer];
    line.string = words;
    line.wrapped = YES;
    line.alignmentMode = kCAAlignmentCenter;
    line.contentsScale = scale;
    line.frame = CGRectMake(edge, edge, in.width, in.height);
    CALayer *const all = [CALayer layer];
    all.backgroundColor = [NSColor colorWithSRGBRed:0 green:0 blue:0 alpha:.8].CGColor;
    all.cornerRadius = edge;
    all.contentsScale = scale;
    all.zPosition = 1000;
    all.frame = CGRectMake(round((window.width - box.width) / 2), y, box.width, box.height);
    [all addSublayer:line];
    [CATransaction begin];
    [CATransaction setDisableActions:YES];
    [slow_note_box removeFromSuperlayer];
    [layer addSublayer:all];
    [CATransaction commit];
    slow_note_box = all;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 25 * (int64_t)NSEC_PER_SEC), dispatch_get_main_queue(), ^{
        if (slow_note_box != all) return;           // there are newer ones
        [CATransaction begin];
        [CATransaction setDisableActions:YES];
        [all removeFromSuperlayer];
        [CATransaction commit];
        slow_note_box = nil;
    });
}

// Once for every picture of the title's, from its present. What the GPU did since the last one counts for this one. It waits
// for nobody.
static void slow_note_present(void)
{
    static struct slow_watch watch;
    static u64 gpu_before, errors_before, error_at;
    if (!gpu_word || !error_word) return;
    const u64 gpu = atomic_load_explicit(gpu_word, memory_order_relaxed), errors = atomic_load_explicit(error_word, memory_order_relaxed);
    const int whole = gpu >= gpu_before;            // the other side begins at 0 again for its log now and then
    const double ms = whole ? (double)(gpu - gpu_before) / 1e6 : 0;
    gpu_before = gpu;
    if (errors != errors_before) { errors_before = errors; error_at = now_ns(); }
    if (!whole) return;
    if (!slow_watch_picture(&watch, ms) || !error_at || now_ns() - error_at > SLOW_AFTER_ERROR_NS) return;
    fprintf(stderr, "hayt_metal: %.0f s after a GPU error every picture takes the GPU three times as long or more (%.0f ms now): "
                    "macOS keeps it slow. The game has to be started again\n", (double)(now_ns() - error_at) / 1e9, ms);
    dispatch_async(dispatch_get_main_queue(), ^{ slow_note_show_main(); });
}
#endif
