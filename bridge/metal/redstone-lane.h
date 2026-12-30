// SPDX-License-Identifier: GPL-3.0-or-later
// When a made picture of AMD Redstone goes over the Neural Engine, until when it may still come from there, and when the graphics chip has it again. Nothing in here knows Metal or Core ML:
// redstone-glue.h has the hands, and tools/tests/redstone-lane.sh has others, so this part is tested without a Mac. C++17.
// The rules for lateness are adapted from earlier GPL-3.0-or-later projects (see NOTICE).
//
// All three acts of the graphics chip are in one command buffer, with a shared event between them. The chip waits there for the numbers, and with it the title's next work on that queue. So:
//   - it is only worth while where both networks take less time on the Neural Engine than on the graphics chip. Setup measured that on this Mac (`budget`), and the lane looks whether it stays so;
//   - nobody waits forever: `deadline` after the first act the chip is let go, whatever the Neural Engine does, and shows the title's own picture in place of the made one.
#pragma once
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>

namespace rslane {

// What becomes of a picture: still open, made, or left out. Whoever changes it from Open decides.
enum { Open, Made, Left };
struct Job {
    std::atomic<int> is{ Open };
    std::atomic<bool> lost{ false };                 // the graphics chip lost it: that says nothing about the Neural Engine
    bool turns(int to) { int from = Open; return is.compare_exchange_strong(from, to); }
};

enum { MOST = 3 };                                   // pictures on their way at once: the processor is ahead of the graphics chip
constexpr double HANGS = 1.0;                        // s: a Neural Engine that is not back by then does not come back
constexpr double CAP = 0.025;                        // s that the graphics chip waits for a picture at the most

class Lane {
public:
    explicit Lane(double budget_) : budget(budget_) { }
    // Behind the first act, both networks and the short act between them have that long.
    double deadline() const { return std::fmin(2 * budget, CAP); }

    // Whether the next picture goes this way. busy: since when the Neural Engine has been calculating (0: it is not). line: what the log is told, or nothing
    bool takes(double now, double busy, std::string &line)
    {
        line.clear();
        const std::lock_guard<std::mutex> hold(lock);
        if (never) return false;
        if (busy > 0 && now - busy > HANGS) {
            never = true;
            line = "AMD Redstone computes on the graphics chip again, for good: the Neural Engine does not come back";
            return false;
        }
        if (now < again) return false;
        if (again > 0) {
            again = 0;
            fresh(now);
            line = "AMD Redstone tries the Neural Engine again";
        }
        if (on_way >= MOST) return false;
        if (!since) since = now;
        if (!sum.since) sum.since = now;
        on_way++;
        return true;
    }

    // takes() said yes and then the picture did not go this way after all.
    void forgets()
    {
        const std::lock_guard<std::mutex> hold(lock);
        on_way--;
    }
    // One that went this way is over. took: from the end of the first act until the numbers of the second network were there (s), for one that was made. broken: what the Neural Engine said, or nullptr
    void ends(double now, const Job &job, double took, const char *broken, std::string &line)
    {
        line.clear();
        const std::lock_guard<std::mutex> hold(lock);
        on_way--;
        if (never) return;
        if (broken) {
            never = true;
            line = std::string("AMD Redstone computes on the graphics chip again, for good: the Neural Engine says: ") + (broken[0] ? broken : "nothing");
            return;
        }
        if (job.lost || again > 0) return;           // those behind the one that began the break say nothing new
        const bool late = job.is != Made;
        sum.n++;
        sum.late += late;
        if (!late) { sum.took += took; usual += (seen_made++ ? 0.05 : 1) * (std::fmin(took, CAP) - usual); }
        if (++seen > LEARNS) {
            looks = (looks << 1 | uint64_t(late)) & ((uint64_t(1) << LOOKS) - 1);
            row = late ? row + 1 : 0;
        }
        int many = 0;
        for (uint64_t x = looks; x; x &= x - 1) many++;
        char text[300];
        if (row >= ROW || many > MANY) {
            rest(now);
            snprintf(text, sizeof text, "AMD Redstone computes on the graphics chip again, for %.0f s: with the Neural Engine %d of the last %d pictures were late (more than %.1f ms)", rests, many, LOOKS, deadline() * 1e3);
            line = text;
        } else if (seen_made >= SETTLED && usual > budget) {
            const double was = usual;
            rest(now);
            snprintf(text, sizeof text, "AMD Redstone computes on the graphics chip again, for %.0f s: both networks take %.1f ms on the Neural Engine in this title, and %.1f on the graphics chip", rests, was * 1e3, budget * 1e3);
            line = text;
        } else if (now - sum.since >= (told ? 60 : 10)) {
            const int made = sum.n - sum.late;
            snprintf(text, sizeof text, "AMD Redstone over the Neural Engine (%.0f s): %d pictures, %d late, both networks %.2f ms (the graphics chip takes %.2f for them)", now - sum.since, sum.n, sum.late,
                     made ? sum.took / made * 1e3 : 0.0, budget * 1e3);
            line = text;
            told = true;
            sum = {};
            sum.since = now;
        }
    }

private:
    enum { LEARNS = 8, LOOKS = 60, ROW = 3, MANY = 6, SETTLED = 60 };
    const double budget;                             // s: what both networks take on the graphics chip, by Setup's test
    std::mutex lock;                                 // for all below
    bool never = false, told = false;
    int on_way = 0, row = 0;
    unsigned seen = 0, seen_made = 0;
    uint64_t looks = 0;                              // which of the last ones were late
    double usual = 0, since = 0, again = 0, rests = 0;      // what a picture takes lately; since when it goes this way; when to try again (0: it is not off); how long the last break was
    struct { double since = 0, took = 0; int n = 0, late = 0; } sum;

    void fresh(double now) { seen = seen_made = 0; looks = 0; row = 0; usual = 0; since = now; sum = {}; sum.since = now; }
    // A break is short unless the one before was only a little while ago. Where it is always late or slow, it is tried less and less often.
    void rest(double now)
    {
        if (now - since > std::fmin(10 * rests, 600)) rests = 0;
        rests = std::fmin(rests > 0 ? 2 * rests : 5, 300);
        again = now + rests;
    }
};

// Leads one picture through, on a thread that does nothing else. Hands:
//   double now(); void busy(double since);          // for Lane::takes. 0: no longer
//   bool reached(int act);                          // waits until the graphics chip is through with act 0 or 1. false: the picture is over, or the chip lost it
//   bool calculates(int network, std::string &why);
//   void made();                                    // the third act's picture counts: called ahead of the last go()
//   void go(int act);                               // the graphics chip may begin with act 1 or 2. Never waits, and what was let go stays so
template <class Hands> void leads(Lane &lane, Job &job, Hands &hands, std::string &line)
{
    std::string why;
    const char *broken = nullptr;
    double from = 0;
    if (hands.reached(0)) {
        from = hands.now();
        for (int network = 0; network < 2 && job.is == Open; network++) {
            if (network && !hands.reached(1)) break;
            hands.busy(hands.now());
            const bool well = hands.calculates(network, why);
            hands.busy(0);
            if (!well) { broken = why.c_str(); break; }
            if (!network) hands.go(1);
            else if (job.turns(Made)) { hands.made(); hands.go(2); }
        }
    }
    const double now = hands.now();
    if (job.turns(Left)) hands.go(2);                // whatever went wrong: the chip does not wait
    lane.ends(now, job, now - from, broken, line);
}
// By a clock that nothing of the above can hold up
template <class Hands> void expires(Job &job, Hands &hands) { if (job.turns(Left)) hands.go(2); }

} // namespace rslane
