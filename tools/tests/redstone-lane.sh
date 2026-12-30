#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# bridge/metal/redstone-lane.h without a graphics chip, Core ML or a Mac: which pictures of AMD Redstone go over the Neural Engine, that the graphics chip is let go in time whatever
# happens, that only a picture that came in time counts, and when the graphics chip has them again.
set -eu
here="$(cd "$(dirname "$0")/../../bridge/metal" && pwd)"
work="$(mktemp -d)"
trap 'rm -r "$work"' EXIT
cat > "$work/lane.cpp" <<'C'
#include "redstone-lane.h"
#include <algorithm>
#include <chrono>
#include <thread>
#include <vector>
using namespace rslane;
static int bad, checked;
static void is(bool yes, const std::string &what) { checked++; if (!yes) { bad++; printf("not so: %s\n", what.c_str()); } }
static bool has(const std::string &line, const char *part) { return line.find(part) != std::string::npos; }

// Hands without a chip. The clock only moves when something takes time.
struct Fake {
    Job &job;
    double t = 100, act = 0.0005, net[2] = { 0.003, 0.002 }, until = 1e9;       // until: when the picture's own clock lets the chip go
    int lost_at = -1, refuses = -1, asked = 0;
    bool counts = false;
    std::vector<int> gone = {};
    std::vector<double> at = {};
    double since = 0;
    void pass(double s) { const double to = t + s; if (to >= until && t < until) { t = until; expires(job, *this); } t = to; }
    double now() const { return t; }
    void busy(double s) { since = s; }
    bool reached(int a) { asked++; if (a == lost_at) { job.lost = true; return false; } if (a) pass(act); return job.is == Open; }
    bool calculates(int n, std::string &why) { pass(net[n]); if (n == refuses) { why = "no"; return false; } return true; }
    void made() { is(gone.empty() || gone.back() < 2, "the picture counts before the chip goes on"); counts = true; }
    void go(int a) { gone.push_back(a); at.push_back(t); }
    int last() const { return gone.empty() ? 0 : *std::max_element(gone.begin(), gone.end()); }
};

int main()
{
    std::string line;
    {   // One that is in time, and what goes wrong with others
        Lane lane(0.010); Job job; Fake h{ job };
        is(lane.takes(100, 0, line) && line.empty(), "the first one goes this way");
        leads(lane, job, h, line);
        is(job.is == Made && h.counts && h.gone == std::vector<int>{ 1, 2 }, "a picture in time: act 1, then act 2");
    }
    for (double first : { 0.003, 0.050 }) {
        Lane lane(0.010); Job job; Fake h{ job };
        lane.takes(100, 0, line);
        h.net[0] = first; h.net[1] = 0.050; h.until = 100 + lane.deadline();
        leads(lane, job, h, line);
        is(job.is == Left && !h.counts && h.last() == 2, "a late one does not count, and the chip goes on");
        double let = 1e9; for (size_t i = 0; i < h.gone.size(); i++) if (h.gone[i] == 2) let = std::min(let, h.at[i]);
        is(std::fabs(let - h.until) < 1e-9, "and it goes on at the deadline, not when the network is back");
    }
    for (int lost : { 0, 1 }) {
        Lane lane(0.010);
        for (int i = 0; i < 100; i++) {
            Job job; Fake h{ job }; h.lost_at = lost;
            is(lane.takes(100 + i * 0.03, 0, line), "lost pictures say nothing about the Neural Engine");
            leads(lane, job, h, line);
            is(!h.counts && h.last() == 2, "nothing waits for a lost one");
        }
    }
    for (int n : { 0, 1 }) {
        Lane lane(0.010); Job job; Fake h{ job }; h.refuses = n;
        lane.takes(100, 0, line);
        leads(lane, job, h, line);
        is(job.is == Left && !h.counts && h.last() == 2 && has(line, "for good: the Neural Engine says: no"), "a refusal: " + line);
        is(!lane.takes(5000, 0, line), "is for good");
    }
    {   // Three on the way, and no more
        Lane lane(0.010);
        is(lane.takes(100, 0, line) && lane.takes(100, 0, line) && lane.takes(100, 0, line) && !lane.takes(100, 0, line), "at most three on their way");
        lane.forgets();
        is(lane.takes(100, 0, line), "one that did not go this way makes room");
    }
    {   // It does not come back
        Lane lane(0.010);
        is(lane.takes(100, 99.5, line) && !lane.takes(100.6, 99.5, line) && has(line, "does not come back") && !lane.takes(1000, 0, line) && line.empty(), "a Neural Engine that hangs is given up for good, and that is said once");
    }
    {   // Late again and again: breaks that get longer, and it is tried again
        Lane lane(0.004); double t = 100, breaks[8] = {}; int n = 0; bool off = false; double began = 0; int in_break = 0;
        for (; t < 2000 && n < 8; t += 0.033) {
            if (!lane.takes(t, 0, line)) { in_break++; continue; }
            if (off) { is(has(line, "tries the Neural Engine again"), "it is said that it is tried again"); breaks[n++] = t - began; off = false; }
            Job job; job.turns(Left);
            lane.ends(t, job, 0, nullptr, line);
            if (!line.empty()) { is(has(line, "were late"), line); off = true; began = t; }
        }
        for (int i = 0; i < 8; i++) is(std::fabs(breaks[i] - std::min(5.0 * (1 << i), 300.0)) < 0.05, "break " + std::to_string(i) + " is " + std::to_string(breaks[i]));
        is(in_break > 100, "the chip has the pictures meanwhile");
    }
    {   // In time, but slower than the graphics chip would be: no gain, so it goes back
        Lane lane(0.004); double t = 100; int n = 0; bool back = false;
        for (; n < 200 && !back; n++, t += 0.033) { Job job; lane.takes(t, 0, line); job.turns(Made); lane.ends(t, job, 0.006, nullptr, line); back = has(line, "both networks take 6.0 ms"); }
        is(back && n == 60 && !lane.takes(t, 0, line), "slower than the graphics chip after " + std::to_string(n));
    }
    {   // Faster: it stays, one late picture now and then does no harm, and the log hears of it
        Lane lane(0.010); double t = 100; int lines = 0;
        for (int i = 0; i < 10000; i++, t += 0.033) {
            Job job; is(lane.takes(t, 0, line) && line.empty(), "it stays");
            job.turns(i % 40 ? Made : Left); lane.ends(t, job, 0.005, nullptr, line);
            if (!line.empty()) { lines++; is(has(line, "AMD Redstone over the Neural Engine ("), line); }
        }
        is(lines == 6, "a line after 10 s and then every minute: " + std::to_string(lines));
    }
    is(Lane(0.003).deadline() == 0.006 && Lane(0.1).deadline() == CAP, "never longer than the cap");
    {   // The real thing: a clock on a thread of its own against the one that leads, many times. Exactly one of them decides.
        struct Real { Job &job; std::atomic<bool> counts{ false }; std::atomic<int> let{ 0 }; double wait; std::atomic<bool> wrong{ false };
            double now() const { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
            void busy(double) { } bool reached(int) { return job.is == Open; }
            bool calculates(int, std::string &) { std::this_thread::sleep_for(std::chrono::duration<double>(wait)); return true; }
            void made() { if (let >= 2) wrong = true; counts = true; }
            void go(int act) { int was = let; while (was < act && !let.compare_exchange_weak(was, act)) { } if (act == 2 && counts != (job.is == Made)) wrong = true; } };
        int made = 0, left = 0;
        for (int i = 0; i < 400; i++) {
            Lane lane(0.010); Job job; Real h{ job, { false }, { 0 }, 100e-6, { false } };
            std::string said; lane.takes(h.now(), 0, said);
            std::thread clock([&] { std::this_thread::sleep_for(std::chrono::microseconds(200 + i)); expires(job, h); });
            leads(lane, job, h, said);
            clock.join();
            is(!h.wrong && h.let == 2 && h.counts == (job.is == Made), "the two threads agree");
            job.is == Made ? made++ : left++;
        }
        printf("  %d made, %d left out by the clock\n", made, left);
    }
    if (bad) printf("redstone-lane: %d of %d wrong\n", bad, checked);
    else printf("redstone-lane: ok (%d checks)\n", checked);
    return bad != 0;
}
C
cxx="$(command -v clang++ || command -v c++)"
build() { "$cxx" -std=c++17 -O1 -g -Wall -Wextra -Werror "$@" -pthread -I"$here" "$work/lane.cpp" -o "$work/lane"; }
# The thread sanitizer where this compiler has it (macOS does)
build -fsanitize=thread 2> /dev/null || build
"$work/lane"
