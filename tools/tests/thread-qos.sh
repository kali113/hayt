#!/bin/sh
# Verifies set_thread_qos in bridge/metal/bridge-resources.h on live Darwin/XNU:
# 1) Tiered pthread QoS ladder (USER_INITIATED -> UI rel=-6 -> UI rel=-3 -> UI rel=0)
#    preserves QOS_CLASS_USER_INTERACTIVE without clearing QoS TSD (imp stays 0).
# 2) No-demotion guard prevents lowering a thread already at higher pthread QoS.
# 3) Explicit Mach precedence guard refuses to strip QOS_CLASS_USER_INTERACTIVE for imp < 17.
# 4) Explicit Mach precedence on a DEFAULT-QoS thread sets imp monotonically without demotion.
# 5) Negative Mach precedence is preserved when a positive precedence is requested.
set -eu
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$ROOT/bridge/metal/bridge-resources.h"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/thread-qos-test.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

python3 - "$SRC" "$TMP/qos_extract.h" <<'PYEOF'
import sys

src = open(sys.argv[1], "r", encoding="utf-8").read()
start = src.index("struct thread_qos_args {")
end = src.index("\n// 22: Metal acceleration structures", start)
body = src[start:end]

with open(sys.argv[2], "w", encoding="utf-8") as out:
    out.write("#include <stdint.h>\n")
    out.write("#include <stdio.h>\n")
    out.write("#include <stdlib.h>\n")
    out.write("#include <string.h>\n")
    out.write("#include <pthread.h>\n")
    out.write("#include <pthread/qos.h>\n")
    out.write("#include <mach/mach.h>\n")
    out.write("#include <mach/mach_time.h>\n")
    out.write("#include <mach/thread_policy.h>\n")
    out.write("typedef uint64_t u64;\n")
    out.write("typedef int32_t NTSTATUS;\n\n")
    out.write(body + "\n")
PYEOF

cat > "$TMP/test_qos.c" <<'CEOF'
#include "qos_extract.h"

static void check(int cond, const char *msg)
{
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        exit(1);
    }
}

static void inspect_self(qos_class_t *qc, int *rel, int *imp)
{
    *qc = QOS_CLASS_UNSPECIFIED;
    *rel = 0;
    pthread_get_qos_class_np(pthread_self(), qc, rel);
    thread_precedence_policy_data_t prec = {0};
    mach_msg_type_number_t cnt = THREAD_PRECEDENCE_POLICY_COUNT;
    boolean_t gd = FALSE;
    kern_return_t kr = thread_policy_get(
        pthread_mach_thread_np(pthread_self()),
        THREAD_PRECEDENCE_POLICY,
        (thread_policy_t)&prec,
        &cnt,
        &gd
    );
    check(kr == KERN_SUCCESS, "thread_policy_get succeeded");
    *imp = prec.importance;
}

static void *test_tiered_qos_ladder(void *arg)
{
    (void)arg;
    qos_class_t qc; int rel, imp;
    check(pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0) == 0, "start at USER_INITIATED");

    struct thread_qos_args a = {0};
    a.qos_class = QOS_CLASS_USER_INTERACTIVE;
    a.relative = (u64)(int64_t)-6;
    check(set_thread_qos(&a) == 0 && a.ok == 1, "record tier UI rel=-6 ok");
    inspect_self(&qc, &rel, &imp);
    check(qc == QOS_CLASS_USER_INTERACTIVE && rel == -6 && imp == 0, "record tier preserves UI QoS rel=-6 and imp=0");

    memset(&a, 0, sizeof(a));
    a.qos_class = QOS_CLASS_USER_INTERACTIVE;
    a.relative = (u64)(int64_t)-3;
    check(set_thread_qos(&a) == 0 && a.ok == 1, "execute tier UI rel=-3 ok");
    inspect_self(&qc, &rel, &imp);
    check(qc == QOS_CLASS_USER_INTERACTIVE && rel == -3 && imp == 0, "execute tier preserves UI QoS rel=-3 and imp=0");

    memset(&a, 0, sizeof(a));
    a.qos_class = QOS_CLASS_USER_INTERACTIVE;
    a.relative = 0;
    check(set_thread_qos(&a) == 0 && a.ok == 1, "submit tier UI rel=0 ok");
    inspect_self(&qc, &rel, &imp);
    check(qc == QOS_CLASS_USER_INTERACTIVE && rel == 0 && imp == 0, "submit tier preserves UI QoS rel=0 and imp=0");

    // No-demotion guard: calling UI rel=-6 on a UI rel=0 thread must not demote it.
    memset(&a, 0, sizeof(a));
    a.qos_class = QOS_CLASS_USER_INTERACTIVE;
    a.relative = (u64)(int64_t)-6;
    check(set_thread_qos(&a) == 0 && a.ok == 1, "no-demotion call succeeds");
    inspect_self(&qc, &rel, &imp);
    check(qc == QOS_CLASS_USER_INTERACTIVE && rel == 0 && imp == 0, "UI rel=0 was not demoted to rel=-6");
    return NULL;
}

static void *test_explicit_prec_preserves_ui(void *arg)
{
    (void)arg;
    qos_class_t qc; int rel, imp;
    check(pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) == 0, "start at USER_INTERACTIVE");

    struct thread_qos_args a = {0};
    a.qos_class = 0;
    a.relative = (u64)(int64_t)14;
    check(set_thread_qos(&a) == 0 && a.ok == 1, "explicit prec=14 on UI thread returns ok");
    inspect_self(&qc, &rel, &imp);
    check(qc == QOS_CLASS_USER_INTERACTIVE && rel == 0 && imp == 0,
          "explicit prec=14 must NOT strip USER_INTERACTIVE QoS TSD");
    return NULL;
}

static void *test_explicit_prec_on_default_and_negative(void *arg)
{
    (void)arg;
    qos_class_t qc; int rel, imp;
    check(pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, 0) == 0, "start at DEFAULT");

    struct thread_qos_args a = {0};
    a.qos_class = 0;
    a.relative = (u64)(int64_t)20;
    check(set_thread_qos(&a) == 0 && a.ok == 1, "explicit prec=20 ok");
    inspect_self(&qc, &rel, &imp);
    check(imp == 20, "explicit prec=20 applied");

    // Subsequent lower prec=14 must not demote.
    memset(&a, 0, sizeof(a));
    a.qos_class = 0;
    a.relative = (u64)(int64_t)14;
    check(set_thread_qos(&a) == 0 && a.ok == 1, "lower prec=14 no-op ok");
    inspect_self(&qc, &rel, &imp);
    check(imp == 20, "prec=20 was not demoted to 14");

    // Lower fallback QoS (rel=-6 -> fallback 14) must not clobber explicit imp=20.
    memset(&a, 0, sizeof(a));
    a.qos_class = QOS_CLASS_USER_INTERACTIVE;
    a.relative = (u64)(int64_t)-6;
    check(set_thread_qos(&a) == 0 && a.ok == 1, "lower fallback QoS keeps higher explicit imp=20");
    inspect_self(&qc, &rel, &imp);
    check(imp == 20, "explicit imp=20 preserved over fallback 14");
    return NULL;
}

static void *test_negative_prec_preserved(void *arg)
{
    (void)arg;
    qos_class_t qc; int rel, imp;
    thread_precedence_policy_data_t p = { .importance = -15 };
    check(thread_policy_set(pthread_mach_thread_np(pthread_self()),
                            THREAD_PRECEDENCE_POLICY,
                            (thread_policy_t)&p,
                            THREAD_PRECEDENCE_POLICY_COUNT) == KERN_SUCCESS,
          "set negative prec=-15");

    struct thread_qos_args a = {0};
    a.qos_class = 0;
    a.relative = (u64)(int64_t)14;
    check(set_thread_qos(&a) == 0 && a.ok == 1, "prec=14 on negative thread returns ok");
    inspect_self(&qc, &rel, &imp);
    check(imp == -15, "negative precedence -15 was preserved");
    return NULL;
}

int main(void)
{
    // Verify fallback mapping helper directly.
    check(hayt_qos_fallback_importance(QOS_CLASS_USER_INTERACTIVE, -6) == 14, "fallback -6 -> 14");
    check(hayt_qos_fallback_importance(QOS_CLASS_USER_INTERACTIVE, -3) == 20, "fallback -3 -> 20");
    check(hayt_qos_fallback_importance(QOS_CLASS_USER_INTERACTIVE, 0) == 31, "fallback 0 -> 31");

    void *(*tests[])(void *) = {
        test_tiered_qos_ladder,
        test_explicit_prec_preserves_ui,
        test_explicit_prec_on_default_and_negative,
        test_negative_prec_preserved,
    };
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
        pthread_t t;
        check(pthread_create(&t, NULL, tests[i], NULL) == 0, "pthread_create");
        check(pthread_join(t, NULL) == 0, "pthread_join");
    }
    printf("thread-qos.sh: ok (tiered pthread QoS ladder, no-demotion, UI TSD guard, Mach fallback)\n");
    return 0;
}
CEOF

clang -Wall -Wextra -Werror -I"$TMP" "$TMP/test_qos.c" -lpthread -o "$TMP/test_qos"
"$TMP/test_qos"
