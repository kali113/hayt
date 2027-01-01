/* What a lifted image built as a dylib of its own (beside the runtime, which is built with -DRT_MULTI) defines:
 * its own IMG and the unit record the runtime registers it by (rt_image_add). Not used by a single-image build,
 * where rt_host.c is compiled in with the lifted code. */
#include "rt.h"
u8 *IMG;
const RtUnit rt_unit = { &IMG, rt_table, &rt_table_n };
/* rt.h leaves out the paths for a chip without FEAT_AFP under RT_HOST_AFP, so this image must not run on one: its NaN
 * and min/max results would be wrong without any sign of it. rt_host.c checks the same for the runtime; an image built
 * on another Mac can still meet a runtime built here. */
#ifdef RT_HOST_AFP
#include <sys/sysctl.h>
__attribute__((constructor)) static void rt_unit_needs_afp(void) {
  int value = 0;
  size_t size = sizeof value;
  if (sysctlbyname("hw.optional.arm.FEAT_AFP", &value, &size, 0, 0) != 0 || value != 1) {
    fputs("this translated code was compiled for a chip with FEAT_AFP, which this one does not have: translate again here\n", stderr);
    abort();
  }
}
#endif
