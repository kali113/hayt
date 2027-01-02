// Metal 3 presentation, all Apple families.
// An error completion still retires its resources. Only an explicit revocation
// is terminal. Do not infer device loss from a timeout or a discarded buffer.
#include "env-switch.h"
#include <stdatomic.h>

static int access_revoked(NSError *error)
{
    return error.code == MTLCommandBufferErrorAccessRevoked &&
           [error.domain isEqualToString:MTLCommandBufferErrorDomain];
}


static _Atomic int present_revoked;

static void note_present_error(NSError *error)
{
    if (!access_revoked(error)) return;
    if (!hayt_env_is_1("HAYT_METAL_REVOKE_GUARD")) return;
    fg_present_stop(YES);
    if (!atomic_exchange(&present_revoked, 1))
        fprintf(stderr, "hayt_metal: macOS revoked GPU access. Presentation stopped. "
                        "Audio and input may continue. Close the game and restart it.\n");
}
