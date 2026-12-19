#include "llama-moe-hooks.h"

static llama_moe_hooks g_moe_hooks;
static bool            g_moe_hooks_set = false;

void llama_set_moe_hooks(const llama_moe_hooks * hooks) {
    g_moe_hooks_set = hooks != nullptr;
    if (hooks) {
        g_moe_hooks = *hooks;
    }
}

const llama_moe_hooks * llama_get_moe_hooks(void) {
    return g_moe_hooks_set ? &g_moe_hooks : nullptr;
}
