#pragma once

// phone-llm: hooks for streaming MoE experts from flash (native/estore in phone-llm).
// With hooks set, build_moe_ffn runs the expert matmuls on pool tensors supplied by the
// hooks, indexed by slots that the residency op returns, and the loader marks tensors the
// hooks name as lazy so they are never read. Without hooks, nothing changes.

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

    struct llama_moe_hooks {
        void * user;

        // Tensor that replaces the model's expert tensor `exps` of layer il for projection
        // "gate", "up" or "down" (same type and ne[0], ne[1]; ne[2] is the number of slots).
        // NULL: use `exps` unchanged.
        struct ggml_tensor * (*pool)(void * user, int il, const char * proj, const struct ggml_tensor * exps);

        // ids to index the pools with: maps the router's expert ids [n_expert_used, n_tokens]
        // (I32) to pool slots, fetching missing experts. cur is the FFN input.
        struct ggml_tensor * (*residency)(void * user, struct ggml_context * ctx, struct ggml_tensor * ids,
                                          struct ggml_tensor * cur, int il);

        // true: the loader must never read this tensor (it is served from the pools)
        bool (*lazy)(void * user, const char * tensor_name);
    };

    // Process-wide; set before loading the model. NULL clears.
    LLAMA_API void llama_set_moe_hooks(const struct llama_moe_hooks * hooks);

    // The hooks in effect, or NULL.
    LLAMA_API const struct llama_moe_hooks * llama_get_moe_hooks(void);

#ifdef __cplusplus
}
#endif
