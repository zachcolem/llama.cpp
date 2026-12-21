#pragma once

#include "llama.h"

#include <vector>

struct llama_vocab;
struct llama_grammar;

// sampler chain

struct llama_sampler_chain {
    llama_sampler_chain_params params;

    // has .backend_init() been called?
    bool is_init = false;

    uint32_t n_nodes = 0;

    struct info {
        bool is_backend;

        llama_sampler * ptr;
    };

    std::vector<info> samplers;

    // pre-allocated buffer for llama_sampler_sample to avoid repeated allocations
    std::vector<llama_token_data> cur;

    // timing

    mutable int64_t t_sample_us;

    mutable int32_t n_sample;

    // with logits split across devices: index of the top-k sampler that runs once per device on the backend
    // and again on the host over the merged candidates, -1 otherwise (-2 requests it before .backend_init())
    int32_t i_parts = -1;
    int32_t n_parts_extra = 0; // candidates each device returns beyond k, one per token a host-side logit bias lowers
};

uint32_t llama_sampler_backend_n_nodes(const llama_sampler * sampler);
void llama_sampler_backend_begin(llama_sampler * sampler);

// call before .backend_init() of a chain when the logits are split across devices along the vocabulary
void llama_sampler_backend_parts(llama_sampler * sampler);
// after backend_init: whether the chain got its per-device top-k
bool llama_sampler_backend_parts_ok(const llama_sampler * sampler);

struct llama_sampler * llama_sampler_init_dry_testing(
        float   dry_multiplier,
        float   dry_base,
        int32_t dry_allowed_length,
        int32_t dry_penalty_last_n,
        const std::vector<std::vector<llama_token>> & seq_breakers);
