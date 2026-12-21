#ifndef EXPERT_POOL_GLSL
#define EXPERT_POOL_GLSL
// Routed expert weights read from either the device arena (binding 0) or the
// host-visible expert pool (binding 2). weight_source selects the buffer for
// the current workgroup; kernels set it before each weight read. Cache-mode
// graphs bind the pool at binding 2; non-cache graphs bind a tiny dummy there
// and leave weight_source at zero, so every read stays in the arena.
#include "private_words.glsl"
layout(binding=2,std430) readonly buffer PoolWords { uint pool_words[]; };
uint weight_source;
uint cache_word(uint i) { return weight_source != 0 ? pool_words[i] : private_words[i]; }
#ifndef WEIGHT_DATA
#define WEIGHT_DATA(x) cache_word(x)
#endif
#endif