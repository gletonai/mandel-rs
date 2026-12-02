// Shared definitions for the Vulkan compute kernels.
// Compiled with -DREAL_BITS=32 or 64.

#if REAL_BITS == 64
#define REAL double
#else
#define REAL float
#endif

// Layout must match the CUDA Point<T> structs and the state stride used by the
// Vulkan backend (20 bytes for float, 32 for double).
struct Point {
    REAL zx, zy;
    uint iterations;
    uint pathIterations;
    uint hits;
};

// Counter-based PCG32 hash. The CUDA path uses the same function, so both
// backends sample the same orbit stream for a given seed.
uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float nextUniform(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    uint r = (word >> 22u) ^ word;
    // Returns a value in (0, 1]; the 0.5 offset keeps 0 out.
    return (float(r) + 0.5) * (1.0 / 4294967296.0);
}

bool escaped(REAL zx, REAL zy) {
    return zx * zx + zy * zy > REAL(4.0);
}

// Pack one pixel as BGRA in little-endian byte order, which is what Cairo's
// ARgb32 image surface expects.
uint packColor(float intensity) {
    float i = clamp(intensity, 0.0, 1.0);
    uint b = uint(0.7 * i * 255.0);
    uint g = uint(i * 255.0);
    uint r = uint(0.3 * i * 255.0);
    return b | (g << 8) | (r << 16) | (0xffu << 24);
}
