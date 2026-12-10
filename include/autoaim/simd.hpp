// Which SIMD paths the build uses. The vectorised code computes exactly what the scalar fallback
// computes; -DAUTOAIM_NO_SIMD (CMake option AUTOAIM_DISABLE_SIMD) forces the fallback on x86 so
// it can be checked there too (it is what an ARM robot computer runs).
#pragma once

#if defined(__SSE2__) && !defined(AUTOAIM_NO_SIMD)
#define AUTOAIM_SSE2 1
#else
#define AUTOAIM_SSE2 0
#endif

#if defined(__SSSE3__) && !defined(AUTOAIM_NO_SIMD)
#define AUTOAIM_SSSE3 1
#else
#define AUTOAIM_SSSE3 0
#endif
