// NVTX 3 is header-only. A CPU build needs neither CUDA headers nor libraries.
#if defined(__linux__) && defined(__has_include)
# if __has_include(<nvtx3/nvToolsExt.h>)
#  include <nvtx3/nvToolsExt.h>
#  define ARVON_NVTX 1
# elif __has_include("/usr/local/cuda/include/nvtx3/nvToolsExt.h")
#  include "/usr/local/cuda/include/nvtx3/nvToolsExt.h"
#  define ARVON_NVTX 1
# endif
#endif

int arvon_nvtx_push(const char *label) {
#ifdef ARVON_NVTX
    return nvtxRangePushA(label);
#else
    return -1;
#endif
}

int arvon_nvtx_pop(void) {
#ifdef ARVON_NVTX
    return nvtxRangePop();
#else
    return -1;
#endif
}

void arvon_nvtx_mark(const char *label) {
#ifdef ARVON_NVTX
    nvtxMarkA(label);
#endif
}
