# Host-side utility headers: image and audio containers (DIP/DAP) and DSP
# helpers. Used by examples, model runners and their tests; the compiler does
# not include them.
# Public includes live under util/include/ → #include "buddy/util/dip/*.h"
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
        DESTINATION include/buddy-mlir
        COMPONENT buddy_runtime)
