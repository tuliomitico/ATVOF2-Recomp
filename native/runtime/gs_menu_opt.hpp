#pragma once

class PS2Runtime;

namespace atv2::runtime {

// Installs play-mode GIF/GS optimizations without modifying
// third_party/PS2Recomp:
//  - ATV2 stores full-screen 640x448 PSM_T8 menu/UI backgrounds and PSS movie
//    frames in Z-buffer VRAM (tbp0 = 0x2300 == zbp 0x118) and draws them with
//    TEST_1 = 0x31001 (ATE=1, ATST=NEVER, AFAIL=FB_ONLY, ZTE=1, ZTST=ALWAYS),
//    which performs neither depth reads nor depth writes.
//  - PS2Recomp's GSCpuBackend::QueuePrimitive() does not account for
//  AFAIL=FB_ONLY
//    and classifies any sprite whose TEX0 overlaps ZBUF as an "alone"
//    primitive, forcing single-threaded DrawPrimitive (~14 ms/frame on one
//    thread).
//  - Intercepting GifArbiter packets and temporarily pointing ZBUF_1 to the
//    inactive display buffer (with ZMSK=1) strictly during such depth-free
//    draws lets GSCpuBackend parallelize the sprite across all RasterWorkers
//    threads with zero Z-buffer writes and zero changes to
//    third_party/PS2Recomp.
void install_gs_menu_optimizations(PS2Runtime& runtime);

}  // namespace atv2::runtime
