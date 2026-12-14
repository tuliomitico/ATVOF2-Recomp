#pragma once

class PS2Runtime;

namespace atv2::runtime {

// Installs play-mode HLE overrides for sceMpegInit / sceMpegCreate /
// sceMpegAddStrCallback / sceMpegDemuxPssRing / sceMpegIsEnd / sceMpegReset so
// private_stream_1 (0xBD) audio callbacks execute synchronously with proper
// buffer-full backpressure and MPEG Program End (0xB9) finalizes stream EOF,
// plus a GIF A+D TEST_1/TEST_2 wrapper (0x001874C0) that normalizes ZTE=0
// (used by movie sprite builder sub_0018BDC0 with TEST_1=0x1001) to
// ZTE=1 | ZTST=ALWAYS so GSCpuBackend renders intro movie frames visibly.
void install_mpeg_audio_demux_overrides(PS2Runtime& runtime);

}  // namespace atv2::runtime
