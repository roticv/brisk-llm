#!/bin/bash
# Makes the test clips (macOS: say, afconvert). Spoken sentences known in advance, so
# transcriptions can be checked; formats chosen to cover the decoder's paths.
set -euo pipefail
cd "$(dirname "$0")"
t=$(mktemp -d)
say -v Samantha -o $t/a.aiff "The quick brown fox jumps over the lazy dog."
afconvert -f WAVE -d LEI16@16000 $t/a.aiff fox16k.wav          # 16 kHz mono s16: no resampling
say -v Fred -o $t/b.aiff "Seven plus five equals twelve."
afconvert -f WAVE -d UI8@22050 $t/b.aiff math8bit.wav          # 22.05 kHz unsigned 8-bit
say -v Daniel -o $t/c.aiff "Hello world."
afconvert -f WAVE -d LEI16@22050 -c 2 $t/c.aiff hello22st.wav  # 22.05 kHz stereo: downmix and resampling
say -v Samantha -o $t/d.aiff "Hi."
afconvert -f WAVE -d LEF32@16000 $t/d.aiff hi16f.wav           # 32-bit float, 0.4 s
# half a second of digital silence
python3 -c "
import struct
d = b'\x00\x00' * 8000
h = b'RIFF' + struct.pack('<I', 36 + len(d)) + b'WAVEfmt ' + struct.pack('<IHHIIHH', 16, 1, 1, 16000, 32000, 2, 16)
open('silence16k.wav', 'wb').write(h + b'data' + struct.pack('<I', len(d)) + d)"
rm -r $t
