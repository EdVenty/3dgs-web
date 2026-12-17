"""Normalize the Adobe NeuralCG half-float fixture for third-party readers."""
from pathlib import Path
import struct,hashlib
src=Path('public/seashell.ply')
data=src.read_bytes()
assert hashlib.sha256(data).hexdigest()=='25a217ed562d3973d3b4dbe6f15394b635b8a48ee16520ea2ffb9647eab63964'
header,b=data.split(b'end_header\n',1)
header=header.split(b'element safe_')[0].replace(b'uint16', b'float')
n=193984
with Path('public/shell.ply').open('wb') as out:
    out.write(header+b'end_header\n')
    for row in struct.iter_unpack('<62e',b[:124*n]):
        out.write(struct.pack('<62f',*row))
print(struct.unpack_from('<62e',b)[-8:])
