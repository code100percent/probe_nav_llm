"""Pack the original 1.5 mm TotalSegmentator v2.0.1 s0287 binary masks."""
import gzip
from pathlib import Path
import struct
import sys

import numpy as np

NAMES = ['tissue', 'liver', 'kidney_right', 'kidney_left', 'heart', 'urinary_bladder',
         'spleen', 'pancreas', 'stomach', 'colon', 'small_bowel', 'aorta',
         'inferior_vena_cava', 'lung_lower_lobe_left', 'lung_lower_lobe_right']


def build(folder):
    # This reader deliberately accepts only the known uint8 grid for this case.
    volume = np.zeros((317, 317, 835-450), dtype=np.uint8, order='F')
    for label, name in enumerate(NAMES[1:], 1):
        with gzip.open(folder / (name + '.nii.gz')) as f:
            header = f.read(352)
            if struct.unpack_from('<3h', header, 42) != (317, 317, 835) or header[70:72] != b'\x02\x00':
                raise ValueError('Expected TotalSegmentator v2.0.1 s0287 uint8 masks')
            f.seek(int(struct.unpack_from('<f', header, 108)[0]) + 450*317*317)
            mask = np.frombuffer(f.read(volume.size), np.uint8).reshape(volume.shape, order='F')
            volume[mask != 0] = label
    out = Path(__file__).resolve().parents[1] / 'probe_nav_llm/assets/torso_atlas.npz'
    np.savez_compressed(out, labels=volume[40:280, 40:240, :], names=NAMES)


if __name__ == '__main__':
    build(Path(sys.argv[1]))
