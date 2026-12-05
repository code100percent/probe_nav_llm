"""Contact-selected recorded examples, separate from synthetic phantom echoes."""
import cv2
import numpy as np
from PIL import Image, ImageSequence

from probe_nav_llm.patient import ASSETS
from probe_nav_llm.scan_policy import endpoints

CAPTIONS = {
    'abdomen': 'Abdominal aorta',
    'liver': 'Liver',
    'right_kidney': 'Right kidney and liver',
    'left_kidney': 'Left kidney',
    'heart': 'Heart / four chambers',
    'bladder': 'Bladder / Foley catheter',
}


class ReferenceDisplay:
    def __init__(self, regions):
        self.windows = {}
        self.frames = {}
        for name, caption in CAPTIONS.items():
            if name not in regions:
                continue
            region = regions[name]
            points = endpoints(region['y'], region['z'])
            self.windows[name] = (points.min(axis=0), points.max(axis=0))
            path = ASSETS / ('reference_' + name + ('.gif' if name == 'heart' else '.jpg'))
            frames, durations = [], []
            with Image.open(path) as source:
                for frame in ImageSequence.Iterator(source):
                    gray = np.asarray(frame.convert('L'))
                    h, w = gray.shape
                    scale = min(640/w, 428/h)
                    resized = cv2.resize(gray, (round(w*scale), round(h*scale)),
                                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                    canvas = np.zeros((480, 640), np.uint8)
                    h, w = resized.shape
                    top, left = 52 + (428-h)//2, (640-w)//2
                    canvas[top:top+h, left:left+w] = resized
                    kind = 'CINE' if getattr(source, 'is_animated', False) else 'STILL'
                    cv2.putText(canvas, 'REFERENCE ' + kind + '  |  ' + caption,
                                (12, 33), cv2.FONT_HERSHEY_SIMPLEX, .75, 255, 2, cv2.LINE_AA)
                    frames.append(canvas)
                    durations.append(frame.info.get('duration', 100))
            self.frames[name] = frames, np.cumsum(durations)
        self.active = None
        self.start = 0

    def update(self, tip, contact, now_ms):
        point = np.asarray(tip[1:])
        name = None
        if contact:
            for key, (low, high) in self.windows.items():
                if np.all(point >= low - 1e-6) and np.all(point <= high + 1e-6):
                    name = key
                    break
        if name != self.active:
            self.active = name
            self.start = now_ms
        if name is None:
            return None
        frames, ends = self.frames[name]
        index = np.searchsorted(ends, (now_ms-self.start) % ends[-1], side='right')
        return frames[index]
