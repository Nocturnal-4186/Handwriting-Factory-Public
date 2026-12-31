"""Prefer the original Windows fonts or an installed CJK font on a Linux worker."""
import os
from PIL import ImageFont


def font(name, size):
    choices = [name, os.getenv('HF_CJK_FONT'), 'NotoSansCJK-Regular.ttc',
               '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
               '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc']
    for file in choices:
        if file:
            try:
                return ImageFont.truetype(file, size)
            except OSError:
                continue
    raise OSError('Set HF_CJK_FONT to an installed Chinese font for PNG previews.')
