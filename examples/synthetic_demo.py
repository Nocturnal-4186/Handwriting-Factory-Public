"""Run integrated synthetic checks without OCR engines, downloaded models or real samples.

From repository root: python -m examples.synthetic_demo [--out demo-output]
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw
from handwriting_factory.pen_trace import trace, compose
from handwriting_factory.separation import isolate
from handwriting_factory.segment import split
from handwriting_factory.study45 import strokes


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    with pymupdf.open() as doc:
        page = doc.new_page(width=128, height=96)
        annot = page.add_ink_annot([[(8, 14), (20, 26), (36, 11)]])
        annot.set_colors(stroke=(.8, 0, 0)); annot.update()
        shape = page.new_shape()
        shape.draw_bezier((25,50),(30,36),(35,34),(42,40))
        shape.draw_bezier((42,40),(48,46),(42,50),(37,48))
        shape.draw_bezier((37,48),(32,52),(26,52),(25,50))
        shape.finish(color=None,fill=(.8,0,0),closePath=True); shape.commit()
        raw = doc.tobytes()
    with pymupdf.open(stream=raw,filetype='pdf') as doc:
        vectors = list(strokes(doc[0]))
        assert vectors, 'vector path not found'
    with pymupdf.open(stream=raw,filetype='pdf') as doc:
        _, native, _, _, stats = isolate(doc[0], long_edge=256)
        assert stats['ink_objects']==1 and stats['native_pixels']>0
        native.save(out/'ink-layer.png')
    rgb = np.full((60,100,3),255,np.uint8)
    rgb[10:30,8:23] = (20,20,20); rgb[9:32,48:72] = (20,20,20)
    detections=[dict(text='AB',box=[[0,0],[85,0],[85,45],[0,45]],confidence=1.0)]
    boxes=split(rgb,detections)
    assert len(boxes)==2, 'synthetic segmentation failed'
    Image.fromarray(rgb).save(out/'synthetic-line.png')
    donor=Image.new('L',(96,96))
    ImageDraw.Draw(donor).line([(15,55),(43,27),(78,52)],fill=255,width=7)
    guides=[[16,55],[43,28],[77,51]]
    trajectory=trace(donor,guides)
    assert len(trajectory)>20 and np.min(trajectory[:,2])>0
    compose({'A':donor},{'shape':['A',guides]},[['shape',[18,24,77,67]]]).save(out/'synthetic-glyph.png')
    result=dict(synthetic=True,vector_fills=len(vectors),native_ink_objects=stats['ink_objects'],
                synthetic_ocr_input=True,boxes=[g['box'] for g in boxes],path_points=len(trajectory),
                median_width_pixels=float(2*np.median(trajectory[:,2])))
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--out',type=Path,default=Path('demo-output'))
    print(json.dumps(run(p.parse_args().out),ensure_ascii=False))
