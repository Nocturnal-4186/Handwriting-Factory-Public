"""Offline vision-only GAR-Font inference with the authors' released checkpoint."""
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from .factory import checked

VERSION = "GAR-Font-5497161"
DIGEST = "6e71e9fb6925fe42c121c20c6dcc2947f1a805a19b2e3845812a37fc26fbb922"


def load(root, adapt=False):
    directory = checked(checked(root / "models") / "gar44")
    weights = checked(directory / "generator_ckpt_pruned.pt")
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("GAR-Font checkpoint mismatch")
    sys.path[:0] = [str(checked(directory / name)) for name in ("GAR-Font-main", "deps")]
    try:
        from sample.generator import sample_generator as gar
    finally:
        del sys.path[:2]
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    ckpt = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
    vq = gar.Tokenizer(gar.VQ_models["VQ-8"](**gar.tokenizer_kwargs))
    gen = gar.Generator(gar.get_vq_content_args(vq), gar.style_args,
                        gar.gpt_models["GPT-314M"](**gar.gpt_kwargs), gar.ffm_args)
    gen.gpt = gar.get_peft_model(gen.gpt, gar.lora_config)
    vq.load_state_dict(ckpt["vq_model"])
    gen.load_state_dict(ckpt["model"])
    if not adapt:
        gen.gpt = gen.gpt.merge_and_unload()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return gar, gen.eval().to(device, dtype), vq.eval().to(device, dtype)


def tensor(images, like):
    arr = np.stack([np.asarray(im.resize((64, 64), Image.Resampling.BILINEAR)) for im in images])
    return (1 - torch.from_numpy(arr).float() / 127.5).unsqueeze(1).repeat(1,3,1,1).to(like)


@torch.inference_mode()
def infer(engine, references, queries, batch=5):
    gar, gen, vq = engine
    like = vq.quantizer.embedding.weight
    style = tensor(references, like)
    result = {}
    for start in range(0, len(queries), batch):
        keys = list(queries)[start:start+batch]
        content = tensor([queries[c] for c in keys], like)
        _, logits = gar.generator_gpt_generate(
            gen, content, style[None].expand(len(keys),-1,-1,-1,-1), 64, like.device, sample=False)
        vectors = logits.softmax(-1).to(like) @ like
        raw = vq.decode(vectors, (8,8)).float().mean(1).clamp(-1,1)
        for c, pixels in zip(keys, raw):
            result[c] = Image.fromarray(((1-pixels)*127.5).byte().cpu().numpy())
    return result


def content(font, c):
    from PIL import ImageDraw
    mask = font.getmask(c)
    if not mask.getbbox() or bytes(mask) == bytes(font.getmask("\uffff")):
        raise ValueError("unsupported character: " + c)
    im = Image.new("L", (64, 64))
    ImageDraw.Draw(im).text((32,32), c, 255, font=font, anchor="mm")
    return im


def personalize(engine, templates, samples, steps=24):
    """Adapt just the released LoRA parameters, with cached image features."""
    _, gen, vq = engine
    vq.requires_grad_(False)
    gen.requires_grad_(False)
    like = vq.quantizer.embedding.weight
    target = tensor(samples, like)
    n = len(samples)
    with torch.no_grad():
        _, _, (_, _, ids), hw = vq.encode(target)
        ids = ids.view(n, -1).long()
        feat = gen.content_encoder(tensor(templates, like))
        styles = gen.style_encoder(target)
        fused = gen.ffm(feat, styles[None].expand(n,-1,-1,-1,-1))
        conditions = torch.cat((feat, fused), dim=1)
    params = []
    for name, param in gen.gpt.named_parameters():
        if "lora_" in name and int(name.split("layers.")[1].split(".")[0]) < 12:
            param.data = param.data.float()
            params.append(param.requires_grad_(True))
    opt = torch.optim.AdamW(params, lr=0.00015)
    mask = torch.ones(127,127,device=like.device,dtype=torch.bool).tril()[None,None]
    losses = []
    model = gen.gpt.get_base_model()
    for step in range(steps):
        idx = torch.arange(step*4, step*4+4, device=like.device) % n
        opt.zero_grad(set_to_none=True)
        logits, loss = model(idx=ids[idx,:-1], imgs_feature_map=conditions[idx],
                             targets=ids[idx], mask=mask, eval_mode_sample=True)
        vectors = logits.softmax(-1).to(like) @ like
        rec = vq.decode(vectors, hw)
        total = loss + (rec.float()-target[idx].float()).abs().mean()
        total.backward()
        opt.step()
        losses.append(total.item())
    if not np.isfinite(losses).all():
        raise ValueError("nonfinite GAR-Font adaptation loss")
    gen.gpt = gen.gpt.merge_and_unload().eval()
    return losses

def canonical(im):
    mask = im.point(lambda x: 255 if x >= 128 else 0)
    box = mask.getbbox()
    if not box:
        raise ValueError("empty GAR-Font output")
    crop = im.crop(box)
    size = tuple(max(1,round(s*64/max(crop.size))) for s in crop.size)
    canvas = Image.new("L",(96,96))
    canvas.paste(crop.resize(size, Image.Resampling.LANCZOS), tuple((96-s)//2 for s in size))
    return canvas.point(lambda x: 255 if x >= 128 else 0)


def distance(left, right):
    import cv2
    def one(a,b):
        dist = cv2.distanceTransform((np.asarray(a)==0).astype(np.uint8),cv2.DIST_L2,5)
        return float(np.mean(dist[np.asarray(b)>0]**1.5))
    return one(left,right)+one(right,left)


def rank_candidates(char, target, candidates, ocr):
    import cv2

    def holes(im):
        count, _, stats, _ = cv2.connectedComponentsWithStats((np.asarray(im)==0).astype(np.uint8))
        return sum(int(area >= 14) for area in stats[2:count, cv2.CC_STAT_AREA])

    masks, metrics = {}, {}
    for key, im in candidates.items():
        raw, _ = ocr(np.asarray(ImageOps.invert(im).convert("RGB")), use_det=False, use_cls=False)
        text, confidence = raw[0] if raw else ("", 0)
        masks[key] = canonical(im)
        shape = distance(target, masks[key])
        metrics[key] = dict(text=text, confidence=float(confidence), distance=shape,
                            holes=holes(masks[key]))
    def order(key):
        m = metrics[key]
        # Structure breaks ties between legible candidates. OCR cannot approve a glyph.
        return (m["text"] != char, m["confidence"] < .8,
                m["distance"] + 2*abs(m["holes"]-holes(target)) + (1-m["confidence"])*4)
    winner = min(metrics, key=order)
    return winner, masks[winner], metrics


def generate(root, font_bytes, training, queries):
    import io
    from PIL import ImageFont
    import gc
    threads = torch.get_num_threads()
    try:
        from .print_model import ChineseLines
        fonts = {n:ImageFont.truetype(io.BytesIO(font_bytes),n) for n in (60,58,62,56)}
        bases = {n:{c:content(font,c) for c in queries} for n,font in fonts.items()}
        refs = [s.crop((9,9,87,87)) for s in training.values()]
        with torch.random.fork_rng(devices=[0] if torch.cuda.is_available() else []):
            torch.manual_seed(0)
            engine = load(root)
            device = str(next(engine[1].parameters()).device)
            variants = {"direct":infer(engine,refs,bases[60],15)}
            variants["plain58"] = infer(engine,refs,bases[58],15)
            del engine
            gc.collect()
            engine = load(root,adapt=True)
            losses = personalize(engine,[content(fonts[60],c) for c in training],refs,steps=12)
            for size in fonts:
                variants[f"lora{size}"] = infer(engine,refs,bases[size],15)
        selected, outputs, scores = {}, {}, {}
        ocr = ChineseLines().engine
        for c, target in queries.items():
            selected[c], outputs[c], scores[c] = rank_candidates(
                c, target, {k:v[c] for k,v in variants.items()}, ocr)
        info = dict(weights_sha256=DIGEST, device=device, losses=losses, layers=12,
                    learning_rate=.00015, selected=selected, scores=scores,
                    reference_chars=list(training), reference_crop=[9,9,87,87], ocr=ChineseLines.version)
        return outputs,info,variants,bases
    finally:
        torch.set_num_threads(threads)
