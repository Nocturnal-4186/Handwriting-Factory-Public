"""Generate additional local SDT comparison candidates for an existing locked trial."""
import json
import re
from uuid import uuid4

import torch
from .factory import checked, read
from .sdt_trial import DIGEST, DEVICE, bank, batch, engine, index_data, infer, load, select, sha
from .sdt_report import render, serial


def generate(writer,trial,characters):
    if not re.fullmatch("[0-9a-f]{32}",trial) or not re.fullmatch("[一-鿿]{1,32}",characters):
        raise ValueError("expected trial and 1 to 32 Chinese characters")
    chars = "".join(dict.fromkeys(characters))
    root,rows,_,table = index_data(writer)
    dest = checked(root/trial)
    config = json.loads(read(dest/"locked.json",16384))
    training = json.loads(read(dest/"training.json",1000000))
    selected = select(rows)
    if (training["writer"]!=writer or config["base"]!=DIGEST or training["base"]!=DIGEST
            or training["samples"]!=[r["key"] for r in selected]):
        raise ValueError("trial inputs changed")
    missing = set(chars)-table.keys()
    if missing:
        raise ValueError("unsupported: "+"".join(sorted(missing)))
    path = checked(dest/f"step{int(config['step'])}.pt")
    if sha(path.read_bytes())!=config["sha256"]:
        raise ValueError("personal weights changed")
    torch.set_num_threads(4)
    net = load()
    args = (bank(selected,config["mode"]),training["groups"],batch([table[c] for c in chars]),chars,engine())
    plain = infer(net,*args)
    params = torch.load(path,map_location=DEVICE,weights_only=True)
    diff = net.load_state_dict(params,strict=False)
    if diff.unexpected_keys:
        raise ValueError("unknown parameters")
    net.lift_bias = config["lift_bias"]
    tuned = infer(net,*args)
    index_data(writer)
    out = dest/uuid4().hex
    out.mkdir()
    refs = {c:sorted([s for s in rows if s["char"]==c],key=lambda s:s["line"]) for c in chars}
    render(out/"compare.png",chars,plain,tuned,refs)
    report = dict(writer=writer,origin="generated",review="pending",trial=trial,
                  plain=serial(plain),personal=serial(tuned))
    (out/"generated.json").write_text(json.dumps(report,ensure_ascii=False),encoding="utf8")
    return out


if __name__=="__main__":
    import sys
    print(generate(*sys.argv[1:]))
