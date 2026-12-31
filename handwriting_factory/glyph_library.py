"""Review snapshots refer to immutable OCR records, never replace their evidence."""
import json
from tempfile import TemporaryDirectory
from pathlib import Path

from .factory import checked, folder, read, save
from .glyph_job import MAX_JSON, identifier, index_by_character, sha, verify_job
from .segment import _category


def snapshot(doc, batch):
    if (batch.get("writer_id") != doc["writer_id"] or batch.get("job") != doc["job"]
            or not isinstance(batch.get("decisions"), list) or not batch["decisions"]):
        raise ValueError("wrong writer/job or no decisions")
    by_id = {item["glyph_id"]: item for item in doc["records"]}
    seen, accepted, decisions = set(), [], []
    for choice in batch["decisions"]:
        gid, action, char = choice["glyph_id"], choice["action"], choice["character"]
        if (set(choice) != {"glyph_id", "action", "character"}
                or gid not in by_id or gid in seen or action not in ("accept", "reject")
                or not isinstance(char, str) or len(char) != 1
                or not char.isprintable() or char.isspace()):
            raise ValueError("invalid, unknown or duplicate decision")
        seen.add(gid)
        original = by_id[gid]
        if action == "accept":
            accepted.append(dict(original, character=char, category=_category(char),
                                 ocr_character=original["character"], review="accepted"))
        elif char != original["character"]:
            raise ValueError("cannot correct a rejected character")
        decisions.append(choice)
    return dict(writer_id=doc["writer_id"], job=doc["job"], decisions=decisions,
                index=index_by_character(accepted), records=accepted)


def import_review(root, writer, path: Path):
    batch = json.loads(read(path, MAX_JSON))
    if batch["writer_id"] != writer:
        raise ValueError("wrong writer")
    dest, doc = verify_job(root, writer, batch["job"])
    result = snapshot(doc, batch)
    token = sha(json.dumps(result, sort_keys=True).encode())[:32]
    reviews = folder(dest, "reviews")
    target = reviews / (token + ".json")
    if target.exists():
        if json.loads(read(target, MAX_JSON)) != result:
            raise ValueError("existing review changed")
    else:
        with TemporaryDirectory(dir=reviews) as temp:
            stage = Path(temp) / "review.json"
            save(stage, result)
            stage.rename(target)
    accepted = len(result["records"])
    return dict(writer_id=writer, job=doc["job"], review=token, accepted=accepted,
                rejected=len(result["decisions"])-accepted,
                pending=len(doc["records"])-len(result["decisions"]), path=str(target))


class ReviewedGlyphs:
    """Verified snapshot of accepted samples. Image paths are relative to the OCR job."""

    def __init__(self, root, writer, job, review):
        self.directory, doc = verify_job(root, writer, job)
        path = checked(self.directory / "reviews") / (identifier(review) + ".json")
        result = json.loads(read(path, MAX_JSON))
        if (sha(json.dumps(result, sort_keys=True).encode())[:32] != review
                or snapshot(doc, result) != result):
            raise ValueError("invalid review evidence")
        self._records = {r["glyph_id"]: r for r in result["records"]}
        self._index = result["index"]

    def characters(self):
        return tuple(sorted(self._index))

    def find(self, character):
        from copy import deepcopy
        return [deepcopy(self._records[gid]) for gid in self._index.get(character, [])]
