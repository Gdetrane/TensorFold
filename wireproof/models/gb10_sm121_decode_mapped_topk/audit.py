"""Audit installed CUDA SASS against a clean build of the base revision."""

import hashlib
import re
import subprocess
import sys
from pathlib import Path

base, installed, scratch = map(Path, sys.argv[1:])
tree = "dsv41_tree_attn.fatbin"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(image, option="--dump-sass"):
    return subprocess.check_output(["cuobjdump", option, image])


def functions(sass):
    result = {}
    for part in sass.split(b"Function : ")[1:]:
        name = part.splitlines()[0].strip().decode()
        words = re.findall(rb"/\* 0x([0-9a-f]{16}) \*/", part)
        assert words and not len(words) % 2 and name not in result, name
        result[name] = sha(b"".join(words))
    return result


files = sorted(p.name for p in base.glob("*.fatbin"))
assert files == sorted(p.name for p in installed.glob("*.fatbin")) and len(files) == 24
originals = 0
for name in files:
    old, new = dump(base / name), dump(installed / name)
    assert b"sm_121" in new and b"sm_121" in old
    if name != tree:
        assert old == new, name
        count = new.count(b"Function : ")
        assert count
        originals += count
        print(name, count, "unchanged SASS", sha(new))

before = functions(dump(base / tree))
current = dump(installed / tree)
after = functions(current)
assert before == functions(dump(scratch / "base121.cubin"))
assert after == functions(dump(scratch / "tree121.cubin"))
assert len(before) == 21 and len(after) == 23
assert after.keys() - before.keys() == {
    "tf_tree_target_peaks",
    "tf_tree_target_collect",
}
assert before.items() <= after.items()
assert not re.search(rb"\b(?:LDL|STL)\b", current)
assert (
    current.split(b"Function : tf_tree_target_peaks")[1]
    .split(b"Function : ")[0]
    .count(b"REDUX.MAX")
    == 2
)
resources = dump(installed / tree, "--dump-resource-usage")
assert resources.count(b"STACK:0 ") == resources.count(b"LOCAL:0 ") == len(after)
log = (scratch / "tree121.ptxas").read_text()
assert log.count(
    "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"
) == len(after)
assert log.count("Compiling entry function") == len(after)
for name, digest in sorted(after.items()):
    print(name, "existing" if name in before else "new", digest)
print("unchanged", originals + len(before), "new", len(after) - len(before))
print("installed tree SASS", sha(current))
print("tree stack / spill loads / spill stores / local bytes / LDL / STL all zero")
print("two REDUX.MAX in tf_tree_target_peaks")
