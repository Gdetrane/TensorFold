"""Audit the two build.sh output directories without using host timings."""
import hashlib
from pathlib import Path
import re
import sys


def read(directory):
    base = Path(directory) / "pfdense_v4"
    raw = base.with_suffix(".sass").read_text()
    assert "arch = sm_121" in raw and not re.search(r"\b(?:LDL|STL)\b", raw)
    kernels = dict(part.split("\n", 1) for part in raw.split("Function : ")[1:])
    log = base.with_suffix(".ptxas").read_text()
    assert log.count("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads") == len(kernels)
    resources = base.with_suffix(".resources").read_text()
    regs = dict(re.findall(r"Function (\w+):\s+REG:(\d+) STACK:0 SHARED:\d+ LOCAL:0 ", resources))
    assert kernels.keys() == regs.keys()
    words = {}
    for symbol, body in kernels.items():
        words[symbol] = re.findall(r"/\* (0x[0-9a-f]{16}) \*/", body)
        assert words[symbol] and len(words[symbol]) % 2 == 0
    digest = hashlib.sha256((base.parent / "dsv41_pfdense_v4.fatbin").read_bytes()).hexdigest()
    print(f"{digest}  {len(kernels)} exports, zero stack, spills, LOCAL, LDL and STL")
    return kernels, regs, words


_, _, old = read(sys.argv[1])
kernels, regs, new = read(sys.argv[2])
assert len(old) == 17 and set(new) == set(old) | {"dsv41_woa4_rot", "dsv41_woa4_v4"}
for name in old:
    assert old[name] == new[name], name
print("17/17 original instruction streams identical including scheduling bits")
for name in ("dsv41_woa4_rot", "dsv41_woa4_v4"):
    print(name, regs[name], "registers,", len(new[name]) // 2, "static slots")
body = kernels["dsv41_woa4_v4"]
assert int(regs["dsv41_woa4_v4"]) <= 128
for op in ("LDGSTS", "QMMA.16832.F32.E4M3.E4M3", "HMMA.16816.F32.BF16"):
    assert op in body
    print(op, body.count(op))
