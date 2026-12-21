"""Deterministic differential checks of the locked chunk-slab protocols."""
import json
from binascii import crc32
from collections import Counter
from dataclasses import dataclass
from random import Random
from struct import Struct


WIDTH = 256
MASK = (1 << 64) - 1
metrics = Counter()


def scan(words):
    for i, word in enumerate(words):
        free = ~word & MASK
        if free:
            return 64 * i + (free & -free).bit_length() - 1
    return None


def check_allocator():
    rng = Random(2601)
    words = [0] * 4
    holes = set(range(WIDTH))

    def change(slot, reserve):
        i, k = divmod(slot, 64)
        old = words.copy()
        if reserve:
            holes.remove(slot)
            words[i] |= 1 << k
        else:
            holes.add(slot)
            words[i] &= ~(1 << k)
        delta = [a ^ b for a, b in zip(old, words)]
        used = sum(w.bit_count() for w in words)
        free = sum((~w & MASK).bit_count() for w in words)
        metrics["bit_steps"] += 1
        metrics["bit_errors"] += (
            delta[i] != 1 << k or sum(delta) != 1 << k
            or bool(words[i] & (1 << k)) != reserve
            or used + free != WIDTH or free != len(holes)
            or scan(words) != min(holes, default=None)
        )

    # Fill, then exercise every possible singleton hole, including word boundaries.
    for slot in range(WIDTH):
        change(slot, True)
    for slot in range(WIDTH):
        change(slot, False)
        change(scan(words), True)
    for _ in range(40000):
        if not holes or (len(holes) < WIDTH and rng.randrange(2)):
            slot = rng.randrange(WIDTH)
            while slot in holes:
                slot = rng.randrange(WIDTH)
            change(slot, False)
        else:
            change(scan(words), True)


@dataclass
class Slot:
    used: bool = False
    deleted: bool = False
    refs: int = 0
    gen: int = 0

    def step(self, action):
        if action in ("alloc", "overwrite") and not self.used:
            self.used = True
            self.gen += 1
        elif action == "pin" and self.used and not self.deleted:
            self.refs += 1
        elif action == "unpin" and self.used and self.refs:
            self.refs -= 1
        elif action == "delete" and self.used and not self.deleted:
            self.deleted = True
        elif action == "reclaim" and self.used and self.deleted and not self.refs:
            self.used = self.deleted = False
        else:
            return False
        return True


def check_readers():
    rng = Random(2602)
    slots = [Slot() for _ in range(16)]
    # Independent reference: visibility, retirement, and distinct reader handles.
    visible, retired = set(), set()
    epochs = [0] * len(slots)
    handles = []

    def step(i, action):
        slot = slots[i]
        readers = sum(j == i for j, _ in handles)
        free = i not in visible and i not in retired
        enabled = {
            "alloc": free, "overwrite": free, "pin": i in visible,
            "unpin": readers > 0, "delete": i in visible,
            "reclaim": i in retired and readers == 0,
        }[action]
        if readers and action in ("alloc", "overwrite", "reclaim"):
            metrics["blocked_reuse"] += 1
        if enabled:
            if action in ("alloc", "overwrite"):
                visible.add(i)
                epochs[i] += 1
            elif action == "pin":
                handles.append((i, epochs[i]))
            elif action == "unpin":
                handles.remove((i, epochs[i]))
            elif action == "delete":
                retired.add(i)
                visible.remove(i)
            elif action == "reclaim":
                retired.remove(i)
                metrics["reclaims"] += 1
        gen = slot.gen
        accepted = slot.step(action)
        metrics["reader_steps"] += 1
        metrics["reader_errors"] += (
            accepted != enabled or slot.used != (i in visible or i in retired)
            or slot.deleted != (i in retired) or slot.gen != epochs[i]
            or slot.refs != sum(j == i for j, _ in handles)
            or (readers > 0 and (not slot.used or gen != slot.gen))
            or any(not slots[j].used or slots[j].gen != epoch for j, epoch in handles)
        )

    # A tombstoned reader must survive competing reclaim and overwrite attempts.
    for action in ("alloc", "pin", "pin", "delete", "pin", "reclaim", "overwrite",
                   "unpin", "alloc", "reclaim", "unpin", "reclaim", "overwrite"):
        step(0, action)
    for _ in range(50000):
        i = rng.randrange(len(slots))
        choice = rng.randrange(10)
        if choice == 0 and visible:
            empty = sorted(set(range(len(slots))) - visible - retired)
            if empty:
                src = rng.choice(sorted(visible))
                # Copy to a fresh slot while old readers still own the source.
                step(src, "pin")
                step(rng.choice(empty), "overwrite")
                step(src, "delete")
                step(src, "reclaim")
                step(src, "unpin")
                metrics["compactions"] += 1
        elif choice < 3 and handles:
            step(rng.choice(handles)[0], "unpin")
        elif choice == 3 and visible:
            step(rng.choice(sorted(visible)), "pin")
        elif choice == 4 and retired:
            step(rng.choice(sorted(retired)), "reclaim")
        else:
            step(i, rng.choice(("alloc", "pin", "unpin", "delete", "reclaim", "overwrite")))


# Four little-endian lanes and a separate frame CRC. The payload CRC is lane 3.
BODY = Struct("<QQQQ")
SEAL = Struct("<I")
SIZE = BODY.size + SEAL.size
CHECKPOINT, COMMIT, DELETE = range(3)


def stamp(tag, key=0, slot=0, payload_crc=0):
    body = BODY.pack(tag, key, slot, payload_crc)
    # Mirror the Lean CRC32X recurrence. The decoder uses the stdlib independently.
    state = 0xFFFFFFFF
    for word in BODY.unpack(body):
        state ^= word
        for _ in range(64):
            state = (state >> 1) ^ (0xEDB88320 if state & 1 else 0)
    seal = state ^ 0xFFFFFFFF
    metrics["crc_errors"] += seal != crc32(body)
    return body + SEAL.pack(seal)


def replay(checkpoint, data):
    recovered = checkpoint.copy()
    offset = 0
    while offset + SIZE <= len(data):
        end = offset + BODY.size
        body = data[offset:end]
        if crc32(body) != SEAL.unpack_from(data, end)[0]:
            break
        tag, key, slot, value = BODY.unpack(body)
        if tag == COMMIT:
            recovered[key] = (slot, value)
        elif tag == DELETE:
            if key not in recovered or recovered[key][0] != slot:
                raise ValueError("delete does not name a live extent")
            del recovered[key]
        elif tag != CHECKPOINT:
            raise ValueError("unknown complete record")
        offset += SIZE
    return recovered, offset


def check_wal():
    rng = Random(2603)
    cuts = set()
    for trial in range(128):
        # Both empty and populated checkpoint images, including the upper slot.
        disk = {255: rng.randbytes(64)} if trial % 2 else {}
        base = {0: (255, crc32(disk[255]))} if disk else {}
        expected = base.copy()
        log = b""

        def check(data, orphan):
            actual, accepted = replay(base, data)
            words = [0] * 4
            for key, (slot, value) in actual.items():
                if not 0 <= slot < WIDTH:
                    raise ValueError("out-of-range recovered extent")
                words[slot // 64] |= 1 << (slot % 64)
                metrics["payload_errors"] += value != crc32(disk[slot])
            count = sum(w.bit_count() for w in words)
            free = sum((~w & MASK).bit_count() for w in words)
            metrics["wal_errors"] += (
                actual != expected or accepted != len(log)
                or count != len(actual) or count + free != WIDTH
                or bool(words[orphan // 64] & (1 << (orphan % 64)))
            )
            metrics["recoveries"] += 1

        # A writer can make a payload durable, then crash anywhere in its frame.
        for _ in range(80):
            live = {s for s, _ in expected.values()}
            slot, orphan = rng.sample(sorted(set(range(WIDTH)) - live), 2)
            disk[orphan] = rng.randbytes(48)
            # A fully valid commit behind the cut would leak the orphan if replay resumed.
            late = stamp(COMMIT, 1000, orphan, crc32(disk[orphan]))
            choice = rng.randrange(10)
            if choice < 5:
                key = rng.choice(sorted(set(range(96)) - expected.keys()))
                disk[slot] = rng.randbytes(rng.randrange(1, 257))
                value = crc32(disk[slot])
                record = stamp(COMMIT, key, slot, value)
                tag = COMMIT
            elif choice < 9 and expected:
                key = rng.choice(sorted(expected))
                slot, _ = expected[key]
                record = stamp(DELETE, key, slot)
                tag = DELETE
            else:
                record = stamp(CHECKPOINT)
                tag = CHECKPOINT

            cut = rng.randrange(SIZE)
            cuts.add(cut)
            check(log + record[:cut], orphan)
            metrics["byte_cuts"] += 1
            broken = bytearray(record)
            broken[rng.randrange(SIZE)] ^= 1 << rng.randrange(8)
            check(log + broken + late + rng.randbytes(rng.randrange(80)), orphan)
            metrics["corrupt_tails"] += 1

            log += record
            if tag == COMMIT:
                expected[key] = (slot, value)
            elif tag == DELETE:
                del expected[key]
            check(log, orphan)
    metrics["cut_offsets"] = len(cuts)


def check_budgets():
    # Integer ticks and byte counts over the full admissible discrete triangle.
    for used in range(WIDTH + 1):
        for retired in range(used + 1):
            vacant = WIDTH - used
            ready = vacant * 4096
            recovered = (vacant + retired) * 4096
            scan_time = 17 + (used + retired) * 3
            seconds = scan_time + (WIDTH - vacant - retired) * 7
            metrics["budget_cases"] += 1
            metrics["budget_errors"] += not (
                0 <= ready <= recovered <= WIDTH * 4096
                and (retired == 0 or ready < recovered)
                and scan_time <= seconds <= scan_time + used * 7
            )


if __name__ == "__main__":
    check_allocator()
    check_readers()
    check_wal()
    check_budgets()
    print(json.dumps({"metrics": dict(metrics)}, sort_keys=True))
