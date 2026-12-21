//! Each slot has a single atomic modification order. Lookup and tryPin
//! share the publication lock so no CAS can cross a reuse of its address.
const std = @import("std");
const Allocator = std.mem.Allocator;
pub const ALIVE_BIT: u32 = 0x8000_0000;
pub const RC_MASK: u32 = 0x7fff_ffff;
pub const PositionState = std.atomic.Value(u32);

pub const SlotStates = struct {
    slot_states: []PositionState,

    pub fn init(gpa: Allocator, count: usize) !SlotStates {
        const states = try gpa.alloc(PositionState, count);
        @memset(states, .init(0));
        return .{ .slot_states = states };
    }

    pub fn deinit(s: SlotStates, gpa: Allocator) void {
        gpa.free(s.slot_states);
    }

    /// One writer reference, released separately after publish or abort.
    pub fn initPending(s: SlotStates, i: u32) void {
        std.debug.assert(s.slot_states[i].load(.acquire) == 0);
        s.slot_states[i].store(1, .release);
    }

    pub fn markAlive(s: SlotStates, i: u32) void {
        const prev = s.slot_states[i].fetchOr(ALIVE_BIT, .release);
        std.debug.assert(prev & ALIVE_BIT == 0);
    }

    pub fn tryPin(s: SlotStates, i: u32) bool {
        const state = &s.slot_states[i];
        var cur = state.load(.acquire);
        while (cur & ALIVE_BIT != 0 and cur & RC_MASK != RC_MASK) {
            cur = state.cmpxchgWeak(cur, cur + 1, .acquire, .monotonic) orelse return true;
        }
        return false;
    }

    /// Only the operation observing the last reference without ALIVE owns reclamation.
    pub fn unpin(s: SlotStates, i: u32) bool {
        const prev = s.slot_states[i].fetchSub(1, .acq_rel);
        std.debug.assert(prev & RC_MASK != 0);
        return prev == 1;
    }

    pub fn markDeleted(s: SlotStates, i: u32) bool {
        return s.slot_states[i].fetchAnd(~ALIVE_BIT, .acq_rel) == ALIVE_BIT;
    }

    pub fn isAlive(s: SlotStates, i: u32) bool {
        return s.slot_states[i].load(.acquire) & ALIVE_BIT != 0;
    }

    pub fn refCount(s: SlotStates, i: u32) u32 {
        return s.slot_states[i].load(.acquire) & RC_MASK;
    }
};
