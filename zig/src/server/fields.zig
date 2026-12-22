//! Request field checks shared by every route: numbers, stops, thinking switches, efforts, probabilities.
const std = @import("std");
const json = @import("json.zig");
const errors = @import("errors.zig");
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

pub const efforts = [_][]const u8{ "none", "minimal", "low", "medium", "high", "xhigh", "max" };
const effort_order = [_][]const u8{ "max", "xhigh", "high", "medium", "low", "minimal" }; // highest first

/// Python's type name for ``'<type>' object has no attribute 'get'``.
pub fn typeName(v: Value) []const u8 {
    return switch (v) {
        .null => "NoneType",
        .bool => "bool",
        .int => "int",
        .float => "float",
        .string => "str",
        .array => "list",
        .object => "dict",
    };
}

/// ``fields.get`` on a body that is not an object fails as Python's AttributeError does.
pub fn requireObject(cx: *Cx, v: Value) errors.Refused!void {
    if (v != .object) return cx.fail(.other, "'{s}' object has no attribute 'get'", .{typeName(v)});
}

pub const Stops = struct { ignore_eos: bool = false, strings: []const []const u8 = &.{} };

/// ``stop_options``: ignore_eos must be a bool when present; stop a string, a list of them, or null.
pub fn stopOptions(cx: *Cx, fields: Value) errors.Refused!Stops {
    var out: Stops = .{};
    if (fields.get("ignore_eos")) |ignore| {
        if (ignore != .bool) return cx.refuse("ignore_eos must be a boolean");
        out.ignore_eos = ignore.bool;
    }
    const stops = fields.field("stop") orelse return out;
    if (stops == .string) {
        if (stops.string.len == 0) return cx.refuse("stop must be a nonempty string, a list of nonempty strings, or null");
        const one = try cx.a.alloc([]const u8, 1);
        one[0] = stops.string;
        out.strings = one;
        return out;
    }
    if (stops != .array) return cx.refuse("stop must be a nonempty string, a list of nonempty strings, or null");
    const list = try cx.a.alloc([]const u8, stops.array.len);
    for (stops.array, list) |s, *slot| {
        if (s != .string or s.string.len == 0) return cx.refuse("stop must be a nonempty string, a list of nonempty strings, or null");
        slot.* = s.string;
    }
    out.strings = list;
    return out;
}

const integer_fields = [_][]const u8{ "max_completion_tokens", "max_tokens", "seed", "thinking_budget", "top_k" };

/// ``parse_numbers``: the body with its numeric fields as numbers, or Python's refusal.
pub fn parseNumbers(cx: *Cx, fields: Value) errors.Refused!Value {
    try requireObject(cx, fields);
    _ = try stopOptions(cx, fields);
    const parsed = try json.copyObject(cx.a, fields.object);
    for (integer_fields ++ [_][]const u8{ "temperature", "top_p", "min_p" }) |name| {
        const value = fields.field(name) orelse continue;
        const integer = for (integer_fields) |f| {
            if (std.mem.eql(u8, f, name)) break true;
        } else false;
        const number: ?Value = if (integer) toInt(cx.a, value) catch null else toFloat(value);
        const n = number orelse return cx.fail(.request, "{s} must be {s} or null", .{ name, if (integer) "an integer" else "a finite number" });
        if (std.mem.eql(u8, name, "min_p") and !(n.float >= 0 and n.float <= 1)) return cx.refuse("min_p must be between 0 and 1, or null");
        const stored = if (std.mem.eql(u8, name, "top_k") and n.int[0] == '-') Value{ .int = "0" } else n;
        try parsed.put(cx.a, name, stored);
    }
    return .{ .object = parsed };
}

/// ``int(value)`` for an int, an integral float or a numeric string; null where Python raises.
fn toInt(a: Allocator, v: Value) Allocator.Error!?Value {
    switch (v) {
        .int => return v,
        .float => |f| {
            if (!std.math.isFinite(f) or f != @trunc(f)) return null;
            if (@abs(f) < 1e38) return .{ .int = try std.fmt.allocPrint(a, "{d}", .{@as(i128, @intFromFloat(f))}) };
            return null;
        },
        .string => |s| return if (try pyIntText(a, s)) |t| Value{ .int = t } else null,
        else => return null,
    }
}

/// ``float(value)`` kept only when finite.
fn toFloat(v: Value) ?Value {
    const f: f64 = switch (v) {
        .int => |t| std.fmt.parseFloat(f64, t) catch return null,
        .float => |f| f,
        .string => |s| pyFloat(s) orelse return null,
        else => return null,
    };
    return if (std.math.isFinite(f)) Value{ .float = f } else null;
}

fn pyStrip(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\n\r\x0b\x0c\x1c\x1d\x1e\x1f");
}

/// Digits with single underscores between them, as Python's int() and float() accept.
fn digitRun(s: []const u8, out: *std.ArrayList(u8), a: Allocator) Allocator.Error!bool {
    if (s.len == 0 or !std.ascii.isDigit(s[0]) or !std.ascii.isDigit(s[s.len - 1])) return false;
    for (s, 0..) |ch, i| {
        if (ch == '_') {
            if (s[i - 1] == '_') return false;
            continue;
        }
        if (!std.ascii.isDigit(ch)) return false;
        try out.append(a, ch);
    }
    return true;
}

/// ``int(text)`` as canonical decimal text, or null.
pub fn pyIntText(a: Allocator, text: []const u8) Allocator.Error!?[]const u8 {
    var s = pyStrip(text);
    var negative = false;
    if (s.len > 0 and (s[0] == '-' or s[0] == '+')) {
        negative = s[0] == '-';
        s = s[1..];
    }
    var digits: std.ArrayList(u8) = .empty;
    if (!try digitRun(s, &digits, a)) return null;
    const trimmed = std.mem.trimStart(u8, digits.items, "0");
    if (trimmed.len == 0) return "0";
    return if (negative) try std.mem.concat(a, u8, &.{ "-", trimmed }) else trimmed;
}

/// ``float(text)``, or null.
pub fn pyFloat(text: []const u8) ?f64 {
    var s = pyStrip(text);
    var sign: f64 = 1;
    if (s.len > 0 and (s[0] == '-' or s[0] == '+')) {
        if (s[0] == '-') sign = -1;
        s = s[1..];
    }
    if (std.ascii.eqlIgnoreCase(s, "inf") or std.ascii.eqlIgnoreCase(s, "infinity")) return sign * std.math.inf(f64);
    if (std.ascii.eqlIgnoreCase(s, "nan")) return std.math.nan(f64);
    if (s.len > 100) return null;
    var buf: [256]u8 = undefined;
    var list: std.ArrayList(u8) = .initBuffer(&buf);
    const e_at = std.mem.indexOfAny(u8, s, "eE") orelse s.len;
    const mantissa = s[0..e_at];
    const dot = std.mem.indexOfScalar(u8, mantissa, '.');
    const whole = if (dot) |d| mantissa[0..d] else mantissa;
    const frac = if (dot) |d| mantissa[d + 1 ..] else "";
    if (whole.len == 0 and frac.len == 0) return null;
    if (whole.len > 0 and !digitsInto(whole, &list)) return null;
    if (list.items.len == 0) list.appendAssumeCapacity('0');
    list.appendAssumeCapacity('.');
    if (frac.len > 0 and !digitsInto(frac, &list)) return null;
    list.appendAssumeCapacity('0');
    if (e_at < s.len) {
        var e = s[e_at + 1 ..];
        list.appendAssumeCapacity('e');
        if (e.len > 0 and (e[0] == '-' or e[0] == '+')) {
            list.appendAssumeCapacity(e[0]);
            e = e[1..];
        }
        if (!digitsInto(e, &list)) return null;
    }
    return sign * (std.fmt.parseFloat(f64, list.items) catch return null);
}

fn digitsInto(s: []const u8, out: *std.ArrayList(u8)) bool {
    if (s.len == 0 or !std.ascii.isDigit(s[0]) or !std.ascii.isDigit(s[s.len - 1])) return false;
    for (s, 0..) |ch, i| {
        if (ch == '_') {
            if (s[i - 1] == '_') return false;
            continue;
        }
        if (!std.ascii.isDigit(ch)) return false;
        out.appendAssumeCapacity(ch);
    }
    return true;
}

/// ``chat_template_kwargs.thinking`` as a switch: a bool, or DeepSeek's ``{"type": "enabled" | "disabled"}``.
fn thinkingSwitch(v: ?Value) ?bool {
    const value = v orelse return null;
    if (value == .bool) return value.bool;
    if (value == .object) if (value.get("type")) |t| if (t == .string) {
        if (std.mem.eql(u8, t.string, "enabled")) return true;
        if (std.mem.eql(u8, t.string, "disabled")) return false;
    };
    return null;
}

pub const Thinking = struct { effort: ?[]const u8 = null, enable: ?bool = null };

/// ``thinking_fields``: a request's effort and thinking switch where it sets them.
pub fn thinkingFields(cx: *Cx, body: Value, levels: []const []const u8) errors.Refused!Thinking {
    var out: Thinking = .{};
    const raw = body.get("chat_template_kwargs");
    const kwargs: ?Value = if (raw != null and raw.?.truthy()) raw.? else null;
    const kw_object = kwargs == null or kwargs.? == .object;
    var enable: ?Value = if (kwargs) |k| k.get("enable_thinking") else null;
    const has_enable = kwargs != null and kwargs.?.has("enable_thinking");
    if (kw_object and !has_enable) if (thinkingSwitch(if (kwargs) |k| k.get("thinking") else null)) |sw| {
        enable = .{ .bool = sw };
    };
    var effort = body.field("reasoning_effort");
    if (effort == null and kw_object) if (kwargs) |k| {
        effort = k.field("reasoning_effort");
    };
    if (effort) |e| {
        if (e != .string or !isEffort(e.string)) return cx.refuse("reasoning_effort must be none, minimal, low, medium, high, xhigh or max");
        out.effort = coerceEffort(e.string, levels);
        out.enable = !std.mem.eql(u8, e.string, "none");
    }
    if (kw_object) if (enable) |on| {
        out.enable = on.truthy();
        if (out.enable.? and out.effort != null and std.mem.eql(u8, out.effort.?, "none")) out.effort = null;
    };
    return out;
}

fn isEffort(s: []const u8) bool {
    for (efforts) |e| if (std.mem.eql(u8, e, s)) return true;
    return false;
}

fn order(name: []const u8) ?usize {
    for (effort_order, 0..) |e, i| if (std.mem.eql(u8, e, name)) return i;
    return null;
}

/// The nearest level the template names, ties going higher; xhigh and none stay.
pub fn coerceEffort(effort: []const u8, levels: []const []const u8) []const u8 {
    if (levels.len == 0) {
        if (std.mem.eql(u8, effort, "high") or std.mem.eql(u8, effort, "max")) return "xhigh";
        if (std.mem.eql(u8, effort, "minimal")) return "low";
        return effort;
    }
    for (levels) |l| if (std.mem.eql(u8, l, effort)) return effort;
    if (std.mem.eql(u8, effort, "xhigh") or std.mem.eql(u8, effort, "none")) return effort;
    const want = order(effort) orelse return effort;
    var best: []const u8 = effort;
    var best_key: [2]usize = .{ std.math.maxInt(usize), std.math.maxInt(usize) };
    for (levels) |l| {
        const at = order(l) orelse continue;
        const key: [2]usize = .{ if (at > want) at - want else want - at, at };
        if (key[0] < best_key[0] or (key[0] == best_key[0] and key[1] < best_key[1])) {
            best = l;
            best_key = key;
        }
    }
    return best;
}

/// The efforts a chat template names in quotes (``effort_levels``).
pub fn effortLevels(a: Allocator, template: []const u8) Allocator.Error![]const []const u8 {
    var found: std.ArrayList([]const u8) = .empty;
    for (effort_order) |name| {
        var at: usize = 0;
        while (std.mem.indexOfPos(u8, template, at, name)) |i| : (at = i + 1) {
            if (i == 0 or i + name.len >= template.len) continue;
            const open = template[i - 1];
            const close = template[i + name.len];
            if ((open == '\'' or open == '"') and (close == '\'' or close == '"')) {
                try found.append(a, name);
                break;
            }
        }
    }
    return found.items;
}

const api = @import("engine_api");
pub fn probabilityOptions(cx: *Cx, body: Value, chat: bool, allow_logprobs: bool) errors.Refused!api.LogprobsConfig {
    if (body.field("n")) |n| if (n != .int or !std.mem.eql(u8, n.int, "1")) return cx.refuse("n must be 1; multiple choices are not supported");
    var cfg: api.LogprobsConfig = .{};
    const enabled = body.field("logprobs");
    if (enabled) |e| {
        if (e == .bool) cfg.enabled = e.bool else if (chat) return cx.refuse("logprobs must be a boolean or null") else {
            const n = e.int64() orelse -1;
            if (n < 0 or n > 20) return cx.refuse("logprobs must be a boolean, an integer between 0 and 20, or null");
            cfg = .{ .enabled = true, .top_k = @intCast(n) };
        }
    }
    if (body.field("top_logprobs")) |top| {
        const n = top.int64();
        if (n == null or n.? < 0 or n.? > 20) return cx.refuse("top_logprobs must be an integer between 0 and 20, or null");
        if (!cfg.enabled or enabled.? != .bool) return cx.refuse("top_logprobs requires logprobs: true");
        cfg.top_k = @intCast(n.?);
    }
    if (cfg.enabled and !allow_logprobs) return cx.refuse("logprobs are not supported by this model or backend");
    return cfg;
}

fn finite(v: Value) ?f64 {
    if (v != .int and v != .float) return null;
    const f = v.float64() orelse return null;
    return if (std.math.isFinite(f)) f else null;
}

fn parseLogitBias(cx: *Cx, v: Value, size: u32) errors.Refused![]const api.logits_processor.Bias {
    if (v != .object or v.object.count() > 4096) return cx.refuse("logit_bias must be an object with at most 4096 entries");
    const list = try cx.a.alloc(api.logits_processor.Bias, v.object.count());
    var seen: std.AutoHashMapUnmanaged(u32, void) = .empty;
    for (v.object.keys(), v.object.values(), list) |key, value, *entry| {
        for (key) |b| if (!std.ascii.isDigit(b)) return cx.refuse("logit_bias keys must be decimal token ids");
        const id = std.fmt.parseInt(u32, key, 10) catch return cx.refuse("invalid logit_bias token id");
        if (id >= size or (try seen.getOrPut(cx.a, id)).found_existing) return cx.refuse("out-of-range or duplicate logit_bias token id");
        const bias = finite(value) orelse return cx.refuse("logit_bias must contain finite numbers");
        if (@abs(bias) > 100) return cx.refuse("logit_bias must be between -100 and 100");
        entry.* = .{ .id = id, .value = @floatCast(bias) };
    }
    return list;
}
fn parseAllowedTokenIds(cx: *Cx, v: Value, size: u32) errors.Refused![]const u32 {
    if (v != .array or v.array.len == 0) return cx.refuse("allowed_token_ids must be a non-empty array");
    const ids = try cx.a.alloc(u32, v.array.len);
    for (v.array, ids) |value, *slot| {
        const id = value.int64() orelse -1;
        if (id < 0 or id >= size) return cx.refuse("allowed_token_ids must contain valid token ids");
        slot.* = @intCast(id);
    }
    return ids;
}

fn parseSoareverix(cx: *Cx, v: Value, size: u32, cfg: *api.LogitControl) errors.Refused!void {
    if (v != .object) return cx.refuse("soareverix must be an object");
    for (v.object.keys(), v.object.values()) |k, x| {
        if (std.mem.eql(u8, k, "alpha")) {
            cfg.alpha = finite(x) orelse return cx.refuse("alpha must be finite");
            if (cfg.alpha <= 0) return cx.refuse("alpha must be positive");
        } else if (std.mem.eql(u8, k, "beta")) {
            cfg.beta = finite(x) orelse return cx.refuse("beta must be finite");
            if (cfg.beta < 0) return cx.refuse("beta must be nonnegative");
        } else if (std.mem.eql(u8, k, "choice_weights")) {
            if (x != .array or x.array.len == 0) return cx.refuse("choice_weights must be a non-empty array");
            const ws = try cx.a.alloc(f64, x.array.len);
            var positive = false;
            for (x.array, ws) |value, *w| {
                w.* = finite(value) orelse return cx.refuse("choice_weights must be finite");
                if (w.* < 0) return cx.refuse("choice_weights must be nonnegative");
                positive = positive or w.* > 0;
            }
            if (!positive) return cx.refuse("choice_weights must include a positive weight");
            cfg.choice_weights = ws;
        } else if (std.mem.eql(u8, k, "step_allowed_token_ids")) {
            if (x != .array or x.array.len > 64) return cx.refuse("step_allowed_token_ids must be an array of at most 64 steps");
            const steps = try cx.a.alloc([]const u32, x.array.len);
            for (steps, x.array) |*step, value| step.* = try parseAllowedTokenIds(cx, value, size);
            cfg.step_allowed_token_ids = steps;
        } else if (std.mem.eql(u8, k, "step_logit_biases")) {
            if (x != .array or x.array.len > 64) return cx.refuse("step_logit_biases must be an array of at most 64 steps");
            const steps = try cx.a.alloc([]const api.logits_processor.Bias, x.array.len);
            for (steps, x.array) |*step, value| step.* = try parseLogitBias(cx, value, size);
            cfg.step_logit_biases = steps;
        } else return cx.refuse("unknown soareverix field");
    }
}
pub const control_fields = [_][]const u8{ "logit_bias", "allowed_token_ids", "soareverix" };
pub fn logitControl(cx: *Cx, body: Value, size: u32) errors.Refused!api.LogitControl {
    var cfg: api.LogitControl = .{};
    if (body.field("logit_bias")) |v| cfg.logit_bias = try parseLogitBias(cx, v, size);
    if (body.field("allowed_token_ids")) |v| cfg.allowed_token_ids = try parseAllowedTokenIds(cx, v, size);
    if (body.field("soareverix")) |v| try parseSoareverix(cx, v, size, &cfg);
    return cfg;
}

const media = [_][]const u8{ "image", "images", "image_url", "input_image", "audio", "input_audio", "video", "video_url" };

/// ``validate_modalities``: text in, text out.
pub fn validateModalities(cx: *Cx, body: Value) errors.Refused!void {
    for (media) |k| if (json.truthyField(body, k)) return cx.refuse("this server accepts and produces text only; image, audio and video are unsupported");
    const modalities = body.field("modalities") orelse return;
    if (modalities == .array and modalities.array.len == 1 and modalities.array[0] == .string and std.mem.eql(u8, modalities.array[0].string, "text")) return;
    return cx.refuse("this server accepts and produces text only; image, audio and video are unsupported");
}

pub fn hasMedia(message: Value) bool {
    for (media) |k| if (json.truthyField(message, k)) return true;
    return false;
}

test "efforts and numbers" {
    const levels = [_][]const u8{ "low", "medium", "xhigh" };
    try std.testing.expectEqualStrings("xhigh", coerceEffort("high", &levels));
    try std.testing.expectEqualStrings("low", coerceEffort("minimal", &levels));
    try std.testing.expectEqualStrings("xhigh", coerceEffort("max", &.{}));
    try std.testing.expectEqual(@as(?f64, 1000.5), pyFloat(" 1_000.5 "));
    try std.testing.expect(pyFloat("1__0") == null and pyFloat(".") == null);
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expectEqualStrings("-12", (try pyIntText(arena.allocator(), " -0_12 ")).?);
    try std.testing.expect(try pyIntText(arena.allocator(), "8.0") == null);
}
