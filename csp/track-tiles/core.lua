--[[
  Tile streaming, decision logic only: which tiles to load, show, hide and drop, and in what
  order. Pure Lua (no ac.*, no ui.*, no clock), so tests/test_stream_tiles.py runs it outside
  the game. runtime.lua does what this module decides. Format and rules: docs/tile_streaming.md.

  An "item" is one tile KN5: { id, kind, x0, z0, x1, z1, load, unload, mb }: its true bounds in
  the ground plane, the distances to load and unload it at (metres), and its size.
]]

local M = {}

M.NONE, M.LOADING, M.READY, M.SHOWN, M.HIDDEN, M.FAILED = 0, 1, 2, 3, 4, 5

M.DEFAULTS = {
  leadS = 6, -- look this many seconds ahead along the driving direction
  maxAheadM = 400, -- but at most this far
  minSpeed = 3, -- m/s; slower than this the direction means nothing
  behindFactor = 1.5, -- tiles behind the car queue as if they were this much farther
  scanS = 0.1, -- distances are checked this often
  maxInflight = 2, -- loads running at once
  showPerFrame = 1,
  burstInflight = 4, -- after a start or a teleport, until everything near is there
  burstShowPerFrame = 4,
  burstMaxS = 20,
  dropDelayFrames = 3, -- frames between hiding a tile and removing it
  dropGapS = 0.25, -- at most one removal per this long
  retryS = 5, -- first retry of a failed load; doubles each time
  maxTries = 3,
  timeoutS = 30, -- a load that never answers frees its slot after this
  lateM = 120, -- a tile still missing this close to the car counts as late
  canDrop = true, -- false: keep loaded tiles hidden instead of removing them
  teleportM = 60,
}

local function max(a, b) return a > b and a or b end
local function min(a, b) return a < b and a or b end

-- Distance from a point to an item's rectangle (0 inside it).
function M.boxDistance(t, x, z)
  local dx = max(max(t.x0 - x, x - t.x1), 0)
  local dz = max(max(t.z0 - z, z - t.z1), 0)
  return math.sqrt(dx * dx + dz * dz)
end

-- Distance from the segment a-b to an item's rectangle, sampled every 40 m or less.
function M.segmentDistance(t, ax, az, bx, bz)
  local dx, dz = bx - ax, bz - az
  local n = math.ceil(math.sqrt(dx * dx + dz * dz) / 40)
  local best = M.boxDistance(t, ax, az)
  for k = 1, n do
    best = min(best, M.boxDistance(t, ax + dx * k / n, az + dz * k / n))
  end
  return best
end

-- Where the car will be in leadS seconds (at most maxAheadM away).
function M.lookAhead(cfg, x, z, vx, vz)
  local v = math.sqrt(vx * vx + vz * vz)
  if v < cfg.minSpeed then return x, z end
  local d = min(v * cfg.leadS, cfg.maxAheadM)
  return x + vx / v * d, z + vz / v * d
end

-- True when the car moved farther in one frame than it can drive.
function M.isTeleport(cfg, x0, z0, x1, z1, speed, dt)
  local dx, dz = x1 - x0, z1 - z0
  return math.sqrt(dx * dx + dz * dz) > max(cfg.teleportM, 3 * speed * dt)
end

-- Lower comes first. The tile you reach soonest wins; tiles behind you wait.
function M.priority(cfg, t, x, z, ax, az)
  local here, ahead = M.boxDistance(t, x, z), M.segmentDistance(t, x, z, ax, az)
  local p = min(here, ahead + 0.25 * here)
  if (ax ~= x or az ~= z) and here > 0 then
    local cx, cz = (t.x0 + t.x1) / 2 - x, (t.z0 + t.z1) / 2 - z
    if cx * (ax - x) + cz * (az - z) < 0 then p = here * cfg.behindFactor end
  end
  return p
end

function M.new(items, overrides)
  local cfg = {}
  for k, v in pairs(M.DEFAULTS) do cfg[k] = v end
  for k, v in pairs(overrides or {}) do cfg[k] = v end
  local st = { cfg = cfg, items = items, s = {}, want = {}, token = {}, tries = {}, retryAt = {},
    since = {}, hideFrame = {}, isLate = {}, order = {}, prio = {}, frame = 0, nextScan = 0,
    nextDrop = 0, inflight = 0, late = 0, failures = 0, timeouts = 0, loads = 0, drops = 0,
    burstUntil = cfg.burstMaxS, burst = true }
  for i = 1, #items do
    st.s[i], st.token[i], st.tries[i], st.retryAt[i] = M.NONE, 0, 0, 0
  end
  return st
end

-- Session start, restart or teleport: everything near is needed at once.
function M.startBurst(st, now)
  st.burst, st.burstUntil, st.nextScan = true, now + st.cfg.burstMaxS, now
end

local function scan(st, f, now)
  local cfg, items = st.cfg, st.items
  local ax, az = M.lookAhead(cfg, f.x, f.z, f.vx, f.vz)
  local order, n, missing = st.order, 0, false
  for k = #order, 1, -1 do order[k] = nil end
  for i = 1, #items do
    local t = items[i]
    local here = M.boxDistance(t, f.x, f.z)
    -- Cheap test first: most tiles of a town are far from both the car and its path.
    local need = here
    if here > t.load and here <= t.unload + cfg.maxAheadM then
      need = M.segmentDistance(t, f.x, f.z, ax, az)
    end
    if need <= t.load then
      st.want[i] = true
    elseif need > t.unload then
      st.want[i] = false
    end -- between the two radii: keep the last decision (hysteresis)
    if st.want[i] and st.s[i] ~= M.SHOWN then
      n = n + 1
      order[n] = i
      st.prio[i] = M.priority(cfg, t, f.x, f.z, ax, az)
      if here < t.load then missing = missing or st.s[i] ~= M.FAILED end
    end
    if here < cfg.lateM and st.s[i] ~= M.SHOWN then
      if not st.isLate[i] and not st.burst then
        st.isLate[i] = true
        st.late = st.late + 1
      end
    elseif st.s[i] == M.SHOWN then
      st.isLate[i] = false
    end
  end
  table.sort(order, function (a, b)
    if st.prio[a] ~= st.prio[b] then return st.prio[a] < st.prio[b] end
    return a < b
  end)
  if st.burst and (not missing or now > st.burstUntil) then st.burst = false end
end

--[[ One frame. f = { x, z, vx, vz } (car position and velocity in the ground plane).
  Returns a list of { op, item index, token }:
    load  start loading; answer with M.loaded(st, index, token, ok, now)
    show  make the loaded tile visible (and hide its simple stand-in)
    hide  bring the stand-in back and hide the tile
    drop  remove the hidden tile for good ]]
function M.step(st, f, now)
  local cfg, out = st.cfg, {}
  st.frame = st.frame + 1
  if now >= st.nextScan then
    st.nextScan = now + cfg.scanS
    for i = 1, #st.items do
      if st.s[i] == M.LOADING and now - st.since[i] > cfg.timeoutS then
        st.timeouts = st.timeouts + 1
        M.loaded(st, i, st.token[i], false, now)
      end
    end
    scan(st, f, now)
  end

  local shows = st.burst and cfg.burstShowPerFrame or cfg.showPerFrame
  local slots = st.burst and cfg.burstInflight or cfg.maxInflight
  for k = 1, #st.order do
    local i = st.order[k]
    local s = st.s[i]
    if (s == M.READY or s == M.HIDDEN) and shows > 0 then
      shows = shows - 1
      st.s[i] = M.SHOWN
      out[#out + 1] = { 'show', i, st.token[i] }
    elseif (s == M.NONE or (s == M.FAILED and now >= st.retryAt[i] and st.tries[i] < cfg.maxTries))
        and st.inflight < slots then
      st.s[i], st.since[i] = M.LOADING, now
      st.token[i] = st.token[i] + 1
      st.inflight = st.inflight + 1
      out[#out + 1] = { 'load', i, st.token[i] }
    end
  end

  local shown = #out > 0
  for i = 1, #st.items do
    if not st.want[i] then
      if st.s[i] == M.SHOWN then
        st.s[i], st.hideFrame[i] = M.HIDDEN, st.frame
        out[#out + 1] = { 'hide', i, st.token[i] }
      elseif cfg.canDrop and not shown and now >= st.nextDrop
          and (st.s[i] == M.READY or (st.s[i] == M.HIDDEN
            and st.frame - st.hideFrame[i] >= cfg.dropDelayFrames)) then
        st.s[i], st.nextDrop = M.NONE, now + cfg.dropGapS
        st.drops = st.drops + 1
        out[#out + 1] = { 'drop', i, st.token[i] }
      end
    end
  end
  return out
end

-- A load answered. False: the answer is stale (timed out or replaced), throw the node away.
function M.loaded(st, i, token, ok, now)
  if st.token[i] ~= token or st.s[i] ~= M.LOADING then return false end
  st.inflight = st.inflight - 1
  if ok then
    st.s[i], st.tries[i], st.loads = M.READY, 0, st.loads + 1
    return true
  end
  st.failures = st.failures + 1
  st.tries[i] = st.tries[i] + 1
  st.retryAt[i] = now + st.cfg.retryS * 2 ^ (st.tries[i] - 1)
  st.s[i], st.token[i] = M.FAILED, token + 1
  return false
end

-- Forget every tile (its nodes are gone): used when the texture method is changed.
function M.reset(st, now)
  for i = 1, #st.items do
    st.s[i], st.token[i], st.tries[i], st.retryAt[i] = M.NONE, st.token[i] + 1, 0, 0
    st.want[i], st.isLate[i] = false, false
  end
  st.inflight = 0
  M.startBurst(st, now)
end

function M.counts(st)
  local c = { shown = 0, loading = 0, waiting = 0, hidden = 0, failed = 0, mb = 0 }
  for i = 1, #st.items do
    local s = st.s[i]
    if s == M.SHOWN then c.shown = c.shown + 1
    elseif s == M.LOADING then c.loading = c.loading + 1
    elseif s == M.READY or s == M.HIDDEN then c.hidden = c.hidden + 1
    elseif s == M.FAILED then c.failed = c.failed + 1 end
    if s == M.SHOWN or s == M.READY or s == M.HIDDEN then c.mb = c.mb + (st.items[i].mb or 0) end
    if st.want[i] and s == M.NONE then c.waiting = c.waiting + 1 end
  end
  return c
end

-- -------------------------------------------------------------------------------------------
-- Measuring
-- -------------------------------------------------------------------------------------------

local BIN_MS, BINS = 0.5, 400

local function bucket() return { n = 0, sum = 0, worst = 0, over33 = 0, over50 = 0, bins = {} } end

-- "busy" frames have tile work going on (or just finished); "quiet" ones have none.
function M.newStats() return { busy = bucket(), quiet = bucket() } end

function M.addFrame(stats, ms, busy)
  local b = busy and stats.busy or stats.quiet
  b.n, b.sum, b.worst = b.n + 1, b.sum + ms, max(b.worst, ms)
  if ms > 33.4 then b.over33 = b.over33 + 1 end
  if ms > 50 then b.over50 = b.over50 + 1 end
  local k = min(math.floor(ms / BIN_MS), BINS)
  b.bins[k] = (b.bins[k] or 0) + 1
end

function M.percentile(b, q)
  local left = b.n * q
  for k = 0, BINS do
    left = left - (b.bins[k] or 0)
    if left <= 0 and b.n > 0 then return (k + 1) * BIN_MS end
  end
  return b.worst
end

function M.average(b) return b.n > 0 and b.sum / b.n or 0 end

--[[ PASS / OK / FAIL in one line. r = { tiles, broken, loads, drops, late, failures }.
  The worst frame during tile work decides, unless the game is as bad without tile work. ]]
function M.verdict(stats, r)
  if r.broken then return 'FAIL', r.broken end
  if r.tiles == 0 then return 'BASELINE', 'this version loads no tiles; compare its numbers' end
  if r.failures > 0 then return 'FAIL', r.failures .. ' tile loads failed' end
  if r.loads < 10 or r.drops < 5 or stats.busy.n + stats.quiet.n < 3000 then
    return 'KEEP DRIVING', 'not enough tiles loaded and removed yet'
  end
  local worst, quiet = stats.busy.worst, stats.quiet.worst
  local where = string.format('worst frame %.0f ms while loading, %.0f ms otherwise', worst, quiet)
  if worst > 50 and worst <= 1.25 * quiet then
    return 'UNCLEAR', where .. ' (the game stutters without tiles too)'
  end
  if r.late > 0 then return 'FAIL', r.late .. ' tiles came too late; ' .. where end
  if worst <= 33.4 then return 'PASS', where end
  if worst <= 50 then return 'OK', where end
  return 'FAIL', where
end

--[[ Is video memory given back? samples: { vram, held, dropped } in MB, oldest first: the game's
  use, what our loaded tiles should take, and the total removed so far. Compares moments with
  about the same tiles loaded. Returns 'released', 'growing' or 'unknown'. ]]
function M.memoryVerdict(samples)
  local last = samples[#samples]
  if not last then return 'unknown' end
  local seen = false
  for i = 1, #samples - 1 do
    local s = samples[i]
    local dropped = last.dropped - s.dropped
    if dropped >= 60 and math.abs(last.held - s.held) < 10 then
      seen = true
      if last.vram - s.vram < max(40, 0.5 * dropped) then return 'released' end
    end
  end
  return seen and 'growing' or 'unknown'
end

return M
