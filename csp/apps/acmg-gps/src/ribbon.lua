-- The line on the road: evenly spaced samples of the route ahead, moved into the driving lane,
-- with the corners rounded and the height taken from the real road surface. Samples are kept, so
-- each frame only works out the few that are new. No CSP calls: `ground` is passed in.
local M = {}
local sqrt, max, min, floor, ceil, abs = math.sqrt, math.max, math.min, math.floor, math.ceil, math.abs

M.STEP = 3 -- metres between samples
M.WIDTH = 0.6
M.TURN_M = 90 -- the line changes colour this far before a turn
M.LIFT = 0.05
M.GRIP = 1.0 -- in g: how hard the car may corner; braking gets a little less
local BRAKE = 0.8 -- of the grip
local BEND = 3 -- samples on each side that a bend is measured over
local G = 9.81
local ROUND_M = 7 -- corners are rounded over this much on each side
local SHADES = 10 -- steps of fading

local Ribbon = {}
Ribbon.__index = Ribbon

-- opts: lane (metres right of the centre on two-way roads), ground(x, y, z) -> height or nil
function M.new(route, opts)
  return setmetatable({
    route = route, lane = opts.lane or 1.7, ground = opts.ground,
    x = {}, y = {}, z = {}, rx = {}, rz = {}, settled = {}, last = floor(route.length / M.STEP),
    bend = {}, allowed = {},
  }, Ribbon)
end

-- The lane offset at s, eased where a two-way road meets a one-way one.
function Ribbon:_lane(s)
  local leg = self.route:legAt(max(0, min(s, self.route.length)))
  return leg.oneway and 0 or self.lane
end

function Ribbon:_sample(i)
  local r = self.route
  local s = i * M.STEP
  local half = min(ROUND_M, s, r.length - s) -- both ends stay where they are
  local x, y, z = 0, 0, 0
  local n = half > 0.5 and 7 or 1
  local hint
  for k = 1, n do
    local at = n == 1 and s or s - half + 2 * half * (k - 1) / (n - 1)
    local px, py, pz, j = r:at(at, hint)
    hint = j
    x, y, z = x + px, y + py, z + pz
  end
  x, y, z = x / n, y / n, z / n
  local ax, _, az = r:at(s - ROUND_M)
  local bx, _, bz = r:at(s + ROUND_M)
  local dx, dz = bx - ax, bz - az
  local d = sqrt(dx * dx + dz * dz)
  if d < 0.5 then -- a U-turn folds back on itself: use the piece ahead
    ax, _, az = r:at(s)
    dx, dz = bx - ax, bz - az
    d = max(sqrt(dx * dx + dz * dz), 1e-6)
  end
  local rx, rz = -dz / d, dx / d -- to the right of the way ahead
  local lane = (self:_lane(s - 10) + self:_lane(s) + self:_lane(s + 10)) / 3
  self.x[i], self.y[i], self.z[i] = x + rx * lane, y, z + rz * lane
  self.rx[i], self.rz[i] = rx, rz
end

-- Makes sure the samples from s to s + range exist; asks the real road for the height of up to
-- `rays` of them. Returns the first and last sample number.
function Ribbon:prepare(s, range, rays)
  local first = max(0, ceil(s / M.STEP))
  local last = min(self.last, floor((s + range) / M.STEP))
  for i = max(0, first - BEND), min(self.last, last + BEND) do
    if not self.x[i] then self:_sample(i) end
  end
  for i = first, last do
    if rays > 0 and self.ground and not self.settled[i] then
      rays = rays - 1
      self.settled[i] = true
      local h = self.ground(self.x[i], self.y[i], self.z[i])
      if h and abs(h - self.y[i]) < 2.5 then self.y[i] = h end
    end
  end
  for i = first - 4, 0, -1 do -- forget what is behind
    if not self.x[i] then break end
    self.x[i], self.y[i], self.z[i], self.rx[i], self.rz[i], self.settled[i] = nil, nil, nil, nil, nil, nil
    self.bend[i], self.allowed[i] = nil, nil
  end
  return first, last
end

-- How far into "turn coming up" the line is at s: 0 (plain colour) to 1. Turns that only say
-- "continue" don't count.
function M.warning(route, s)
  local turn = route:nextTurn(s - 0.01)
  if turn.type == 'straight' or turn.type == 'arrive' then return 0 end
  local d = turn.s - s
  if d > M.TURN_M then return 0 end
  return min(1, (M.TURN_M - d) / 25)
end

-- 1 / radius of the line's bend at sample i.
function Ribbon:_bend(i)
  local k = self.bend[i]
  if k then return k end
  local a, b = max(0, i - BEND), min(self.last, i + BEND)
  if b <= a then return 0 end
  local ax, az, bx, bz = self.rx[a], self.rz[a], self.rx[b], self.rz[b]
  k = abs(math.atan2(ax * bz - az * bx, ax * bx + az * bz)) / ((b - a) * M.STEP)
  self.bend[i] = k
  return k
end

-- Works out the fastest speed (m/s) at each sample that still makes every bend up to `last`.
function Ribbon:speeds(first, last, grip)
  local g = (grip or M.GRIP) * G
  local v2 = 1e9
  for i = last, first, -1 do
    v2 = min(v2 + 2 * BRAKE * g * M.STEP, g / max(self:_bend(i), 1e-6))
    self.allowed[i] = sqrt(v2)
  end
end

-- What to do at sample i when arriving there at `speed`: 0 (fine) to 1 (ease off) to 2 (brake).
function Ribbon:heat(i, speed)
  local over = speed / self.allowed[i]
  return max(0, min(2, (over - 0.88) / 0.12))
end

-- The runs of samples to draw with one colour each: {from, to, alpha, warn, heat}. The line fades
-- in just ahead of the car and out towards `range`. `heat` only with a speed (m/s): how much the
-- car is too fast for that spot, see above.
function Ribbon:runs(s, first, last, range, out, speed, grip)
  local n = 0
  local lastShade, lastWarn, lastHeat
  if speed then self:speeds(first, last, grip) end
  for i = first, last - 1 do
    local d = i * M.STEP - s
    local a = min(1, max(0, (d - 1) / 14)) * min(1, max(0, (range - d) / (range * 0.45)))
    local shade = ceil(a * SHADES)
    local w = floor(M.warning(self.route, i * M.STEP) * 3 + 0.5)
    local h = speed and floor(self:heat(i, speed) * 3 + 0.5) / 3 or false
    if shade ~= lastShade or w ~= lastWarn or h ~= lastHeat then
      n = n + 1
      out[n] = out[n] or {}
      out[n].from, out[n].alpha, out[n].warn = i, shade / SHADES, w / 3
      out[n].heat = h
      lastShade, lastWarn, lastHeat = shade, w, h
    end
    out[n].to = i + 1
  end
  return n
end

return M
