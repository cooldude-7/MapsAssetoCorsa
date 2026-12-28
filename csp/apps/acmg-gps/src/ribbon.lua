-- The line on the road: evenly spaced samples of the route ahead, moved into the driving lane,
-- with the corners rounded and the height taken from the real road surface. Samples are kept, so
-- each frame only works out the few that are new. No CSP calls: `ground` is passed in.
local M = {}
local sqrt, max, min, floor, ceil, abs = math.sqrt, math.max, math.min, math.floor, math.ceil, math.abs

M.STEP = 3 -- metres between samples
M.WIDTH = 0.6
M.TURN_M = 90 -- the line changes colour this far before a turn
M.LIFT = 0.05
local ROUND_M = 7 -- corners are rounded over this much on each side
local SHADES = 10 -- steps of fading

local Ribbon = {}
Ribbon.__index = Ribbon

-- opts: lane (metres right of the centre on two-way roads), ground(x, y, z) -> height or nil
function M.new(route, opts)
  return setmetatable({
    route = route, lane = opts.lane or 1.7, ground = opts.ground,
    x = {}, y = {}, z = {}, rx = {}, rz = {}, settled = {}, last = floor(route.length / M.STEP),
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
  for i = first, last do
    if not self.x[i] then self:_sample(i) end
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

-- The runs of samples to draw with one colour each: {from, to, alpha, warn}. The line fades in
-- just ahead of the car and out towards `range`.
function Ribbon:runs(s, first, last, range, out)
  local n = 0
  local lastShade, lastWarn
  for i = first, last - 1 do
    local d = i * M.STEP - s
    local a = min(1, max(0, (d - 1) / 14)) * min(1, max(0, (range - d) / (range * 0.45)))
    local shade = ceil(a * SHADES)
    local w = floor(M.warning(self.route, i * M.STEP) * 3 + 0.5)
    if shade ~= lastShade or w ~= lastWarn then
      n = n + 1
      out[n] = out[n] or {}
      out[n].from, out[n].alpha, out[n].warn = i, shade / SHADES, w / 3
      lastShade, lastWarn = shade, w
    end
    out[n].to = i + 1
  end
  return n
end

return M
