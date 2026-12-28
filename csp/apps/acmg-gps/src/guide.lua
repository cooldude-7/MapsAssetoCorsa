-- A found route as something to follow: one line with distances, the turns on it with their
-- wording, and the time left. No CSP calls.
local graphlib = require('src/graph')

local M = {}
local sqrt, max, min, abs, deg = math.sqrt, math.max, math.min, math.abs, math.deg

local LOOK_M = 12 -- a turn's angle is measured this far before and after the junction
local MERGE_M = 28 -- two turns the same way this close together are one

local Route = {}
Route.__index = Route

function M.build(graph, found, dest)
  local r = setmetatable({
    graph = graph, dest = dest, x = {}, y = {}, z = {}, s = {}, legs = {}, turns = {}, n = 0,
    turnedAround = false,
  }, Route)
  local count = #found.arcs
  local time = 0
  for i, arc in ipairs(found.arcs) do
    local ei = graphlib.arcEdge(arc)
    local e = graph.edges[ei]
    local fwd = arc % 2 == 1
    local s0, s1 = 0, e.len
    if i == 1 then if fwd then s0 = found.fromS else s1 = found.fromS end end
    if i == count then if fwd then s1 = found.toS else s0 = found.toS end end
    s0, s1 = min(s0, s1), max(s0, s1)
    local leg = {
      arc = arc, edge = ei, name = e.name, speed = e.speed, ring = e.ring, oneway = e.oneway,
      s0 = r.n > 0 and r.s[r.n] or 0, t0 = time, against = e.oneway and not fwd,
    }
    r.against = r.against or leg.against
    r:_add(graphlib.at(e, fwd and s0 or s1))
    if fwd then
      for k = 1, e.n do if e.s[k] > s0 and e.s[k] < s1 then r:_add(e.px[k], e.py[k], e.pz[k]) end end
    else
      for k = e.n, 1, -1 do if e.s[k] > s0 and e.s[k] < s1 then r:_add(e.px[k], e.py[k], e.pz[k]) end end
    end
    r:_add(graphlib.at(e, fwd and s1 or s0))
    leg.s1 = r.s[r.n]
    time = time + (leg.s1 - leg.s0) / e.speed
    leg.t1 = time
    r.legs[i] = leg
  end
  if r.n == 1 then -- already standing on the destination
    r.x[2], r.y[2], r.z[2], r.s[2], r.n = r.x[1], r.y[1], r.z[1], 0, 2
  end
  r.length = r.s[r.n]
  r.time = time
  r:_turns()
  return r
end

function Route:_add(x, y, z)
  local n = self.n
  if n > 0 then
    local dx, dy, dz = x - self.x[n], y - self.y[n], z - self.z[n]
    local d = sqrt(dx * dx + dy * dy + dz * dz)
    if d < 0.02 then return end
    self.s[n + 1] = self.s[n] + d
  else
    self.s[1] = 0
  end
  n = n + 1
  self.x[n], self.y[n], self.z[n], self.n = x, y, z, n
end

-- Index of the piece of line holding distance s (hint: a nearby index from last time).
function Route:index(s, hint)
  local list, n = self.s, self.n
  if hint and hint >= 1 and hint < n and list[hint] <= s then
    for i = hint, min(hint + 6, n - 1) do
      if s <= list[i + 1] then return i end
    end
  end
  local lo, hi = 1, n
  while hi - lo > 1 do
    local mid = math.floor((lo + hi) / 2)
    if list[mid] <= s then lo = mid else hi = mid end
  end
  return lo
end

-- Point at distance s, and the index it was found at.
function Route:at(s, hint)
  s = max(0, min(s, self.length))
  local i = self:index(s, hint)
  local t = (s - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-9)
  t = max(0, min(1, t))
  return self.x[i] + t * (self.x[i + 1] - self.x[i]), self.y[i] + t * (self.y[i + 1] - self.y[i]),
    self.z[i] + t * (self.z[i + 1] - self.z[i]), i
end

function Route:legAt(s)
  local lo, hi = 1, #self.legs
  while lo < hi do
    local mid = math.floor((lo + hi + 1) / 2)
    if self.legs[mid].s0 <= s then lo = mid else hi = mid - 1 end
  end
  return self.legs[lo], lo
end

-- Seconds to the end from distance s, at the roads' own speeds.
function Route:timeLeft(s)
  local leg = self:legAt(s)
  local t = leg.t0 + max(0, s - leg.s0) / leg.speed
  local turns = 0
  for _, turn in ipairs(self.turns) do
    if turn.s > s and turn.type ~= 'arrive' then turns = turns + 4 end
  end
  return max(0, self.time - t) + turns
end

-- Signed angle in degrees between two directions, + to the right.
function M.angle(ax, az, bx, bz)
  return deg(math.atan2(ax * bz - az * bx, ax * bx + az * bz))
end

local function side(a) return a > 0 and 'right' or 'left' end

function Route:_dir(s0, s1)
  local x0, _, z0 = self:at(s0)
  local x1, _, z1 = self:at(s1)
  return x1 - x0, z1 - z0
end

-- The street a leg leads onto: its own name, or the next named one a little further on.
function Route:_nameFrom(i)
  local from = self.legs[i].s0
  while self.legs[i] and self.legs[i].s0 - from < 80 do
    if self.legs[i].name ~= '' and not self.legs[i].ring then return self.legs[i].name end
    i = i + 1
  end
  return ''
end

function Route:_turns()
  local g, legs = self.graph, self.legs
  local first = legs[1]
  local i = 1
  while i < #legs do
    local a, b = legs[i], legs[i + 1]
    local s = a.s1
    if b.ring and not a.ring then
      -- a roundabout: count the ways out up to ours
      local exits, k = 0, i + 1
      while k < #legs and legs[k].ring do
        for _, arc in ipairs(g.out[g:to(legs[k].arc)]) do
          if not g.edges[graphlib.arcEdge(arc)].ring then exits = exits + 1 break end
        end
        k = k + 1
      end
      if legs[k].ring then
        i = k -- the destination is on the roundabout itself
      else
        local ax, az = self:_dir(max(0, s - 25), s)
        local bx, bz = self:_dir(legs[k].s0, min(self.length, legs[k].s0 + 25))
        self:_turn({ s = s, type = 'roundabout', exit = max(1, exits), angle = M.angle(ax, az, bx, bz),
          name = self:_nameFrom(k), out = legs[k].s0 })
        i = k
      end
    else
      self:_junction(i, a, b, s)
      i = i + 1
    end
  end
  local last = legs[#legs]
  self.turns[#self.turns + 1] = { s = self.length, type = 'arrive', angle = 0, name = last.name }
  self.startName = first.name
end

function Route:_junction(i, a, b, s)
  local g = self.graph
  if b.arc == graphlib.reverse(a.arc) then
    return self:_turn({ s = s, type = 'uturn', angle = 180, name = b.name })
  end
  local out = g.out[g:to(a.arc)]
  local back = graphlib.reverse(a.arc)
  local ax, az = self:_dir(max(0, s - LOOK_M), s)
  local bx, bz = self:_dir(s, min(self.length, s + LOOK_M))
  local angle = M.angle(ax, az, bx, bz)
  local choices, straighter, close = b.against and 1 or 0, false, false
  local lx, lz = g:arriveDir(a.arc)
  for _, arc in ipairs(out) do
    if arc ~= back then
      choices = choices + 1
      if arc ~= b.arc then
        local ox, oz = g:leaveDir(arc)
        local other = M.angle(lx, lz, ox, oz)
        if abs(other) < abs(angle) - 3 then straighter = true end
        if abs(other - angle) < 35 then close = true end
      end
    end
  end
  if choices < 2 then
    -- no choice, but it can be the second half of a turn across a divided road
    local last = self.turns[#self.turns]
    if last and abs(angle) >= 40 and s - last.s < MERGE_M and last.angle * angle > 0 and last.type ~= 'roundabout' then
      self:_turn({ s = s, type = 'turn', angle = angle, name = self:_nameFrom(i + 1) })
    end
    return
  end
  local name = self:_nameFrom(i + 1)
  local renamed = b.name ~= '' and b.name ~= a.name
  local size = abs(angle)
  if size >= 40 then
    if size < 60 and not renamed and not straighter then return end -- the road itself bends
    self:_turn({ s = s, type = size > 115 and 'sharp' or 'turn', angle = angle, name = name })
  elseif size >= 18 and (straighter or close) then
    self:_turn({ s = s, type = 'keep', angle = angle, name = name })
  elseif renamed and a.name ~= '' then
    self:_turn({ s = s, type = 'straight', angle = 0, name = name })
  end
end

function Route:_turn(t)
  local last = self.turns[#self.turns]
  if last and last.type ~= 'straight' and last.type ~= 'roundabout' and t.type ~= 'straight'
      and t.type ~= 'roundabout' and t.type ~= 'uturn' and last.type ~= 'uturn'
      and t.s - last.s < MERGE_M and last.angle * t.angle > 0 then
    -- left and left again across a divided road is one U-turn, two half turns are one turn
    last.angle = last.angle + t.angle
    last.type = abs(last.angle) > 155 and 'uturn' or abs(last.angle) > 115 and 'sharp' or 'turn'
    last.name = t.name
    return
  end
  self.turns[#self.turns + 1] = t
end

-- The next turn after s and its number.
function Route:nextTurn(s, hint)
  for i = hint or 1, #self.turns do
    if self.turns[i].s > s then return self.turns[i], i end
  end
  return self.turns[#self.turns], #self.turns
end

local ORDINALS = { '1st', '2nd', '3rd', '4th', '5th', '6th', '7th', '8th' }

-- "Turn right", "Dundas Street"
function M.words(turn)
  local name = turn.name or ''
  if turn.type == 'arrive' then return 'Arrive', name end
  if turn.type == 'uturn' then return 'Make a U-turn', name end
  if turn.type == 'straight' then return 'Continue', name end
  if turn.type == 'keep' then return 'Keep ' .. side(turn.angle), name end
  if turn.type == 'sharp' then return 'Sharp ' .. side(turn.angle), name end
  if turn.type == 'roundabout' then
    return 'Roundabout, ' .. (ORDINALS[turn.exit] or turn.exit .. 'th') .. ' exit', name
  end
  return 'Turn ' .. side(turn.angle), name
end

-- Nearest place on the line to x, z between distances lo and hi: s, distance away, direction there.
function Route:project(x, z, lo, hi, hint)
  local i = self:index(max(0, lo), hint and max(1, hint - 12))
  local bs, bd, bx, bz, bi = nil, math.huge, 0, 0, i
  while i < self.n and self.s[i] <= hi do
    local x0, z0 = self.x[i], self.z[i]
    local dx, dz = self.x[i + 1] - x0, self.z[i + 1] - z0
    local ll = dx * dx + dz * dz
    local t = ll > 0 and max(0, min(1, ((x - x0) * dx + (z - z0) * dz) / ll)) or 0
    local ex, ez = x0 + t * dx - x, z0 + t * dz - z
    local d = ex * ex + ez * ez
    if d < bd then
      local l = sqrt(max(ll, 1e-12))
      bd, bs, bx, bz, bi = d, self.s[i] + t * (self.s[i + 1] - self.s[i]), dx / l, dz / l, i
    end
    i = i + 1
  end
  return bs, sqrt(bd), bx, bz, bi
end

return M
