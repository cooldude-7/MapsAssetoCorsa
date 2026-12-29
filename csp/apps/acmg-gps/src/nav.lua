-- What the GPS is doing: finding a route, following it, noticing a wrong turn, a car going the
-- wrong way, a teleport and the arrival. No CSP calls: the app feeds it the car once a frame.
local graphlib = require('src/graph')
local routelib = require('src/route')
local guidelib = require('src/guide')

local M = {}
local sqrt, max, min = math.sqrt, math.max, math.min

M.OFF_ROUTE_M = 22 -- further than this from the line...
M.OFF_ROUTE_S = 0.7 -- ...for this long is a wrong turn
M.WRONG_WAY_S = 1.5 -- driving against the line this long shows a warning...
M.WRONG_WAY_REROUTE_S = 5 -- ...and this long looks for a way on from here
M.ARRIVE_M = 18
M.ARRIVED_SHOW_S = 10
M.FAILED_SHOW_S = 12
M.NOTE_SHOW_S = 8
M.JOIN_M = 25 -- a line starting further from the car than this has to be driven to first
M.OTHER_GOAL_M = 40 -- a road this much further from the place than the nearest will do as well
M.SNAP_LIMIT_M = 600
M.SEARCH_MS = 1.5
local REROUTE_GAP_S = 1.5
local MOVING_MS = 3
local JUMP_M = 45 -- a car that moved this much more than it could have in a frame was teleported

local Nav = {}
Nav.__index = Nav

-- clock (optional) keeps a search under SEARCH_MS a frame.
function M.new(graph, log, clock)
  return setmetatable({
    graph = graph, router = routelib.new(graph), log = log or function () end, clock_ = clock,
    state = 'idle', -- idle, routing, driving, arrived, failed
    s = 0, clock = 0, reroutes = 0, budget = 500,
  }, Nav)
end

-- dest: {label, x, y, z, edge?, s?}
function Nav:go(dest)
  self.dest, self.route, self.warning = dest, nil, nil
  self.state, self.wanted, self.reason, self.tries = 'routing', true, 'new destination', 0
  self.router.busy = false
  self.goals = self:roadsAt(dest)
end

function Nav:clear()
  self.dest, self.route, self.warning, self.wanted = nil, nil, nil, nil
  self.state, self.router.busy = 'idle', false
end

function Nav:roadsAt(dest)
  local g = self.graph
  if dest.edge and g.edges[dest.edge] and dest.s then return { { edge = dest.edge, s = dest.s } } end
  if dest.edge and g.edges[dest.edge] then
    local radius = 60
    while radius < 4000 do
      for _, c in ipairs(g:near(dest.x, dest.z, radius)) do
        if c.edge == dest.edge then return { { edge = c.edge, s = c.s } } end
      end
      radius = radius * 3
    end
  end
  local out = {}
  for _, c in ipairs(g:nearest(dest.x, dest.z, M.SNAP_LIMIT_M)) do
    if #out < 3 and (#out == 0 or c.dist < out[1].dist + M.OTHER_GOAL_M) then
      out[#out + 1] = { edge = c.edge, s = c.s, dist = c.dist }
    end
  end
  return out
end

function Nav:_fail(text)
  self.log('no route to ' .. tostring(self.dest and self.dest.label) .. ': ' .. text)
  self.state, self.message, self.route, self.wanted = 'failed', text, nil, nil
  self.until_ = self.clock + M.FAILED_SHOW_S
end

function Nav:_want(reason)
  if self.wanted or self.router.busy then return end
  if self.clock - (self.lastRoute or -99) < REROUTE_GAP_S then return end
  self.wanted, self.reason, self.tries = true, reason, 0
  self.reroutes = self.reroutes + 1
end

-- One step of finding a route. The old line stays until the new one is ready.
function Nav:_search(car)
  if self.wanted then
    self.wanted = nil
    self.starts = self.graph:snapCar(car.x, car.y, car.z, car.hx, car.hz, M.SNAP_LIMIT_M)
    if #self.starts == 0 then return self:_fail('You are too far from any road on this map.') end
    if #self.goals == 0 then return self:_fail('That place is too far from any road on this map.') end
    self.pairs = {} -- the best guess first, then the runners-up on another road
    for gi = 1, #self.goals do
      for si = 1, min(3, #self.starts) do
        if si == 1 or self.starts[si].dist < self.starts[1].dist + 30 then
          self.pairs[#self.pairs + 1] = { self.starts[si], self.goals[gi] }
        end
      end
    end
    self:_joinUp(car)
    self.pair, self.frames, self.anyWay = 0, 0, false
    self.hx, self.hz = car.hx, car.hz
    self:_nextPair()
  end
  if not self.router.busy then return end
  self.frames = self.frames + 1
  local got = self.router:step(self.budget, self.clock_, M.SEARCH_MS)
  if got == 'busy' then return end
  if got == 'none' then
    if self:_nextPair() then return end
    return self:_fail('No road on this map leads there from here.')
  end
  local route = guidelib.build(self.graph, got, self.dest)
  self.route, self.state = route, 'driving'
  self.s, self.hint, self.turnHint, self.offFor, self.againstFor = 0, 1, 1, 0, 0
  self.warning = nil
  self.note = route.against and 'No other way: part of this is one-way against you' or nil
  if self.short then
    self.note = 'No road joins up there: the line ends ' .. M.distance(max(10, self.short), self.miles) .. ' away'
  end
  self.joining = sqrt((route.x[1] - car.x) ^ 2 + (route.z[1] - car.z) ^ 2) > M.JOIN_M and self.clock or nil
  self.lastRoute = self.clock
  local ax, az = route:_dir(0, min(route.length, 10))
  self.behind = ax * car.hx + az * car.hz < -0.3 -- it starts by turning around
  self.routedAt = self.clock
  self.log(string.format('route to %s (%s)%s: %.0f m, %d roads, %d turns, %d looked at in %d frames',
    tostring(self.dest.label), self.reason, route.against and ' against a one-way road' or '', route.length, #route.legs, #route.turns,
    self.router.expanded, self.frames))
end

-- The car or the place is on a piece of road that isn't joined to the rest (a car park, a road cut
-- off by the edge of the map): go from, or to, the nearest road that is.
function Nav:_joinUp(car)
  local g = self.graph
  self.short = nil
  for _, p in ipairs(self.pairs) do
    if g.edges[p[1].edge].group == g.edges[p[2].edge].group then return end
  end
  local start, goal = self.starts[1], self.goals[1]
  if g.edges[start.edge].group ~= g.main then start = g:nearestMain(car.x, car.z, M.SNAP_LIMIT_M) end
  if g.edges[goal.edge].group ~= g.main then
    local x, _, z = graphlib.at(g.edges[goal.edge], goal.s)
    goal = g:nearestMain(x, z, M.SNAP_LIMIT_M)
    if goal then self.short = goal.dist end
  end
  if start and goal then self.pairs = { { start, goal } } end
end

function Nav:_nextPair()
  self.pair = self.pair + 1
  local p = self.pairs[self.pair]
  if not p and not self.anyWay then -- by the rules there is no way: try against one-way roads
    self.anyWay, self.pair = true, 1
    p = self.pairs[1]
  end
  if not p then return false end
  self.router:start({ edge = p[1].edge, s = p[1].s, hx = self.hx, hz = self.hz }, p[2], self.anyWay)
  return true
end

-- car: {x, y, z, hx, hz (heading, unit), speed (m/s)}; dt in seconds, 0 while paused.
function Nav:update(car, dt, jumped)
  self.clock = self.clock + dt
  local last = self.lastCar
  if last then
    local d = sqrt((car.x - last.x) ^ 2 + (car.z - last.z) ^ 2)
    if d > JUMP_M + max(car.speed, last.speed) * dt * 2 then jumped = true end
  end
  self.lastCar = self.lastCar or {}
  self.lastCar.x, self.lastCar.z, self.lastCar.speed = car.x, car.z, car.speed

  if self.state == 'idle' then return end
  if self.state == 'arrived' or self.state == 'failed' then
    if self.clock > self.until_ then self:clear() end
    return
  end
  if jumped then
    self.router.busy, self.lastRoute = false, nil
    self.wanted, self.reason, self.tries = true, 'the car was moved', 0
    self.route, self.state = nil, 'routing' -- the old line is somewhere else entirely
  end
  if self.wanted or self.router.busy then self:_search(car) end
  if self.route and self.state == 'driving' then self:_follow(car, dt) end
end

function Nav:_follow(car, dt)
  local r = self.route
  local reach = 40 + car.speed * max(dt, 0.02) * 4
  local s, off, hx, hz, i = r:project(car.x, car.z, self.s - reach, self.s + reach, self.hint)
  if not s then return end
  self.s, self.off, self.hint = s, off, i
  self.turn, self.turnHint = r:nextTurn(s, nil)
  self.toTurn = max(0, self.turn.s - s)
  if self.behind and hx * car.hx + hz * car.hz > 0 then self.behind = false end
  self.left = max(0, r.length - s)
  self.timeLeft = r:timeLeft(s)
  local leg = r:legAt(s)
  self.street = leg.name

  if self.behind then -- the line starts behind the car: that comes before any other turn
    self.turn, self.toTurn = { s = s, type = 'uturn', angle = 180, name = leg.name }, 0
  end

  local straight = sqrt((car.x - r.x[r.n]) ^ 2 + (car.z - r.z[r.n]) ^ 2)
  if self.left < M.ARRIVE_M and off < 30 or straight < M.ARRIVE_M and self.left < 60 then
    self.state, self.message = 'arrived', 'You have arrived'
    self.until_ = self.clock + M.ARRIVED_SHOW_S
    self.route, self.warning, self.router.busy, self.wanted = nil, nil, false, nil
    self.log('arrived at ' .. tostring(self.dest.label))
    return
  end

  if self.joining and (off < M.OFF_ROUTE_M / 2 or self.clock - self.joining > 30) then self.joining = nil end
  if self.joining then
    self.offFor = 0 -- still on the way to where the line starts
  elseif off > M.OFF_ROUTE_M then
    self.offFor = self.offFor + dt
    if self.offFor > M.OFF_ROUTE_S or off > 80 then
      self:_want('left the route')
      self.offFor = 0
    end
  else
    self.offFor = 0
  end

  local against = car.speed > MOVING_MS and hx * car.hx + hz * car.hz < -0.5
  self.againstFor = against and self.againstFor + dt or 0
  if self.againstFor > M.WRONG_WAY_S and off <= M.OFF_ROUTE_M then
    -- against the line on a one-way piece of road is worse than just the wrong direction
    self.warning = leg.oneway and not leg.against and off < 6 and 'Wrong way: one-way road' or 'Turn around when it is safe'
    if self.againstFor > M.WRONG_WAY_REROUTE_S and not (self.behind and self.clock - self.routedAt < 15 and off < 12) then
      self:_want('going the other way')
      self.againstFor = M.WRONG_WAY_S
    end
  else
    self.warning = nil
  end
  if self.note and self.clock - self.routedAt > M.NOTE_SHOW_S then self.note = nil end
end

-- Distances and times as text.
function M.distance(m, miles)
  if miles then
    local ft = m * 3.28084
    if ft < 1000 then return string.format('%d ft', max(0, math.floor(ft / 50 + 0.5) * 50)) end
    return string.format('%.1f mi', m / 1609.34)
  end
  if m < 100 then return string.format('%d m', math.floor(m / 10 + 0.5) * 10) end
  if m < 975 then return string.format('%d m', math.floor(m / 50 + 0.5) * 50) end
  if m < 9950 then return string.format('%.1f km', m / 1000) end
  return string.format('%d km', math.floor(m / 1000 + 0.5))
end

function M.duration(seconds)
  local m = math.floor(seconds / 60 + 0.5)
  if m < 1 then return 'under 1 min' end
  if m < 60 then return m .. ' min' end
  return string.format('%d h %02d', math.floor(m / 60), m % 60)
end

local WINDS = { 'north', 'north-east', 'east', 'south-east', 'south', 'south-west', 'west', 'north-west' }

function M.compass(dx, dz)
  local a = math.deg(math.atan2(dx, -dz))
  return WINDS[math.floor((a + 382.5) / 45) % 8 + 1]
end

return M
