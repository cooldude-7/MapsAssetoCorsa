-- The quickest way over the network: A* over driving directions ("arcs"), with one-way roads and
-- the cost of turning. A search runs in small steps so a long one never holds up a frame.
-- No CSP calls.
local graphlib = require('src/graph')

local M = {}
local sqrt, max, abs = math.sqrt, math.max, math.abs

M.UTURN_S = 20 -- turning around where you start
M.UTURN_NODE_S = 35 -- turning around at a junction
M.DEAD_END_S = 10 -- at the end of a dead end there is nothing else to do
M.AGAINST = 8 -- a one-way road the wrong way counts as this many times longer
local JUNCTION_S = 1.5 -- any junction
local RIGHT_S, LEFT_S = 3, 6 -- turning, where traffic drives on the right (swapped otherwise)
local SHARP_S = 3

local Router = {}
Router.__index = Router

function M.new(graph)
  return setmetatable({ graph = graph, busy = false, keepRight = true }, Router)
end

-- A binary heap in two arrays: priorities and arcs.
local function push(hf, ha, n, f, arc)
  n = n + 1
  local i = n
  while i > 1 do
    local p = (i - i % 2) / 2
    if hf[p] <= f then break end
    hf[i], ha[i] = hf[p], ha[p]
    i = p
  end
  hf[i], ha[i] = f, arc
  return n
end

local function pop(hf, ha, n)
  local topf, topa = hf[1], ha[1]
  local f, a = hf[n], ha[n]
  hf[n], ha[n] = nil, nil
  n = n - 1
  if n > 0 then
    local i = 1
    while true do
      local c = 2 * i
      if c > n then break end
      if c < n and hf[c + 1] < hf[c] then c = c + 1 end
      if hf[c] >= f then break end
      hf[i], ha[i] = hf[c], ha[c]
      i = c
    end
    hf[i], ha[i] = f, a
  end
  return topf, topa, n
end

local GOAL = 0

-- from: {edge, s, hx, hz} (the car's place and heading); to: {edge, s}. `anyWay` also allows
-- one-way roads the wrong way (not roundabouts): where a map ends it cuts through divided roads,
-- and some places can then not be reached, or left, by the rules.
function Router:start(from, to, anyWay)
  local g = self.graph
  local goalEdge = g.edges[to.edge]
  self.from, self.to, self.anyWay = from, to, anyWay
  self.gx, self.goalY, self.gz = graphlib.at(goalEdge, to.s)
  self.cost, self.parent, self.closed = {}, {}, {}
  self.hf, self.ha, self.n = {}, {}, 0
  self.busy, self.expanded, self.total = true, 0, nil
  local e = g.edges[from.edge]
  local x, _, z, k = graphlib.at(e, from.s)
  local dx, dz = e.px[k + 1] - e.px[k], e.pz[k + 1] - e.pz[k]
  local forward = dx * (from.hx or 0) + dz * (from.hz or 0) >= 0
  for dir = 1, e.oneway and not (anyWay and not e.ring) and 1 or 2 do
    local speed = e.oneway and dir == 2 and e.speed / M.AGAINST or e.speed
    local arc = 2 * from.edge - 2 + dir
    local left = dir == 1 and e.len - from.s or from.s
    local turn = (dir == 1) ~= forward and M.UTURN_S or 0
    self:_open(arc, turn + left / speed, nil)
    if from.edge == to.edge then
      local ahead = dir == 1 and to.s - from.s or from.s - to.s
      if ahead >= 0 then self:_goal(turn + ahead / speed, -arc) end -- -arc: never leaves the edge
    end
  end
  self.x, self.z = x, z
end

function Router:_open(arc, cost, parent)
  local old = self.cost[arc]
  if old and old <= cost then return end
  self.cost[arc], self.parent[arc] = cost, parent
  local node = self.graph.nodes[self.graph:to(arc)]
  local dx, dz = node.x - self.gx, node.z - self.gz
  self.n = push(self.hf, self.ha, self.n, cost + sqrt(dx * dx + dz * dz) / self.graph.vmax, arc)
end

function Router:_goal(cost, parent)
  local old = self.cost[GOAL]
  if old and old <= cost then return end
  self.cost[GOAL], self.parent[GOAL] = cost, parent
  self.n = push(self.hf, self.ha, self.n, cost, GOAL)
end

-- Seconds lost going from one arc to the next.
function Router:turnCost(arc, nxt, choices)
  local g = self.graph
  if nxt == graphlib.reverse(arc) then return choices == 1 and M.DEAD_END_S or M.UTURN_NODE_S end
  if choices <= 2 then return 0 end
  local ax, az = g:arriveDir(arc)
  local bx, bz = g:leaveDir(nxt)
  local dot, cross = ax * bx + az * bz, ax * bz - az * bx -- cross > 0: to the right
  if dot > 0.87 then return JUNCTION_S end
  local ea, eb = g.edges[graphlib.arcEdge(arc)], g.edges[graphlib.arcEdge(nxt)]
  if ea.ring or eb.ring then return JUNCTION_S end
  local right = (cross > 0) == self.keepRight
  return JUNCTION_S + (right and RIGHT_S or LEFT_S) + (dot < -0.5 and SHARP_S or 0)
end

function Router:_visit(arc, cost, nxt, choices, slower)
  local e = self.graph.edges[graphlib.arcEdge(nxt)]
  local at = cost + self:turnCost(arc, nxt, choices)
  if graphlib.arcEdge(nxt) == self.to.edge then
    local part = nxt % 2 == 1 and self.to.s or e.len - self.to.s
    self:_goal(at + part / e.speed * slower, { arc, nxt })
  end
  if not self.closed[nxt] then self:_open(nxt, at + e.time * slower, arc) end
end

-- Looks at up to `budget` arcs, or for about `ms` milliseconds if a clock was given. Returns
-- 'busy', 'none' (no way there) or the route: {arcs, fromS, toS, time}.
function Router:step(budget, clock, ms)
  if not self.busy then return 'none' end
  local g = self.graph
  local stop = clock and clock() + ms / 1000
  for count = 1, budget do
    if stop and count % 32 == 0 and clock() > stop then return 'busy' end
    if self.n == 0 then
      self.busy = false
      return 'none'
    end
    local _, arc
    _, arc, self.n = pop(self.hf, self.ha, self.n)
    if arc == GOAL then
      self.busy = false
      return self:_result()
    end
    if not self.closed[arc] then
      self.closed[arc] = true
      self.expanded = self.expanded + 1
      local cost = self.cost[arc]
      local node = g:to(arc)
      local out = g.out[node]
      local against = self.anyWay and g.against[node]
      local choices = #out + (against and #against or 0)
      for i = 1, #out do self:_visit(arc, cost, out[i], choices, 1) end
      if against then
        for i = 1, #against do
          if not g.edges[graphlib.arcEdge(against[i])].ring then
            self:_visit(arc, cost, against[i], choices, M.AGAINST)
          end
        end
      end
    end
  end
  return 'busy'
end

function Router:_result()
  local arcs = {}
  local p = self.parent[GOAL]
  if type(p) == 'number' then
    arcs[1] = -p
  else
    arcs[1] = p[2]
    local arc = p[1]
    while arc do
      arcs[#arcs + 1] = arc
      arc = self.parent[arc]
    end
    for i = 1, math.floor(#arcs / 2) do arcs[i], arcs[#arcs + 1 - i] = arcs[#arcs + 1 - i], arcs[i] end
  end
  return { arcs = arcs, fromS = self.from.s, toS = self.to.s, time = self.cost[GOAL] }
end

-- The whole search at once (tests, and small maps).
function Router:run(from, to, anyWay)
  self:start(from, to, anyWay)
  while true do
    local r = self:step(10000)
    if r ~= 'busy' then return r end
  end
end

return M
