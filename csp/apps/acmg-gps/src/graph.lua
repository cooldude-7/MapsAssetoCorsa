-- The road network of data/acmg_nav.json, indexed for routing, snapping and drawing.
-- AC world metres: x east, y up, z south. No CSP calls.
--
-- File: nodes [[x,y,z]], edges {a, b, name, class, oneway, speed_kmh, pts}, places. Node and edge
-- numbers in the file count from 0; in here everything counts from 1.
--
-- An "arc" is an edge in one driving direction: arc 2e-1 is edge e from a to b, 2e from b to a.
local M = {}

local sqrt, floor, abs, max, min = math.sqrt, math.floor, math.abs, math.max, math.min

local CELL = 64 -- spatial index cell, metres
local PAUSE_EVERY = 64 -- edges between two pauses
local HEADING_M = 10 -- an arc's direction at its ends is measured over this distance
local RING_MAX_M = 400 -- a roundabout's longest way round

local DEFAULT_SPEED = {
  motorway = 100, motorway_link = 60, trunk = 80, trunk_link = 50, primary = 60, primary_link = 50,
  secondary = 60, secondary_link = 45, tertiary = 50, tertiary_link = 40, unclassified = 50,
  residential = 40, living_street = 20, service = 20, track = 20,
}

function M.arcEdge(arc) return floor((arc + 1) / 2) end
function M.arcForward(arc) return arc % 2 == 1 end
function M.reverse(arc) return arc % 2 == 1 and arc + 1 or arc - 1 end

local function key(ix, iz) return (ix + 32768) * 65536 + iz + 32768 end

local function num(v) return type(v) == 'number' and v == v and abs(v) < 1e7 end

local function point(p) return type(p) == 'table' and num(p[1]) and num(p[2]) and num(p[3]) end

local function noPause() end

local Graph = {}
Graph.__index = Graph

-- Builds the index from the parsed file. Returns graph, or nil and what is wrong with the file.
function M.build(data, pause)
  pause = pause or noPause
  if type(data) ~= 'table' then return nil, 'the file is not a JSON object' end
  if data.version ~= 1 then return nil, 'unknown file version ' .. tostring(data.version) end
  if type(data.nodes) ~= 'table' or type(data.edges) ~= 'table' then
    return nil, 'nodes or edges are missing'
  end
  local g = setmetatable({
    nodes = {}, edges = {}, out = {}, against = {}, places = {}, cells = {}, skipped = 0, vmax = 1, length = 0,
  }, Graph)
  for i, p in ipairs(data.nodes) do
    if not point(p) then return nil, 'node ' .. (i - 1) .. ' has no position' end
    g.nodes[i] = { x = p[1], y = p[2], z = p[3] }
    g.out[i] = {}
  end
  local fileEdge = {} -- file edge number -> ours (bad edges are left out)
  for i, e in ipairs(data.edges) do
    if i % PAUSE_EVERY == 0 then pause() end
    local edge = type(e) == 'table' and g:_edge(e)
    if edge then
      g.edges[#g.edges + 1] = edge
      fileEdge[i - 1] = #g.edges
      g:_index(#g.edges, edge)
    else
      g.skipped = g.skipped + 1
    end
  end
  if #g.edges == 0 then return nil, 'there are no usable roads in it' end
  for i, e in ipairs(g.edges) do
    local fwd = 2 * i - 1
    local oa, ob = g.out[e.a], g.out[e.b]
    oa[#oa + 1] = fwd
    if not e.oneway then
      ob[#ob + 1] = fwd + 1
    else
      local against = g.against[e.b] or {}
      g.against[e.b] = against
      against[#against + 1] = fwd + 1
    end
    g.vmax = max(g.vmax, e.speed)
    g.length = g.length + e.len
  end
  pause()
  g:_rings()
  g:_groups()
  pause()
  for _, p in ipairs(type(data.places) == 'table' and data.places or {}) do
    if type(p) == 'table' and type(p.name) == 'string' and p.name ~= '' and num(p.x) and num(p.z) then
      g.places[#g.places + 1] = {
        name = p.name, kind = type(p.kind) == 'string' and p.kind or 'place',
        x = p.x, y = num(p.y) and p.y or 0, z = p.z, edge = fileEdge[p.edge],
      }
    end
  end
  return g
end

function Graph:_edge(e)
  local a = num(e.a) and self.nodes[e.a + 1]
  local b = num(e.b) and self.nodes[e.b + 1]
  if not a or not b then return nil end
  local px, py, pz, s, n = {}, {}, {}, {}, 0
  local function add(x, y, z)
    if n > 0 then
      local dx, dy, dz = x - px[n], y - py[n], z - pz[n]
      local d = sqrt(dx * dx + dz * dz)
      if d < 0.05 then return end
      s[n + 1] = s[n] + sqrt(d * d + dy * dy)
    else
      s[1] = 0
    end
    n = n + 1
    px[n], py[n], pz[n] = x, y, z
  end
  local pts = type(e.pts) == 'table' and e.pts or {}
  local first, last = pts[1], pts[#pts]
  -- pts may or may not repeat the end nodes
  if not point(first) or (first[1] - a.x) ^ 2 + (first[3] - a.z) ^ 2 > 0.25 then add(a.x, a.y, a.z) end
  for _, p in ipairs(pts) do
    if point(p) then add(p[1], p[2], p[3]) end
  end
  if not point(last) or (last[1] - b.x) ^ 2 + (last[3] - b.z) ^ 2 > 0.25 then add(b.x, b.y, b.z) end
  if n < 2 then return nil end
  local class = type(e['class']) == 'string' and e['class'] or ''
  local kmh = num(e.speed_kmh) and e.speed_kmh > 0 and e.speed_kmh or DEFAULT_SPEED[class] or 40
  local speed = max(5, min(kmh, 130)) / 3.6
  local edge = {
    a = e.a + 1, b = e.b + 1, name = type(e.name) == 'string' and e.name or '', class = class,
    oneway = e.oneway == true, kmh = kmh, speed = speed, n = n, px = px, py = py, pz = pz, s = s,
    len = s[n], time = s[n] / speed,
  }
  edge.ax, edge.az = self._dir(edge, 0, min(HEADING_M, edge.len)) -- direction leaving a
  edge.bx, edge.bz = self._dir(edge, max(0, edge.len - HEADING_M), edge.len) -- arriving at b
  edge.sx, edge.sz = M.simplify(px, pz, n, 1.5)
  return edge
end

-- Fewer points for the mini-map: Douglas-Peucker within `tol` metres.
function M.simplify(px, pz, n, tol)
  local keep = { [1] = true, [n] = true }
  local stack = { 1, n }
  while #stack > 0 do
    local j, i = table.remove(stack), table.remove(stack)
    local dx, dz = px[j] - px[i], pz[j] - pz[i]
    local ll = dx * dx + dz * dz
    local worst, at = tol * tol, nil
    for k = i + 1, j - 1 do
      local t = ll > 0 and max(0, min(1, ((px[k] - px[i]) * dx + (pz[k] - pz[i]) * dz) / ll)) or 0
      local ex, ez = px[k] - px[i] - t * dx, pz[k] - pz[i] - t * dz
      local d = ex * ex + ez * ez
      if d > worst then worst, at = d, k end
    end
    if at then
      keep[at] = true
      stack[#stack + 1], stack[#stack + 2] = i, at
      stack[#stack + 1], stack[#stack + 2] = at, j
    end
  end
  local ox, oz = {}, {}
  for k = 1, n do
    if keep[k] then ox[#ox + 1], oz[#oz + 1] = px[k], pz[k] end
  end
  return ox, oz
end

-- Position on an edge `at` metres from a: x, y, z, segment number.
function M.at(edge, at)
  local s, n = edge.s, edge.n
  at = max(0, min(at, edge.len))
  local lo, hi = 1, n
  while hi - lo > 1 do
    local mid = floor((lo + hi) / 2)
    if s[mid] <= at then lo = mid else hi = mid end
  end
  local t = (at - s[lo]) / max(s[hi] - s[lo], 1e-9)
  return edge.px[lo] + t * (edge.px[hi] - edge.px[lo]), edge.py[lo] + t * (edge.py[hi] - edge.py[lo]),
    edge.pz[lo] + t * (edge.pz[hi] - edge.pz[lo]), lo
end

function Graph._dir(edge, s0, s1)
  local x0, _, z0 = M.at(edge, s0)
  local x1, _, z1 = M.at(edge, s1)
  local dx, dz = x1 - x0, z1 - z0
  local d = sqrt(dx * dx + dz * dz)
  if d < 1e-6 then return 0, 0 end
  return dx / d, dz / d
end

function Graph:_index(i, e)
  for k = 1, e.n - 1 do
    local x0, z0 = e.px[k], e.pz[k]
    local dx, dz = e.px[k + 1] - x0, e.pz[k + 1] - z0
    local steps = max(1, math.ceil(sqrt(dx * dx + dz * dz) / (CELL / 4)))
    local lastKey
    for j = 0, steps do
      local q = key(floor((x0 + dx * j / steps) / CELL), floor((z0 + dz * j / steps) / CELL))
      if q ~= lastKey then
        lastKey = q
        local cell = self.cells[q]
        if not cell then cell = {} self.cells[q] = cell end
        local m = #cell
        if cell[m - 1] ~= i or cell[m] ~= k then cell[m + 1], cell[m + 2] = i, k end
      end
    end
  end
end

-- Arc ends: the node an arc leads to, and its unit direction when leaving / arriving.
function Graph:to(arc)
  local e = self.edges[M.arcEdge(arc)]
  return arc % 2 == 1 and e.b or e.a
end

function Graph:from(arc)
  local e = self.edges[M.arcEdge(arc)]
  return arc % 2 == 1 and e.a or e.b
end

function Graph:leaveDir(arc)
  local e = self.edges[M.arcEdge(arc)]
  if arc % 2 == 1 then return e.ax, e.az end
  return -e.bx, -e.bz
end

function Graph:arriveDir(arc)
  local e = self.edges[M.arcEdge(arc)]
  if arc % 2 == 1 then return e.bx, e.bz end
  return -e.ax, -e.az
end

-- The closest point on every edge within `radius`, nearest first: {edge, s, x, y, z, dist, hx, hz}.
function Graph:near(x, z, radius)
  local best = {}
  for ix = floor((x - radius) / CELL), floor((x + radius) / CELL) do
    for iz = floor((z - radius) / CELL), floor((z + radius) / CELL) do
      local cell = self.cells[key(ix, iz)]
      if cell then
        for c = 1, #cell, 2 do
          local i, k = cell[c], cell[c + 1]
          local e = self.edges[i]
          local x0, z0 = e.px[k], e.pz[k]
          local dx, dz = e.px[k + 1] - x0, e.pz[k + 1] - z0
          local ll = dx * dx + dz * dz
          local t = max(0, min(1, ((x - x0) * dx + (z - z0) * dz) / ll))
          local fx, fz = x0 + t * dx, z0 + t * dz
          local d = (fx - x) * (fx - x) + (fz - z) * (fz - z)
          local b = best[i]
          if d <= radius * radius and (not b or d < b.d2) then
            if not b then b = { edge = i } best[i] = b end
            local l = sqrt(ll)
            b.d2, b.x, b.z, b.hx, b.hz = d, fx, fz, dx / l, dz / l
            b.y = e.py[k] + t * (e.py[k + 1] - e.py[k])
            b.s = e.s[k] + t * (e.s[k + 1] - e.s[k])
          end
        end
      end
    end
  end
  local list = {}
  for _, b in pairs(best) do
    b.dist = sqrt(b.d2)
    list[#list + 1] = b
  end
  table.sort(list, function (p, q)
    if p.d2 ~= q.d2 then return p.d2 < q.d2 end
    return p.edge < q.edge
  end)
  return list
end

-- Like near(), looking further and further out (to `limit` metres) until something turns up.
function Graph:nearest(x, z, limit)
  local radius = 30
  while true do
    local list = self:near(x, z, min(radius, limit))
    if #list > 0 or radius >= limit then return list end
    radius = radius * 3
  end
end

-- Where a car is on the network, best guess first. Height tells a bridge from the road below it,
-- the heading tells a road from the one crossing it.
function Graph:snapCar(x, y, z, hx, hz, limit)
  local list = self:nearest(x, z, limit or 400)
  for _, c in ipairs(list) do
    local along = c.hx * hx + c.hz * hz
    if not self.edges[c.edge].oneway then along = abs(along) end
    c.score = c.dist + (1 - along) * 6 + max(0, abs(c.y - y) - 2.5) * 4
  end
  table.sort(list, function (p, q)
    if p.score ~= q.score then return p.score < q.score end
    return p.edge < q.edge
  end)
  return list
end

-- Edge numbers with a piece in the square of half size `radius` around a point, each once.
function Graph:around(x, z, radius, out, seen)
  local n = 0
  for ix = floor((x - radius) / CELL), floor((x + radius) / CELL) do
    for iz = floor((z - radius) / CELL), floor((z + radius) / CELL) do
      local cell = self.cells[key(ix, iz)]
      if cell then
        for c = 1, #cell, 2 do
          local i = cell[c]
          if not seen[i] then
            seen[i] = true
            n = n + 1
            out[n] = i
          end
        end
      end
    end
  end
  return n
end

-- Which edges are joined up at all: edge.group is the same for all of them. `self.main` is the
-- group with the most road; a map can also hold short pieces cut off from it.
function Graph:_groups()
  local up = {}
  for i = 1, #self.nodes do up[i] = i end
  local function root(i)
    while up[i] ~= i do
      up[i] = up[up[i]]
      i = up[i]
    end
    return i
  end
  for _, e in ipairs(self.edges) do up[root(e.a)] = root(e.b) end
  local length = {}
  for _, e in ipairs(self.edges) do
    e.group = root(e.a)
    length[e.group] = (length[e.group] or 0) + e.len
    if not self.main or length[e.group] > length[self.main] then self.main = e.group end
  end
end

-- The closest point within `limit` on a road of the main group, or nil.
function Graph:nearestMain(x, z, limit)
  local radius = 60
  while true do
    for _, c in ipairs(self:near(x, z, min(radius, limit))) do
      if self.edges[c.edge].group == self.main then return c end
    end
    if radius >= limit then return nil end
    radius = radius * 3
  end
end

-- Roundabouts: short, round, one-way loops. Marks edge.ring = ring number on their edges.
function Graph:_rings()
  self.rings = 0
  for i, e in ipairs(self.edges) do
    if e.oneway and not e.ring and e.len < RING_MAX_M then
      local chain = self:_loop(2 * i - 1)
      if chain then
        self.rings = self.rings + 1
        for _, arc in ipairs(chain) do self.edges[M.arcEdge(arc)].ring = self.rings end
      end
    end
  end
end

function Graph:_loop(first)
  local start = self:from(first)
  local best
  local function walk(arc, chain, length)
    if best then return end
    chain[#chain + 1] = arc
    length = length + self.edges[M.arcEdge(arc)].len
    if length <= RING_MAX_M and #chain <= 16 then
      local node = self:to(arc)
      if node == start then
        if self:_round(chain, length) then best = { unpack(chain) } end
      else
        for _, nxt in ipairs(self.out[node]) do
          local e = self.edges[M.arcEdge(nxt)]
          if e.oneway and not e.ring then
            -- a roundabout never turns sharply from one piece to the next
            local ax, az = self:arriveDir(arc)
            local lx, lz = self:leaveDir(nxt)
            if ax * lx + az * lz > 0.1 then walk(nxt, chain, length) end
          end
        end
      end
    end
    chain[#chain] = nil
  end
  walk(first, {}, 0)
  return best
end

function Graph:_round(chain, length)
  local area = 0
  for _, arc in ipairs(chain) do
    local e = self.edges[M.arcEdge(arc)]
    for k = 1, e.n - 1 do area = area + e.px[k] * e.pz[k + 1] - e.px[k + 1] * e.pz[k] end
  end
  return 4 * math.pi * abs(area / 2) / (length * length) > 0.86 -- 1 for a circle, 0.79 for a square
end

return M
