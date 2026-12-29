-- Where to put the car for "teleport": in the right lane, facing along the road, a little before a
-- corner and not in the middle of it. No CSP calls.
local graphlib = require('src/graph')

local M = {}
local sqrt, max, min = math.sqrt, math.max, math.min

M.BACK_M = 15 -- this far before a junction

-- goal: {edge, s} (nav:roadsAt); item: the place, corner or street; lane: metres right of the centre
-- on two-way roads (negative: left). Returns {x, y, z, hx, hz}.
function M.spot(graph, goal, item, lane)
  local e = graph.edges[goal.edge]
  local back = min(M.BACK_M, e.len / 2)
  local s = max(back, min(e.len - back, goal.s))
  local x, y, z = graphlib.at(e, s)
  local ax, _, az = graphlib.at(e, max(0, s - 2))
  local bx, _, bz = graphlib.at(e, min(e.len, s + 2))
  local hx, hz = bx - ax, bz - az
  local d = max(sqrt(hx * hx + hz * hz), 1e-6)
  hx, hz = hx / d, hz / d
  if e.oneway then return { x = x, y = y, z = z, hx = hx, hz = hz } end
  local ahead = true
  if goal.s < back then
    ahead = false -- the corner is at the start of this road: face it
  elseif goal.s <= e.len - back and item.kind == 'place' then
    local right = (item.x - x) * -hz + (item.z - z) * hx -- on the driver's own side of the road
    ahead = right * lane >= 0
  end
  if not ahead then hx, hz = -hx, -hz end
  return { x = x - hz * lane, y = y, z = z + hx * lane, hx = hx, hz = hz }
end

return M
