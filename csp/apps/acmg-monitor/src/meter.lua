-- Collects frame times: what the drive was like as a whole and where it was slowest.
-- No CSP calls in here, so it is tested outside the game.
local M = {}

local WARM_UP = 10 -- s: the first seconds after loading are never smooth
local LONGEST = 1.0 -- s: a longer frame is a pause or a loading screen, not a slow frame
local STEP = 0.0005 -- s: frame times are counted in steps of half a millisecond
local STEPS = 2000
local CELL = 50 -- m
local MIN_CELL_TIME = 1.5 -- s in a place before it can be called slow

function M.new()
  return { warm = 0, time = 0, frames = 0, hist = {}, cells = {}, vramMax = nil, vramBudget = nil, moved = 0 }
end

function M.frame(m, dt, x, z, speedKmh)
  if not (dt > 0) or dt > LONGEST then return end
  if m.warm < WARM_UP then m.warm = m.warm + dt return end
  m.time, m.frames = m.time + dt, m.frames + 1
  local i = math.min(STEPS, math.floor(dt / STEP + 0.5))
  m.hist[i] = (m.hist[i] or 0) + 1
  if (speedKmh or 0) > 5 then m.moved = m.moved + dt end
  if x and z then
    local key = math.floor(x / CELL) .. ',' .. math.floor(z / CELL)
    local c = m.cells[key]
    if not c then
      c = { x = (math.floor(x / CELL) + 0.5) * CELL, z = (math.floor(z / CELL) + 0.5) * CELL, time = 0, frames = 0 }
      m.cells[key] = c
    end
    c.time, c.frames = c.time + dt, c.frames + 1
  end
end

function M.memory(m, used, budget)
  if used and used > 0 then m.vramMax = math.max(m.vramMax or 0, used) end
  if budget and budget > 0 then m.vramBudget = budget end
end

-- FPS that `share` of the frames were slower than (0.5: the usual FPS, 0.01: the slowest 1%).
function M.percentile(m, share)
  if m.frames == 0 then return nil end
  local left = math.max(1, math.floor(m.frames * share + 0.5))
  for i = STEPS, 0, -1 do
    left = left - (m.hist[i] or 0)
    if left <= 0 then return 1 / (math.max(i, 1) * STEP) end
  end
end

function M.slowest(m, count)
  local list = {}
  for _, c in pairs(m.cells) do
    if c.time >= MIN_CELL_TIME then list[#list + 1] = { x = c.x, z = c.z, fps = c.frames / c.time } end
  end
  table.sort(list, function (a, b)
    if a.fps ~= b.fps then return a.fps < b.fps end
    if a.x ~= b.x then return a.x < b.x end
    return a.z < b.z
  end)
  for i = #list, count + 1, -1 do list[i] = nil end
  return list
end

local function quote(s)
  return '"' .. tostring(s):gsub('[%c"\\]', function (c) return string.format('\\u%04x', c:byte()) end) .. '"'
end

local function num(v, format)
  if type(v) ~= 'number' or v ~= v or math.abs(v) == math.huge then return 'null' end
  return (string.format(format or '%.1f', v):gsub(',', '.'))
end

-- The report as JSON. `about`: track, csp and start (texts), width and height (numbers).
function M.report(m, about)
  local slow = {}
  for i, c in ipairs(M.slowest(m, 5)) do
    slow[i] = string.format('{"x":%s,"z":%s,"fps":%s}', num(c.x), num(c.z), num(c.fps))
  end
  return string.format(
    '{"version":1,"track":%s,"csp":%s,"start":%s,"width":%s,"height":%s,"seconds":%s,"moving_seconds":%s,'
      .. '"frames":%s,"fps_usual":%s,"fps_low":%s,"fps_best":%s,"vram_used":%s,"vram_budget":%s,"slow":[%s]}\n',
    quote(about.track), quote(about.csp), quote(about.start), num(about.width, '%.0f'), num(about.height, '%.0f'),
    num(m.time), num(m.moved), num(m.frames, '%.0f'), num(M.percentile(m, 0.5)), num(M.percentile(m, 0.01)),
    num(M.percentile(m, 0.95)), num(m.vramMax, '%.0f'), num(m.vramBudget, '%.0f'), table.concat(slow, ','))
end

return M
