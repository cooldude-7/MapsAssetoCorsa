-- Puts the line on the road. The first of these that works is used:
--   1. render.glBegin / glVertex quads: a flat ribbon, fading, with chevrons before a turn
--   2. render.quad: the same shapes, one call each
--   3. render.debugLine: three thin lines side by side
-- A way that is missing or raises an error is dropped for good and the reason is logged.
local ribbonlib = require('src/ribbon')
local hud = require('src/hud')

local M = {}
local max, min, floor = math.max, math.min, math.floor

local CHEVRON_EVERY = 4 -- samples
local LIFT_FAR = 0.0008 -- extra height per metre of distance, against flicker

local ways
local current = 1
local runs = {}
local V, color

local function has(t, name) return t and rawget(t, name) ~= nil or t and t[name] ~= nil end

local function state()
  -- none of these is needed for the line to show, so each is optional
  if has(render, 'setBlendMode') and has(render, 'BlendMode') then render.setBlendMode(render.BlendMode.AlphaBlend) end
  if has(render, 'setCullMode') and has(render, 'CullMode') then render.setCullMode(render.CullMode.None) end
  if has(render, 'setDepthMode') and has(render, 'DepthMode') then
    render.setDepthMode(render.DepthMode.ReadOnlyLessEqual)
  end
end

-- heat: the braking colours (ribbon.lua); without it the line only turns orange before a turn
local function tint(run, alpha, bright)
  local a, b, warn = hud.COLORS.line, hud.COLORS.act, run.warn
  if run.heat then
    if run.heat <= 1 then b, warn = hud.COLORS.ease, run.heat
    else a, b, warn = hud.COLORS.ease, hud.COLORS.brake, run.heat - 1 end
  end
  color.r = (a[1] + (b[1] - a[1]) * warn) * bright
  color.g = (a[2] + (b[2] - a[2]) * warn) * bright
  color.b = (a[3] + (b[3] - a[3]) * warn) * bright
  color.mult = alpha
  return color
end

local function lift(i, s) return ribbonlib.LIFT + max(0, i * ribbonlib.STEP - s) * LIFT_FAR end

-- The corners of the ribbon at sample i, `side` metres to the right of its middle.
local function corner(v, r, i, side, up, ahead)
  local x, z = r.x[i] + r.rx[i] * side, r.z[i] + r.rz[i] * side
  if ahead then x, z = x + r.rz[i] * ahead, z - r.rx[i] * ahead end
  v.x, v.y, v.z = x, r.y[i] + up, z
  return v
end

-- A chevron at sample i as two quads; calls quad(v1, v2, v3, v4).
local function chevron(r, i, up, quad)
  for side = -1, 1, 2 do
    quad(corner(V[1], r, i, 0, up, 2.2), corner(V[2], r, i, 0, up, 0.7),
      corner(V[3], r, i, 0.65 * side, up, -1.5), corner(V[4], r, i, 0.65 * side, up, 0))
  end
end

local function ribbonWith(begin, quad, finish)
  return function (r, s, first, last, n, bright)
    state()
    local half = ribbonlib.WIDTH / 2
    for j = 1, n do
      local run = runs[j]
      if run.alpha > 0 then
        begin(tint(run, run.alpha * 0.85, bright))
        for i = run.from, run.to - 1 do
          local u0, u1 = lift(i, s), lift(i + 1, s)
          quad(corner(V[1], r, i, -half, u0), corner(V[2], r, i, half, u0), corner(V[3], r, i + 1, half, u1),
            corner(V[4], r, i + 1, -half, u1))
        end
        finish()
      end
    end
    for j = 1, n do
      local run = runs[j]
      if run.warn > 0 and run.alpha > 0 then
        color.r, color.g, color.b, color.mult = bright, bright, bright, run.alpha * 0.9
        begin(color)
        for i = run.from, run.to - 1 do
          if i % CHEVRON_EVERY == 0 then chevron(r, i, lift(i, s) + 0.02, quad) end
        end
        finish()
      end
    end
  end
end

local function makeWays()
  ways = {}
  V = { vec3(0, 0, 0), vec3(0, 0, 0), vec3(0, 0, 0), vec3(0, 0, 0) }
  color = rgbm(1, 1, 1, 1)
  if has(render, 'glBegin') and has(render, 'glVertex') and has(render, 'glEnd') and has(render, 'glSetColor')
      and has(render, 'GLPrimitiveType') then
    local quads = render.GLPrimitiveType.Quads
    ways[#ways + 1] = { 'glBegin ribbon', ribbonWith(function (c)
      render.glSetColor(c)
      render.glBegin(quads)
    end, function (a, b, c, d)
      render.glVertex(a) render.glVertex(b) render.glVertex(c) render.glVertex(d)
    end, function () render.glEnd() end) }
  end
  if has(render, 'quad') then
    local now
    ways[#ways + 1] = { 'render.quad ribbon', ribbonWith(function (c) now = c end, function (a, b, c, d)
      render.quad(a, b, c, d, now)
    end, function () end) }
  end
  if has(render, 'debugLine') then
    ways[#ways + 1] = { 'debugLine', function (r, s, first, last, n, bright)
      for j = 1, n do
        local run = runs[j]
        if run.alpha > 0 then
          local c = tint(run, run.alpha, bright)
          for i = run.from, run.to - 1 do
            for side = -0.12, 0.13, 0.12 do
              render.debugLine(corner(V[1], r, i, side, lift(i, s) + 0.05),
                corner(V[2], r, i + 1, side, lift(i + 1, s) + 0.05), c)
            end
          end
        end
      end
    end }
  end
end

-- Draws the line for `ribbon` from s to s + range. With a speed (m/s) it is coloured by how much
-- the car, with `grip` in g, has to slow down. log(text) hears about every change of method.
function M.draw(ribbon, s, range, bright, log, speed, grip)
  if not ways then
    makeWays()
    log('line: drawing with ' .. (ways[1] and ways[1][1] or 'nothing (no 3D drawing calls found)'))
  end
  local way = ways[current]
  if not way then return false end
  local first, last = ribbon:prepare(s, range, 12)
  if last <= first then return true end
  local n = ribbon:runs(s, first, last, range, runs, speed, grip)
  local ok, err = pcall(way[2], ribbon, s, first, last, n, bright)
  if not ok then
    current = current + 1
    log(string.format('line: %s failed (%s); now %s', way[1], tostring(err),
      ways[current] and ways[current][1] or 'no line'))
  end
  return ok
end

function M.method() return ways and ways[current] and ways[current][1] or 'none' end

return M
