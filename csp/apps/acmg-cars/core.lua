--[[
  Real parked cars, decisions only: which spots get a loaded car, and which model. Pure Lua (no
  ac.*, no clock), so tests/test_traffic_cars.py runs it outside the game. runtime.lua does what
  this decides. Guide: docs/TRAFFIC_CARS.md.

  A spot is { x, y, z, heading, pitch, roll, kind, mesh }. An instance is one loaded model that
  stands at a spot or waits hidden for the next one, so nothing is ever loaded twice for the
  same place and never more than cfg.cap models are loaded in all.
]]

local M = {}

M.LOADING, M.FREE, M.USED = 1, 2, 3

-- Which kinds of plain car a model may stand in for. A long car only gets a long place.
local FITS = {
  sedan = { sedan = true, hatchback = true },
  hatchback = { hatchback = true, sedan = true },
  suv = { suv = true, minivan = true, pickup = true },
  long = { pickup = true },
}

function M.fits(shape, kind) return (FITS[shape] or FITS.sedan)[kind] == true end

-- models: { { id, shape } ... }. cfg: cap, near, far (metres), loadGap (seconds), scan (seconds).
function M.new(spots, models, cfg)
  local st = { spots = spots, models = models, cfg = cfg, inst = {}, at = {}, bad = {}, asked = {},
    loading = 0, nextScan = 0, nextLoad = 0, loads = 0, failures = 0 }
  for k = 1, #models do st.asked[k] = 0 end
  return st
end

local function distance(s, x, z)
  local dx, dz = s.x - x, s.z - z
  return math.sqrt(dx * dx + dz * dz)
end

-- The same model already standing this close looks odd.
local function twin(st, model, spot)
  for _, i in ipairs(st.inst) do
    if i.state == M.USED and i.model == model
      and distance(st.spots[i.spot], spot.x, spot.z) < 25 then return true end
  end
  return false
end

local function release(st, n, out)
  local i = st.inst[n]
  st.at[i.spot] = nil
  out[#out + 1] = { 'release', n, i.spot }
  i.state, i.spot = M.FREE, nil
end

local function take(st, n, spot, out)
  local i = st.inst[n]
  i.state, i.spot = M.USED, spot
  st.at[spot] = n
  out[#out + 1] = { 'place', n, spot }
end

-- The model to load for a spot: the least used one that fits. None when each of them already
-- stands next to it: then the plain car stays, which looks better than twins.
local function choose(st, spot)
  local best, score
  for k, m in ipairs(st.models) do
    if not st.bad[k] and M.fits(m.shape, spot.kind) and not twin(st, k, spot) then
      local s = st.asked[k] + k * 0.001
      if not score or s < score then best, score = k, s end
    end
  end
  return best
end

--[[ One look around the player at (x, z). Returns a list of
    { 'load', instance, model }   load the model, then call M.loaded(st, instance, ok)
    { 'place', instance, spot }   stand it there, show it, hide the plain car
    { 'release', instance, spot } show the plain car again, hide the loaded one ]]
function M.step(st, x, z, now)
  local out, cfg = {}, st.cfg
  if now < st.nextScan then return out end
  st.nextScan = now + cfg.scan
  for n, i in ipairs(st.inst) do
    if i.state == M.USED and distance(st.spots[i.spot], x, z) > cfg.far then release(st, n, out) end
  end
  local near = {}
  for k, s in ipairs(st.spots) do
    if not st.at[k] and not s.broken then
      local d = distance(s, x, z)
      if d < cfg.near then near[#near + 1] = { k, d } end
    end
  end
  table.sort(near, function (a, b) return a[2] ~= b[2] and a[2] < b[2] or a[2] == b[2] and a[1] < b[1] end)
  for _, w in ipairs(near) do
    local spot = st.spots[w[1]]
    local free
    for n, i in ipairs(st.inst) do
      if i.state == M.FREE and M.fits(st.models[i.model].shape, spot.kind) then
        if not free and not twin(st, i.model, spot) then free = n end
      end
    end
    if free then
      take(st, free, w[1], out)
    elseif #st.inst < cfg.cap and st.loading == 0 and now >= st.nextLoad then
      local model = choose(st, spot)
      if model then
        st.asked[model] = st.asked[model] + 1
        st.loading, st.nextLoad = 1, now + cfg.loadGap
        st.inst[#st.inst + 1] = { state = M.LOADING, model = model, since = now }
        out[#out + 1] = { 'load', #st.inst, model }
      end
    end
  end
  return out
end

-- A load answered. A failed model is not tried again; its place in the cap is given back.
function M.loaded(st, n, ok)
  local i = st.inst[n]
  if not i or i.state ~= M.LOADING then return false end
  st.loading = 0
  if ok then
    i.state, st.loads = M.FREE, st.loads + 1
    return true
  end
  st.failures = st.failures + 1
  st.bad[i.model] = true
  if n == #st.inst then table.remove(st.inst) else i.state = nil end
  return false
end

-- A car that could not stand where `step` said: it waits again, without a 'release'.
function M.giveBack(st, n)
  local i = st.inst[n]
  if i.spot then st.at[i.spot] = nil end
  i.state, i.spot = M.FREE, nil
end

function M.counts(st)
  local c = { standing = 0, waiting = 0, loading = st.loading, usable = 0 }
  for _, i in ipairs(st.inst) do
    if i.state == M.USED then c.standing = c.standing + 1
    elseif i.state == M.FREE then c.waiting = c.waiting + 1 end
  end
  for k = 1, #st.models do if not st.bad[k] then c.usable = c.usable + 1 end end
  return c
end

-- Of a model's KN5 files ({ name, size } or { name }), the one to show and the main one. The
-- biggest is the full car and holds the textures; `level` 1 shows that, 2 the next smaller ...
function M.pickFiles(files, level)
  local list = {}
  for _, f in ipairs(files) do
    local low = f.name:lower()
    if low:sub(-4) == '.kn5' and not low:find('collider', 1, true) then list[#list + 1] = f end
  end
  if #list == 0 then return nil end
  table.sort(list, function (a, b)
    local sa, sb = a.size or 0, b.size or 0
    if sa ~= sb then return sa > sb end
    if #a.name ~= #b.name then return #a.name < #b.name end -- car.kn5 before car_lod_b.kn5
    return a.name:lower() < b.name:lower()
  end)
  local pick = list[math.min(math.max(level, 1), #list)]
  return pick.name, list[1].name, #list
end

-- The way a car's nose points and its up direction, for AC's axes (X east, Y up, Z south).
-- `turn` (degrees) is added to the heading for models that face another way.
function M.axes(heading, pitch, roll, turn)
  local h, p, r = math.rad(heading), math.rad(pitch), math.rad(roll)
  local ch, sh, cp, sp = math.cos(h), math.sin(h), math.cos(p), math.sin(p)
  local nose = { sh * cp, sp, -ch * cp }
  local right = { ch * math.cos(r), -math.sin(r), sh * math.cos(r) }
  local up = { right[2] * nose[3] - right[3] * nose[2], right[3] * nose[1] - right[1] * nose[3],
    right[1] * nose[2] - right[2] * nose[1] }
  local n = math.sqrt(up[1] ^ 2 + up[2] ^ 2 + up[3] ^ 2)
  up = { up[1] / n, up[2] / n, up[3] / n }
  local side = { nose[2] * up[3] - nose[3] * up[2], nose[3] * up[1] - nose[1] * up[3],
    nose[1] * up[2] - nose[2] * up[1] }
  local ct, st = math.cos(math.rad(turn or 0)), math.sin(math.rad(turn or 0))
  local look = {}
  for k = 1, 3 do look[k] = nose[k] * ct + side[k] * st end
  return look, up
end

return M
