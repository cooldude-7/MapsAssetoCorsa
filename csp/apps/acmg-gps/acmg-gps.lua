--[[
  GPS (ACMG) v0.2: search for a street, a corner or a place, follow a line on the road, or teleport.

  A CSP Lua app for maps made by Assetto Corsa Map Generator (apps/lua/acmg-gps). It reads
  data/acmg_nav.json of the current track. Everything that thinks (search, routing, following)
  is in src/ without any CSP calls and is tested outside the game; this file connects it to CSP.

  Only names present in the CSP 0.2.11 app SDK (extension/internal/lua-sdk/ac_apps) are used.
  Those that aren't essential are checked first, and what is missing goes into the log:
  Documents/Assetto Corsa/logs/acmg-gps.log
]]

local VERSION = '0.2'
local DATA_FILE = 'acmg_nav.json'
local NO_DATA = 'This track has no road map for the GPS. Build it again with Assetto Corsa Map Generator.'
local LOAD_MS = 3 -- how long the loading may take out of one frame
local MAX_RECENT = 8
local NOT_ALLOWED = 'Teleport is off for this map. Click Install GPS in the map app.'

local json = require('src/json')
local graphlib = require('src/graph')
local searchlib = require('src/search')
local navlib = require('src/nav')
local ribbonlib = require('src/ribbon')
local draw3d = require('src/draw3d')
local jumplib = require('src/jump')
local hud = require('src/hud')

local sim = ac.getSim()

local app = {
  text = 'Reading the road map...', -- shown instead of everything else
  graph = nil, index = nil, nav = nil,
  searching = false, query = '', results = {}, scroll = 0, focusInput = false,
  view = { x = 0, z = 0, hx = 0, hz = -1, scale = 0.35 }, street = nil, recent = {},
}

-- ---------------------------------------------------------------------------------------------
-- Log file
-- ---------------------------------------------------------------------------------------------

local logLines, logDirty, logFile, logAt = {}, false, nil, -10

local function log(text)
  ac.log('[acmg-gps] ' .. text)
  if #logLines >= 400 then table.remove(logLines, 30) end -- keep the start: it has the versions
  logLines[#logLines + 1] = string.format('%9.2f  %s', os.preciseClock and os.preciseClock() or os.clock(), text)
  logDirty = true
end

local function logPath()
  if logFile == nil then
    logFile = false
    local ok, folder = pcall(function () return ac.getFolder(ac.FolderID.Logs) end)
    if ok and type(folder) == 'string' and folder ~= '' then logFile = folder .. '/acmg-gps.log' end
  end
  return logFile
end

local function saveLog(now)
  if not logDirty or now - logAt < 2 or not io.save then return end
  logDirty, logAt = false, now
  if logPath() then pcall(io.save, logPath(), table.concat(logLines, '\n') .. '\n') end
end

-- Runs fn; an error is logged and shown instead of stopping the app. After 5 it isn't run again.
local failures = {}

local function guarded(name, fn, ...)
  if (failures[name] or 0) >= 5 then return end
  local ok, err = xpcall(fn, function (e) return debug and debug.traceback(tostring(e), 2) or tostring(e) end, ...)
  if ok then return true end
  failures[name] = (failures[name] or 0) + 1
  log('ERROR in ' .. name .. ': ' .. tostring(err))
  if failures[name] == 5 then log(name .. ' is switched off after 5 errors') end
end

-- ---------------------------------------------------------------------------------------------
-- Settings and recent places (kept by CSP between sessions)
-- ---------------------------------------------------------------------------------------------

local DEFAULTS = {
  miles = false, northUp = false, line = true, range = 250, brightness = 1, keepRight = true, zoom = 1, lane = 1.7,
  braking = true, grip = 1, look = 1, -- look: 1 or -1, which way CSP wants a direction
}

local function trackId()
  local ok, id = pcall(function () return ac.getTrackFullID('/') end)
  return ok and type(id) == 'string' and id or 'track'
end

local ok, stored = pcall(function () return ac.storage(DEFAULTS) end)
if ok and stored ~= nil then
  app.settings = stored
else
  app.settings = {}
  for k, v in pairs(DEFAULTS) do app.settings[k] = v end
  log('settings are not kept: ' .. tostring(stored))
end
local recentStore
ok, recentStore = pcall(function () return ac.storage('recent/' .. trackId(), '') end)
if not ok or not recentStore then recentStore = nil end

local function loadRecent()
  app.recent = {}
  local text = recentStore and recentStore:get() or ''
  for row in tostring(text):gmatch('[^\n]+') do
    local kind, x, y, z, name = row:match('^(%w+)\t([%d.-]+)\t([%d.-]+)\t([%d.-]+)\t(.+)$')
    if name and tonumber(x) and tonumber(y) and tonumber(z) then
      app.recent[#app.recent + 1] = { kind = kind, x = tonumber(x), y = tonumber(y), z = tonumber(z), label = name }
    end
  end
end

local function remember(item)
  local list = { item }
  for _, r in ipairs(app.recent) do
    if r.label ~= item.label and #list < MAX_RECENT then list[#list + 1] = r end
  end
  app.recent = list
  local rows = {}
  for i, r in ipairs(list) do
    rows[i] = string.format('%s\t%.2f\t%.2f\t%.2f\t%s', r.kind, r.x, r.y, r.z, (r.label:gsub('[\t\n]', ' ')))
  end
  if recentStore then pcall(function () recentStore:set(table.concat(rows, '\n')) end) end
end

-- ---------------------------------------------------------------------------------------------
-- Loading, a little in every frame
-- ---------------------------------------------------------------------------------------------

local function clock() return (os.preciseClock or os.clock)() end

local function load()
  local path = ac.getTrackDataFilename(DATA_FILE)
  local raw = io.load(path)
  if not raw then
    log('no ' .. tostring(path))
    return nil, NO_DATA
  end
  coroutine.yield()
  local good, data = pcall(json.parse, raw, coroutine.yield)
  if not good then return nil, 'The road map of this track is damaged. Build the track again.', data end
  local graph, err = graphlib.build(data, coroutine.yield)
  if not graph then return nil, 'The road map of this track can\'t be used. Build the track again.', err end
  local index = searchlib.index(graph, coroutine.yield)
  log(string.format('road map: %d KB, %d nodes, %d edges (%d left out), %.1f km, %d streets, %d corners, '
    .. '%d places, %d roundabouts', #raw / 1024, #graph.nodes, #graph.edges, graph.skipped,
    graph.length / 1000, #index.streets, #index.corners, #index.places, graph.rings))
  return graph, index
end

local loader = coroutine.create(load)
local loadTime = 0

local function loadStep()
  local t0 = clock()
  repeat
    local good, a, b, c = coroutine.resume(loader)
    if not good then
      log('ERROR while loading: ' .. tostring(a))
      app.text, loader = 'The road map of this track could not be read.', nil
    elseif coroutine.status(loader) == 'dead' then
      loader = nil
      if a then
        app.graph, app.index, app.text = a, b, nil
        app.nav = navlib.new(a, log, clock)
        loadRecent()
        log(string.format('ready after %.0f ms of work', (loadTime + clock() - t0) * 1000))
      else
        app.text = b
        if c then log('can\'t use the road map: ' .. tostring(c)) end
      end
    end
  until not loader or (clock() - t0) * 1000 > LOAD_MS
  loadTime = loadTime + clock() - t0
end

-- ---------------------------------------------------------------------------------------------
-- What the window asks for
-- ---------------------------------------------------------------------------------------------

function app:openSearch()
  self.searching, self.query, self.scroll, self.focusInput = true, '', 0, true
  self.results = self.recent
end

function app:closeSearch() self.searching = false end

function app:type(text)
  self.query, self.scroll = text, 0
  self.results = text:find('%S') and self.index:find(text, self.view.x, self.view.z, 30) or self.recent
end

function app:pick(item)
  self.searching = false
  remember(item)
  self.nav:go(item)
end

-- Teleport: the car is put there, and checkJump() looks a moment later whether it worked.
local jump
local toPos, toLook, still

local function putCar(spot)
  if not physics or not physics.setCarPosition then return false end
  toPos, toLook, still = toPos or vec3(0, 0, 0), toLook or vec3(0, 0, 0), still or vec3(0, 0, 0)
  toPos.x, toPos.y, toPos.z = spot.x, spot.y, spot.z
  toLook.x, toLook.z = spot.hx * app.settings.look, spot.hz * app.settings.look
  local good, err = pcall(physics.setCarPosition, 0, toPos, toLook)
  if good and physics.setCarVelocity then pcall(physics.setCarVelocity, 0, still) end
  if not good then log('teleport refused: ' .. tostring(err)) end
  return good
end

function app:say(text, seconds) self.notice, self.noticeFor = text, seconds or 8 end

function app:teleport(item)
  self.searching = false
  remember(item)
  local goal = self.nav:roadsAt(item)[1]
  if not goal then return self:say('That place is too far from any road on this map.') end
  local spot = jumplib.spot(self.graph, goal, item, self.settings.keepRight and self.settings.lane or -self.settings.lane)
  spot.y = self.ground and self.ground(spot.x, spot.y, spot.z) or spot.y
  log(string.format('teleport to %s: %.1f %.1f %.1f', item.label, spot.x, spot.y, spot.z))
  if not putCar(spot) then return self:say(NOT_ALLOWED, 12) end
  jump = { spot = spot, wait = 0.3 }
end

function app:stop() self.nav:clear() end

function app:zoom(by) self.settings.zoom = math.max(0.3, math.min(4, self.settings.zoom * by)) end

function app:describe(item)
  local dx, dz = item.x - self.view.x, item.z - self.view.z
  local what = item.kind == 'street' and 'Street' or item.kind == 'corner' and 'Corner'
    or (item.what or 'place'):gsub('_', ' '):gsub('^%l', string.upper)
  return what .. ', ' .. navlib.distance(math.sqrt(dx * dx + dz * dz), self.settings.miles) .. ' '
    .. navlib.compass(dx, dz)
end

-- ---------------------------------------------------------------------------------------------
-- Every frame
-- ---------------------------------------------------------------------------------------------

local car = { x = 0, y = 0, z = 0, hx = 0, hz = -1, speed = 0 }
local jumped = false
local ribbon, ribbonRoute
local lastTick, slowest, streetAt = nil, 0, 0

local function readCar()
  local c = ac.getCar(0)
  if not c then return false end
  local at, look = c.position, c.look
  local d = math.sqrt(look.x * look.x + look.z * look.z)
  car.x, car.y, car.z, car.speed = at.x, at.y, at.z, math.abs(c.speedKmh) / 3.6
  if d > 0.05 then car.hx, car.hz = look.x / d, look.z / d end
  return true
end

local function follow(dt)
  local v = app.view
  v.x, v.z, v.hx, v.hz = car.x, car.z, car.hx, car.hz
  local want = 0.42 - 0.24 * math.min(1, car.speed / 30)
  if app.nav.turn and app.nav.route and app.nav.toTurn < 120 then want = math.max(want, 0.45) end
  want = want * app.settings.zoom
  v.scale = v.scale + (want - v.scale) * math.min(1, dt * 1.5)
end

local function checkJump(dt)
  if app.notice then
    app.noticeFor = app.noticeFor - dt
    if app.noticeFor <= 0 then app.notice = nil end
  end
  if not jump then return end
  jump.wait = jump.wait - dt
  if jump.wait > 0 then return end
  local spot, turned = jump.spot, jump.turned
  jump = nil
  if (car.x - spot.x) ^ 2 + (car.z - spot.z) ^ 2 > 30 ^ 2 then
    log('teleport did nothing')
    app:say(NOT_ALLOWED, 12)
  elseif car.hx * spot.hx + car.hz * spot.hz < -0.3 and not turned then -- backwards: this CSP means the other way
    app.settings.look = -app.settings.look
    log('teleport: the car faced backwards, turned around')
    if putCar(spot) then jump = { spot = spot, wait = 0.3, turned = true } end
  end
end

local function tick(dt)
  if loader then loadStep() end
  if not app.graph or not readCar() then return end
  local t0 = clock()
  checkJump(dt)
  app.nav.router.keepRight = app.settings.keepRight
  app.nav.miles = app.settings.miles
  app.nav:update(car, dt, jumped)
  jumped = false
  follow(math.max(dt, 0.001))
  if app.nav.route ~= ribbonRoute then
    ribbonRoute = app.nav.route
    ribbon = ribbonRoute and ribbonlib.new(ribbonRoute, {
      lane = app.settings.keepRight and app.settings.lane or -app.settings.lane, ground = app.ground,
    }) or nil
  end
  streetAt = streetAt - dt
  if streetAt <= 0 and app.nav.state ~= 'driving' then
    streetAt = 0.5
    local here = app.graph:snapCar(car.x, car.y, car.z, car.hx, car.hz, 30)[1]
    app.street = here and app.graph.edges[here.edge].name or nil
  end
  local ms = (clock() - t0) * 1000
  if ms > math.max(4, slowest * 1.5) then
    slowest = ms
    log(string.format('slowest frame of work so far: %.1f ms (%s)', ms, app.nav.state))
  end
end

local function frame(dt)
  local now = clock()
  if dt == nil or sim.isPaused then dt = 0 end
  lastTick = now
  guarded('update', tick, math.min(dt, 0.1))
  saveLog(now)
end

function script.update(dt)
  frame(dt)
end

local lineCalls, waited = 0, 0

function script.draw3D()
  lineCalls = lineCalls + 1
  local nav = app.nav
  if not ribbon or not nav or nav.state ~= 'driving' or not app.settings.line then return end
  local bright = app.settings.brightness * math.max(0.05, tonumber(sim.whiteReferencePoint) or 1)
  guarded('draw3D', draw3d.draw, ribbon, nav.s, app.settings.range, bright, log,
    app.settings.braking and car.speed or nil, app.settings.grip)
end

function script.windowMain(dt)
  -- should script.update ever not be called, the open window keeps the GPS going
  if not lastTick or clock() - lastTick > 0.5 then frame(dt) end
  if ribbon and lineCalls == 0 then
    waited = waited + dt
    if waited > 3 and waited - dt <= 3 then log('the 3D callback was never called: no line on the road') end
  end
  local at, size = ui.getCursor(), ui.availableSpace()
  if (failures.window or 0) >= 5 then
    ui.text('The GPS stopped after an error.\nPlease send this file:\n' .. tostring(logPath()))
    return
  end
  guarded('window', hud.draw, app, size.x, size.y, at.x, at.y)
end

function script.windowSettings()
  local s = app.settings
  local function check(text, key, inverted)
    local on = s[key]
    if inverted then on = not on end
    if ui.checkbox(text, on) then s[key] = not s[key] end
  end
  local function slide(id, key, lo, hi, format)
    ui.setNextItemWidth(220)
    local value, changed = ui.slider('##' .. id, s[key], lo, hi, format)
    if changed then s[key] = value end
  end
  check('Line on the road', 'line')
  check('Colours show when to brake', 'braking')
  slide('grip', 'grip', 0.5, 2.5, 'Grip of your car: %.1f g')
  slide('range', 'range', 80, 500, 'Line length: %.0f m')
  slide('brightness', 'brightness', 0.2, 3, 'Line brightness: %.1f')
  slide('lane', 'lane', 0, 4, 'Line beside the centre: %.1f m')
  check('Drive on the left', 'keepRight', true)
  check('North up on the map', 'northUp')
  check('Miles', 'miles')
  if ui.button('Forget recent places') then
    app.recent = {}
    if recentStore then recentStore:set('') end
  end
  ui.text('Drawing: ' .. draw3d.method())
  ui.text('If something fails, send this file:\n' .. tostring(logPath() or 'the CSP log'))
end

-- ---------------------------------------------------------------------------------------------
-- Start
-- ---------------------------------------------------------------------------------------------

log('GPS (ACMG) ' .. VERSION .. ', CSP ' .. tostring(ac.getPatchVersion and ac.getPatchVersion()) .. ' build '
  .. tostring(ac.getPatchVersionCode and ac.getPatchVersionCode()) .. ', track ' .. trackId())

do
  local missing = {}
  local function need(name, t, keys)
    for key in keys:gmatch('%S+') do
      if type(t) ~= 'table' and type(t) ~= 'userdata' or t[key] == nil then missing[#missing + 1] = name .. key end
    end
  end
  need('ac.', ac, 'getCar getFolder storage onCarJumped getTrackDataFilename')
  need('io.', io, 'load save')
  need('os.', os, 'preciseClock')
  need('render.', render, 'glBegin glVertex glEnd glSetColor GLPrimitiveType quad debugLine setBlendMode '
    .. 'setCullMode setDepthMode')
  need('physics.', physics, 'raycastTrack')
  need('ui.', ui, 'inputText invisibleButton itemHovered setCursor getCursor availableSpace drawLine drawRectFilled '
    .. 'drawCircle drawCircleFilled drawTriangleFilled pathLineTo pathStroke pushClipRect popClipRect '
    .. 'pushDWriteFont popDWriteFont dwriteDrawTextClipped measureDWriteText setKeyboardFocusHere mouseWheel '
    .. 'windowHovered')
  log(#missing == 0 and 'all CSP functions found' or 'missing CSP functions: ' .. table.concat(missing, ', '))
end

-- The height of the road under a point, from the physics surface.
if physics and physics.raycastTrack then
  local from, down = vec3(0, 0, 0), vec3(0, -1, 0)
  app.ground = function (x, y, z)
    from.x, from.y, from.z = x, y + 2.5, z
    local d = physics.raycastTrack(from, down, 6)
    if d and d >= 0 then return y + 2.5 - d end
  end
end

-- Teleports (back to the pits, a restart) are also noticed from the distance jumped.
if ac.onCarJumped then pcall(ac.onCarJumped, 0, function () jumped = true end) end

return app
