--[[
  Monitor (ACMG) v0.1: measures how smoothly the current track runs.

  A CSP Lua app (apps/lua/acmg-monitor). It counts frame times while you drive and writes
  Documents/Assetto Corsa/logs/acmg-monitor.json every few seconds. Assetto Corsa Map Generator
  reads that file, adds what the graphics card reports, and suggests a detail level.
  It changes nothing in the game and sends nothing anywhere.
]]

local VERSION = '0.1'
local SAVE_EVERY = 5
local meter = require('src/meter')

local sim = ac.getSim()
local app = { meter = meter.new(), fps = nil, note = nil }
local lastClock, savedAt, memoryAt, shownAt = nil, 0, -10, 0
local shownTime, shownFrames = 0, 0

-- A field that may be missing in some CSP versions.
local function field(t, key)
  local ok, v = pcall(function () return t[key] end)
  if ok then return v end
end

local function call(name)
  local fn = field(ac, name)
  if type(fn) ~= 'function' then return nil end
  local ok, v = pcall(fn)
  if ok then return v end
end

local function trackId()
  local ok, id = pcall(function () return ac.getTrackFullID('/') end)
  return ok and type(id) == 'string' and id or ''
end

local about = {
  track = trackId(),
  csp = tostring(call('getPatchVersion') or ''),
  start = (field(os, 'date') and tostring(os.date('!%Y-%m-%dT%H:%M:%SZ'))) or '',
  width = tonumber(field(sim, 'windowWidth')),
  height = tonumber(field(sim, 'windowHeight')),
}

local path
do
  local ok, folder = pcall(function () return ac.getFolder(ac.FolderID.Logs) end)
  if ok and type(folder) == 'string' and folder ~= '' then path = folder .. '/acmg-monitor.json' end
end
ac.log('[acmg-monitor] ' .. VERSION .. ', writes ' .. tostring(path))

-- MB in use by the game and what Windows lets it use; nil when this CSP doesn't tell.
local function memory()
  local v = call('getVRAMConsumption')
  if type(v) == 'number' then return v end
  if v == nil then return nil end
  return tonumber(field(v, 'usage')), tonumber(field(v, 'budget'))
end

local function step(dt)
  local clock = field(os, 'preciseClock') and os.preciseClock() or nil
  local real = clock and lastClock and clock - lastClock or dt
  lastClock = clock
  if field(sim, 'isPaused') or field(sim, 'isInMainMenu') or field(sim, 'isReplayActive') then return end
  local car = ac.getCar(0)
  local m = app.meter
  meter.frame(m, real, car and car.position.x, car and car.position.z, car and car.speedKmh)
  shownAt = shownAt + real
  shownTime, shownFrames = shownTime + real, shownFrames + 1
  if shownAt >= 0.5 then
    app.fps = shownFrames / shownTime
    shownAt, shownTime, shownFrames = 0, 0, 0
  end
  if m.time - memoryAt >= 2 then
    memoryAt = m.time
    meter.memory(m, memory())
  end
  if path and m.frames > 0 and m.time - savedAt >= SAVE_EVERY then
    savedAt = m.time
    io.save(path, meter.report(m, about))
  end
end

local failures = 0

function script.update(dt)
  if failures >= 5 then return end
  local ok, err = pcall(step, dt)
  if not ok then
    failures = failures + 1
    app.note = 'Error: ' .. tostring(err)
    ac.log('[acmg-monitor] ' .. app.note)
  end
end

function script.windowMain()
  local m = app.meter
  local usual, low = meter.percentile(m, 0.5), meter.percentile(m, 0.01)
  ui.text(app.fps and string.format('Now: %.0f FPS', app.fps) or 'Starting...')
  if usual then
    ui.text(string.format('Usual: %.0f FPS', usual))
    ui.text(string.format('Slowest moments: %.0f FPS', low))
  end
  if m.vramMax then ui.text(string.format('Graphics memory: %.1f GB', m.vramMax / 1024)) end
  ui.text(m.time < 60 and string.format('Drive %.0f more seconds', 60 - m.time) or 'Enough measured. Drive on or quit.')
  if app.note then ui.text(app.note) end
end

return app
