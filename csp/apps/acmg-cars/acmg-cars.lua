--[[
  Parked Cars (ACMG) v0.1, TEST VERSION, UNTESTED IN GAME.

  On a map built with the option "my own traffic cars", the map's own script puts the player's
  installed traffic cars where the plain parked cars are (runtime.lua). CSP's docs say such track
  scripts can't write files; apps can. So this app
  - writes the log: Documents/Assetto Corsa/logs/acmg-parked-cars.log (the one to send back),
  - has the buttons for height and direction, and remembers them,
  - runs the map's script itself if CSP didn't start it, or didn't let it reach the cars.
  On any other map it does nothing.
]]

local KEY = 'acmg.cars.'
local SETTINGS = require('settings')
local findCars = require('files')

local okPath, dataFile = pcall(function () return ac.getTrackDataFilename('surfaces.ini') end)
local TRACK_DIR = okPath and type(dataFile) == 'string'
  and dataFile:gsub('\\', '/'):match('^(.*)/data/[^/]*$') or ''
local TRACK = TRACK_DIR:match('[^/]*$')

local function read(path)
  local ok, text = pcall(function () return io.load(path) end)
  return ok and type(text) == 'string' and text or nil
end
local SCRIPT = read(TRACK_DIR .. '/extension/acmg_cars.lua')

local function get(key)
  local ok, v = pcall(function () return ac.load(KEY .. key) end)
  return ok and v or nil
end
local function put(key, value) pcall(function () ac.store(KEY .. key, value) end) end

-- -------------------------------------------------------------------------------------------
-- Log file
-- -------------------------------------------------------------------------------------------

local lines, dirty, logPath = {}, false, nil
local function log(text)
  if ac.log then pcall(ac.log, '[acmg-cars app] ' .. text) end
  if #lines >= 600 then table.remove(lines, 60) end -- keep the start: it has the file names
  lines[#lines + 1] = text
  dirty = true
end

local function save()
  if not dirty then return end
  dirty = false
  if logPath == nil then
    logPath = false
    local ok, folder = pcall(function () return ac.getFolder(ac.FolderID.Logs) end)
    if ok and type(folder) == 'string' and folder ~= '' then logPath = folder .. '/acmg-parked-cars.log' end
  end
  if logPath then pcall(function () io.save(logPath, table.concat(lines, '\n') .. '\n') end) end
end

local taken = 0
local function copyTrackLog() -- what the track script handed over since the last look
  local count = tonumber(get('logCount')) or 0
  if count < taken then taken = 0 end
  if count == taken then return end
  local all = {}
  for line in tostring(get('log') or ''):gmatch('[^\n]+') do all[#all + 1] = line end
  for k = math.max(1, #all - (count - taken) + 1), #all do log('map: ' .. all[k]) end
  taken = count
end

-- -------------------------------------------------------------------------------------------
-- Height and direction, remembered by CSP as one line of text: up=0.02;turn=180;up.audi_a6=...
-- -------------------------------------------------------------------------------------------

local adjust, keep = {}, nil
do
  local ok, stored = pcall(function () return ac.storage('adjust', '') end)
  if ok and stored then keep = stored end
  local okText, text = pcall(function () return keep:get() end)
  for key, value in tostring(okText and text or ''):gmatch('([%w._]+)=([%d.-]+)') do
    adjust[key] = tonumber(value)
  end
end

local function send()
  put('up', adjust.up or 0)
  put('turn', adjust.turn or 0)
  for _, m in ipairs(SETTINGS.models) do
    put('up.' .. m.id, adjust['up.' .. m.id] or 0)
    put('turn.' .. m.id, adjust['turn.' .. m.id] or 0)
  end
end

local function change(key, value)
  adjust[key] = value
  local parts = {}
  for k, v in pairs(adjust) do if v ~= 0 then parts[#parts + 1] = k .. '=' .. string.format('%.2f', v) end end
  table.sort(parts)
  local text = table.concat(parts, ';')
  if keep then pcall(function () keep:set(text) end) end
  log('settings now: ' .. (text ~= '' and text or 'none'))
  send()
end

-- -------------------------------------------------------------------------------------------
-- Watching the map's script, and running it from here if it can't do its work
-- -------------------------------------------------------------------------------------------

local time, nextTick = 0, 0
local beat, beatAt = get('alive'), nil
local host, tried, why = nil, false, nil
local startAt = nil

local function takeOver(reason)
  tried, why = true, reason
  log('the app takes over: ' .. reason)
  put('command', 'stop ' .. TRACK)
  startAt = time + 2 -- the map's script puts its cars away first
end

local function startHost()
  startAt = nil
  ACMG_CARS_HOST = 'app' -- read by runtime.lua
  local chunk, problem = loadstring(SCRIPT, '@acmg_cars.lua')
  local ok, result = false, problem
  if chunk then ok, result = pcall(chunk) end
  if ok and type(result) == 'table' and result.update then
    host = result
    log('the app runs the cars')
  else
    log('the app cannot run them either: ' .. tostring(result))
  end
end

if SCRIPT then
  put('command', '')
  local okV, v = pcall(function () return ac.getPatchVersion() end)
  log('Parked Cars (ACMG) 0.1, CSP ' .. tostring(okV and v) .. ', map ' .. TRACK)
  local seen = {}
  for id, f in pairs(findCars(SETTINGS.models, function (text) log('files: ' .. text) end)) do
    for _, one in ipairs(f.files) do
      seen[#seen + 1] = string.format('  %s/%s %s%s', f.folder, one.name,
        one.size and string.format('%.1f MB', one.size / 1e6) or 'size unknown',
        f.guessed and ' (name guessed)' or '')
    end
    if #f.files == 0 then seen[#seen + 1] = '  ' .. id .. ': no KN5' end
  end
  table.sort(seen)
  log(#seen .. ' KN5 files of your traffic cars:')
  for _, line in ipairs(seen) do log(line) end
  send()
end

function script.update(dt)
  if not SCRIPT then return end
  time = time + dt
  if startAt and time >= startAt then startHost() end
  if host then host.update() end
  if time < nextTick then return end
  nextTick = time + 1
  local now = get('alive')
  if now ~= beat then beat, beatAt = now, time end
  if not tried and time > 20 then
    if not beatAt then takeOver('CSP did not start the map\'s script')
    elseif get('state') == 'plain' then takeOver('the map\'s script could not use the cars') end
  end
  copyTrackLog()
  save()
end

-- -------------------------------------------------------------------------------------------
-- Window
-- -------------------------------------------------------------------------------------------

local function rows(name, suffix)
  local up, turn = adjust['up' .. suffix] or 0, adjust['turn' .. suffix] or 0
  ui.text(string.format('%s: %+.0f cm, turned %.0f degrees', name, up * 100, turn))
  if ui.button('Up 1 cm##' .. name) then change('up' .. suffix, up + 0.01) end
  ui.sameLine()
  if ui.button('Down 1 cm##' .. name) then change('up' .. suffix, up - 0.01) end
  ui.sameLine()
  if ui.button('Up 10##' .. name) then change('up' .. suffix, up + 0.1) end
  ui.sameLine()
  if ui.button('Down 10##' .. name) then change('up' .. suffix, up - 0.1) end
  ui.sameLine()
  if ui.button('Turn 90##' .. name) then change('turn' .. suffix, (turn + 90) % 360) end
end

function script.windowMain()
  if not SCRIPT then
    ui.text('This map was not built with "my own traffic cars".')
    return
  end
  ui.text(tostring(get('report') or 'Waiting for the map\'s script...'))
  if tried then ui.text((host and 'Running from this app: ' or 'Tried from this app: ') .. why) end
  ui.separator()
  rows('All cars', '')
  local id = get('nearest')
  if type(id) == 'string' and id ~= '' then rows('Only ' .. id, '.' .. id) end
  ui.separator()
  ui.text('If something is wrong, send this file:\n' .. tostring(logPath or 'the CSP log'))
end
