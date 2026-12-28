--[[
  Tile streaming, the part that talks to Custom Shaders Patch. The generator joins core.lua, the
  track's tile list (TILES) and this file into one extension/acmg_tiles.lua, so the script needs
  no file access of its own (track scripts have none outside their folder, and can't write).

  It runs as a CSP track script. The ACMG Stream Test app can also run it (ACMG_STREAM_HOST =
  'app'), as a backup if CSP doesn't start track scripts.

  UNTESTED IN GAME. Every CSP call goes through `api` or `method`: a missing function is noted
  in the report and the track keeps working with its simple stand-in buildings.
]]

local okHost, HOST = pcall(function () return ACMG_STREAM_HOST end)
HOST = okHost and HOST or 'track'
local GLOBALS = { ac = ac, ui = ui, os = os }
local KEY = 'acmg.stream.' -- ac.store keys shared with the app

local missing, missingList = {}, {}
local function note(name)
  if not missing[name] then
    missing[name] = true
    missingList[#missingList + 1] = name
  end
end

-- A function of a global table (ac, ui, os), or nil when this CSP doesn't have it.
local function api(tableName, name, quiet)
  local ok, fn = pcall(function () return GLOBALS[tableName][name] end)
  if ok and fn ~= nil then return fn end
  if not quiet then note(tableName .. '.' .. name) end
  return nil
end

-- Calls object:name(...); returns true and the results, or false when missing or failing.
local function method(obj, name, ...)
  if obj == nil then return false end
  local ok, fn = pcall(function () return obj[name] end)
  if not ok or fn == nil then
    note(':' .. name)
    return false
  end
  local res = { pcall(fn, obj, ...) }
  if not res[1] then note(':' .. name .. ' (error: ' .. tostring(res[2]):sub(1, 90) .. ')') end
  return res[1], res[2]
end

local function field(obj, name)
  local ok, v = pcall(function () return obj[name] end)
  if ok then return v end
  return nil
end

local preciseClock = api('os', 'preciseClock', true)
local function clock()
  if preciseClock then return preciseClock() end
  return os.clock()
end

local store, loadKey = api('ac', 'store'), api('ac', 'load')
local function put(key, value) if store then pcall(store, KEY .. key, value) end end
local function get(key)
  if not loadKey then return nil end
  local ok, v = pcall(loadKey, KEY .. key)
  return ok and v or nil
end

local lines, lineCount = {}, 0
local t0 = clock()
local function log(fmt, ...)
  local text = string.format('%8.2f  ', clock() - t0) .. string.format(fmt, ...)
  if ac.log then pcall(ac.log, '[acmg-stream] ' .. text) end
  lineCount = lineCount + 1
  lines[#lines + 1] = text
  if #lines > 80 then table.remove(lines, 1) end
  put('log', table.concat(lines, '\n'))
  put('logCount', lineCount)
end

-- -------------------------------------------------------------------------------------------
-- State
-- -------------------------------------------------------------------------------------------

local sim = ac.getSim()
local st = core.new(TILES.items, TILES.config)
local stats = core.newStats()
local refs = {} -- item index -> scene reference of its loaded KN5
local lows = {} -- item index -> scene reference of its simple stand-in (false: none)
local broken = nil
local parent = nil
local shared = nil -- the KN5 holding the shared textures
local folderIndex, folders = 1, nil
local loadMs = { last = 0, worst = 0, sum = 0, n = 0 }
local lastWork, lastOp, spikes = -10, 'start', 0
local lastTime, lastPos = nil, nil
local samples, nextReport, nextSample = {}, 0, 0
local droppedMb, maxHeldMb = 0, 0
local beats = 0
local warm = false -- measuring starts once the first tiles are in

-- How a tile finds the shared textures; the app can switch between them.
--   lod    loadKN5LODAsync(tile, shared KN5): the tile reads textures from the shared file
--   files  loadKN5Async(tile), then setMaterialTexture with .dds files from tiles/tex
local textureMethod = 'lod'

local function candidateFolders()
  local out = { 'tiles/' } -- relative to this script (CSP's rule for loadKN5, ASSUMED)
  local dataFile = api('ac', 'getTrackDataFilename')
  if dataFile then
    local ok, path = pcall(dataFile, 'surfaces.ini')
    if ok and type(path) == 'string' then
      local root = path:gsub('\\', '/'):match('^(.*)/data/[^/]*$')
      if root then out[#out + 1] = root .. '/extension/tiles/' end
    end
  end
  out[#out + 1] = 'content/tracks/' .. TILES.track .. '/extension/tiles/' -- from the AC folder
  if HOST == 'app' then table.remove(out, 1) end
  return out
end

local function isNode(ref)
  if ref == nil or type(ref) == 'string' or type(ref) == 'boolean' then return false end
  local ok, empty = pcall(function () return ref:empty() end)
  return not (ok and empty)
end

-- Runs one of the four loaders. done(ref or nil, error text) is called once, now or later.
local function loadNode(file, mainFile, done)
  local names = mainFile and { 'loadKN5LODAsync', 'loadKN5LOD' } or { 'loadKN5Async', 'loadKN5' }
  local answered = false
  local function answer(a, b)
    if answered then return end
    answered = true
    -- The SDK passes (error, node); the order isn't documented, so take whichever is a node.
    local ref = isNode(b) and b or isNode(a) and a or nil
    local err = type(a) == 'string' and a or type(b) == 'string' and b or 'empty node'
    local ok, problem = pcall(done, ref, err)
    if not ok then log('error after loading %s: %s', file, tostring(problem)) end
  end
  for k, name in ipairs(names) do
    local ok, fn = pcall(function () return parent[name] end)
    if ok and fn ~= nil then
      local called, res
      if k == 1 then
        if mainFile then called, res = pcall(fn, parent, file, mainFile, answer)
        else called, res = pcall(fn, parent, file, answer) end
        if called then return end
      else
        if mainFile then called, res = pcall(fn, parent, file, mainFile)
        else called, res = pcall(fn, parent, file) end
        if called then return answer(res) end
      end
      note(':' .. name .. ' (error: ' .. tostring(res):sub(1, 90) .. ')')
    else
      note(':' .. name)
    end
  end
  answer(nil, 'no loader')
end

local function remove(ref)
  if ref == nil then return true end
  method(ref, 'setVisible', false)
  if method(ref, 'dispose') then return true end
  if st.cfg.canDrop then
    st.cfg.canDrop = false
    log('tiles cannot be removed; they are hidden and reused from now on')
  end
  return false
end

local function fromFiles(ref)
  for _, t in ipairs(TILES.textures) do
    local ok, mesh = method(ref, 'findMeshes', 'material:' .. t[1])
    if ok and isNode(mesh) then
      method(mesh, 'setMaterialTexture', t[2], folders[folderIndex] .. 'tex/' .. t[3])
    end
  end
end

local function lowNode(i)
  if lows[i] == nil then
    local find, name = api('ac', 'findMeshes'), TILES.items[i].low
    lows[i] = false
    if find and name then
      local ok, ref = pcall(find, name)
      if ok and isNode(ref) then lows[i] = ref end
    end
  end
  return lows[i] or nil
end

local function work(op, i)
  lastWork = clock()
  lastOp = op .. ' ' .. (i and TILES.items[i].id or '')
end

local ops = {}

function ops.load(i, token)
  local item, started = TILES.items[i], clock()
  local folder = folders[folderIndex]
  work('load', i)
  local main = item.shared and textureMethod == 'lod' and folder .. TILES.shared or nil
  loadNode(folder .. item.file, main, function (ref, err)
    local ms = (clock() - started) * 1000
    work('arrive', i)
    if ref then method(ref, 'setVisible', false) end
    if core.loaded(st, i, token, ref ~= nil, clock()) then
      refs[i] = ref
      if item.shared and textureMethod == 'files' then fromFiles(ref) end
      loadMs.last, loadMs.worst = ms, math.max(loadMs.worst, ms)
      loadMs.sum, loadMs.n = loadMs.sum + ms, loadMs.n + 1
      log('loaded %s in %.0f ms (%.2f MB)', item.id, ms, item.mb)
    elseif ref then
      remove(ref) -- too late, or already replaced
    else
      log('could not load %s: %s', item.id, tostring(err))
    end
  end)
end

function ops.show(i)
  work('show', i)
  method(refs[i], 'setVisible', true)
  local low = lowNode(i)
  if low then method(low, 'setVisible', false) end
end

function ops.hide(i)
  work('hide', i)
  local low = lowNode(i)
  if low then method(low, 'setVisible', true) end
  method(refs[i], 'setVisible', false)
end

function ops.drop(i)
  work('drop', i)
  local ref = refs[i]
  if remove(ref) then
    refs[i] = nil
    droppedMb = droppedMb + TILES.items[i].mb
  else
    st.s[i] = core.HIDDEN -- it is still there: show it again when needed
  end
end

-- -------------------------------------------------------------------------------------------
-- Start: find the parent node and a folder spelling that works, by loading the shared file
-- -------------------------------------------------------------------------------------------

local started = false

local function tryFolder()
  if folderIndex > #folders then
    broken = 'no tile file could be loaded'
    log('FAILED: %s', broken)
    return
  end
  local path = folders[folderIndex] .. TILES.shared
  loadNode(path, nil, function (ref, err)
    if ref then
      shared = ref -- kept for good, so its textures stay in memory
      method(shared, 'setVisible', false)
      log('shared textures loaded from %s', path)
      core.startBurst(st, clock())
      started = true
    else
      log('not found as %s: %s', path, tostring(err))
      folderIndex = folderIndex + 1
      tryFolder()
    end
  end)
end

local function start()
  log('ACMG tile streaming %s, host %s, track %s, %d tile files', TILES.version, HOST,
    TILES.track, #TILES.items)
  if #TILES.items == 0 then
    started = true
    return
  end
  local find = api('ac', 'findNodes')
  for _, query in ipairs({ 'trackRoot:yes', 'staticRoot:yes', 'sceneRoot:yes' }) do
    local ok, ref = false, nil
    if find then ok, ref = pcall(find, query) end
    if ok and isNode(ref) then
      parent = ref
      log('tiles go under %s', query)
      break
    end
  end
  if not parent then
    broken = 'the track node was not found'
    log('FAILED: %s', broken)
    return
  end
  folders = candidateFolders()
  tryFolder()
end

-- -------------------------------------------------------------------------------------------
-- Report
-- -------------------------------------------------------------------------------------------

local function vram()
  local fn = api('ac', 'getVRAMConsumption')
  if not fn then return nil end
  local ok, v = pcall(fn)
  if not ok then return nil end
  if type(v) == 'number' then return v end
  return tonumber(field(v, 'usage'))
end

local function results()
  return { tiles = #TILES.items, broken = broken, loads = st.loads, drops = st.drops,
    late = st.late, failures = st.failures + st.timeouts }
end

local function report()
  local c = core.counts(st)
  local word, why = core.verdict(stats, results())
  local q, b = stats.quiet, stats.busy
  local out = {
    string.format('%s: %s', word, why),
    string.format('Tiles: %d shown, %d loading, %d waiting, %d hidden, %d failed (%.0f MB held)',
      c.shown, c.loading, c.waiting, c.hidden, c.failed, c.mb),
    string.format('Loads: %d done, last %.0f ms, average %.0f ms, worst %.0f ms; %d removed, %d late',
      st.loads, loadMs.last, loadMs.n > 0 and loadMs.sum / loadMs.n or 0, loadMs.worst, st.drops,
      st.late),
    string.format('Frames while loading: average %.1f ms, 1%% worst %.1f ms, worst %.0f ms (%d over 50)',
      core.average(b), core.percentile(b, 0.99), b.worst, b.over50),
    string.format('Frames otherwise:     average %.1f ms, 1%% worst %.1f ms, worst %.0f ms (%d over 50)',
      core.average(q), core.percentile(q, 0.99), q.worst, q.over50),
    string.format('Graphics memory: %s, tiles removed so far %.0f MB, given back: %s',
      samples[#samples] and string.format('%.0f MB', samples[#samples].vram) or 'not available',
      droppedMb, core.memoryVerdict(samples)),
    string.format('Textures: %s. Removing tiles: %s.', textureMethod, st.cfg.canDrop and 'on' or 'off'),
    'Missing: ' .. (#missingList > 0 and table.concat(missingList, ', ') or 'nothing'),
  }
  return table.concat(out, '\n'), word
end

local function resetStats()
  stats, spikes = core.newStats(), 0
  st.late = 0
end

local lastCommand = get('command')
local function commands()
  local cmd = get('command') -- '<number> <word>', written by the app
  if cmd == nil or cmd == lastCommand then return end
  lastCommand = cmd
  local word = tostring(cmd):match('%s(%w+)$')
  log('command: %s', tostring(word))
  if word == 'reset' then
    resetStats()
  elseif word == 'textures' and started and #TILES.items > 0 then
    textureMethod = textureMethod == 'lod' and 'files' or 'lod'
    for i, ref in pairs(refs) do
      ops.hide(i)
      remove(ref)
      refs[i] = nil
    end
    core.reset(st, clock())
  elseif word == 'keep' then
    st.cfg.canDrop = not st.cfg.canDrop
  end
end

-- -------------------------------------------------------------------------------------------
-- Every frame
-- -------------------------------------------------------------------------------------------

local function measure(ms, now)
  local busy = st.inflight > 0 or now - lastWork < 0.25
  core.addFrame(stats, ms, busy)
  if ms > 33.4 and spikes < 200 then
    spikes = spikes + 1
    log('slow frame %.0f ms%s', ms, busy and (', after ' .. lastOp) or ', no tile work')
  end
end

local function update()
  local now = clock()
  local ms = lastTime and (now - lastTime) * 1000 or 0
  lastTime = now
  if not started and not broken and parent == nil then start() end

  local car = ac.getCar(0)
  if not car then return end
  local pos, vel = car.position, field(car, 'velocity')
  local dt = ms / 1000
  if lastPos then
    local speed = vel and math.sqrt(vel.x * vel.x + vel.z * vel.z) or 0
    if core.isTeleport(st.cfg, lastPos.x, lastPos.z, pos.x, pos.z, speed, dt) then
      log('teleport or restart')
      core.startBurst(st, now)
    end
  else
    lastPos = {}
  end

  local paused = field(sim, 'dt') == 0
  if started and not broken and #TILES.items > 0 then
    local focus = { x = pos.x, z = pos.z, vx = vel and vel.x or 0, vz = vel and vel.z or 0 }
    if not vel and lastPos.x and dt > 0 then -- no velocity in this CSP: from the last position
      focus.vx, focus.vz = (pos.x - lastPos.x) / dt, (pos.z - lastPos.z) / dt
    end
    for _, a in ipairs(core.step(st, focus, now)) do ops[a[1]](a[2], a[3]) end
  end
  lastPos.x, lastPos.z = pos.x, pos.z

  if started and not st.burst and not warm then
    warm = true
    log('first tiles are in; measuring starts')
  end
  if #TILES.items == 0 and now - t0 > 15 then warm = true end
  if warm and not paused and not st.burst and ms > 0 then measure(ms, now) end

  if now >= nextSample then
    nextSample = now + 2
    local v = vram()
    if v and warm then
      local held = core.counts(st).mb
      samples[#samples + 1] = { vram = v, held = held, dropped = droppedMb }
      if #samples > 900 then table.remove(samples, 1) end
      if held > maxHeldMb then maxHeldMb = held end
      if #samples % 60 == 0 and st.cfg.canDrop and core.memoryVerdict(samples) == 'growing' then
        st.cfg.canDrop = false
        log('graphics memory is not given back; tiles are hidden and reused from now on')
      end
    end
  end
  if now >= nextReport then
    nextReport = now + 0.5
    commands()
    local text, word = report()
    put('report', text)
    beats = beats + 1
    put('alive', HOST .. ' ' .. beats)
    if ac.debug then
      pcall(ac.debug, 'stream result', word)
      pcall(ac.debug, 'stream worst frame while loading (ms)', stats.busy.worst)
    end
  end
end

local crashed = false
local function safeUpdate()
  if crashed then return end
  local ok, err = pcall(update)
  if not ok then -- never let an error break the track: stop and say so
    crashed = true
    broken = 'script error: ' .. tostring(err)
    log('FAILED: %s', broken)
    put('report', 'FAIL: ' .. broken)
  end
end

local onStart = api('ac', 'onSessionStart')
if onStart then
  pcall(onStart, function ()
    log('session start')
    core.startBurst(st, clock())
  end)
end

-- Docs say track scripts have no HUD; if this CSP gives them one, use it until the app runs.
local appBeat, appSeen = get('app'), -10
local function draw()
  local beat = get('app') -- a counter: it changes while the app runs
  if beat ~= appBeat then appBeat, appSeen = beat, clock() end
  if clock() - appSeen < 3 then return end
  local window, text = api('ui', 'transparentWindow', true), api('ui', 'text', true)
  if not window or not text then return end
  window('acmgStream', vec2(20, 120), vec2(760, 220), true, false, function () text((report())) end)
end

if HOST == 'app' then
  return { update = safeUpdate, report = report }
end
function script.update() safeUpdate() end
function script.drawUI() pcall(draw) end
