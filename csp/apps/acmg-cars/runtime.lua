--[[
  Real parked cars, the part that talks to Custom Shaders Patch. TEST VERSION, UNTESTED IN GAME.

  The generator joins settings.lua, core.lua, files.lua, the track's list of parked cars (PARKED)
  and this file into one extension/acmg_cars.lua, a CSP track script. It loads the player's own
  installed traffic cars (nobody else has them, and no file of theirs is in the track) and stands
  them where the plain cars are. A plain car is hidden only once a loaded one stands in its place.
  Every CSP call goes through `api` or `method`: when one is missing, the plain cars stay.

  The app "Parked Cars (ACMG)" writes the log file, adjusts height and direction, and can run
  this same file itself (ACMG_CARS_HOST = 'app') if CSP doesn't let the track script do it. The
  two talk through ac.store: numbers, model names and states only, never file names or folders.
]]

local okHost, HOST = pcall(function () return ACMG_CARS_HOST end)
HOST = okHost and HOST or 'track'
local KEY = 'acmg.cars.'
local GLOBALS = { ac = ac, os = os, io = io }
local MAX_FAR = 60 -- beyond this the plain cars' far shapes would show through
local TIMEOUT = 30

local missing, missingList = {}, {}
local function note(name)
  if missing[name] then return end
  missing[name] = true
  missingList[#missingList + 1] = name
end

local function api(tableName, name, quiet)
  local ok, fn = pcall(function () return GLOBALS[tableName][name] end)
  if ok and fn ~= nil then return fn end
  if not quiet then note(tableName .. '.' .. name) end
  return nil
end

-- Calls object:name(...); returns true and the result, or false when missing or failing.
local function method(obj, name, ...)
  if obj == nil then return false end
  local ok, fn = pcall(function () return obj[name] end)
  if not ok or fn == nil then
    note(':' .. name)
    return false
  end
  local done, res = pcall(fn, obj, ...)
  if not done then note(':' .. name .. ' (error: ' .. tostring(res):sub(1, 90) .. ')') end
  return done, res
end

local function field(obj, name)
  local ok, v = pcall(function () return obj[name] end)
  if ok then return v end
  return nil
end

local preciseClock = api('os', 'preciseClock', true)
local function clock() return preciseClock and preciseClock() or os.clock() end

local store, loadKey = api('ac', 'store'), api('ac', 'load')
local function put(key, value) if store then pcall(store, KEY .. key, value) end end
local function get(key)
  if not loadKey then return nil end
  local ok, v = pcall(loadKey, KEY .. key)
  return ok and v or nil
end

-- -------------------------------------------------------------------------------------------
-- Log: CSP's own log, a file of our own where that is allowed, and the app
-- -------------------------------------------------------------------------------------------

local lines, shared, lineCount, dirty, savedAt = {}, {}, 0, false, -10
local t0 = clock()

-- Nothing that names a file or a folder goes to the app or anywhere else.
local function shareable(text)
  return (text:gsub('%S*[/\\]%S*', '<path>'):gsub('%S+%.[kK][nN]5', '<file>'))
end

local function log(fmt, ...)
  local text = string.format('%8.2f  ', clock() - t0) .. string.format(fmt, ...)
  text = text:gsub('%a:[/\\]%S*', '<path>') -- the log is sent to others: no user names
  if ac.log then pcall(ac.log, '[acmg-cars] ' .. text) end
  if #lines >= 400 then table.remove(lines, 40) end
  lines[#lines + 1] = text
  if #shared >= 80 then table.remove(shared, 1) end
  shared[#shared + 1] = shareable(text)
  lineCount, dirty = lineCount + 1, true
  put('log', table.concat(shared, '\n'))
  put('logCount', lineCount)
end

local logFile
local function saveLog(now)
  if not dirty or now - savedAt < 2 then return end
  dirty, savedAt = false, now
  if logFile == nil then
    logFile = false
    local ok, folder = pcall(function () return ac.getFolder(ac.FolderID.Logs) end)
    if ok and type(folder) == 'string' and folder ~= '' then
      logFile = folder .. '/acmg-parked-cars' .. (HOST == 'app' and '-app-host' or '-track') .. '.log'
    end
  end
  local save = api('io', 'save')
  if logFile and save then pcall(save, logFile, table.concat(lines, '\n') .. '\n') end
end

-- -------------------------------------------------------------------------------------------
-- State
-- -------------------------------------------------------------------------------------------

local sim = ac.getSim()
local st, parent, broken
local refs, waiting = {}, {} -- instance -> its loaded node / when its load started
local plain = {} -- mesh name -> scene reference (false: not found)
local found = {}
local files = {} -- model index -> { path, main path }
local levels = {}
local adjusted = ''

local function isNode(ref)
  if ref == nil or type(ref) == 'string' or type(ref) == 'boolean' then return false end
  local ok, empty = pcall(function () return ref:empty() end)
  return not (ok and empty)
end

local function plainMesh(name)
  if plain[name] == nil then
    local find = api('ac', 'findMeshes')
    plain[name] = false
    if find then
      local ok, ref = pcall(find, name)
      if ok and isNode(ref) then plain[name] = ref end
    end
  end
  return plain[name] or nil
end

-- done(node or nil, error text) is called once, now or later.
local function loadNode(file, mainFile, done)
  local tries = {}
  if mainFile and mainFile ~= file then
    tries = { { 'loadKN5LODAsync', true, true }, { 'loadKN5LOD', true, false } }
  else
    tries = { { 'loadKN5Async', false, true }, { 'loadKN5', false, false } }
  end
  local answered = false
  local function answer(a, b)
    if answered then return end
    answered = true
    -- (error, node) or (node): the order isn't documented, so take whichever is a node.
    local ref = isNode(b) and b or isNode(a) and a or nil
    local err = type(a) == 'string' and a or type(b) == 'string' and b or 'empty node'
    local ok, problem = pcall(done, ref, err)
    if not ok then log('error after a load: %s', tostring(problem)) end
  end
  for _, t in ipairs(tries) do
    local name, lod, async = t[1], t[2], t[3]
    local ok, fn = pcall(function () return parent[name] end)
    if ok and fn ~= nil then
      local called, res
      if async and lod then called, res = pcall(fn, parent, file, mainFile, answer)
      elseif async then called, res = pcall(fn, parent, file, answer)
      elseif lod then called, res = pcall(fn, parent, file, mainFile)
      else called, res = pcall(fn, parent, file) end
      if called and async then return end
      if called then return answer(res) end
      note(':' .. name .. ' (error: ' .. tostring(res):sub(1, 90) .. ')')
    else
      note(':' .. name)
    end
  end
  answer(nil, 'no loader')
end

-- What the window added to the settings: metres and degrees for all cars and for one model.
local function adjust(model)
  local id = SETTINGS.models[model].id
  local m = SETTINGS.models[model]
  local up = SETTINGS.up + m.up + (tonumber(get('up')) or 0) + (tonumber(get('up.' .. id)) or 0)
  local turn = SETTINGS.turn + m.turn + (tonumber(get('turn')) or 0)
    + (tonumber(get('turn.' .. id)) or 0)
  return up, turn
end

local function stand(n)
  local i = st.inst[n]
  local s, ref = st.spots[i.spot], refs[n]
  local up, turn = adjust(i.model)
  local look, top = core.axes(s.heading, s.pitch, s.roll, turn)
  if not method(ref, 'setPosition', vec3(s.x + top[1] * up, s.y + top[2] * up, s.z + top[3] * up)) then
    return false
  end
  if method(ref, 'setOrientation', vec3(look[1], look[2], look[3]), vec3(top[1], top[2], top[3])) then
    return true
  end
  -- Without it: turned about the upright axis only, level.
  return (method(ref, 'setRotation', vec3(0, 1, 0), math.atan2(look[1], look[3])))
end

local ops = {}

function ops.load(n, model)
  local started = clock()
  local id, f, inst = SETTINGS.models[model].id, files[model], st.inst[n]
  waiting[n] = started
  log('loading %s (file %d of %d)', id, levels[model][1], levels[model][2])
  loadNode(f[1], f[2], function (ref, err)
    if ref then method(ref, 'setVisible', false) end
    if st.inst[n] ~= inst then return end -- it answered after the time ran out
    waiting[n] = nil
    if ref then
      refs[n] = ref
      -- Shown together these would overlap: moving rims, broken glass, the far-away cockpit.
      for _, q in ipairs({ 'RIM_BLUR_?', 'DAMAGE_GLASS_?', levels[model][1] == 1 and 'COCKPIT_LR' or nil }) do
        local ok, extra = method(ref, 'findNodes', q)
        if ok and isNode(extra) then method(extra, 'setVisible', false) end
      end
      log('loaded %s in %.0f ms', id, (clock() - started) * 1000)
    else
      log('could not load %s: %s', id, tostring(err))
    end
    core.loaded(st, n, ref ~= nil)
  end)
end

function ops.release(n, spot)
  method(refs[n], 'setVisible', false)
  local mesh = plainMesh(st.spots[spot].mesh)
  if mesh then method(mesh, 'setVisible', true) end
end

function ops.place(n, spot)
  local mesh = plainMesh(st.spots[spot].mesh)
  if not mesh then -- two cars in one place would be worse than a plain one
    st.spots[spot].broken = true
    core.giveBack(st, n)
    log('plain car %d was not found; it is left alone', spot)
    return
  end
  if stand(n) and method(refs[n], 'setVisible', true) then
    method(mesh, 'setVisible', false)
    return
  end
  method(refs[n], 'setVisible', false)
  core.giveBack(st, n)
  broken = 'loaded cars cannot be moved'
  log('FAILED: %s; the plain cars stay', broken)
end

-- -------------------------------------------------------------------------------------------
-- Start
-- -------------------------------------------------------------------------------------------

local function start()
  local version = api('ac', 'getPatchVersion', true)
  local okV, v = pcall(function () return version and version() end)
  log('ACMG parked cars %s, host %s, CSP %s, %d places', PARKED.version, HOST,
    tostring(okV and v), #PARKED.spots)
  if #PARKED.spots == 0 then broken = 'no parked cars on this track' return end
  local find = api('ac', 'findNodes')
  for _, query in ipairs({ 'trackRoot:yes', 'staticRoot:yes', 'sceneRoot:yes' }) do
    local ok, ref = false, nil
    if find then ok, ref = pcall(find, query) end
    if ok and isNode(ref) then
      parent = ref
      break
    end
  end
  if not parent then
    broken = 'the track node was not found'
    log('FAILED: %s', broken)
    return
  end
  found = findCars(SETTINGS.models, function (text) log('%s', text) end)
  local models, all = {}, SETTINGS.models
  SETTINGS.models = {}
  for _, m in ipairs(all) do
    local f = found[m.id]
    if f then
      local file, main, count = core.pickFiles(f.files, SETTINGS.level)
      if file then
        models[#models + 1] = m
        files[#models] = { f.root .. f.folder .. '/' .. file, f.root .. f.folder .. '/' .. main }
        levels[#models] = { math.min(SETTINGS.level, count), count }
        for _, one in ipairs(f.files) do
          log('found %s/%s, %s%s', f.folder, one.name,
            one.size and string.format('%.1f MB', one.size / 1e6) or 'size unknown',
            f.guessed and ' (name guessed)' or '')
        end
      end
    end
  end
  SETTINGS.models = models
  if #models == 0 then
    broken = 'none of the traffic cars is installed (or CSP does not let this script look)'
    log('%s; the plain cars stay', broken)
    return
  end
  log('%d traffic cars to choose from', #models)
  local far = math.min(SETTINGS.far, MAX_FAR)
  st = core.new(PARKED.spots, models, { cap = SETTINGS.cap, near = math.min(SETTINGS.near, far - 5),
    far = far, loadGap = SETTINGS.loadGap, scan = 0.25 })
end

local function allPlain()
  if not st then return end
  for n, i in ipairs(st.inst) do
    if refs[n] then method(refs[n], 'setVisible', false) end
    if i.spot then
      local mesh = plainMesh(st.spots[i.spot].mesh)
      if mesh then method(mesh, 'setVisible', true) end
    end
  end
end

local function report()
  local missingText = 'Missing: ' .. (#missingList > 0 and table.concat(missingList, ', ') or 'nothing')
  if broken then return 'Plain cars only: ' .. broken .. '\n' .. missingText end
  if not st then return 'Starting\n' .. missingText end
  local c = core.counts(st)
  return string.format('%d traffic cars standing, %d waiting, %d loading\n%d models usable, %d failed\n%s',
    c.standing, c.waiting, c.loading, c.usable, st.failures, missingText)
end

-- The nearest car standing: the one the window adjusts.
local function nearest(x, z)
  local best, d
  for _, i in ipairs(st.inst) do
    if i.state == core.USED then
      local s = st.spots[i.spot]
      local e = (s.x - x) ^ 2 + (s.z - z) ^ 2
      if not d or e < d then best, d = i.model, e end
    end
  end
  return best and SETTINGS.models[best].id or ''
end

-- -------------------------------------------------------------------------------------------
-- Every frame
-- -------------------------------------------------------------------------------------------

local begun, nextReport, beats, reported, reportedAt, stopped = false, 0, 0, '', -10, false

local function update()
  local now = clock()
  if stopped then return end
  if HOST == 'track' and get('command') == 'stop ' .. PARKED.track then -- the app takes over
    allPlain()
    log('stopped: the app runs the cars now')
    saveLog(now + 10)
    stopped = true
    return
  end
  if not begun then
    if now - t0 < 3 then return end -- let the game finish loading first
    begun = true
    start()
  end
  if st and not broken then
    local at = field(sim, 'cameraPosition')
    if not at then
      local car = ac.getCar(0)
      at = car and car.position
    end
    if not at then return end
    for n, since in pairs(waiting) do
      if now - since > TIMEOUT then
        waiting[n] = nil
        log('%s never answered', SETTINGS.models[st.inst[n].model].id)
        core.loaded(st, n, false)
      end
    end
    for _, a in ipairs(core.step(st, at.x, at.z, now)) do
      if broken then break end
      ops[a[1]](a[2], a[3])
    end
    if broken then allPlain() end
    if now >= nextReport and not broken then -- moved by the window: stand them again
      local parts = { tostring(get('up')), tostring(get('turn')) }
      for _, m in ipairs(SETTINGS.models) do
        parts[#parts + 1] = tostring(get('up.' .. m.id)) .. tostring(get('turn.' .. m.id))
      end
      local text = table.concat(parts, '|')
      if text ~= adjusted then
        adjusted = text
        for n, i in ipairs(st.inst) do if i.state == core.USED then stand(n) end end
      end
      put('nearest', nearest(at.x, at.z))
    end
  end
  if now >= nextReport then
    nextReport = now + 0.5
    local text = report()
    put('report', text)
    beats = beats + 1
    put('alive', HOST .. ' ' .. beats)
    put('state', broken and 'plain' or st and 'running' or 'starting')
    if text ~= reported and now - reportedAt > 10 then
      reported, reportedAt = text, now
      log('%s', (text:gsub('\n', '; ')))
    end
    saveLog(now)
  end
end

local crashed = false
local function safeUpdate()
  if crashed then return end
  local ok, err = pcall(update)
  if not ok then -- never let an error break the track: plain cars back, and stop
    crashed = true
    broken = 'script error'
    pcall(allPlain)
    pcall(log, 'FAILED: script error: %s', tostring(err))
    pcall(saveLog, clock() + 10)
    put('report', 'Plain cars only: ' .. broken)
    put('state', 'plain')
  end
end

if HOST == 'app' then return { update = safeUpdate, report = report } end
function script.update() safeUpdate() end
