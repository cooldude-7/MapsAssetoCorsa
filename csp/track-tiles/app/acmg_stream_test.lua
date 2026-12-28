--[[
  ACMG Stream Test: the window and the log file for the tile streaming test tracks.

  CSP's docs say track scripts can't write files or draw on the screen; apps can do both. The
  track's script hands its report over with ac.store; this app shows it and writes it to a file.
  On any other track it does nothing. UNTESTED IN GAME.
]]

local KEY = 'acmg.stream.'

-- The track's folder and the AC folder, from the full path of one of the track's files.
local okPath, dataFile = pcall(function () return ac.getTrackDataFilename('surfaces.ini') end)
local TRACK_DIR = okPath and type(dataFile) == 'string'
  and dataFile:gsub('\\', '/'):match('^(.*)/data/[^/]*$') or ''
local TRACK = TRACK_DIR:match('[^/]*$')
local AC_DIR = TRACK_DIR:match('^(.*)/content/tracks/') or '.'
local SCRIPT = TRACK_DIR .. '/extension/acmg_tiles.lua'

local function exists(path)
  local ok, file = pcall(io.open, path, 'r')
  if ok and file then file:close() end
  return ok and file ~= nil
end
local OURS = exists(SCRIPT)

local function get(key)
  local ok, v = pcall(function () return ac.load(KEY .. key) end)
  return ok and v or nil
end
local function put(key, value) pcall(function () ac.store(KEY .. key, value) end) end

-- The first place that can be written wins; the window shows it.
local logPath, logError
local function openLog()
  local names = { AC_DIR .. '/apps/lua/acmg_stream_test/acmg_stream_log.txt' }
  local ok, folder = pcall(function () return ac.getFolder(ac.FolderID.ACDocuments) end)
  if ok and type(folder) == 'string' and folder ~= '' then
    names[2] = folder .. '/logs/acmg_stream_log.txt'
  end
  for _, name in ipairs(names) do
    local done, file = pcall(io.open, name, 'a')
    if done and file then
      file:write('\n===== ' .. os.date('%Y-%m-%d %H:%M:%S') .. '  track ' .. TRACK .. '\n')
      file:close()
      logPath = name
      return
    end
    logError = tostring(file)
  end
end

local function append(text)
  if not logPath then return end
  local ok, file = pcall(io.open, logPath, 'a')
  if ok and file then
    file:write(text .. '\n')
    file:close()
  end
end

local written = tonumber(get('logCount')) or 0
local beat, beatSeen, beats = get('alive'), nil, 0
local time, nextTick, nextSave = 0, 0, 10
local backup, backupError = nil, nil

local function saveLines()
  local count = tonumber(get('logCount')) or 0
  if count < written then written = 0 end -- the track was reloaded
  if count == written then return end
  local all = {}
  for line in tostring(get('log') or ''):gmatch('[^\n]+') do all[#all + 1] = line end
  local from = math.max(1, #all - (count - written) + 1)
  if count - written > #all then append('(' .. (count - written - #all) .. ' lines missed)') end
  append(table.concat(all, '\n', from))
  written = count
end

-- If CSP didn't start the track's script, this app can run the very same file itself.
local function startBackup()
  local file, err = io.open(SCRIPT, 'r')
  if not file then
    backupError = tostring(err)
    return
  end
  local text = file:read('*a')
  file:close()
  ACMG_STREAM_HOST = 'app' -- read by runtime.lua
  local chunk, problem = loadstring(text, '@acmg_tiles.lua')
  local ok, result = false, problem
  if chunk then ok, result = pcall(chunk) end
  if ok and type(result) == 'table' then
    backup = result
    append('the app runs the tiles (backup)')
  else
    backupError = tostring(result)
    append('backup failed: ' .. backupError)
  end
end

if OURS then openLog() end

function script.update(dt)
  if not OURS then return end
  time = time + dt
  if backup then backup.update() end
  if time < nextTick then return end
  nextTick = time + 0.5
  beats = beats + 1
  put('app', beats)
  local now = get('alive')
  if now ~= beat then beat, beatSeen = now, time end
  if not beatSeen and not backup and not backupError and time > 20 then
    append('the track script did not start; trying the backup')
    startBackup()
  end
  saveLines()
  if time >= nextSave then
    nextSave = time + 10
    append('--- report\n' .. tostring(get('report') or 'nothing from the track script yet'))
  end
end

local commandNumber = 0
local function command(word)
  commandNumber = commandNumber + 1
  put('command', os.time() .. '-' .. commandNumber .. ' ' .. word)
  append('button: ' .. word)
end

function script.windowMain()
  if not OURS then
    ui.text('This track has no ACMG tiles: load one of the stream test tracks.')
    return
  end
  ui.text(tostring(get('report') or 'Waiting for the track script...'))
  if backup then ui.text('Running from this app: the track script did not start.') end
  if backupError then ui.text('Backup failed: ' .. backupError) end
  ui.text(logPath and ('Log file: ' .. logPath) or ('No log file: ' .. tostring(logError)))
  if ui.button('Start measuring again') then command('reset') end
  ui.sameLine()
  if ui.button('Textures look wrong') then command('textures') end
  ui.sameLine()
  if ui.button('Keep tiles in memory: on/off') then command('keep') end
end
