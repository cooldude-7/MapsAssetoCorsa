--[[
  Finds the player's own traffic cars: content/cars/nohesi_traffic_<model>/*.kn5. Only looks:
  nothing is copied, changed or sent anywhere. Every call is checked first; `say` gets a line
  for the log. Returns a function: find(models, say) -> { [model id] = { root, folder, files } }.
]]
local PREFIX = 'nohesi_traffic_'

local function acFolder()
  local ok, path = pcall(function () return ac.getTrackDataFilename('surfaces.ini') end)
  if not ok or type(path) ~= 'string' then return nil end
  return path:gsub('\\', '/'):match('^(.*)/content/tracks/')
end

-- Names in a folder, or nil when this script may not look (or CSP has no such function).
local function list(dir, mask, say)
  local ok, scan = pcall(function () return io.scanDir end)
  if not ok or scan == nil then
    say('io.scanDir is missing: file names are guessed')
    return nil
  end
  local names, seen = {}, {}
  local function add(name)
    if type(name) == 'string' and not seen[name] then
      seen[name] = true
      names[#names + 1] = name
    end
  end
  local done, res = pcall(scan, dir, mask, function (name) add(name) end)
  if not done then
    say('io.scanDir failed: ' .. (tostring(res):gsub('%S*[/\\]%S*', '<path>')):sub(1, 80))
    return nil
  end
  if type(res) == 'table' then for _, name in ipairs(res) do add(name) end end
  return names
end

-- Size in bytes; false when there is no such file; nil when files can't be opened from here.
local function size(path)
  local ok, open = pcall(function () return io.open end)
  if not ok or open == nil then return nil end
  local done, file = pcall(open, path, 'rb')
  if not done then return nil end
  if not file then return false end
  local got, bytes = pcall(function () return file:seek('end') end)
  pcall(function () file:close() end)
  return got and tonumber(bytes) or 0
end

local function guesses(folder, id)
  local out = {}
  for _, stem in ipairs({ folder, id }) do
    out[#out + 1] = stem .. '.kn5'
    for _, l in ipairs({ 'b', 'c', 'd' }) do
      out[#out + 1] = stem .. '_lod_' .. l .. '.kn5'
      out[#out + 1] = stem .. '_' .. l .. '.kn5'
    end
  end
  return out
end

return function (models, say)
  local found = {}
  local base = acFolder()
  local roots = { base and base .. '/content/cars/' or nil }
  roots[#roots + 1] = 'content/cars/' -- from the game's folder
  local here, dirs = nil, nil
  for _, root in ipairs(roots) do
    local names = list(root:sub(1, -2), PREFIX .. '*', say)
    if names and #names > 0 then
      here, dirs = root, {}
      for _, n in ipairs(names) do dirs[n:lower()] = n end
      break
    end
  end
  say(here and 'traffic car folders seen' or 'no traffic car folder could be listed')
  for _, m in ipairs(models) do
    local folder = PREFIX .. m.id
    if dirs then folder = dirs[folder] end
    if folder then
      local root = here or roots[1]
      local dir, files, blind = root .. folder, {}, true
      local names = here and list(dir, '*.kn5', say)
      if names and #names > 0 then
        blind = false
        for _, n in ipairs(names) do files[#files + 1] = { name = n, size = size(dir .. '/' .. n) or nil } end
      else
        for _, n in ipairs(guesses(folder, m.id)) do
          local bytes = size(dir .. '/' .. n)
          if bytes then files[#files + 1] = { name = n, size = bytes } end
          if bytes ~= nil then blind = false end -- opening files works, so "no" means no
        end
      end
      if blind then files = { { name = folder .. '.kn5' } } end
      if #files > 0 then
        found[m.id] = { root = root, folder = folder, files = files, guessed = blind }
      end
    end
  end
  return found
end
