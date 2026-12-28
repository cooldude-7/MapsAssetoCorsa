-- A stand-in for the parts of CSP the parked cars script and its app use (csp/apps/acmg-cars).
-- STUB.lacks names functions to leave out; STUB.fail makes loads fail; files are STUB.disk.
STUB = { clock = 0, kv = {}, log = {}, saved = {}, disk = {}, lacks = {}, loads = {}, pending = {},
  nodes = {}, meshes = {}, loadMode = 'async', kept = '', clicks = {}, text = {} }

local function known(name, t)
  return setmetatable({}, { __index = function (_, k)
    if STUB.lacks[name .. '.' .. k] then return nil end
    return t[k]
  end })
end

function vec3(x, y, z)
  assert(x == x and y == y and z == z, 'vec3 got NaN')
  return { x = x, y = y, z = z }
end

local Node = {}
local function node(name)
  local n = { name = name, visible = true }
  STUB.nodes[#STUB.nodes + 1] = n
  return setmetatable(n, { __index = function (_, k)
    if STUB.lacks[':' .. k] then return nil end
    return Node[k]
  end })
end
function Node:empty() return self.name == '' end
function Node:setVisible(v) self.visible = v return self end
function Node:setPosition(p) self.pos = p return self end
function Node:setOrientation(look, up) self.look, self.up = look, up return self end
function Node:setRotation(axis, angle) self.axis, self.angle = axis, angle return self end
function Node:findNodes(q) return node('') end

local function load(file, main)
  STUB.loads[#STUB.loads + 1] = { file = file, main = main }
  if STUB.fail and file:find(STUB.fail, 1, true) then return nil end
  assert(STUB.disk[file], 'loaded a file that is not there: ' .. file)
  local n = node(file)
  n.car = true
  return n
end
local function later(file, main, callback)
  STUB.pending[#STUB.pending + 1] = function ()
    local n = load(file, main)
    if n then callback(nil, n) else callback('cannot read the file', nil) end
  end
end
function Node:loadKN5LODAsync(file, main, callback) later(file, main, callback) end
function Node:loadKN5Async(file, callback) later(file, nil, callback) end
function Node:loadKN5LOD(file, main) return load(file, main) end
function Node:loadKN5(file) return load(file) end

function answer() -- CSP finishes the loads that wait
  local list = STUB.pending
  STUB.pending = {}
  for _, fn in ipairs(list) do fn() end
end

SIM = { cameraPosition = vec3(0, 0, 0) }
ac = known('ac', {
  getSim = function () return SIM end,
  getCar = function () return { position = SIM.cameraPosition } end,
  log = function (t) STUB.log[#STUB.log + 1] = t end,
  store = function (k, v) STUB.kv[k] = v end,
  load = function (k) return STUB.kv[k] end,
  getPatchVersion = function () return '0.2.11' end,
  getTrackDataFilename = function (n) return 'C:\\Users\\someone\\AC\\content\\tracks\\test_map\\data\\' .. n end,
  FolderID = { Logs = 7 },
  getFolder = function (id) assert(id == 7) return 'C:/Users/someone/logs' end,
  storage = function (_, d) return { get = function () return STUB.kept end, set = function (_, v) STUB.kept = v end } end,
  findNodes = function (q) return node(q == 'trackRoot:yes' and 'track' or '') end,
  findMeshes = function (name)
    if STUB.meshes[name] == nil then return node('') end
    return STUB.meshes[name]
  end,
})

local realOpen = io.open
io = known('io', {
  scanDir = function (dir, mask)
    if STUB.scanFails then error('access denied: ' .. dir) end
    local out, seen = {}, {}
    local pattern = '^' .. mask:gsub('[%.%-]', '%%%0'):gsub('%*', '.*') .. '$'
    for path in pairs(STUB.disk) do
      if path:sub(1, #dir + 1) == dir .. '/' then
        local name = path:sub(#dir + 2):match('^[^/]+')
        if name:match(pattern) and not seen[name] then
          seen[name] = true
          out[#out + 1] = name
        end
      end
    end
    table.sort(out)
    return out
  end,
  open = function (path)
    if not STUB.disk[path] then return nil end
    return { seek = function () return STUB.disk[path] end, close = function () end }
  end,
  load = function (path) return STUB.texts and STUB.texts[path] end,
  save = function (path, data) STUB.saved[path] = data return true end,
})
os = { clock = function () return STUB.clock end, preciseClock = function () return STUB.clock end }
ui = {
  text = function (t) STUB.text[#STUB.text + 1] = t end, sameLine = function () end, separator = function () end,
  button = function (label) return STUB.clicks[label] == true end,
}
script = {}

function plainCar(name) STUB.meshes[name] = node(name) end

function run(seconds, answers)
  for _ = 1, math.floor(seconds * 20 + 0.5) do
    STUB.clock = STUB.clock + 0.05
    script.update(0.05)
    if answers ~= false then answer() end
  end
end

function standing()
  local out = {}
  for _, n in ipairs(STUB.nodes) do if n.car and n.visible then out[#out + 1] = n end end
  return out
end
