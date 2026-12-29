-- A stand-in for the parts of CSP the GPS app uses, for running the whole app outside the game.
-- Every name here exists in CSP 0.2.11's app SDK; using any other name is an error. Drawing calls
-- are recorded in STUB.calls (tools/gps_mockup.py turns them into a picture).
STUB = {
  files = {}, saved = {}, calls = {}, record = false, clicks = {}, typed = nil, entered = false, wheel = 0,
  clock = 0, store = {}, kv = {}, log = {}, raycast = nil, jump = nil, verts = 0, cursor = nil,
  size = { 300, 420 }, origin = { 0, 22 }, hover = {},
}

local function strict(name, t)
  return setmetatable(t, { __index = function (_, k)
    if type(k) ~= 'string' then return nil end
    if STUB.probing then return nil end
    error(name .. '.' .. k .. ' is not in the stub', 2)
  end })
end

local function type3(name, fields)
  local mt = { __index = function (_, k) error(name .. ' has no ' .. tostring(k), 2) end }
  mt.__newindex = mt.__index
  return function (...)
    local v = {}
    local given = { ... }
    for i, f in ipairs(fields) do
      assert(type(given[i]) == 'number', name .. ' needs numbers')
      v[f] = given[i]
    end
    v.is = name
    return setmetatable(v, mt)
  end
end

vec2 = type3('vec2', { 'x', 'y' })
vec3 = type3('vec3', { 'x', 'y', 'z' })
rgbm = type3('rgbm', { 'r', 'g', 'b', 'mult' })

local function want(v, kind)
  if type(v) ~= 'table' or v.is ~= kind then error('expected ' .. kind .. ', got ' .. tostring(v), 3) end
  for _, f in ipairs({ 'x', 'y', 'z', 'r', 'g', 'b', 'mult' }) do
    local n = rawget(v, f)
    if n and (n ~= n or math.abs(n) > 1e8) then error(kind .. '.' .. f .. ' is ' .. n, 3) end
  end
  return v
end

local function number(n) assert(type(n) == 'number' and n == n, 'expected a number') return n end

local function rec(...)
  if STUB.record then STUB.calls[#STUB.calls + 1] = { ... } end
end

local function rgba(c) want(c, 'rgbm') return { c.r, c.g, c.b, c.mult } end

SIM = { isPaused = false, whiteReferencePoint = 1.5 }
CAR = { position = vec3(0, 0, 0), look = vec3(0, 0, -1), speedKmh = 0 }

ac = strict('ac', {
  getSim = function () return SIM end,
  getCar = function (i) assert(i == 0) return CAR end,
  log = function (t) STUB.log[#STUB.log + 1] = t end,
  getPatchVersion = function () return '0.2.11' end,
  getPatchVersionCode = function () return 3465 end,
  getTrackFullID = function (sep) return 'acmg_test' end,
  getTrackDataFilename = function (name) return 'track/data/' .. name end,
  FolderID = strict('ac.FolderID', { Logs = 7 }),
  getFolder = function (id) assert(id == 7) return 'docs/logs' end,
  onCarJumped = function (i, fn) STUB.jump = fn end,
  storage = function (a, b)
    if type(a) == 'table' then
      for k, v in pairs(a) do if STUB.store[k] == nil then STUB.store[k] = v end end
      return setmetatable({}, { __index = STUB.store, __newindex = function (_, k, v)
        assert(a[k] ~= nil, 'unknown setting ' .. k)
        STUB.store[k] = v
      end })
    end
    if STUB.kv[a] == nil then STUB.kv[a] = b end
    return { get = function () return STUB.kv[a] end, set = function (_, v) STUB.kv[a] = v end }
  end,
})

io = strict('io', {
  load = function (path) return STUB.files[path] end,
  save = function (path, data) STUB.saved[path] = data return true end,
})

local realClock = os.clock
os = { clock = realClock, preciseClock = function () return STUB.realtime and realClock() or STUB.clock end }

physics = strict('physics', {
  raycastTrack = function (pos, dir, length)
    want(pos, 'vec3') want(dir, 'vec3')
    if not STUB.raycast then return -1 end
    local h = STUB.raycast(pos.x, pos.z)
    local d = pos.y - h
    return d >= 0 and d <= length and d or -1
  end,
  -- STUB.teleport: nil (the track doesn't allow it: nothing happens), 1, or -1 (a CSP that means
  -- the direction the other way round)
  setCarPosition = function (i, pos, dir)
    assert(i == 0) want(pos, 'vec3') want(dir, 'vec3')
    if STUB.teleport == 'error' then error('not allowed') end
    if not STUB.teleport then return end
    CAR.position.x, CAR.position.y, CAR.position.z = pos.x, pos.y, pos.z
    CAR.look.x, CAR.look.z = dir.x * STUB.teleport, dir.z * STUB.teleport
  end,
  setCarVelocity = function (i, v) assert(i == 0) want(v, 'vec3') if STUB.teleport then CAR.speedKmh = 0 end end,
})

local began = false
render = strict('render', {
  GLPrimitiveType = strict('GLPrimitiveType', { Quads = 3 }),
  BlendMode = strict('BlendMode', { AlphaBlend = 1 }),
  CullMode = strict('CullMode', { None = 2 }),
  DepthMode = strict('DepthMode', { ReadOnlyLessEqual = 4 }),
  setBlendMode = number, setCullMode = number, setDepthMode = number,
  glSetColor = function (c) STUB.color = rgba(c) end,
  glBegin = function (t) assert(t == 3 and not began) began = true end,
  glVertex = function (v)
    assert(began)
    want(v, 'vec3')
    STUB.verts = STUB.verts + 1
    if STUB.record then rec('vertex', v.x, v.y, v.z, STUB.color) end
  end,
  glEnd = function () assert(began) began = false end,
  quad = function (a, b, c, d, color)
    want(a, 'vec3') want(b, 'vec3') want(c, 'vec3') want(d, 'vec3') want(color, 'rgbm')
    STUB.verts = STUB.verts + 4
  end,
  debugLine = function (a, b, color)
    want(a, 'vec3') want(b, 'vec3') want(color, 'rgbm')
    STUB.verts = STUB.verts + 2
  end,
})

local path, fonts, clips = {}, 0, 0
local last

local function width(text, size) -- close to Segoe UI
  local _, chars = text:gsub('[^\128-\191]', '')
  return chars * size * 0.53
end

ui = strict('ui', {
  Alignment = strict('Alignment', { Start = -1, Center = 0, End = 1 }),
  InputTextFlags = strict('InputTextFlags', { Placeholder = 0x400000 }),
  getCursor = function () return vec2(STUB.origin[1], STUB.origin[2]) end,
  availableSpace = function () return vec2(STUB.size[1] - STUB.origin[1], STUB.size[2] - STUB.origin[2]) end,
  setCursor = function (v) want(v, 'vec2') STUB.cursor = { v.x, v.y } end,
  setNextItemWidth = number,
  setKeyboardFocusHere = function () STUB.focused = true end,
  pushDWriteFont = function (f) assert(type(f) == 'string') fonts = fonts + 1 end,
  popDWriteFont = function () fonts = fonts - 1 assert(fonts >= 0) end,
  measureDWriteText = function (t, size) return vec2(width(t, number(size)), size * 1.3) end,
  dwriteDrawTextClipped = function (t, size, a, b, h, v, wrap, color)
    assert(type(t) == 'string' and type(wrap) == 'boolean')
    want(a, 'vec2') want(b, 'vec2')
    rec('text', t, number(size), a.x, a.y, b.x, b.y, h, v, wrap, rgba(color))
  end,
  drawRectFilled = function (a, b, color, round)
    want(a, 'vec2') want(b, 'vec2')
    rec('rect', a.x, a.y, b.x, b.y, rgba(color), number(round or 0))
  end,
  drawLine = function (a, b, color, thick)
    want(a, 'vec2') want(b, 'vec2')
    rec('path', { a.x, a.y, b.x, b.y }, rgba(color), number(thick))
  end,
  drawCircle = function (a, r, color, n, thick)
    want(a, 'vec2')
    rec('ring', a.x, a.y, number(r), rgba(color), number(thick))
  end,
  drawCircleFilled = function (a, r, color)
    want(a, 'vec2')
    rec('disc', a.x, a.y, number(r), rgba(color))
  end,
  drawTriangleFilled = function (a, b, c, color)
    want(a, 'vec2') want(b, 'vec2') want(c, 'vec2')
    rec('triangle', a.x, a.y, b.x, b.y, c.x, c.y, rgba(color))
  end,
  pathLineTo = function (v) want(v, 'vec2') path[#path + 1] = v.x path[#path + 1] = v.y end,
  pathStroke = function (color, closed, thick)
    rec('path', path, rgba(color), number(thick))
    path = {}
  end,
  pushClipRect = function (a, b) clips = clips + 1 rec('clip', a.x, a.y, b.x, b.y) end,
  popClipRect = function () clips = clips - 1 rec('unclip') end,
  invisibleButton = function (id, size)
    want(size, 'vec2')
    last = id
    STUB.buttons = STUB.buttons or {}
    STUB.buttons[id] = { STUB.cursor[1], STUB.cursor[2], size.x, size.y }
    local hit = STUB.clicks[id]
    STUB.clicks[id] = nil
    return hit or false
  end,
  itemHovered = function () return STUB.hover[last] or false end,
  windowHovered = function () return true end,
  mouseWheel = function () return STUB.wheel end,
  inputText = function (label, text, flags)
    local out = STUB.typed or text
    local changed = out ~= text
    local entered = STUB.entered
    STUB.typed, STUB.entered = nil, false
    rec('input', STUB.cursor[1], STUB.cursor[2], out ~= '' and out or label, out ~= '')
    return out, changed, entered
  end,
  checkbox = function (label) local c = STUB.clicks[label] STUB.clicks[label] = nil return c or false end,
  slider = function (id, value) local v = STUB.clicks[id] STUB.clicks[id] = nil return v or value, v ~= nil end,
  button = function (label) local c = STUB.clicks[label] STUB.clicks[label] = nil return c or false end,
  text = function (t) assert(type(t) == 'string') end,
})

function STUB.balanced() return fonts == 0 and clips == 0 and not began and #path == 0 end

script = {}
