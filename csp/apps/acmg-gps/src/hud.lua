-- Draws the window: next turn, turning map, trip strip and the search screen. All positions come
-- from layout.lua. CSP names used here are in the CSP 0.2.11 app SDK.
local layout = require('src/layout')
local navlib = require('src/nav')
local guidelib = require('src/guide')

local M = {}
local max, min, abs, floor, sqrt = math.max, math.min, math.abs, math.floor, math.sqrt
local sin, cos, rad, pi = math.sin, math.cos, math.rad, math.pi

-- One colour for the way to go (the line on the road, the route on the map, the arrow), one for
-- "act now". Everything else stays quiet.
M.COLORS = {
  panel = { 0.055, 0.07, 0.09, 0.90 }, card = { 0.10, 0.125, 0.155, 0.96 },
  map = { 0.075, 0.095, 0.12, 1 }, line = { 0.16, 0.86, 0.72, 1 }, act = { 1.0, 0.62, 0.12, 1 },
  minor = { 0.27, 0.31, 0.36, 1 }, major = { 0.43, 0.48, 0.54, 1 },
  ease = { 1.0, 0.83, 0.10, 1 }, brake = { 1.0, 0.10, 0.06, 1 }, -- the braking colours of the line
  text = { 0.95, 0.97, 0.98, 1 }, dim = { 0.62, 0.68, 0.74, 1 }, faint = { 0.30, 0.35, 0.40, 1 },
  hover = { 0.17, 0.21, 0.25, 1 }, edge = { 0.03, 0.04, 0.05, 1 }, bad = { 1.0, 0.38, 0.33, 1 },
}
local MAJOR = {
  motorway = 3, trunk = 3, primary = 3, secondary = 2, tertiary = 2, motorway_link = 2, trunk_link = 2,
  primary_link = 2, secondary_link = 2,
}
local ROAD_WIDTH = { 2.2, 3.4, 4.4 }
local MAX_SEGMENTS = 1500 -- the map never draws more pieces than this in a frame

local C, V1, V2, V3 -- colours and scratch vectors, made once CSP's types are known

local function setup()
  C = {}
  for k, c in pairs(M.COLORS) do C[k] = rgbm(c[1], c[2], c[3], c[4]) end
  V1, V2, V3 = vec2(0, 0), vec2(0, 0), vec2(0, 0)
end

local function p(v, x, y) v.x, v.y = x, y return v end

local function fill(b, color, round)
  ui.drawRectFilled(p(V1, b.x, b.y), p(V2, b.x + b.w, b.y + b.h), color, round or 0)
end

-- Text cut to fit its box, with "..." when it was too long.
local cut = {}
local cutCount = 0

local function fitText(text, size, width)
  local id = text .. '\0' .. floor(size * 4) .. '\0' .. floor(width)
  local got = cut[id]
  if got then return got end
  got = text
  if ui.measureDWriteText(text, size).x > width then
    local n = #text
    repeat
      n = n - 1
      while n > 1 and text:byte(n + 1) and text:byte(n + 1) >= 128 and text:byte(n + 1) < 192 do n = n - 1 end
      got = text:sub(1, n):gsub('%s+$', '') .. '...'
    until n <= 1 or ui.measureDWriteText(got, size).x <= width
  end
  if cutCount > 300 then cut, cutCount = {}, 0 end
  cut[id], cutCount = got, cutCount + 1
  return got
end

local function text(str, size, b, color, align, wrap)
  if not wrap then str = fitText(str, size, b.w) end
  ui.dwriteDrawTextClipped(str, size, p(V1, b.x, b.y), p(V2, b.x + b.w, b.y + b.h),
    align or ui.Alignment.Start, ui.Alignment.Center, wrap or false, color)
end

local function button(id, b)
  ui.setCursor(p(V1, b.x, b.y))
  local clicked = ui.invisibleButton(id, p(V2, b.w, b.h))
  return clicked, ui.itemHovered()
end

local function line(x1, y1, x2, y2, color, thick)
  ui.drawLine(p(V1, x1, y1), p(V2, x2, y2), color, thick)
end

local function triangle(x1, y1, x2, y2, x3, y3, color)
  ui.drawTriangleFilled(p(V1, x1, y1), p(V2, x2, y2), p(V3, x3, y3), color)
end

local function path(points, color, thick)
  for i = 1, #points, 2 do ui.pathLineTo(p(V1, points[i], points[i + 1])) end
  ui.pathStroke(color, false, thick)
end

-- ---------------------------------------------------------------------------------------------
-- The turn arrow
-- ---------------------------------------------------------------------------------------------

local function head(x, y, a, size, color)
  -- a: 0 = up, + to the right
  local dx, dy = sin(a), -cos(a)
  triangle(x + dx * size, y + dy * size, x - dy * size * 0.85, y + dx * size * 0.85,
    x + dy * size * 0.85, y - dx * size * 0.85, color)
end

function M.turnArrow(b, turn, color)
  local s = min(b.w, b.h)
  local cx, cy = b.x + b.w / 2, b.y + b.h / 2
  local thick = s * 0.15
  if turn.type == 'arrive' then
    ui.drawCircleFilled(p(V1, cx, cy - s * 0.12), s * 0.27, color, 24)
    triangle(cx - s * 0.2, cy + s * 0.05, cx + s * 0.2, cy + s * 0.05, cx, cy + s * 0.45, color)
    ui.drawCircleFilled(p(V1, cx, cy - s * 0.12), s * 0.11, C.card, 16)
  elseif turn.type == 'uturn' then
    local r = s * 0.2
    local pts = { cx + r, cy + s * 0.42, cx + r, cy - s * 0.1 }
    for i = 1, 9 do
      local a = pi * i / 10
      pts[#pts + 1], pts[#pts + 2] = cx + r * cos(a), cy - s * 0.1 - r * sin(a)
    end
    pts[#pts + 1], pts[#pts + 2] = cx - r, cy - s * 0.1
    pts[#pts + 1], pts[#pts + 2] = cx - r, cy + s * 0.12
    path(pts, color, thick)
    head(cx - r, cy + s * 0.12, pi, s * 0.24, color)
  elseif turn.type == 'roundabout' then
    local r = s * 0.17
    local a = rad(max(-150, min(150, turn.angle)))
    ui.drawCircle(p(V1, cx, cy), r, C.dim, 24, thick * 0.6)
    line(cx, cy + r, cx, cy + s * 0.46, color, thick)
    local out = pi / 2 - a -- angle of the way out, anticlockwise from the right
    local pts = {}
    local from, to = -pi / 2, out
    if to < from then to = to + 2 * pi end
    for i = 0, 12 do
      local q = from + (to - from) * i / 12
      pts[#pts + 1], pts[#pts + 2] = cx + r * cos(q), cy - r * sin(q)
    end
    path(pts, color, thick)
    local ex, ey = sin(a), -cos(a)
    line(cx + ex * r, cy + ey * r, cx + ex * s * 0.3, cy + ey * s * 0.3, color, thick)
    head(cx + ex * s * 0.28, cy + ey * s * 0.28, a, s * 0.2, color)
  else
    local a = rad(max(-150, min(150, turn.angle)))
    if turn.type == 'straight' then a = 0 end
    if turn.type == 'keep' then a = a > 0 and rad(28) or rad(-28) end
    local bx, by = cx - sin(a) * s * 0.14, cy + (abs(a) > rad(100) and -s * 0.12 or s * 0.02)
    local ex, ey = bx + sin(a) * s * 0.3, by - cos(a) * s * 0.3
    path({ bx, cy + s * 0.44, bx, by, ex, ey }, color, thick)
    ui.drawCircleFilled(p(V1, bx, by), thick / 2, color, 12)
    head(ex - sin(a) * s * 0.04, ey + cos(a) * s * 0.04, a, s * 0.23, color)
  end
end

-- ---------------------------------------------------------------------------------------------
-- The map
-- ---------------------------------------------------------------------------------------------

local aroundList, aroundSeen = {}, {}

-- Draws the roads and the route around the car. view: {x, z, hx, hz, scale (px per metre)}.
local function drawMap(L, app, view)
  local m = L.map
  fill(m, C.map, L.round)
  ui.pushClipRect(p(V1, m.x, m.y), p(V2, m.x + m.w, m.y + m.h))
  local g = app.graph
  local k = view.scale
  local hx, hz = view.hx, view.hz
  if app.settings.northUp then hx, hz = 0, -1 end
  -- up on the map is the heading (hx, hz); right is (-hz, hx)
  local ox, oy, cx, cz = L.car.x, L.car.y, view.x, view.z
  local a, b, c, d = -hz * k, hx * k, -hx * k, -hz * k
  local radius = sqrt((m.w / 2) ^ 2 + max(L.car.y - m.y, m.y + m.h - L.car.y) ^ 2) / k
  for i in pairs(aroundSeen) do aroundSeen[i] = nil end
  local n = g:around(cx, cz, radius, aroundList, aroundSeen)
  local left = MAX_SEGMENTS
  local pathLineTo, pathStroke = ui.pathLineTo, ui.pathStroke
  for level = 1, 3 do
    local color = level > 1 and C.major or C.minor
    local thick = ROAD_WIDTH[level] * L.k * max(0.7, min(1.6, k / 0.35))
    for i = 1, n do
      local e = g.edges[aroundList[i]]
      if (MAJOR[e.class] or 1) == level and left > 0 then
        local sx, sz = e.sx, e.sz
        local count = #sx
        for j = 1, count do
          local dx, dz = sx[j] - cx, sz[j] - cz
          V1.x, V1.y = ox + dx * a + dz * b, oy + dx * c + dz * d
          pathLineTo(V1)
        end
        pathStroke(color, false, thick)
        left = left - count + 1
      end
    end
  end
  local r = app.nav.route
  if r then
    local s0 = app.nav.s
    local x, _, z, i = r:at(s0, app.nav.hint)
    V1.x, V1.y = ox + (x - cx) * a + (z - cz) * b, oy + (x - cx) * c + (z - cz) * d
    pathLineTo(V1)
    local px, py = V1.x, V1.y
    while i < r.n and r.s[i + 1] - s0 < radius * 3 and left > -600 do
      i = i + 1
      local dx, dz = r.x[i] - cx, r.z[i] - cz
      local qx, qy = ox + dx * a + dz * b, oy + dx * c + dz * d
      if (qx - px) ^ 2 + (qy - py) ^ 2 > 6 or i == r.n then
        V1.x, V1.y = qx, qy
        pathLineTo(V1)
        px, py, left = qx, qy, left - 1
      end
    end
    pathStroke(C.line, false, 5.5 * L.k)
    local t = app.nav.turn
    if t and t.type ~= 'arrive' and not app.nav.behind then
      local tx, _, tz = r:at(t.s)
      ui.drawCircleFilled(p(V1, ox + (tx - cx) * a + (tz - cz) * b, oy + (tx - cx) * c + (tz - cz) * d),
        4.5 * L.k, C.act, 16)
    end
    local ex, ez = r.x[r.n] - cx, r.z[r.n] - cz
    p(V1, ox + ex * a + ez * b, oy + ex * c + ez * d)
    ui.drawCircleFilled(V1, 7 * L.k, C.text, 20)
    ui.drawCircleFilled(V1, 4 * L.k, C.line, 16)
  end
  -- the car
  local s = 9 * L.k
  local ux, uy = 0, -1
  if app.settings.northUp then ux, uy = view.hx, view.hz end
  for ring = 1, 2 do
    local q = ring == 1 and s * 1.35 or s
    triangle(ox + ux * q, oy + uy * q, ox - ux * q * 0.8 - uy * q * 0.75, oy - uy * q * 0.8 + ux * q * 0.75,
      ox - ux * q * 0.8 + uy * q * 0.75, oy - uy * q * 0.8 - ux * q * 0.75, ring == 1 and C.edge or C.text)
  end
  ui.popClipRect()
  -- north
  local nx, ny = -b / k, -d / k -- where (0, -1) points on the map
  local q = L.north
  ui.drawCircleFilled(p(V1, q.x, q.y), q.r, C.card, 20)
  triangle(q.x + nx * q.r * 0.8, q.y + ny * q.r * 0.8, q.x - ny * q.r * 0.4, q.y + nx * q.r * 0.4,
    q.x + ny * q.r * 0.4, q.y - nx * q.r * 0.4, C.bad)
  for _, z in ipairs({ { 'zoomIn', L.zoomIn, 1.3 }, { 'zoomOut', L.zoomOut, 1 / 1.3 } }) do
    local clicked, hovered = button(z[1], z[2])
    if clicked then app:zoom(z[3]) end
    fill(z[2], hovered and C.hover or C.card, 6 * L.k)
    local mx, my, l = z[2].x + z[2].w / 2, z[2].y + z[2].h / 2, z[2].w * 0.24
    line(mx - l, my, mx + l, my, C.text, 2 * L.k)
    if z[3] > 1 then line(mx, my - l, mx, my + l, C.text, 2 * L.k) end
  end
end

local function label(L, b, str, color, size)
  local w = min(b.w, ui.measureDWriteText(fitText(str, size, b.w - 16 * L.k), size).x + 16 * L.k)
  local box = { x = b.x + (b.w - w) / 2, y = b.y, w = w, h = b.h }
  fill(box, C.card, b.h / 2)
  box.x, box.w = box.x + 7 * L.k, box.w - 14 * L.k + 2
  text(str, size, box, color, ui.Alignment.Center)
end

local function notice(L, str, color)
  local b = L.notice
  fill(b, C.card, L.round)
  fill({ x = b.x, y = b.y + 8 * L.k, w = 3 * L.k, h = b.h - 16 * L.k }, color, 1)
  text(str, L.font.title, { x = b.x + 12 * L.k, y = b.y + 4, w = b.w - 24 * L.k, h = b.h - 8 }, C.text,
    ui.Alignment.Center, true)
end

-- ---------------------------------------------------------------------------------------------
-- Screens
-- ---------------------------------------------------------------------------------------------

local function magnifier(b, color, k)
  local x, y, r = b.x + b.w / 2 - 2 * k, b.y + b.h / 2 - 2 * k, 5.5 * k
  ui.drawCircle(p(V1, x, y), r, color, 20, 2 * k)
  line(x + r * 0.75, y + r * 0.75, x + r * 1.8, y + r * 1.8, color, 2.2 * k)
end

local function drawGuide(L, app)
  local nav, turn = app.nav, app.nav.turn
  local miles = app.settings.miles
  fill(L.card, C.card, L.round)
  if nav.route and turn then
    local near = turn.type ~= 'arrive' and turn.type ~= 'straight' and nav.toTurn < 150
    local color = near and C.act or C.line
    M.turnArrow(L.arrow, turn, color)
    local what, street = guidelib.words(turn)
    if turn.type == 'arrive' then street = nav.dest.label end
    text(nav.toTurn < 8 and 'Now' or navlib.distance(nav.toTurn, miles), L.font.big, L.turnDistance, C.text)
    text(what, L.font.body, L.turnWhat, near and C.act or C.dim, ui.Alignment.End)
    text(street ~= '' and street or 'unnamed road', L.font.title, L.turnStreet, C.text)
    if near then
      local b = L.turnBar
      fill(b, C.faint, b.h / 2)
      fill({ x = b.x, y = b.y, w = b.w * max(0.02, min(1, 1 - nav.toTurn / 150)), h = b.h }, C.act, b.h / 2)
    end
  else
    text('Finding the way...', L.font.title, { x = L.card.x + L.pad, y = L.card.y, w = L.card.w - 2 * L.pad,
      h = L.card.h }, C.text)
  end
  drawMap(L, app, app.view)
  if nav.street and nav.street ~= '' then label(L, L.street, nav.street, C.text, L.font.small) end
  local say = app.notice or nav.warning or nav.note
  if say then notice(L, say, C.act) end
  fill(L.strip, C.card, L.round)
  if nav.route and nav.left then
    text(navlib.duration(nav.timeLeft) .. '  ·  ' .. navlib.distance(nav.left, miles), L.font.title, L.trip, C.text)
  end
  text(nav.dest and nav.dest.label or '', L.font.small, L.dest, C.dim)
  local clicked, hovered = button('find', L.find)
  if clicked then app:openSearch() end
  fill(L.find, hovered and C.hover or C.map, 7 * L.k)
  magnifier(L.find, C.text, L.k)
  clicked, hovered = button('stop', L.stop)
  if clicked then app:stop() end
  fill(L.stop, hovered and C.hover or C.map, 7 * L.k)
  local x, y, q = L.stop.x + L.stop.w / 2, L.stop.y + L.stop.h / 2, 5 * L.k
  line(x - q, y - q, x + q, y + q, C.bad, 2.2 * L.k)
  line(x - q, y + q, x + q, y - q, C.bad, 2.2 * L.k)
end

local function drawIdle(L, app)
  local nav = app.nav
  local clicked, hovered = button('search', L.pill)
  if clicked then app:openSearch() end
  fill(L.pill, hovered and C.hover or C.card, L.round)
  magnifier({ x = L.pill.x, y = L.pill.y, w = 38 * L.k, h = L.pill.h }, C.line, L.k)
  text('Where to?', L.font.title, { x = L.pill.x + 38 * L.k, y = L.pill.y, w = L.pill.w - 48 * L.k, h = L.pill.h },
    C.dim)
  drawMap(L, app, app.view)
  if app.notice then
    notice(L, app.notice, C.act)
  elseif nav.state == 'arrived' then
    notice(L, 'You have arrived: ' .. nav.dest.label, C.line)
  elseif nav.state == 'failed' then
    notice(L, nav.message, C.act)
  end
  fill(L.strip, C.card, L.round)
  text(app.street and app.street ~= '' and app.street or 'No street name here', L.font.body, L.trip,
    app.street and app.street ~= '' and C.text or C.dim, ui.Alignment.Center)
end

local ICON = { street = 'line', corner = 'corner', place = 'place' }

local function rowIcon(kind, x, y, k, color)
  if ICON[kind] == 'corner' then
    line(x - 7 * k, y, x + 7 * k, y, color, 2.4 * k)
    line(x, y - 7 * k, x, y + 7 * k, color, 2.4 * k)
  elseif ICON[kind] == 'line' then
    line(x - 5 * k, y + 7 * k, x + 5 * k, y - 7 * k, color, 2.8 * k)
  else
    ui.drawCircleFilled(p(V1, x, y - 2 * k), 5 * k, color, 16)
    triangle(x - 4 * k, y + 1 * k, x + 4 * k, y + 1 * k, x, y + 8 * k, color)
  end
end

local function drawSearch(L, app)
  local clicked, hovered = button('back', L.back)
  if clicked then app:closeSearch() end
  fill(L.back, hovered and C.hover or C.card, 7 * L.k)
  local x, y, q = L.back.x + L.back.w / 2, L.back.y + L.back.h / 2, 5 * L.k
  path({ x + q * 0.5, y - q, x - q * 0.5, y, x + q * 0.5, y + q }, C.text, 2.2 * L.k)

  fill(L.input, C.card, 7 * L.k)
  ui.setCursor(p(V1, L.input.x + 4 * L.k, L.input.y + (L.input.h - 22) / 2))
  ui.setNextItemWidth(L.input.w - 8 * L.k)
  if app.focusInput then
    app.focusInput = false
    if ui.setKeyboardFocusHere then ui.setKeyboardFocusHere() end
  end
  local typed, _, entered = ui.inputText('Street, corner or place', app.query, ui.InputTextFlags.Placeholder)
  if type(typed) == 'string' and typed ~= app.query then app:type(typed) end

  local list = app.results
  if entered and list[1] then return app:pick(list[1]) end
  local caption = app.query ~= '' and (#list == 0 and 'Nothing found. Try part of the name.' or 'Best matches')
    or (#list > 0 and 'Recent' or 'For example "Main St" or "Main & First"')
  text(caption, L.font.small, L.caption, C.dim)
  local top = max(0, min(app.scroll, #list - L.rows))
  if #list > L.rows then
    local wheel = ui.mouseWheel()
    if wheel ~= 0 and ui.windowHovered() then top = max(0, min(#list - L.rows, top - (wheel > 0 and 1 or -1))) end
  end
  app.scroll = top
  for i = 1, min(L.rows, #list - top) do
    local item = list[top + i]
    local b = { x = L.list.x, y = L.list.y + (i - 1) * L.rowHeight, w = L.list.w, h = L.rowHeight - 3 * L.k }
    local j = { x = b.x + b.w - 60 * L.k, y = b.y, w = 60 * L.k, h = b.h }
    b.w = b.w - j.w - 3 * L.k
    clicked, hovered = button('jump' .. i, j)
    if clicked then return app:teleport(item) end
    fill(j, hovered and C.hover or C.card, 7 * L.k)
    text('Teleport', L.font.small, j, C.line, ui.Alignment.Center)
    clicked, hovered = button('row' .. i, b)
    if clicked then return app:pick(item) end
    fill(b, hovered and C.hover or C.card, 7 * L.k)
    rowIcon(item.kind, b.x + 17 * L.k, b.y + b.h / 2, L.k, C.line)
    local tx = b.x + 34 * L.k
    text(item.label, L.font.body, { x = tx, y = b.y + 2 * L.k, w = b.x + b.w - tx - 8 * L.k, h = b.h * 0.52 }, C.text)
    text(app:describe(item), L.font.small, { x = tx, y = b.y + b.h * 0.5, w = b.x + b.w - tx - 8 * L.k,
      h = b.h * 0.42 }, C.dim)
  end
end

-- The whole window: w by h with its top left corner at x, y.
function M.draw(app, w, h, x, y)
  if not C then setup() end
  ui.pushDWriteFont('Segoe UI')
  if app.text then
    local L = layout.compute(w, h, 'idle', x, y)
    fill(L.panel, C.panel, L.round)
    text(app.text, L.font.title, L.message, C.text, ui.Alignment.Center, true)
  else
    local mode = app.searching and 'search'
      or (app.nav.state == 'driving' or app.nav.state == 'routing') and 'guide' or 'idle'
    local L = layout.compute(w, h, mode, x, y)
    fill(L.panel, C.panel, L.round)
    if mode == 'search' then drawSearch(L, app)
    elseif mode == 'guide' then drawGuide(L, app)
    else drawIdle(L, app) end
  end
  ui.popDWriteFont()
end

return M
