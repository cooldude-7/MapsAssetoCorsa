-- Where everything in the window goes, from its size alone. No CSP calls.
local M = {}
local max, min, floor = math.max, math.min, math.floor

local function box(x, y, w, h) return { x = x, y = y, w = max(w, 1), h = max(h, 1) } end

local function build(w, h, mode)
  local k = max(0.8, min(1.9, min(w / 300, h / 380)))
  local L = { k = k, gap = floor(6 * k), pad = floor(10 * k), round = floor(10 * k) }
  local gap, pad = L.gap, L.pad
  L.panel = box(0, 0, w, h)
  L.message = box(pad * 2, pad, w - 4 * pad, h - 2 * pad)
  L.font = { big = 27 * k, title = 16 * k, body = 14 * k, small = 12 * k }
  local inner = w - 2 * gap

  if mode == 'search' then
    L.back = box(gap, gap, 34 * k, 34 * k)
    L.input = box(gap * 2 + 34 * k, gap, inner - 34 * k - gap, 34 * k)
    local top = L.input.y + L.input.h + gap
    L.caption = box(gap + pad / 2, top, inner - pad, 18 * k)
    top = top + 20 * k
    L.rowHeight = floor(42 * k)
    L.list = box(gap, top, inner, h - top - gap)
    L.rows = max(1, floor(L.list.h / L.rowHeight))
    return L
  end

  local strip = floor(42 * k)
  L.strip = box(gap, h - strip - gap, inner, strip)
  if mode == 'guide' then
    L.card = box(gap, gap, inner, floor(76 * k))
    L.arrow = box(L.card.x + pad * 0.6, L.card.y + pad * 0.7, 56 * k, L.card.h - pad * 1.4)
    local tx = L.arrow.x + L.arrow.w + pad
    L.turnDistance = box(tx, L.card.y + 5 * k, L.card.x + L.card.w - tx - pad, 33 * k)
    L.turnWhat = box(L.turnDistance.x + 98 * k, L.card.y + 10 * k, L.turnDistance.w - 98 * k, 26 * k)
    L.turnStreet = box(tx, L.card.y + 40 * k, L.turnDistance.w, 24 * k)
    L.turnBar = box(L.card.x + pad, L.card.y + L.card.h - 7 * k, L.card.w - 2 * pad, 3 * k)
    local b = 34 * k
    L.stop = box(L.strip.x + L.strip.w - b - 4 * k, L.strip.y + 4 * k, b, strip - 8 * k)
    L.find = box(L.stop.x - b - 4 * k, L.stop.y, b, L.stop.h)
    L.trip = box(L.strip.x + pad, L.strip.y, L.find.x - L.strip.x - pad, strip * 0.56)
    L.dest = box(L.strip.x + pad, L.strip.y + strip * 0.5, L.trip.w, strip * 0.42)
  else
    L.card = box(gap, gap, inner, floor(42 * k))
    L.pill = false -- the card itself, set below
    L.trip = box(L.strip.x + pad, L.strip.y, L.strip.w - 2 * pad, strip)
  end
  local top = L.card.y + L.card.h + gap
  L.map = box(gap, top, inner, L.strip.y - gap - top)
  L.car = { x = L.map.x + L.map.w / 2, y = L.map.y + L.map.h * (mode == 'guide' and 0.68 or 0.55) }
  local z = 26 * k
  L.zoomIn = box(L.map.x + L.map.w - z - 5 * k, L.map.y + 5 * k, z, z)
  L.zoomOut = box(L.zoomIn.x, L.zoomIn.y + z + 4 * k, z, z)
  L.north = { x = L.map.x + 18 * k, y = L.map.y + 18 * k, r = 11 * k }
  L.street = box(L.map.x + pad, L.map.y + L.map.h - 26 * k, L.map.w - 2 * pad, 21 * k)
  L.notice = box(L.map.x + pad, L.map.y + L.map.h * 0.3, L.map.w - 2 * pad, 64 * k)
  return L
end

-- mode: 'guide' (following a route), 'idle' (no route) or 'search'. x0, y0: the top left corner.
function M.compute(w, h, mode, x0, y0)
  local L = build(w, h, mode)
  for _, b in pairs(L) do
    if type(b) == 'table' and b.x then b.x, b.y = b.x + (x0 or 0), b.y + (y0 or 0) end
  end
  if L.pill == false then L.pill = L.card end
  return L
end

return M
