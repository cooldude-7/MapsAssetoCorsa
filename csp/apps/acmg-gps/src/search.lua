-- Finds streets, street corners and places by name. Forgiving: any letter case, part of a word,
-- "Rd" for "Road", "3rd" for "Third", small typing mistakes. No CSP calls.
local graphlib = require('src/graph')

local M = {}
local max, min, abs, sqrt = math.max, math.min, math.abs, math.sqrt

-- Short forms, all written one way. The kinds of street count for less than its name.
local KINDS = {
  road = 'rd', rd = 'rd', street = 'st', st = 'st', str = 'st', avenue = 'ave', ave = 'ave', av = 'ave',
  boulevard = 'blvd', blvd = 'blvd', drive = 'dr', dr = 'dr', crescent = 'cres', cres = 'cres',
  cr = 'cres', court = 'crt', crt = 'crt', ct = 'crt', place = 'pl', pl = 'pl', lane = 'ln', ln = 'ln',
  parkway = 'pkwy', pkwy = 'pkwy', pky = 'pkwy', highway = 'hwy', hwy = 'hwy', terrace = 'terr',
  terr = 'terr', ter = 'terr', trail = 'trl', trl = 'trl', tr = 'trl', circle = 'cir', cir = 'cir',
  square = 'sq', sq = 'sq', gate = 'gate', gt = 'gate', way = 'way', line = 'line', close = 'close',
  sideroad = 'sdrd', sdrd = 'sdrd', concession = 'conc', conc = 'conc', expressway = 'expy',
  expy = 'expy', heights = 'hts', hts = 'hts', gardens = 'gdns', gdns = 'gdns', path = 'path',
  grove = 'grv', grv = 'grv', common = 'common', mews = 'mews', row = 'row', walk = 'walk',
  north = 'n', n = 'n', south = 's', s = 's', east = 'e', e = 'e', west = 'w', w = 'w',
}
local WORDS = {
  first = '1st', second = '2nd', third = '3rd', fourth = '4th', fifth = '5th', sixth = '6th',
  seventh = '7th', eighth = '8th', ninth = '9th', tenth = '10th', eleventh = '11th',
  twelfth = '12th', one = '1', two = '2', three = '3', four = '4', five = '5', six = '6',
  seven = '7', eight = '8', nine = '9', ten = '10', mount = 'mt', saint = 'st', sainte = 'ste',
  regional = 'reg',
}
local ACCENTS = {
  ['\195\160'] = 'a', ['\195\162'] = 'a', ['\195\164'] = 'a', ['\195\128'] = 'a', ['\195\130'] = 'a',
  ['\195\167'] = 'c', ['\195\135'] = 'c', ['\195\168'] = 'e', ['\195\169'] = 'e', ['\195\170'] = 'e',
  ['\195\171'] = 'e', ['\195\136'] = 'e', ['\195\137'] = 'e', ['\195\138'] = 'e', ['\195\174'] = 'i',
  ['\195\175'] = 'i', ['\195\142'] = 'i', ['\195\180'] = 'o', ['\195\182'] = 'o', ['\195\148'] = 'o',
  ['\195\185'] = 'u', ['\195\187'] = 'u', ['\195\188'] = 'u', ['\195\155'] = 'u',
  ['\226\128\153'] = '', ['\226\128\152'] = '',
}

local function plain(text)
  text = text:gsub('[\195\226][\128-\191]+', ACCENTS)
  return (text:lower():gsub("['`]", ''))
end

-- "St. Clair Ave W" -> { {'st'}, {'clair'}, {'ave', kind}, {'w', kind} }
function M.tokens(text)
  local out = {}
  for word in plain(text):gmatch('[%w\128-\255]+') do
    if word ~= 'the' and word ~= 'of' then
      local t = { raw = word, text = WORDS[word] or word }
      out[#out + 1] = t
    end
  end
  for i, t in ipairs(out) do
    if KINDS[t.text] and i > 1 then t.text, t.kind = KINDS[t.text], true end
  end
  return out
end

-- Typing mistakes between two words (swapped neighbours count once), giving up above `limit`.
function M.distance(a, b, limit)
  local la, lb = #a, #b
  if abs(la - lb) > limit then return limit + 1 end
  local before, prev, cur = nil, {}, {}
  for j = 0, lb do prev[j] = j end
  for i = 1, la do
    cur = { [0] = i }
    local low = i
    local ca = a:byte(i)
    for j = 1, lb do
      local cb = b:byte(j)
      local v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca == cb and 0 or 1))
      if before and j > 1 and ca == b:byte(j - 1) and a:byte(i - 1) == cb then
        v = min(v, before[j - 2] + 1)
      end
      cur[j] = v
      low = min(low, v)
    end
    if low > limit then return limit + 1 end
    before, prev = prev, cur
  end
  return prev[lb]
end

-- How well a typed word fits a word of a name, 0 to 1.
local function fit(q, t)
  local a, b = q.text, t.text
  if a == b or q.raw == t.raw then return 1 end
  local len = #q.raw
  if t.raw:sub(1, len) == q.raw or b:sub(1, #a) == a then return 0.75 + 0.2 * len / max(#t.raw, len) end
  if len >= 3 and t.raw:find(q.raw, 2, true) then return 0.55 end
  if len >= 4 and not a:find('%d') then
    local allowed = len >= 8 and 2 or 1
    local d = M.distance(q.raw, t.raw, allowed)
    if d <= allowed then return 0.72 - 0.12 * d end
    -- a mistake in a word that is only half typed
    if #t.raw > len then
      d = M.distance(q.raw, t.raw:sub(1, len), allowed)
      if d <= allowed then return 0.62 - 0.12 * d end
    end
  end
  return 0
end

-- Score of a typed name against a name, 0 (no match) to about 1.1.
function M.score(query, name)
  if #query == 0 then return 0 end
  local used, total, weight, inOrder, last = {}, 0, 0, true, 0
  for _, q in ipairs(query) do
    local best, at = 0, nil
    for i, t in ipairs(name) do
      if not used[i] then
        local f = fit(q, t)
        if f > best then best, at = f, i end
      end
    end
    local w = q.kind and 0.35 or 1
    if at then
      used[at] = true
      if at < last then inOrder = false end
      last = at
    elseif not q.kind then
      return 0 -- every real word must be in the name; a wrong "Road"/"Street" only costs points
    end
    total, weight = total + best * w, weight + w
  end
  local extra = 0
  for i, t in ipairs(name) do
    if not used[i] and not t.kind then extra = extra + 1 end
  end
  return total / weight + (inOrder and 0.05 or 0) - 0.04 * min(extra, 4) + (used[1] and 0.05 or 0)
end

local Index = {}
Index.__index = Index

-- Everything that can be found. `pause()` is called now and then.
function M.index(g, pause)
  pause = pause or function () end
  local self = setmetatable({ graph = g, streets = {}, corners = {}, places = {} }, Index)
  local byName = {}
  for i, e in ipairs(g.edges) do
    if e.name ~= '' then
      local id = plain(e.name)
      local st = byName[id]
      if not st then
        st = { kind = 'street', label = e.name, tokens = M.tokens(e.name), edges = {}, len = 0, sx = 0, sz = 0 }
        byName[id] = st
        self.streets[#self.streets + 1] = st
      end
      st.edges[#st.edges + 1] = i
      local x, _, z = graphlib.at(e, e.len / 2)
      st.len, st.sx, st.sz = st.len + e.len, st.sx + x * e.len, st.sz + z * e.len
    end
    if i % 200 == 0 then pause() end
  end
  for _, st in ipairs(self.streets) do
    -- a street's destination is the point on it nearest to its middle
    local cx, cz, best = st.sx / st.len, st.sz / st.len, nil
    for _, i in ipairs(st.edges) do
      local e = g.edges[i]
      local x, y, z = graphlib.at(e, e.len / 2)
      local d = (x - cx) ^ 2 + (z - cz) ^ 2
      if not best or d < best then best, st.x, st.y, st.z, st.edge, st.s = d, x, y, z, i, e.len / 2 end
    end
  end
  pause()
  self:_corners(byName, pause)
  for _, p in ipairs(g.places) do
    self.places[#self.places + 1] = {
      kind = 'place', what = p.kind, label = p.name, tokens = M.tokens(p.name), x = p.x, y = p.y, z = p.z,
      edge = p.edge,
    }
  end
  return self
end

-- Street corners. Nodes joined by short nameless pieces (roundabouts, turn lanes) or lying close
-- together (divided roads) are one corner.
function Index:_corners(byName, pause)
  local g = self.graph
  local up = {}
  local function root(n)
    while up[n] do n = up[n] end
    return n
  end
  for _, e in ipairs(g.edges) do
    if e.len < 60 and (e.name == '' or e.ring) then
      local a, b = root(e.a), root(e.b)
      if a ~= b then up[a] = b end
    end
  end
  local names = {} -- cluster -> { [street] = node }
  for i, e in ipairs(g.edges) do
    if e.name ~= '' and not e.ring then
      local st = byName[plain(e.name)]
      for _, n in ipairs({ e.a, e.b }) do
        local c = root(n)
        names[c] = names[c] or { list = {} }
        if not names[c][st] then
          names[c][st] = n
          names[c].list[#names[c].list + 1] = st
        end
      end
    end
    if i % 200 == 0 then pause() end
  end
  local pairsSeen = {}
  for c = 1, #g.nodes do
    local set = names[c]
    if set and #set.list > 1 then
      local list = set.list
      table.sort(list, function (p, q)
        if p.len ~= q.len then return p.len > q.len end
        return p.label < q.label
      end)
      for i = 1, #list do
        for j = i + 1, #list do
          local id = list[i].label .. '\0' .. list[j].label
          local n = g.nodes[set[list[j]]]
          local seen = pairsSeen[id] or {}
          pairsSeen[id] = seen
          local double = false
          for _, o in ipairs(seen) do
            if (o.x - n.x) ^ 2 + (o.z - n.z) ^ 2 < 120 ^ 2 then double = true end
          end
          if not double then
            local corner = {
              kind = 'corner', label = list[i].label .. ' & ' .. list[j].label, a = list[i], b = list[j],
              x = n.x, y = n.y, z = n.z, node = set[list[j]],
            }
            seen[#seen + 1] = corner
            self.corners[#self.corners + 1] = corner
          end
        end
      end
    end
  end
end

-- "third & dundas", "third and dundas", "third at dundas", "third / dundas" -> the two halves
function M.split(text)
  local t = plain(text)
  for _, sep in ipairs({ '%s*[&/@+,]%s*', '%s+and%s+', '%s+at%s+', '%s+x%s+' }) do
    local a, b = t:find(sep)
    if a and a > 1 then return t:sub(1, a - 1), t:sub(b + 1) end
  end
end

local function sorted(list, limit)
  table.sort(list, function (p, q)
    if abs(p.rank - q.rank) > 1e-9 then return p.rank > q.rank end
    return p.item.label < q.item.label
  end)
  local out = {}
  for i = 1, min(limit, #list) do out[i] = list[i].item end
  return out
end

-- Best matches for what was typed, best first; x, z (the car) breaks ties towards what is near.
function Index:find(text, x, z, limit)
  limit = limit or 12
  local found = {}
  local function add(item, score)
    local d = x and sqrt((item.x - x) ^ 2 + (item.z - z) ^ 2) or 0
    found[#found + 1] = { item = item, rank = score - 0.03 * min(d / 5000, 1) }
  end
  local left, right = M.split(text)
  if left then
    local qa, qb = M.tokens(left), M.tokens(right)
    local sa, sb = {}, {}
    for _, st in ipairs(self.streets) do
      sa[st] = M.score(qa, st.tokens)
      sb[st] = #qb > 0 and M.score(qb, st.tokens) or 0.5
    end
    for _, c in ipairs(self.corners) do
      local s = max(sa[c.a] > 0 and sb[c.b] > 0 and sa[c.a] + sb[c.b] or 0,
        sa[c.b] > 0 and sb[c.a] > 0 and sa[c.b] + sb[c.a] or 0) / 2
      if s > 0 then add(c, s + 0.2) end
    end
  end
  local q = M.tokens(text)
  local top, topStreet = 0, nil
  for _, st in ipairs(self.streets) do
    local s = M.score(q, st.tokens)
    if s > 0 then
      add(st, s + 0.02 * min(st.len / 5000, 1))
      if s > top then top, topStreet = s, st end
    end
  end
  for _, p in ipairs(self.places) do
    local s = M.score(q, p.tokens)
    if s > 0 then
      add(p, s)
      if s > top then top, topStreet = s, nil end
    end
  end
  if topStreet and not left and #found <= 3 then
    -- only one street fits: offer its corners too
    for _, c in ipairs(self.corners) do
      if c.a == topStreet or c.b == topStreet then add(c, top - 0.5) end
    end
  end
  return sorted(found, limit)
end

return M
