-- A small strict JSON reader. CSP's own JSON.parse accepts damaged files and returns something
-- unpredictable; this one fails with a message, and it can hand control back every few thousand
-- values so a big town doesn't freeze the game while it loads. No CSP calls.
local M = {}

local find, sub, byte = string.find, string.sub, string.byte
local ESC = { b = '\b', f = '\f', n = '\n', r = '\r', t = '\t', ['"'] = '"', ['\\'] = '\\', ['/'] = '/' }
local PAUSE_EVERY = 2000

local function utf8char(c)
  if c < 0x80 then return string.char(c) end
  if c < 0x800 then return string.char(0xC0 + math.floor(c / 64), 0x80 + c % 64) end
  if c < 0x10000 then
    return string.char(0xE0 + math.floor(c / 4096), 0x80 + math.floor(c / 64) % 64, 0x80 + c % 64)
  end
  return string.char(0xF0 + math.floor(c / 262144), 0x80 + math.floor(c / 4096) % 64,
    0x80 + math.floor(c / 64) % 64, 0x80 + c % 64)
end

-- Parses `text`; `pause()` (optional) is called now and then. Raises an error on bad JSON.
function M.parse(text, pause)
  local pos, count = 1, 0

  local function fail(what)
    error('bad JSON at byte ' .. pos .. ': ' .. what, 0)
  end

  local function skip()
    pos = find(text, '[^ \t\r\n]', pos) or #text + 1
  end

  local function str()
    local start = pos + 1
    local stop = find(text, '["\\]', start)
    if not stop then fail('unfinished text') end
    if byte(text, stop) == 34 then
      pos = stop + 1
      return sub(text, start, stop - 1)
    end
    local out = {}
    while true do
      out[#out + 1] = sub(text, start, stop - 1)
      if byte(text, stop) == 34 then
        pos = stop + 1
        return table.concat(out)
      end
      local e = sub(text, stop + 1, stop + 1)
      if e == 'u' then
        local c = tonumber(sub(text, stop + 2, stop + 5), 16)
        if not c then fail('bad \\u') end
        start = stop + 6
        if c >= 0xD800 and c < 0xDC00 and sub(text, start, start + 1) == '\\u' then
          local d = tonumber(sub(text, start + 2, start + 5), 16)
          if d and d >= 0xDC00 and d < 0xE000 then
            c = 0x10000 + (c - 0xD800) * 1024 + (d - 0xDC00)
            start = start + 6
          end
        end
        out[#out + 1] = utf8char(c)
      elseif ESC[e] then
        out[#out + 1] = ESC[e]
        start = stop + 2
      else
        fail('bad escape')
      end
      stop = find(text, '["\\]', start)
      if not stop then fail('unfinished text') end
    end
  end

  local value

  local function list()
    local out, n = {}, 0
    pos = pos + 1
    skip()
    if byte(text, pos) == 93 then pos = pos + 1 return out end
    while true do
      n = n + 1
      out[n] = value()
      skip()
      local c = byte(text, pos)
      pos = pos + 1
      if c == 93 then return out end
      if c ~= 44 then fail('expected , or ]') end
    end
  end

  local function object()
    local out = {}
    pos = pos + 1
    skip()
    if byte(text, pos) == 125 then pos = pos + 1 return out end
    while true do
      skip()
      if byte(text, pos) ~= 34 then fail('expected a name') end
      local key = str()
      skip()
      if byte(text, pos) ~= 58 then fail('expected :') end
      pos = pos + 1
      out[key] = value()
      skip()
      local c = byte(text, pos)
      pos = pos + 1
      if c == 125 then return out end
      if c ~= 44 then fail('expected , or }') end
    end
  end

  function value()
    count = count + 1
    if pause and count % PAUSE_EVERY == 0 then pause() end
    skip()
    local c = byte(text, pos)
    if c == 91 then return list() end
    if c == 123 then return object() end
    if c == 34 then return str() end
    local _, stop = find(text, '^-?%d+%.?%d*[eE]?[+-]?%d*', pos)
    if stop then
      local n = tonumber(sub(text, pos, stop))
      if not n then fail('bad number') end
      pos = stop + 1
      return n
    end
    if sub(text, pos, pos + 3) == 'true' then pos = pos + 4 return true end
    if sub(text, pos, pos + 4) == 'false' then pos = pos + 5 return false end
    if sub(text, pos, pos + 3) == 'null' then pos = pos + 4 return nil end
    fail('unexpected ' .. (c and ('"' .. sub(text, pos, pos) .. '"') or 'end of file'))
  end

  if sub(text, 1, 3) == '\239\187\191' then pos = 4 end
  local out = value()
  skip()
  if pos <= #text then fail('text after the end') end
  return out
end

return M
