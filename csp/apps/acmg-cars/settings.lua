--[[
  SETTINGS: the one place to change how the cars stand. The window "Parked Cars (ACMG)" changes
  `up` and `turn` while the game runs; what is set there is added to these.
]]
return {
  up = 0.00,    -- metres: raise (+) or lower (-) every car, until the tyres touch the ground
  turn = 0,     -- degrees: turn every car, e.g. 180 when they all stand back to front
  cap = 10,     -- at most this many are loaded, ever
  near = 48,    -- metres: a plain car this close is replaced
  far = 58,     -- metres: and is plain again this far away (never more than 60)
  loadGap = 1.5, -- seconds between two loads
  level = 2,    -- which of a car's files: 1 the biggest (full detail), 2 the next smaller, ...
  -- Per car: shape sedan, hatchback, suv or long (what it may stand in for), its own up, turn.
  models = {
    { id = 'audi_a6', shape = 'sedan', up = 0, turn = 0 },
    { id = 'bmw_i7', shape = 'long', up = 0, turn = 0 },
    { id = 'bmw_x5', shape = 'suv', up = 0, turn = 0 },
    { id = 'ford_bronco', shape = 'suv', up = 0, turn = 0 },
    { id = 'ford_puma', shape = 'hatchback', up = 0, turn = 0 },
    { id = 'kia_k5', shape = 'sedan', up = 0, turn = 0 },
    { id = 'mazda_3', shape = 'hatchback', up = 0, turn = 0 },
    { id = 'mercedes_sclass', shape = 'long', up = 0, turn = 0 },
    { id = 'porsche_panamera', shape = 'sedan', up = 0, turn = 0 },
    { id = 'tesla_model_3', shape = 'sedan', up = 0, turn = 0 },
    { id = 'tesla_model_y', shape = 'suv', up = 0, turn = 0 },
    { id = 'toyota_camry', shape = 'sedan', up = 0, turn = 0 },
    { id = 'toyota_prius', shape = 'hatchback', up = 0, turn = 0 },
    { id = 'volkswagen_jetta', shape = 'sedan', up = 0, turn = 0 },
  },
}
