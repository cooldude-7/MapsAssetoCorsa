# Reality check: how far is a map from the real place?

`tools/realitycheck/check.py` compares a finished track with real street photos, the Ontario
aerial photo and the Ontario lidar survey, and keeps the result as JSON, so the next version can
be measured the same way. It only reads the track; it never changes the generator.

It needs a built track folder, network access the first time (everything is cached) and the
headless browser `tools/kn5view` uses. The work folder must be outside any git checkout: it
holds street photos, which must not be committed.

    PY="uv run python tools/realitycheck/check.py"
    T=/path/to/out/my_track          # the folder with route.json and my_track.kn5
    W=/path/outside/the/repo         # photos and results

    $PY views   $T --work $W --name v1      # real photo | our map, same camera
    $PY plans   $T --work $W --name v1      # aerial photo | our map from above, same scale
    $PY measure $T --work $W --name v1      # numbers from the KN5 against lidar and photo
    $PY card    $T --work $W --name v1      # writes review_blank.json and lists the codes
    #  look at every *_pair.jpg, fill in the blank, save it as review.json, then again:
    $PY card    $T --work $W --name v1      # -> scorecard.json

## The next round

Use the same cameras, so only the map differs:

    $PY views   $T2 --work $W --name v2 --points $W/v1/points.json
    ...plans, measure and card with --name v2...
    $PY compare $W/v1/scorecard.json $W/v2/scorecard.json

Review the new pairs without looking at the old review first. If you can, let someone else (or
another agent) do it: the person who made a fix sees it everywhere.

Side roads near the route are photographed too. The card counts them apart (`on_route`), because
the generator builds the driven road and the side roads with different code. `--max-off 15` keeps
to the driven road.

## How the street views are matched

- Photos come from Mapillary (the app's own client and token), by day, reasonably sharp, and
  only where GPS and Mapillary's reconstruction agree. Within each setting (intersection, house
  street, main road, shops, rural road) newer and sharper ones win, spread over the route and
  over different roads. `--quota '{"house street": 8}'` changes the mix.
- Each photo is straightened with its own lens model into a level camera. Our map is drawn with
  the same position, heading, tilt and field of view. Eye height is not known: 1.6 m is used.
- Photo positions are a few metres off. A camera that lands off the road is put back in its
  lane; `moved_to_lane_m` in `points.json` says how far.
- Look at the date on each pair. Drop photos of a place that was rebuilt since, with
  `--skip PHOTO_ID ...`, instead of counting the change as a fault.

## What the numbers mean

There is no overall score: it would hide which part is wrong. Every number has its sample size
and says how far to trust it:

- `independent`: the generator did not use this source for this item.
- `same source`: it did, so a good value only proves the data reached the map.
- `same photo, measured separately`: same picture, another method.

| Number | Meaning |
|---|---|
| `x of n` views (review) | our picture has the fault in x of the n pairs that could show it |
| `sidewalk_sides` | road sides where a sidewalk is there or not, as in the photo |
| `lamps_counted`, `lanes_counted` | totals counted by eye in the same views |
| buildings `present` | lidar buildings at least half covered by ours (touching houses are one) |
| `footprint_overlap_iou` | shared area / total area, 1 = identical |
| height `median_error_m` | our top minus the lidar's |
| trees `real_cover` / `our_cover` | share of the ground under crowns taller than 3 m |
| `road_grey` | grey (0-255) of the real road in the aerial photo, and of our asphalt texture |
| `road_width` | kerb to kerb at the same cross-sections, away from junctions |

## Limits

- The viewer has no game lighting, clouds, grass shaders or reflections. Don't score those.
- Photo coverage is patchy and often years old; many streets have none.
- The width check reads "hard surface until grass", so parked cars, snow or a sidewalk against
  the kerb blur it. Use the median, not single values.
- Driveways are not measured: from above, a real sidewalk or bike lane is easily counted as a
  driveway where our road is narrower than the real one. Judge them on the `plans` pictures.
- Sidewalks, lanes and lamps are counted by the reviewer; signs and parking lots are not scored.
- The review is one person's (or agent's) judgement. Small differences mean nothing: look for
  changes of several views.

## Credits

Street photos: Mapillary contributors, CC BY-SA 4.0. Pictures made from them must keep the
credit line that is written on each one, and stay under the same licence. Aerial photo:
contains information licensed under the Open Government Licence - Ontario. Lidar: see
`geo/lidar.py`. Roads: OpenStreetMap contributors, ODbL.
