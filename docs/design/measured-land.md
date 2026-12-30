# Measured land

**Goal:** a program gets a real valley as a height map, with maps beside it that say where rock, loose stones and water lie. No model draws any of it, and no graphics card is needed.

**Status:** built. The numbers below are from real downloads. No engine has loaded a height map from here yet.

## What was missing

A `scan` line brings ground, things and skies. It brings no land. Shapes from noise have no memory: water never ran there, no glacier went through, and one sees it at once. Mapping offices have measured whole countries with lasers from the air and give the result away.

## Where it goes

| What | Home | Why there |
| --- | --- | --- |
| `scan PART land "LIBRARY:PLACE" size METRES` | `Scan` in `program.py` and the scan line in `syntax.py` | It is a fourth kind of real thing, taken as it is, like the other three |
| Search, download, credit and check | `library.py`, one more library | One place talks to the outside |
| Putting the squares of a survey together, the height map, the maps beside it, the models | `land.py` | Nothing in the forge worked on land before |
| `strew LAND THING on MAP each SQUARE_METRES` | `Strewn` in `program.py`, a list on the `Scan` of a land, and `strew` in `land.py` | Where a tree stands follows from the maps, and they are here |
| Delivery | `scans.json`, as for grounds and skies | The game lays its own ground, and this is one |

Replaced: the constant `LICENCE` in `library.py`. Each library now says its own.

## Decisions

**A library may ask for its name to be told.** So far only libraries under CC0 were taken, so that no build has to weigh a licence. A survey under one licence for all of its data keeps that promise: swisstopo allows every use, also a commercial one, and asks that the source is named. The build writes that into `scans.json`. A library with another licence for each item still stays out.

**The place is a pair of numbers.** `program find land "NAME"` asks the place search of the library and prints `swisstopo:46.4449,7.7264`. A name can mean three valleys, and a build next year has to take the same one.

**Squares are kept once for all lands.** Two lands that overlap share what was loaded. Each square is compared with the SHA-256 that the survey publishes, also when it is used again.

**The side of the height map is one an engine takes.** `library.land.points` lists them. The one closest to the points of the survey is used, so that little is invented and little is lost.

**Water is worked out, not measured.** Every point sends its water to the lowest neighbour, and hollows fill until they run over. What comes from outside the square is not known, so a river that enters at the edge starts too small. Lakes are taken from the survey, which has them as level areas. `waters.json` has all of it as lines, because an engine makes a river from a line and not from a picture. The model of a river is laid out in metres and leans as its bed falls, so a shader can let the water run at its true speed and break where it is steep.

**The bed is invented.** A laser from the air stops at the surface of the water. Without a bed, water and ground would lie in the same place. The ground falls from the shore by `library.land.bed` until `deepest`. This is the only height that nobody measured.

**The land also comes as models.** Unreal makes no landscape from a script: its Python knows no way, and the C++ call for it changes between versions. Every engine loads a GLB. So `squares 8` cuts the land into 8 by 8 models with skirts at their edges, because an engine makes far ones coarser and the edges would come apart. Heights in a model are not rounded to 65,536 steps either. The height map stays for an engine that wants its own kind of land.

**The maps say how much, from 0 to 255.** An engine mixes its grounds with them. They are named after what one sees there and not after a material, because the game decides what grows on a wet place.

**Trees and boulders are set here, grass is not.** The survey removed every tree, so a valley arrives bare. What is large is set once for the whole land, from its maps, and every visit finds the same tree at the same place. What is small would be billions, and the engine grows it around the camera from the same maps. A line that asks for more than five million tries is refused and says so, unless it has `near`: then it is a rule that goes on to the engine as it was written. So one program says all that grows on a land, and the engine invents nothing. The land needs only the name of a thing. Its model can come from another program.

**Trees make ground too.** Under a wood lie needles and ferns, and beside it grows grass. No map of the slope knows that. `shades METRES` on a line adds up the circles around the feet of its things, and `1 - exp(-how often a place is covered)` is the map `shade`. A grove that stands close is dark all through, and a single tree is a soft spot.

**Nothing stands even and nothing stands in anything.** The land is cut into cells of the size that `each` says, one thing is tried in each cell somewhere near its middle, and the map says how likely it stays. A thing keeps `library.land.apart` from those of the lines before it. `groups` multiplies that with a slow noise, so there are woods and glades. Heights are soft limits over `library.land.line`. Each line has its own chance from its own name, so a new line does not move the trees of the others.

## Measured

On a laptop processor, 24 December, with other work running beside it. Each valley is 8,064 m wide with a height every 2 m.

| Place | Loaded | Time to load | To work out | With `squares 8` |
| --- | --- | --- | --- | --- |
| 46.4700,7.7300 | 81 files, 93 MB | 15 s | 39 s | 76 s, 66 models, 921 MB |
| 46.5600,7.9050 | 81 files, 96 MB | 11 s | 55 s, three at once | - |
| 46.3560,8.7750 | 81 files, 98 MB | 9 s | 59 s, three at once | - |

The largest lake of the first valley came out at 1,574.9 m above the sea and 1.02 square kilometres. Its hollow has no way out over ground, so no river leaves it. On that valley ten `strew` lines set 331,486 things in 4 seconds, 242,000 of them firs up to 2,080 m, in a list of 14 MB. From above the woods lie along the river and at the foot of the walls, with glades between them.

Six squares with their water were loaded into Blender: no seam shows, and the water meets the shore.

## What it does not do

- The trees of the real place are not in it. The survey removed them. Those of `strew` stand where they could.
- A thing knows the slope only at its own middle. A wide one on broken ground needs `sunk`.
- It has no colour. Photographs from the air have the light of their hour in them and are another decision.
- Overhangs and caves do not fit into a height map. A wall that is nearly upright is ragged at 2 m; scanned rocks have to stand in front of it.
