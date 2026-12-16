# Notes on the failed scenes

Name: Munish

Date: 2026-12-15

Write what went wrong in your own words. "From step" is the step at which it starts to go wrong.

## `omni`

| Clip | What went wrong | From step | Sure (yes, partly, no) |
|---|---|---|---|
| omni-01 | Actor gets stuck in between the barriers, never gets to two|100ish |yes |
| omni-02 | Actor gets stuck on pillar near blue| 130|yes |
| omni-03 |Actor gets stuck going around pillar |80 | yes|
| omni-04 | Actor gets stuck navigating to 3, tries to go between, kind of tries to go around. Also almost took one off of its goal after it finished|144 |yes |
| omni-05 |One gets stuck on the barrier, won't go around |62 |yes |
| omni-06 |Overall struggles to navigate around the walls but ultimately runs out of steps | 300| yes|
| omni-07 | Struggles to navigate around the pillar, does try to go around but I think it ran out of steps|74 |yes |
| omni-08 | Swapped 1 for 2, then took too long to get 1 and 2 in. Ran out of steps| 76| yes|
| omni-09 | 3 basically made it, it just didn't leave it in the end correct positions| 104|yes |
| omni-10 |took too long to get around the pillar for 1, ended up getting  to 3 but ran out of steps |56 | yes|
| omni-11 |1 got stuck navigating a wall | 64|yes |
| omni-12 | Accidentally pushes 1 out of the barrier to get 2 in there. Takes too long to get around the pillar for 2, 3 never makes it in. |68 |yes |

## `diff`

| Clip | What went wrong | From step | Sure (yes, partly, no) |
|---|---|---|---|
| diff-01 |Stuck trying to get 3 between the pillars |104 | yes|
| diff-02 | Used 3 to knock 1 and 2 out of their positions, never ended up getting any in| 92| yes|
| diff-03 |Used 1 to knock 2 out of its position, never gets one or 2 on the goal |122 | yes|
| diff-04 | Never got 3 to it's position. It seems to just get confused or lost.| 188|yes |
| diff-05 |Never gets 2 to its position. Messes around with 1 too much. 3 Never makes it. |132 |maybe |
| diff-06 | 3 pushes 2 out of its goal, then it tries to wrangle both. 1 is never touched| 76|yes |
| diff-07 | struggles to get 3 to goal. 1 and 2 never make it. | 244| maybe|
| diff-08 |Actually makes it goal | NA| yes|
| diff-09 | Car gets stuck trying to through a wall directly. Doesn't make it to any of the goals| 24| yes|
| diff-10 |  Car gets stuck trying to through a wall directly. Doesn't make it to any of the goals| | yes|
| diff-11 | Knocks 3 out of the way to put 2 in. Gets both. Doesn't get to 1 to put that in.| 76|yes |
| diff-12 |Gets 1 to its position but never truly in and just kind of dances around it. | 88| yes|

## `car`

| Clip | What went wrong | From step | Sure (yes, partly, no) |
|---|---|---|---|
| car-01 | Knocks 2 out of the goal to get 1 in, then struggles to get either of them in there.| 144|yes |
| car-02 |It actually makes all three in, not efficiently. Then drags 2 out at the very end. |295 |yes |
| car-03 |Gets stuck in a corner. Then gets 2 in, 3 in, then drags it out and fixes it, 1 never makes it. |20 | yes|
| car-04 | Gets 1 in, knocks it out slightly with 3. Then loops 3 around continuously.|175 |yes |
| car-05 |Gets 1 in, knocks it out with 2, never gets 1 back in |130 | yes|
| car-06 |Gets stuck driving into a wall. Then gets 3 in, get 1 in and knocks it out with 3 |60 | yes|
| car-07 |2 gets into the zone, 1 knocks it out. then moves back in. 3 makes it but barely |104 | yes|
| car-08 |2 and 3 make it, getting 1 just gets it into the wall continuously |148 | yes|
| car-09 |None ever really make it. It just drags and loops around. | 232| yes|
| car-10 |Gets stuck trying to go through a wall with 3|196 |yes |
| car-11 | Loops around getting 1 and 2 into the zone| 112| yes|
| car-12 | 1 gets stuck trying to go through a wall|72 |yes |

## `reach`

| Clip | What went wrong | From step | Sure (yes, partly, no) |
|---|---|---|---|
| reach-01 |1 and 3 make it, robot gets stuck going through a wall to 2 |88 | yes|
| reach-02 |Robot gets stuck rotating 2 between the pillar and wall |168 |yes |
| reach-03 |None ever make it, they all get stuck on walls | 70| yes|
| reach-04 | 1 gets stuck on a wall. | 204| yes|
| reach-05 | 3 gets stuck rotating between the pillar and wall then runs out of time| 162|yes |
| reach-06 |Robot gets stuck bringing 2 over to the right region |128 |yes |
| reach-07 |robot seems to get lost navigating to 3 |128 | yes|
| reach-08 |robot gets stuck rotating for 2 bwetween the pillar and wall |112 |yes |
| reach-09 | robot gets tuck moving 3 to the right region and knocks 2 out of the way.|130 |yes |
| reach-10 |1 knocks 3 out of the way. |136 | yes|
| reach-11 |2 gets stuck trying to go through a wall | 40| yes|
| reach-12 |Struggles to get 2 around a wall. 3 knocks 1 out of the way.| 96|yes |

## `fork`

| Clip | What went wrong | From step | Sure (yes, partly, no) |
|---|---|---|---|
| fork-01 |Seems to get lost trying to get to 1 after placing 2 and 3. |176 |maybe |
| fork-02 | Loops around too long with 1.| 88| maybe|
| fork-03 | Gets stucking trying to bring 1 to the goal region| 176|yes |
| fork-04 |Gets stuck trying to get to 1 through a wall after placing 2 and 3 | 150|yes |
| fork-05 | Looped around getting 1 and 3 into and out of the zone, almost gets 2.| 168|yes |
| fork-06 |1 pushes 2 out of the zone and never makes it to its own |176 |yes |
| fork-07 |Did good just accidentoally moved 3 |204 |yes |
| fork-08 |Stuck on betting 2 into place. |80 |yes |
| fork-09 |Struggles to backup after 1 and uses 3 to knock 1 and 2 out of position |250 | yes|
| fork-10 |Knocks 1 out of position with 3 then wastes time going into a wall. |244 |yes |
| fork-11 | Gets stuck between the two pillars|152 | yes|
| fork-12 | Wwstes time moving 1 in and out of position. |120 |yes |
