# SECOND IDEA: robot simulation data from Wi-Fi sensing of people at home

**Status on 2026-12-13: an idea of Munish, recorded as the second idea. Nothing is built. A search
of prior work runs. This file is the place to come back to when the labels work does not give a
result.**

## 1. What this file is for

Munish on 2026-12-13 named this idea beside the labels work of `LABELS.md`. Its role, in his words:

- "both potential pivot for ICML, but also a potential second paper if we can't find a good topic
  for ICML or later."
- "Maybe just stored in documentation as like big star, exclamation mark, second idea if we can't
  seem to get something working, even if this doesn't land for ICML."

So this idea has two possible uses:

1. A pivot for ICML 2027 (full paper on 2027-01-22), if the labels work does not hold.
2. A second paper, for ICML or for a later venue.

The labels work stays the active direction. No decision replaces it.

## 2. The idea

The first words of Munish: "building data sets for robotic simulations using Wi-Fi to map people
doing household tasks".

His plan in one sentence: "We make the framework, we test it out in multiple people's houses, and
we call it a day."

The reading of Claude, which Munish did not correct or confirm yet. Wi-Fi signals in a home
recover where people are and how their bodies move while they cook, clean, tidy, and carry things,
with no camera and no wearable. That record becomes a data set that a robot simulator uses: human
motion for a robot to copy, demonstrations of tasks, models of people who move in a home, or the
routines and layouts of real homes. The reasons are privacy and scale: Wi-Fi is in each home
already.

## 3. Prior work

Three agents search on 2026-12-13. Each has the instruction to refute the novelty and its own
lens: the Wi-Fi and radio sensing literature; robot learning and robot simulation; the join itself
with the neighbour sensors (radar and others) and companies. No agent sees the report of another.
Their result goes into this section when it is in.

The parts that the search reports on:

| Part | Content |
|---|---|
| P1 | Wi-Fi sensing that recovers human body pose or motion indoors |
| P2 | Wi-Fi sensing of household activities in real homes over long times |
| P3 | Detail at the level of an object interaction (hands, which object, contact) |
| P4 | A public data set of people who do household tasks, captured with Wi-Fi |
| P5 | Human data with no camera and no wearable as a source for robot learning or simulation |
| P6 | Sensed human motion in a home turned into a simulation asset |
| P7 | The join: from Wi-Fi sensing in homes to a data set for robot simulation |
| P8 | The reverse direction: a simulator that makes synthetic Wi-Fi signals |

## 4. Notes of Claude before the search result (from memory, not checked)

- The sensing half exists: works recover body pose from Wi-Fi signals, and public data sets hold
  Wi-Fi beside cameras. Claude does not know whether a work feeds this into robot simulation.
- Three points decide whether the idea is fast enough for a deadline, more than the novelty does:
  1. Hardware. An ordinary router does not give the raw signal data. Each house needs a network
     card or a board with special firmware.
  2. Labels. The true pose to train or to check a model in a new house comes from cameras. So
     cameras go into the homes at least one time, which weakens the privacy reason and costs time
     for each house.
  3. People. A recording of people in their homes needs their written consent, and a paper must
     say how that was handled.
- The lean of Claude, not a decision: a real contribution is possible, but not for 2027-01-22
  beside the labels paper.

## 5. Open questions for Munish

1. Is the reading of section 2 right? What does "map" hold: the place of a person, the body pose,
   the activity, or all three?
2. What is the data set for: human motion that a robot copies, or people as moving parts of a
   simulated home?
3. Which hardware and how many houses are at hand?
