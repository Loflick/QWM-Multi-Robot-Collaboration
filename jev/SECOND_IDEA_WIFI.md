# SECOND IDEA: robot simulation data from Wi-Fi sensing of people at home

**Status on 2026-12-13: an idea of Munish, recorded as the second idea. Nothing is built. A search
of prior work ran (section 3): the join was not found, and each part exists by itself. This file
is the place to come back to when the labels work does not give a result.**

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

## 3. Prior work (search of 2026-12-13)

Three agents searched (35, 34, and 34 tool calls). Each had the instruction to refute the novelty
and its own lens: the Wi-Fi and radio sensing literature; robot learning and robot simulation; the
join itself with the neighbour sensors and companies. No agent saw the report of another.

Read marks: FT full text, EX an excerpt or a project page, AB the abstract only, SN a search
snippet only, MEM the memory of the agent with no source read. Most works are AB or SN. **Check
each source before a citation.** Two works could not be verified at all (RF-HOI, WaveVerse).

### 3.1 The parts

| Part | Content | State | Nearest works (read mark) |
|---|---|---|---|
| P1 | Wi-Fi sensing that recovers body pose or motion indoors | Published | Person-in-WiFi 3D, Yan, CVPR 2024 (EX): 3D pose of 1 to 3 persons. MM-Fi, Yang, arXiv 2305.10345 (FT). DensePose From WiFi, Geng, arXiv 2301.00250 (AB). GoPose, Ren, arXiv 2204.07878 (AB). RF-Avatar, Zhao, ICCV 2019 (SN): a body mesh through walls, with a radio that is not Wi-Fi |
| P2 | Wi-Fi sensing of household activities in real homes over long times | Published in part | RF-Diary, Fan, arXiv 2008.10966 (AB): captions of home life through walls, with a floor map made by hand; its radio is not Wi-Fi (MEM). AmbientFM, Zhu, arXiv 2602.11200 (AB): pre-training on 9.2 million Wi-Fi samples from 439 days in real homes. XRF V2, Lan, arXiv 2501.19034 (AB): daily actions of 16 persons in 3 rooms |
| P3 | Detail of an object interaction (hands, which object, contact) | Published in part, weak | XRF55, Wang, IMWUT 2024 (EX): 15 classes of actions with an object, with no place of the object, the hand, or the contact. HandFi, arXiv 2312.15507 (SN): a hand pose from Wi-Fi; another agent found no Wi-Fi hand pose work, and this is not resolved |
| P4 | A public Wi-Fi data set of people who do household tasks | Published, but not household tasks | MM-Fi (FT): 40 subjects, 27 actions, 4 environments, 320,000 frames, rehabilitation and simple daily motions. XRF55 (EX): 39 subjects, 55 classes, about 60 hours; "mopping the floor" is a class, cooking is not. OctoNet, Yuan, NeurIPS 2025 data sets track (AB): 41 persons, 62 daily activities, 12 sensor kinds with Wi-Fi. All are lab sessions with labels from cameras or motion capture |
| P5 | Human data with no camera and no wearable as a source for robot learning or simulation | Published in part: an input at run time only | mmHRI, Fan, arXiv 2609.34220 (AB): radar pose and action become text commands for a robot policy at run time, with privacy as the reason. Chen, arXiv 2407.12537 (AB): Wi-Fi fall detection that sends a companion robot. Neither uses radio data as training data or demonstrations |
| P6 | Sensed human motion in a home turned into a simulation asset | Published in part, with no radio | Smart Home Digital Twin, Bouchabou, Sensors 23(17):7586, 2023 (FT): a real apartment copied into a household simulator, with avatars that repeat the activities of volunteers; the sensors are ambient switches and a camera, persons write the avatar scripts by hand, and the output trains activity recognition, not robots. Idrees, arXiv 2311.15400 (AB) and Singh, arXiv 2602.07243 (AB): simulated household routines to test a home robot |
| P7 | The join: from Wi-Fi sensing in homes to a data set for robot simulation | **Not found by each of the three agents** | The nearest outside hit is patent US11586952B2 (FT in part), which is the reverse: a robot mimics human motion to make Wi-Fi training data |
| P8 | The reverse direction: a simulator that makes synthetic radio signals | Published | RF-Genesis, Chen, SenSys 2023 (SN): radar data from generated human motion. WiFi-JEPA, Kim, arXiv 2607.11064 (AB): Wi-Fi signals from ray tracing for pre-training. AgentSense, Leng, arXiv 2506.11773 (AB): ambient sensor data from a household simulator |

### 3.2 The numbers that matter

- Pose error of Wi-Fi, MM-Fi (FT, its table 3, three receive antennas): 187 to 214 mm in a random
  split, 222 to 247 mm for a new person, and 360 to 370 mm in a room that the model did not see.
  Radar gets 162 to 168 mm and lidar 98 mm in the random split.
- Person-in-WiFi 3D (EX): 91.7, 108.1, and 125.3 mm for 1, 2, and 3 persons, in one area of 4 by
  3.5 m with 7 volunteers.
- A new room: a 2025 survey (Wang, arXiv 2503.08008, AB) says that the "performance of Wi-Fi sensing
  often degrades when applied to new users, devices, or environments". PerceptAlign (Jia, MobiCom
  2026, AB) says that models "memorize deployment-specific WiFi transceiver layouts".
- Hands: a 2026 robot paper (EgoCPT, Sun, arXiv 2610.17572, AB) reports 67.3 percent success with
  noisy camera hand poses against 92.0 percent with motion capture hands. Wi-Fi gives no hands.
- IEEE 802.11bf-2025, the sensing amendment of Wi-Fi, was approved on 2025-05-28 (SN). It sets up
  the measurement. It does not give a pose.

### 3.3 The blockers, each with a source

1. The labels come from cameras or motion capture, in each Wi-Fi pose data set that the agents
   read (MM-Fi, XRF55, OctoNet, XRF V2). So "no camera" holds only after the training.
2. The models do not hold in a new room (section 3.2).
3. No source gives hands, the object, or contact from Wi-Fi. A robot that learns to handle things
   needs them.
4. The privacy reason has competition: companies collect household data with head cameras (SN).

### 3.4 What a reviewer will say (the words of the agents)

- "Each part exists. The claim is only that they compose."
- "Commodity Wi-Fi gives about 20 cm joint error in the training room and about 37 cm in a new
  room. That is not motion that a robot can retarget."
- "The privacy claim weakens if you need a camera or mocap for the ground truth."
- "Coarse body pose and activity labels are already plentiful from AMASS, Nymeria and internet
  video, so what does radio add?"

### 3.5 The form that the agents call most defensible (their opinion, not a decision)

Do not claim demonstrations for the handling of objects. Claim Wi-Fi as a source of the routines
of real homes over long times: who is where, on which path, in which room, at which activity, and
when. These numbers drive the simulated persons in a simulator for home robots. The Wi-Fi model
trains with cameras in a few rooms and then runs with no camera at scale. This form avoids the
blocker of the hands and keeps the reasons of privacy and scale.

What a paper in this form needs:

- A result of a robot, not a pose error alone: for example navigation among persons, or a robot
  that helps before a person asks.
- Baselines: routines that a language model writes, routines of the simulators that exist
  (Idrees, Singh), motion clips from motion capture, and a camera as the upper bound.

### 3.6 What the search does not show

- "Not found" in about 100 tool calls is not a proof that no work exists.
- AmbientFM (439 days of Wi-Fi in real homes) is the nearest data to the form of section 3.5. Is
  its data public, and does it hold labels of the place or the activity? Not checked.
- Where the routines of the home robot simulators come from today (not read in full).

## 4. Notes of Claude from before the search result (from memory)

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
