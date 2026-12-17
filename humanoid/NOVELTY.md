# Novelty map: a Skydive-class controller for a simulated humanoid

Date of the search: 2026-12-16. Question: what is done, and which testable hypothesis is still open?
This file reports findings. It does not choose the direction. "Opened" means that I read the abstract, README or HTML.

## Short answer

The plain idea ("Skydive drives a humanoid in a simulator") is taken. Many people did it within 48 hours of the launch.
Four narrower hypotheses stay open. Each needs a controlled study with open models, because Skydive has no API.

| Rank | Hypothesis (short) | Reading | Novelty | Result in 5 weeks | ICML fit | Most dangerous prior work |
|---|---|---|---|---|---|---|
| 1 | H4: spoken corrections during the action, with weight updates while the robot runs, need fewer teacher-seconds than the same corrections after the episode | R4 | medium | medium | good | Live Imitation 2612.16126; Yell At Your Robot 2403.12910 |
| 2 | H2: training under a token clock teaches a small VLM agent to act in time on a humanoid | R1 + R3 | medium-high | medium-low | good | LAGEN 2612.08038; Realtime-Bench 2610.22155 |
| 3 | H1: one ratio (reaction time / command horizon) predicts the real-time loss of an agent on a humanoid | R3 | low-medium | high | weak-medium | RUABench (GitHub); AutoPILOT 2611.28202 |
| 4 | H3: an agent in the loop follows mid-task command changes better than a VLA, until the change comes too late | R1 + R3 | medium | medium | weak-medium | DTU-Bench 2611.34538; DeRail 2611.28803 |
| - | R2 as stated: a computer-use agent drives a humanoid through a screen, zero-shot | R2 | none | high | weak | VIA 2607.11119; Skydive-Humanoid (GitHub) |

H1 is a cheap measurement that can open a paper on H2 or H4. H1 alone fits a benchmark track better than the ICML main track.
No source in this search does H1 to H4 on a humanoid.

## The claim "nobody has applied Skydive to a robot" (refuted)

The claim is false at the demo level. It is true only for arXiv papers that name Skydive: I found none on 2026-12-16.

Evidence from 2026-12-14 (launch) to 2026-12-16:
- Awesome-skydive-robotics (GitHub, created 2026-12-15) counts 174 Skydive robot projects and demos and checks for new posts every 30 minutes. It lists 8 humanoid and 14 locomotion entries. (opened)
- Tutor Intelligence (Josh Gruenstein), X post, about 2026-12-14: Skydive clicks a web panel with four camera feeds and 40 mm nudge buttons. A real dual-arm robot puts a block in a box in about 66 s, first try. (news opened; X post not opened)
- Skydive-Humanoid (GitHub, CASIA lab, 2026-12-15): browser console for a Unitree G1 in MuJoCo, whole-body tracker "Anchor 1" at 50 Hz, head RGB-D views. Reported: can in the drawer in 37 s after five tries. (opened)
- More G1 consoles: BiGym 2.0 Teleop (drawer closed in about 40 s at 50 Hz real time), HUA Humanoid-Use-Agent, GraspDock, an X post of a G1 that walks and moves a bottle by keyboard from video only, an H2-X walking demo. (list entries only)
- Mid-task voice changes are already shown: "switch from red to yellow mid-stack" (X post) and RoboParty RUA 0.3 (3 passes in 9 tries). (list entries only)
- Robodive (GitHub, 2026-12-15, "formerly Skydive-RUA"): streams a frontier VLM into a three-clock controller. LIBERO 33/40; 10/10 against 5/10 for a single-move baseline; "mid-air human intent redirect". (opened)
- RUABench (RLinf, GitHub, 2026-12-13): 65 arm tasks in Isaac Sim, four timing modes from paused to real time. Its author tested Skydive offline against real time and announced a leaderboard for about 2026-12-19. No humanoid track. (opened)
- A replication report (GitHub, 2026-12-16): Qwen3-VL-4B succeeds 9/10 with a paused clock and 0/10 in real time. (opened)

Before the launch, under the names "robot-use agent" or "visual interface agent": VIA (2607.11119) does R2 almost word for word. Show-Harness, OpenRUA, RobotUse, Fast-RUA, SpecRUA, RoboLive and Game2Bot follow (see R2).
An essay by Phillip Isola, "Robot-use agents" (2026-09-07), names latency as the main open problem. (opened)

Scoop risk in the next five weeks:
- "Skydive or a similar agent drives a humanoid in simulation": near certain. It is public as code and video.
- "Skydive loses most of its success in real time": high. RUABench will show it for arms within days.
- "A controlled latency study on a humanoid" (H1): medium.
- "Live spoken corrections that train a humanoid policy" (H4): medium. Live Imitation (2026-12-10) can add speech easily.
- "A learning method for agents under a running clock" (H2): low to medium.

What still stands after a demo or a short arXiv paper: a controlled study with open models and a learning result.

## R4: live spoken corrections plus the robot's camera, for faster training and the same model in deployment

The reading: a person watches the robot and speaks corrections while it acts. The robot joins the speech with its camera view, acts on the correction at once, and learns from it.
The claim to test: this needs less training time or less human time than demonstrations, rewards or feedback after the episode. The same streaming model runs in training and in deployment.

### Closest work, with the four questions

D/A = correction during the action or after it. Keeps = the robot keeps what it learned. Cam = uses the robot camera. Cost = training time or human time measured, and against what.

| Work | D/A | Keeps | Cam | Cost measured | Status |
|---|---|---|---|---|---|
| Interactive Language, 2210.06407 (2022) | during | no (guidance only) | yes | no | opened |
| LILAC "No, to the Right", 2301.02555 (2023) | during | partly (control space per correction) | yes | user study, fewer demonstrations | opened |
| Continual Learning from Realtime Feedback, 2212.09710 (2022) | during (binary, live) | yes (bandit updates between rounds) | game view | feedback roughly equals demonstrations as a learning signal | opened |
| OLAF, 2310.17555 (2023) | during ("stop", then speech) | yes (LLM relabels actions, retrain) | yes | +20% success, no human time | opened |
| DROC, 2311.10678 (2023) | during | yes (knowledge base, no weight change) | yes (visual retrieval) | fewer corrections over time | opened |
| RT-H, 2403.01823 (2024) | during (typed language motions) | yes (offline retrain) | yes | 30 episodes a task: language 40% to 63%, teleop (RT-2-IWR) 25% to 13%; no human time | opened (HTML) |
| Yell At Your Robot, 2403.12910 (2024) | during (live speech, real humans) | yes (high level only, 2 to 3 offline rounds) | yes, 4 cameras | number of correction segments (4 to 11% of base data); no human time; no simulation | opened (HTML) |
| HIL-SERL, 2410.21845 (2024) | during (teleop takeover) | yes (online RL while running) | yes | 1 to 2.5 h training, against imitation and RL | opened |
| VLAS, 2502.13508 (ICLR 2025) | before (spoken command, no correction) | no | yes | no; CALVIN simulation, arm; code public, weight release not confirmed | opened |
| Hi Robot, 2502.19417 (2025) | during | no (situated feedback, no learning) | yes | no | opened |
| Talk-and-Tweak, 2509.13774 (2025) | during (physical, turned into language) | yes (online RL fine-tuning) | yes | 101 min to 100% on three tasks | opened |
| ELLSA, 2510.16756 (2025) | during (full duplex, "action barge-in") | no | yes | no | opened |
| RoboOmni, 2510.23763 (2025) | before (spoken dialogue and sounds give intent) | no | yes | beats text and ASR baselines; sim and real arm | opened |
| SVA, Pattern Recognition 2025, doi 10.1016/j.patcog.2025.112915 | unknown | unknown | unknown | publisher page refused access (HTTP 403); title only | not opened |
| Premover, 2605.12160 (2026-05) | during the instruction (streamed ASR words) | no (frozen VLA, modules trained offline) | yes | wall-clock 60.5 s to 49.7 s on SO-101; LIBERO -8.3%; no change after motion starts ("future work"); no code link found | opened (HTML) |
| What Can One Sentence Fix?, 2608.29967 (2026-08) | after (one retrospective sentence) | yes (bias on a frozen VLA) | yes | xArm7 10/30 to 30/30; no live comparison | opened |
| CoachSI, 2611.25529 (2026-11) | during (frozen VLM coach names the next step) | yes (fine-tune on coached rollouts) | yes | +9.8 points over fine-tuning on human demonstrations | opened |
| Who Taught the Robot That?, 2611.10280 (2026-11) | during (takeover or nudge, scripted users) | yes (online learning) | sim | not the question | opened |
| FlowCorrect, 2602.22056 (2026-02) | during (VR pose nudges) | yes (adapter, no backbone retrain) | yes | low correction budget, 80% on failed cases | opened |
| Live Imitation, 2612.16126 (2026-12-10) | during (kinesthetic takeover, pedal) | yes (gradient steps during collection, newest weights mid-episode) | yes | 17 to 40 min to 88 to 100%; against batch updates at matched samples: 100% vs 69% and 75%, half the wall-clock time | opened (HTML) |
| Evo-RL, 2610.13345 (2026-10) | during (interventions) | yes | yes | interventions beat more demonstrations at matched human-control budget (search summary) | opened |
| LEXP, 2610.41320 (2026-10) | during (execution evidence) | yes, in context only | yes | 23/36 against 2/36 | opened |

All of these use arms, except Interactive Language (tabletop arm) and the text game of 2212.09710. No humanoid paper learns from spoken corrections in this search.
TAMER and COACH (scalar human feedback during the action) have no robot successor with speech in this search. HG-DAgger and DAgger appear as baselines in Live Imitation and Talk-and-Tweak.
"The robot acts before the person ends the sentence" is taken for arms (Premover). Premover excludes a change after the motion starts.

### What is really left open

- (a) Live correction against the same correction after the episode, at equal human time. Open for language. Live Imitation answers a nearby question (mid-episode against batch weight updates) for kinesthetic takeover. Evo-RL compares interventions with demonstrations. No source compares the timing of a spoken correction at an equal teacher budget.
- (b) One streaming model in training and in deployment with no change of interface. Weak as a claim. YAY, Hi Robot, ELLSA and all robot-use agents already keep one interface. It becomes testable only as "no drop in success when the teacher stops talking", which YAY already reports.
- (c) Weight updates while the robot runs. Taken for physical corrections (Live Imitation, HIL-SERL, FlowCorrect). Open for spoken corrections and for a humanoid.

### How papers simulate the teacher at scale, and what reviewers accept

- Scripted teachers with privileged state: "Who Taught the Robot That?" uses scripted users in simulation. CoEvoDAgger (2612.13474) uses an agentic teacher in simulation. (opened)
- Template feedback with paraphrase: LLF-Bench (2312.06853) generates language feedback inside the environment and randomizes wording. (opened)
- A frozen VLM as the speaker from the same camera images: CoachSI (2611.25529); an LLM judge in LFM (2402.07876); automatic language labels in RACER (2409.14674). (opened)
- Recorded speech timing: Premover replays recorded ASR word timestamps in simulation. RoboOmni builds 140k episodes with 5k+ speakers. (opened)
- Reviewers accept a simulated teacher when the claim is about the learning method and the paper shows robustness to teacher noise, delay and wording. A claim about "human time" invites a request for a small human study. A safer unit is teacher-seconds of speech or number of words, with a fixed reaction delay.

### Hypothesis H4

At equal teacher speaking time, a humanoid policy that gets spoken corrections during the action and updates its weights while it runs reaches a target success rate with fewer teacher-seconds than the same policy that gets the same corrections after each episode.
- Killing experiment: one simulated teacher (privileged script, LLM paraphrase, 0.5 to 1 s reaction delay, cost = speech duration). Three arms with the same budget: live correction plus online updates; live correction plus updates between episodes; one retrospective correction per episode plus the same updates. If the live arm does not need fewer teacher-seconds to reach the target, H4 is false.
- Strongest simple baseline: scripted DAgger with privileged expert actions at equal teacher time (cheap in simulation), and the retrospective sentence of 2608.29967.
- Main reviewer objection: "Live Imitation and YAY already show this. The simulated teacher decides the result, and the price of one spoken second against one teleop second is arbitrary." A second objection: "Why a humanoid? The tracker hides the body."
- Feasibility: a small high-level policy over a whole-body tracker (the YAY and RT-H structure) trains fast on one RTX 5090. Online updates are easy at that size.

## R1: a live, interruptible controller for a humanoid

- TextOp, 2602.07439 (opened): streams text into motion diffusion and a tracker on a real humanoid; commands change during motion. Open: no vision, no objects.
- ALV, 2611.37854 (opened): language-conditioned whole-body flow policy with online instruction switching. Open: no latency study, no agent.
- DAJI, 2605.14417 (opened) and ECHO, 2603.16188 (opened): streaming or edge-cloud language-to-motion. Open: no correction, no vision.
- DASH, 2611.11854 (opened): slow VLM and fast action head as two processes on a humanoid. Open: fixed instruction.
- RTC 2506.07339, StreamingVLA 2603.28565, StreamPI 2608.26067 (opened): asynchronous or streaming VLAs on arms. Open: no command change.
- Premover, 2605.12160 (opened): the arm starts before the spoken instruction ends. Open: no change after the motion starts, no learning, no humanoid.
- DeRail, 2611.28803 (opened): mid-execution switch; pi0.5 goes from 5.8% to 54.6% with a training-free fix. Open: arms only.
- Holo-M 2609.35709 and LeVERB 2506.13751 (opened): humanoid VLAs and benchmarks. Open: no latency or switch tests.

Verdict: partly open. The gap is the timing of a command change against the reaction time of an agent, on a humanoid with objects.
H3: an agent in the loop follows a mid-task command change in more trials than an end-to-end VLA, and the advantage falls to zero when the change comes less than one agent reaction time before a grasp, release or foot placement.
- Killing comparison: same tasks and switch times, agent against VLA. If the VLA matches at early switches, or the agent keeps its lead at late switches, H3 is false.
- Strongest simple baseline: the scripted "release and go back" rule of DTU-Bench (2% to 38% for pi0.5), and DeRail.
- Main objection: "Two paradigms with different inputs and speeds; the result follows from the design. An empirical study, not a learning contribution."

## R2: a computer-use agent as the robot brain

- VIA, 2607.11119 (opened): off-the-shelf agents drive a robot through a visual interface, zero-shot, in simulation and on a real mobile manipulator.
- Show-Harness with GUMI, 2609.10522 (opened): one GUI action space for humans and VLM agents across robots.
- OpenRUA 2610.02459, RobotUse 2610.04929, URAI 2609.39018 (opened): coding and tool agents as zero-shot policies.
- "An Unexpected Robot Policy", 2609.24170 (opened): GPT-6 Astra on 42 RoboDojo tasks; weak on dynamic control.
- Game2Bot 2612.10228, Gamer 2611.18397, VideoGameBench 2505.18134 (opened); Lumine 2511.08892 (search result only): game agents as robot agents.

Verdict: taken. The humanoid version exists as code (Skydive-Humanoid, BiGym 2.0, HUA). Use R2 only as the testbed for H1 to H4.

## R3: what latency and command changes cost

- RUABench (GitHub, opened): arms only, four timing modes, an "agent" policy type. Open: no humanoid, no command change.
- LAGEN, 2612.08038 (opened): VLAs keep a median 6.6% of zero-latency return in real time; training under the delay profile helps in 36 of 36 pairs. Open: VLAs only.
- VLALagBench 2611.03103, ReflexBench 2608.14379, RoboLive 2612.15093, RoboTeam 2611.22138 (opened): latency costs for VLAs and agents on arms.
- Realtime-Bench, 2610.22155 (opened): wall, paused and token clocks; best wall-clock success 44%; models do not adapt reasoning length. Open: games and web, no training.
- AutoPILOT, 2611.28202 (opened): macros and agent-written controllers; 68.6% against 38.3% in real time. Open: no robots.
- CALVIN-MAX 2611.31868, DTU-Bench 2611.34538 (VLAs fall from 95.8% to 1.6%), Real-Time Reasoning Gym 2511.04898, RARRL 2603.16673, ARLI 2608.23831 (all opened).

Verdict: partly open. No source sweeps agent latency and command length together on a humanoid.
H1: for a VLM agent that drives a simulated humanoid through a screen under a running clock, real-time success divided by paused-clock success depends only on r = agent reaction time / execution time of one command.
- Killing comparison: change r in two independent ways (token-clock delay; command size from a 4 cm nudge to click-to-goal). If equal r gives more than 10 points of difference, H1 is false.
- Strongest simple baseline: the paused-clock score and the latency-only predictor of VLALagBench.
- Main objection: "AutoPILOT, Robodive, RoboLive and TypeGo already show that longer commands hide latency."

H2: fine-tuning a small open VLM agent (fits one RTX 5090) on a humanoid screen interface under a token clock gives higher running-clock success than the same fine-tuning under a paused clock, at equal paused-clock success.
- Killing comparison: two runs that differ only in the training clock. No gain beyond seed noise means H2 is false. A second test: the token-clock model must shorten its output more in urgent states than in calm states.
- Strongest simple baseline: a paused-clock model with a short fixed output limit, and the same model with AutoPILOT-style macros.
- Main objection: "This is LAGEN for language agents." The paper must show thinking length that depends on the state.

## Ranking

| | H4 live speech | H2 token clock | H1 latency ratio | H3 command change |
|---|---|---|---|---|
| Novelty | medium: the timing comparison at equal teacher cost is new; the parts are not | medium-high | low-medium | medium |
| Result in 5 weeks, 2 people, 2 RTX 5090 | medium: small policy, simulated teacher, online updates | medium-low: trace generator plus VLM fine-tuning | high: inference only | medium: needs a humanoid VLA in simulation |
| ICML fit | good: interactive learning claim | good: learning claim | weak-medium | weak-medium |

## Venues if ICML is a weak fit

- IROS 2027: paper deadline 2027-03-01 (IEEE RAS list; search result only).
- RSS 2027: extended abstracts closed on 2026-12-04 (official call; search result only).
- CoRL 2027: no date found; CoRL 2026 closed on 2026-05-28, so expect late May 2027 (inference).
- NeurIPS 2027 datasets and benchmarks track for H1: no date found.

## Source list (links)

Opened: 2607.11119, 2609.10522, 2609.39018, 2609.24170, 2610.02459, 2610.04929, 2612.06021, 2612.14929, 2612.15093, 2612.10228,
2612.08038, 2611.03103, 2608.14379, 2610.22155, 2611.28202, 2511.04898, 2603.16673, 2611.22138, 2611.31868, 2611.28803, 2611.34538,
2605.12160, 2603.28565, 2608.26067, 2506.07339, 2611.11854, 2602.07439, 2611.37854, 2605.14417, 2603.16188, 2609.35709, 2506.13751,
2612.12968, 2611.18397, 2505.18134, 2607.05482, 2601.20334, 2608.23831, 2210.06407, 2301.02555, 2212.09710, 2310.17555, 2311.10678,
2403.01823, 2403.12910, 2410.21845, 2502.19417, 2509.13774, 2510.16756, 2608.29967, 2611.25529, 2611.10280, 2602.22056, 2612.16126,
2610.13345, 2610.41320, 2606.12299, 2609.21022, 2611.08462, 2610.28893, 2611.31446, 2612.13474, 2402.07876, 2409.14674, 2312.06853,
2606.22860, 2610.06921, 2602.02482, 2502.13508, 2510.23763. Each is at https://arxiv.org/abs/ followed by the number.
Search result only: Lumine 2511.08892, SafeFlow 2603.23983. Not opened (HTTP 403): SVA, https://doi.org/10.1016/j.patcog.2025.112915.

Web and GitHub (opened unless marked):
- https://github.com/LambdaHumanoid/Awesome-skydive-robotics
- https://github.com/ShengqianChen/Skydive-Humanoid
- https://github.com/OpenDCAI/Robodive
- https://github.com/RLinf/RUABench
- https://github.com/tzhazuma/agentic-sim2real-repro/blob/main/results/Skydive_RUABench_like/report.md
- https://github.com/whichwhichgone/VLAS (VLAS code; README read in part)
- https://www.tokenpost.com/news/technology/75414 (Tutor Intelligence demo)
- https://web.mit.edu/phillipi/www/writing/robot-use-agents.html
- https://x.com/joshgruenstein/status/2132690652102037679 (search result only)
- https://x.com/Shi_Soul/status/2132712395860762666 (search result only)
- https://github.com/swirl-uk/BiGym2 and https://github.com/QiuQiuCave/Humanoid-Use-Agent (list entries only)

Not verified: full texts beyond the abstracts, except the HTML of 2403.12910, 2403.01823, 2612.16126 and 2605.12160; the X posts and rednote videos;
the SVA abstract; VLAS and Premover weight releases; whether Fast-RUA trains under a running clock; whether RUABench adds a humanoid track; the Evo-RL "matched budget" detail (search summary).

## For the other agents

- Skydive runs only in the ChatGPT macOS app (Pro tier). I found no API. A Linux RTX 5090 cannot run it, and nobody can set its latency.
- Skydive-Humanoid ships a MuJoCo G1 console with a CPU tracker; the tracker weights are CC BY-NC 4.0.
- Open copies to check: NanoSkydive, RoboSky, PyRUA-Skydive, Robodive, skydive-robot-harness (listed in Awesome-skydive-robotics).
- RUABench needs Isaac Sim 5.1 and Isaac Lab 2.3.2. BiGym 2.0 has a G1 Skydive prompt.
- Speech-input VLAs to consider: VLAS (code public, CALVIN) and RoboOmni (omni-modal LLM, 140k-episode OmniAction data).
