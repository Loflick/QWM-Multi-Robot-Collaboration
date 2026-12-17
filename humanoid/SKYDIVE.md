# Skydive: what it is, how it works, and which open parts can reproduce it

Date of the check: 2026-12-16. Scope: the product, the open clones, and open-weight models for one RTX 5090 (32 GB).
Tags: [OpenAI] = stated by OpenAI on its own page. [Press] = reported by a journalist. [Guess] = my inference.
"not verified" = I could not open the source, or I did not run the code.

## 1. Short answer

- Skydive is a feature of the ChatGPT desktop app for macOS, launched 2026-12-14. It is not a new model and not an API. [OpenAI] https://openai.com/index/meet-skydive/
- The model is GPT-6.1 Terra. [OpenAI] https://deploymentsafety.openai.com/gpt-6-1-terra/skydive
- What OpenAI says makes it fast: a live video feed of the whole desktop replaces the screenshot-per-step loop, the voice goes into the model as audio tokens, the inference stack is tuned to stream audio and images, and the "connection software" is rebuilt for real-time control. [OpenAI] meet-skydive page.
- OpenAI gives no frame rate, no latency in milliseconds, no architecture detail and no training detail. The system card appendix also says only that Skydive "can 'see' what's on the computer screen". [OpenAI] deploymentsafety page.
- The speed claims are relative: action response time 17x faster (Default) and 26x faster (Fastest) than GPT-6.1 Terra computer use on the Fast tier. OSWorld 2.1 average task time falls from about 11 min to about 2 min at "similar" accuracy. The system card says "over 10x faster". [OpenAI]
- A researcher cannot call Skydive. The `gpt-6.1-terra` API takes text and image only (no audio, no video), has a `computer_use` tool in the Responses API, and has no Realtime endpoint. Price: $1 input, $0.05 cached, $5 output per 1M tokens. [OpenAI] https://developers.openai.com/api/docs/models/gpt-6.1-terra
- It controls only the macOS desktop ("any app"). Windows is "coming soon". Nothing about robots or other devices. [OpenAI]
- All eight open "Skydive" clones are 1 to 2 days old. Seven are wrappers around hosted models (Gemini Live, OpenAI Realtime, Qwen-Omni-Realtime, DeepSeek, Codex, Claude). Only wr-web/openskydive publishes its own weights and training code, and its model is small and weak on unseen screens.
- The open part closest to "live video in, continuous actions out" is not a clone. It is Dexter-1-0.8B (Apache-2.0, 2026-12-10): a 0.8B vision-language-action model that reads two frames 200 ms apart plus 2 s of cursor history and emits a cursor action about every 133 ms. Its training code is not public.
- For a full-duplex "video and voice in, decisions out" frontend on one 32 GB card, the open candidates are MiniCPM-o 4.5 (9B, 19 GB bf16) and Realtime-Venus-Omni (9B, built on it, with a delegation channel to a slower planner).

## 2. Skydive: claims by source class

### 2.1 Stated by OpenAI (meet-skydive page and system card appendix)

| Topic | Statement | Source |
|---|---|---|
| Model | "GPT-6 model family"; speed and accuracy are measured against GPT-6.1 Terra. The system card says "Skydive uses GPT-6.1 Terra". | meet-skydive; deploymentsafety |
| Input | "a live video feed of the entire desktop", also while actions run; voice "straight into the model as a stream of audio tokens". | meet-skydive |
| Serving | Inference optimized to stream audio and images; connection software rebuilt for real-time control. | meet-skydive |
| Speed | Action response time 17x (Default) and 26x (Fastest) faster than GPT-6.1 Terra computer use on the Fast tier. | meet-skydive |
| Benchmark | OSWorld 2.1: about 11 min to about 2 min per task, similar accuracy; median human time 1.6 h per task. | meet-skydive |
| Interruption | Stop button, Escape twice, or a shortcut. "Skydive will always prioritize user inputs over agent inputs": a mouse move takes control. A pause of a few seconds before a send or a permanent delete. | meet-skydive |
| Output | Clicks, typing, app navigation; text, drawings and annotations on an overlay. | meet-skydive; deploymentsafety |
| Safety | Two tiers: fast probes, then a lower-latency reasoning reviewer. "The safeguards run synchronously for all users at the speed of Skydive." Tables 14 and 15 give recall numbers. | deploymentsafety |
| Data | Screen video and microphone audio are not stored. A transcript, a screen summary and an action record can be kept when a check flags a concern. | meet-skydive |
| Access | macOS only; Pro outside EEA, UK and Switzerland; Business Premium worldwide. Fastest tier only on Pro 500. | meet-skydive |
| Quota | Weekly hours if the full allowance goes to Skydive: Pro 100: 5; Pro 200: 10; Pro 500 Default: 25; Pro 500 Fastest: 2.7; Business Premium: 5. | meet-skydive |

### 2.2 Reported by the press

- TechCrunch quotes Hanson Wang: in Fastest mode Skydive "can click 300 times per minute". It also writes "17x faster than its existing Voice offering", which uses a different baseline from the OpenAI page. https://techcrunch.com/2026/12/14/openais-skydive-offers-high-speed-voice-controlled-computer-use/
- TechCrunch quotes Ari Weinstein: it is a "bit compute-intensive to run".
- VentureBeat calls the design "parallel streaming"; Weinstein says the bottleneck is now "the computer, the software, or the website to load". Thibault Sottiaux calls it "quite novel under the hood". https://venturebeat.com/orchestration/openai-unveils-skydive-a-persistent-audio-visual-agent-that-controls-your-entire-computer-by-voice-in-near-realtime
- MacStories: interruption also works "by talking to it"; no pinch or zoom gestures; it does not run on a locked Mac. The author had no access to the system card and gives no stopwatch timings. https://www.macstories.net/stories/openais-skydive-redefines-computer-use-again/
- 9to5Mac confirms the earlier tool used "a series of screenshots". https://9to5mac.com/2026/12/14/openai-launches-skydive-a-new-way-to-control-your-mac-by-voice-with-chatgpt/
- Not opened (not verified): the Yahoo article and the OpenAI post on X (x.com/OpenAI/status/2132557293476823050).

### 2.3 Guess (mine, not a source)

- [Guess] The 17x to 26x gain comes mostly from three engineering changes: no new request per screenshot, a persistent session with a warm KV cache, and actions emitted while the model still reads. OpenAI's own OSWorld number (about 5x per task) is much lower than the per-action number. So most of the gain is in reaction time, not in task planning.
- [Guess] "Prioritize user inputs" is a client rule (the harness drops agent input when the user moves the mouse), not a model property.
- [Guess] The frame rate is low and change-driven. One clone (freefall) uses about 1 fps in Live mode; the open duplex models run a 1 Hz decision loop. No source states the Skydive rate.

### 2.4 Properties that differ from older computer-use agents (with a source)

| Property | Older tool | Skydive | Source |
|---|---|---|---|
| Screen input | A screenshot per step | A continuous video feed | meet-skydive; 9to5Mac |
| Instruction input | Text turns | Audio tokens straight into the model; voice and text mix in one session | meet-skydive |
| Start of action | After the full request | Can "get to work before you've even finished telling it what to do" | 9to5Mac quoting OpenAI |
| Interruption | Stop the task | Mouse move or speech takes over at once | meet-skydive; MacStories |
| Reaction time | Baseline | 17x / 26x faster per action; about 5x faster per OSWorld task | meet-skydive |
| Safety check | Per prompt | Probe plus reviewer, synchronous with each action | deploymentsafety; TechCrunch |

## 3. Can a researcher call it?

- No Skydive API exists. The OpenAI page and the press mention none. [OpenAI] meet-skydive.
- `gpt-6.1-terra` (API): input text and image; "Unsupported modalities: audio, video"; Responses API supports `computer_use`; Realtime endpoint not supported; $1 / $0.05 / $5 per 1M tokens. https://developers.openai.com/api/docs/models/gpt-6.1-terra
- `gpt-realtime-2` (API): input text, audio and image; output text and audio; no video; function calling yes; audio $32 in / $64 out per 1M tokens. https://developers.openai.com/api/docs/models/gpt-realtime-2
- So the API gives either a screenshot loop with Terra or a voice session with still images. Neither is the Skydive stream. I found no official API latency figure.

## 4. Open projects

Dates and sizes are from the public GitHub API on 2026-12-16 (size = repository size in MB). "Wrapper" = the decisions come from a hosted model. I read the README of each project and the file tree of three; I ran no code.

| Project | Licence | Created / size / lang | Model that decides | Stream or screenshot loop | Weights / training code | Measured latency (README, not verified) |
|---|---|---|---|---|---|---|
| saadkamal/opensky | MIT | 2026-12-14 / 89 MB / JS | ChatGPT via Codex, Gemini Live, OpenAI Realtime, OpenRouter; local Ollama (qwen3-vl:2b) or MiniCPM Live | Live video only through Gemini Live or local MiniCPM; else screenshots on demand | None (no training or weight files in the tree) | "Scroll down" 266 ms with local Whisper and no model call; Gemini Live 1.31 s to label a change; qwen3-vl:2b 1.14 s to point (M3 Max). Wrapper. |
| Abhishek764/opensky | MIT | 2026-12-15 / 2 MB / Python | Hosted APIs (default `gpt-4.1`, Claude, Gemini) or Ollama `qwen2.5vl:7b` | Screenshot loop; batched actions; streamed reply runs each action when written. "Streaming voice" is an open roadmap item. | None | JPEG capture 70 ms at 1080p; UI Automation press 9 ms vs click 365 ms. Wrapper. |
| icodehq/icode-dive | Apache-2.0 | 2026-12-15 / 10 MB / Go | One hosted realtime model: Qwen-Omni-Realtime or Gemini Live | Realtime session with 16 kHz audio and optional active-window frames | None | None found. Wrapper. |
| lymvista/DeskDive | Apache-2.0 | 2026-12-15 / 5 MB / Rust | DeepSeek, Gemini 4 Live, Ollama, any OpenAI-compatible API; optional local CUDA workers Dexter-1-0.8B and VLX-Decide-1.0-2B | Capture loop; Dexter path reads video frames | None of its own; uses third-party weights | RTX 4090: capture 5.74 ms p50; loop 49 ms/step; Dexter 24.83 ms (3.1 GiB); VLX 403.71 ms p50 (5.7 GiB). Wrapper plus local third-party models. |
| Valen-Team/open-skydive | Apache-2.0 | 2026-12-15 / 94 MB / JS | DeepSeek API; "Dual" mode also sends screenshots to a "Valen" checker | Screenshots | None | None found. Wrapper. |
| wr-web/openskydive | Apache-2.0 (code); Qwen Research License (weights, non-commercial) | 2026-12-15 / 218 MB / Python | Hosted (Codex, Claude, Gemini, OpenAI-compatible, Realtime adapters) or its own local Qwen2.5-Omni-3B LoRA | WebSocket JPEG frames at 1 to 30 fps plus PCM16 audio; latest frame wins; action streaming | Yes: 3 LoRA adapters and a grounding head on Hugging Face; `training/` has SFT, GRPO, RL env, importers | Compact 3B LoRA: 220.6 ms p50 per step (vLLM, RTX 5060 Ti 16 GB). See 4.1. |
| walidboulanouar/freefall | MIT | 2026-12-15 / 10 MB / Python + Swift | Any hosted model as planner plus a fast "decider"; Live mode: Gemini Live (default) or OpenAI Realtime | Change-gated frames; Live mode about 1 fps while the user talks; commands run per streamed line | None | None in README; logs six timings per action. README says the OpenAI Realtime path is untested. 19,302 stars after 2 days. Wrapper. |
| zicojiao/opendive | MIT | 2026-12-15 / 1 MB / Swift | Gemini Live only | Screenshot after each action batch, sent into the Live session | None | None found. Wrapper. |
| Steelman-Labs/dexter (not a clone) | Apache-2.0 | 2026-12-10 / 1 MB / Python | Its own Dexter-1-0.8B, as the "hand" under an LLM planner | Video-style input: two frames 200 ms apart, cursor crop, 2 s of mouse states | Weights on Hugging Face; no training code or data in the tree | New action about every 133 ms; 4 mouse states 33 ms apart; MLX on a Mac 700 ms or more. |

Sources: https://github.com/<owner>/<repo> for each row; Dexter card https://huggingface.co/SteelmanLabs/Dexter-1-0.8B .
Observation: all clones appeared within 48 hours of the launch and several have very large trees. Treat their measured numbers as self-reported.

### 4.1 wr-web/openskydive in detail

- Weights exist (checked through the Hugging Face API): `rui232/openskydive-omni-3b-lora-v2` (164 MB adapter), `rui232/openskydive-omni-3b-compact-v2-lora`, `rui232/openskydive-omni-7b-qlora` (base Qwen2.5-Omni-7B, 4-bit NF4), `rui232/openskydive-grounding-head-v5-524k`. All created 2026-12-15 or 2026-12-16.
- Base model: Qwen2.5-Omni-3B "thinker" only (no speech output). LoRA r=16, alpha 32; 29.9M trainable of 4.74B parameters.
- Data: v2 used 227 training records from its own synthetic virtual desktop, 2 epochs, 56 optimizer steps, 993 s, 13.44 GB peak VRAM. Compact v2 used 472 records (virtual plus VideoCUA). Source: `results/*_train_summary.json` in each Hugging Face repo.
- Results stated by the authors: 18/24 virtual next actions, 4/8 closed-loop rollouts, 2/32 on unseen VideoCUA actions. The README says the local model is "not yet a general desktop agent".
- The demo is 2048 in a locked browser with four key commands. The README calls it "a loop test, not a benchmark".
- Value for us: a working, readable pipeline (frame stream, action codec, latest-frame-wins, LoRA and GRPO scripts) on a 16 GB card. Its model is not a usable policy.

## 5. Open-weight models for "live video and language in, actions out" on one RTX 5090

No source gives a measurement on an RTX 5090. Speeds below are from other GPUs. Parameter counts are from the Hugging Face safetensors total.

| Model | Params | Licence | Released | Modalities | Memory | Measured speed (GPU) | Source |
|---|---|---|---|---|---|---|---|
| MiniCPM-o 4.5 | 9.4B (Qwen3-8B, SigLip2, Whisper-medium, CosyVoice2) | Apache-2.0 | 2026-02 | Full duplex: video + audio in, text + speech out; decides to speak at 1 Hz; video up to 10 fps | 19.0 GB bf16; 11.0 GB int4 | TTFT 0.6 s; decode 154.3 tok/s bf16, 212.3 int4 (GPU not named) | https://huggingface.co/openbmb/MiniCPM-o-4_5 |
| Realtime-Venus-Omni | 9B (from MiniCPM-o 4.5) | Apache-2.0 | 2026-09 | Full duplex audio-visual; in-stream `<delegate>` calls to a background harness | Not stated (bf16, so about 19 GB) [Guess] | 1 s prefill/generate step in the examples; no latency on the card | https://huggingface.co/inclusionAI/Realtime-Venus ; arXiv 2609.13814 |
| Qwen3-Omni-30B-A3B-Instruct | 35.3B total, 3B active | HF tag "other" (not verified) | 2025-09 | Video + audio in, text + speech out | bf16 out of memory; 20.3 GB int4 | TTFT 1.0 s int4 (MiniCPM-o table, GPU not named) | MiniCPM-o 4.5 card |
| Qwen2.5-Omni-3B | 5.5B total | Qwen Research License (non-commercial) | 2025-04 | Video + audio in, text + speech out | 18.38 GB bf16 for 15 s of video (card says x1.2 in practice) | 220.6 ms p50 per action step, LoRA merged, vLLM, RTX 5060 Ti | Qwen card; wr-web/openskydive README |
| Qwen2.5-Omni-7B | 10.7B total | HF tag "other" (not verified) | 2025-03 | As 3B | 31.11 GB bf16 for 15 s of video: too tight for 32 GB; AWQ and GPTQ-Int4 exist | None found | https://huggingface.co/Qwen/Qwen2.5-Omni-7B |
| StreamingVLM | 8.3B (Qwen2.5-VL-7B base) | Apache-2.0 | 2025-10 | Infinite video stream in, text out; attention-sink KV cache | Not stated | Up to 8 FPS on one H100 | arXiv 2510.09608 |
| Dexter-1-0.8B | 0.8B (Holo-3.1-0.8B, Qwen3.5-0.8B) | Apache-2.0 | 2026-12-10 | Instruction + 2 frames + cursor crop + mouse history in; status, target point and gesture out | 3.1 GiB peak | 24.83 ms per step cached (RTX 4090); about 133 ms per action by design | Dexter card; DeskDive README |
| Holo-3.1-4B / 0.8B | 5.2B / 1.1B (Qwen3.5 base) | Apache-2.0 | 2026-05 | Image + text in, GUI actions and points out | Not stated | 775 ms p50 / 270 ms p50 per grounding at 1M px (RTX 5060 Ti) | https://huggingface.co/Hcompany/Holo-3.1-4B ; openskydive README |
| Qwen3-VL-2B / 4B / 8B | 2.1B / 4.4B / 8.8B | Apache-2.0 | 2025-10 | Image + video + text in, text out | Not stated | 4B-FP8: 452 ms p50 per click via SGLang (RTX 5060 Ti); 2B: 1.14 s via Ollama (M3 Max) | openskydive README; saadkamal/opensky README |
| VLX-Decide-1.0-2B | 2.2B | HF tag "other" | 2026-11 | Screen check: "did the action work" verdict | 5.7 GiB peak | 403.71 ms p50 (RTX 4090) | DeskDive README |
| Qwen3.5 0.8B to 9B | 0.8B to 9B | Not verified | 2026-02 | Native image + text in, text out | Not stated | None found | Hugging Face Qwen org listing |

Not available as open weights: Qwen3.5-Omni and its Realtime variant. The Qwen Hugging Face organization lists no Qwen3.5-Omni repository on 2026-12-16; third-party blogs disagree.

Recommendation for a 5090 prototype [Guess]: MiniCPM-o 4.5 int4 (11 GB) or Realtime-Venus-Omni as the slow "see, hear, decide" loop at 1 Hz, and a small fast policy for the control loop. That split copies the structure of the clones (planner plus fast decider) and of Dexter (planner plus 0.8B hand).

## 6. Open questions

1. Skydive frame rate, resolution and action format: not published. The system card appendix does not describe the input path.
2. Is GPT-6.1 Terra in Skydive a separate fine-tune or the same weights with a new harness? One secondary source calls it "an interface, not a new model" (not verified).
3. OpenAI's 17x baseline differs between the OpenAI page (Terra computer use, Fast tier) and TechCrunch ("existing Voice offering"). The OpenAI page is authoritative.
4. No source gives a latency number in milliseconds for Skydive or for the `gpt-6.1-terra` API.
5. No model in section 5 has a published measurement on an RTX 5090. A short local benchmark is needed after the current GPU run.
6. The Realtime-Venus paper (arXiv 2609.13814) probably has latency tables; I read only the abstract.
7. Dexter-1 training data and training code are not public. Only inference code and weights are.
8. The licences of Qwen2.5-Omni-7B, Qwen3-Omni and Qwen3.5 small models need a check of the LICENSE file; the Hugging Face tag says "other" or is missing.
9. Star counts of the clones (for example 19,302 on freefall in 2 days) are as reported by GitHub; I did not check their authenticity.

## 7. For the other agents

- Dexter-1-0.8B is tagged "robotics" on Hugging Face: a VLA with a status head (in progress, done, impossible), a target head and a gesture head, at about 7.5 Hz. The design maps to a humanoid policy head.
- Realtime-Venus "dual-loop runtime": a 1 Hz duplex frontend plus asynchronous delegation to a slower planner. This is a System 1 / System 2 split that a robot controller can reuse.
- StreamingVLM gives a training recipe (short overlapped chunks, attention sinks) for an unbounded video stream at 8 FPS on an H100.
- wr-web/openskydive has an L1 reflex gate, an L2 local policy with a 500 ms budget and an L3 frontier model. This tiering is a ready baseline structure.
