# Text-Prompted Video Segmentation / Tracking: RVOS, Open-Vocabulary VIS, and Detect+Track Pipelines (fact sheet, as of Nov 2026)

Conventions: "author" = number reported by the system's own authors; "3rd-party" = reported in someone else's paper. J&F = region/contour mean. Rows marked UNVERIFIED-THIS-SESSION are recalled from prior knowledge and were not re-fetched; the report writer should treat them as tentative or move them to gaps.

## Q1. Identity, venue, org, prompt type, online/offline, open weights (per system)

### Takeaway
The field splits into three families. (a) Detect+track pipelines (Grounded-SAM-2, SAM 3, YOLOE/YOLO-World + ByteTrack) are causal by construction and are the only ones shown on a live webcam. (b) Classic RVOS transformers (MTTR, ReferFormer, SgMg, SOC, DsHmp, ReferDINO) are mostly clip-based or offline, though some are fast. (c) MLLM-based reasoning segmenters (VISA, VideoLISA, VideoGLaMM, Sa2VA) are offline or key-frame-plus-propagation and cost hundreds of ms per call. Truly online RVOS (OnlineRefer, ORVOS, CVPR 2026 streaming RVOS) is a small but growing niche.

### Cited Findings

**Grounded-SAM-2 live camera script (IDEA-Research, GitHub, 2024-25, open weights)**
- `grounded_sam2_tracking_camera_with_continuous_id.py` uses Hugging Face Grounding DINO `IDEA-Research/grounding-dino-tiny` as the detector. It does not use Florence-2 or DINO-X. — [script](https://raw.githubusercontent.com/IDEA-Research/Grounded-SAM-2/main/grounded_sam2_tracking_camera_with_continuous_id.py)
- The tracker is SAM 2.1 Hiera-Large (`configs/sam2.1/sam2.1_hiera_l.yaml`, `sam2.1_hiera_large.pt`). — [script](https://raw.githubusercontent.com/IDEA-Research/Grounded-SAM-2/main/grounded_sam2_tracking_camera_with_continuous_id.py)
- Detection runs every 20 frames (`detection_interval = 20`); the frames in between use SAM 2 incremental tracking only. The frame cache limit is 19, and calling `set_prompt()` forces an immediate re-detect. — [script](https://raw.githubusercontent.com/IDEA-Research/Grounded-SAM-2/main/grounded_sam2_tracking_camera_with_continuous_id.py)
- Other script details:
  - It reads the webcam through `cv2.VideoCapture(0)`.
  - It requires CUDA, runs with bfloat16 autocast, and turns on TF32 when the GPU is compute capability 8 or higher.
  - It calls `torch.cuda.empty_cache()` every frame.
  - `max_frames = 300`.
  - The prompt is a category phrase in Grounding DINO's "person." format.
  - The script reports no FPS and names no hardware. — [script](https://raw.githubusercontent.com/IDEA-Research/Grounded-SAM-2/main/grounded_sam2_tracking_camera_with_continuous_id.py)
- 3rd-party: ReferDINO's paper measures Grounded-SAM2 as an RVOS baseline at 6.1 FPS, and AL-Ref-SAM2 at under 6.1 FPS. The GPU used for that measurement is not stated. — [ReferDINO arXiv](https://arxiv.org/html/2501.14607)

**SAM 3 / SAM 3 tracker / SAM 3 Agent (Meta, arXiv 2511.16719, Nov 2025; SAM 3.1 on 27 Mar 2026)**
- "SAM 3: Segment Anything with Concepts", arXiv 2511.16719. — [GitHub](https://github.com/facebookresearch/sam3)
- Architecture: 848M parameters, with a DETR-style detector and a tracker sharing one vision encoder. — [GitHub](https://github.com/facebookresearch/sam3)
- Prompts are concept prompts (short noun phrases) and/or image exemplars. — [GitHub](https://github.com/facebookresearch/sam3)
- Requirements: Python 3.12+, PyTorch 2.7+, CUDA 12.6+. — [GitHub](https://github.com/facebookresearch/sam3)
- Weights: the checkpoints are on Hugging Face and gated (access approval required), under the "SAM License". — [GitHub](https://github.com/facebookresearch/sam3)
- Online processing: the detector runs on every frame (O_t = detect(I_t, P)), and the tracker propagates masklets from memory of past frames. That makes it causal in structure, although the paper does not use the word "online". — [SAM 3 paper](https://arxiv.org/html/2511.16719)
- SAM 3.1 "Object Multiplex" (27 Mar 2026) adds shared memory for joint multi-object tracking. It is described as "significantly faster without sacrificing accuracy"; the numbers could not be fetched because the release note returned HTTP 503. Checkpoints: huggingface.co/facebook/sam3.1. — [GitHub](https://github.com/facebookresearch/sam3)
- SAM 3 Agent: an MLLM uses SAM 3 as a tool. It proposes noun phrases, inspects the returned masks, and iterates. It is evaluated zero-shot on ReasonSeg and OmniLabel, and the paper claims it beats prior zero-shot results on RefCOCO+ and RefCOCOg. The repo notebook demonstrates it on images, not video. — [SAM 3 paper](https://arxiv.org/html/2511.16719); [GitHub](https://github.com/facebookresearch/sam3)

**MLLM-based RVOS**
- Sa2VA (ByteDance and collaborators; arXiv 2501.04001; now IEEE TPAMI 2026; Apache-2.0 repo):
  - Backbones: InternVL2.5/3 and Qwen2.5-VL/Qwen3-VL. — [GitHub](https://github.com/magic-research/Sa2VA)
  - Inference is offline-style. The MLLM sees 5 key frames (by default the first five) and emits a [SEG] token. That token prompts SAM 2, which then propagates masks to the remaining frames. — [Sa2VA paper](https://arxiv.org/html/2501.04001)
  - The SaSaSa2VA extension won 1st place in the ICCV 2025 LSVOS RVOS track. — [GitHub](https://github.com/magic-research/Sa2VA)
- VISA-13B, VideoLISA-3.8B, VideoGLaMM-3.8B, HyperSeg-3B, InstructSeg: their J&F numbers below come from Sa2VA's own comparison table. — [Sa2VA paper](https://arxiv.org/html/2501.04001)
- ORVOS, "Online Reasoning Video Object Segmentation" (arXiv 2604.11411, 13 Apr 2026, no venue listed):
  - Authors: Liu, Wang, Zhao, Li, Wang, Han (Shenzhen Univ. of Advanced Technology / Beihang / Northeast Petroleum).
  - Formally causal task: M_t = f(V≤t, q), with no dependence on future frames.
  - Built on Chat-UniVi-7B-v1.5 with LoRA.
  - Introduces the ORVOSB benchmark. — [ORVOS](https://arxiv.org/html/2604.11411v1)
- "Towards Streaming Referring Video Segmentation via Large Language Model" (CVPR 2026, Zhang et al.):
  - Uses streaming inference with an "Online Mask Consistency Perception" check that re-invokes the MLLM when masks become inconsistent.
  - The PDF returned 403, so no numbers were extracted. — [CVF open access](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_Towards_Streaming_Referring_Video_Segmentation_via_Large_Language_Model_CVPR_2026_paper.pdf)

**Classic RVOS transformers**
- OnlineRefer (ICCV 2023): an explicitly online model that uses query propagation across frames. It is positioned against the "offline" pattern of prior work. Code: github.com/wudongming97/OnlineRefer. — [arXiv](https://arxiv.org/abs/2307.09356)
- ReferDINO (ICCV 2025; Sun Yat-sen Univ. and SUSTech): builds on Grounding DINO. Its temporal enhancer pools object features across frames, so it is clip-level; the paper never claims frame-causal operation. — [ReferDINO](https://arxiv.org/html/2501.14607)
- Venues per the ReferDINO comparison table:

  | Method | Venue |
  |---|---|
  | ReferFormer | CVPR'22 |
  | MTTR | CVPR'22 |
  | HTML | ICCV'23 |
  | SgMg | ICCV'23 |
  | SOC | NeurIPS'23 |
  | LoSh | CVPR'24 |
  | DsHmp | CVPR'24 |

  — [ReferDINO](https://arxiv.org/html/2501.14607)

**Open-vocabulary VIS**
- OVFormer (arXiv 2407.07427; Shandong Univ. and ETH Zurich):
  - Uses a "semi-online" inference scheme that associates instances clip by clip with Hungarian matching.
  - The paper treats OV2Seg and Detic-based baselines as image-level, propose-reduce-association methods, and treats MinVIS and IDOL as online.
  - The paper itself lists no venue. — [OVFormer](https://arxiv.org/html/2407.07427)

**Detect+track with open-vocabulary YOLO**
- YOLOE (THU-MIG, ICCV 2025, AGPL-3.0):
  - Supports text prompts (`--names person dog cat`), visual prompts, and a prompt-free mode.
  - Has "-seg" checkpoints for instance segmentation.
  - Tracking is not mentioned in the YOLOE repo itself. — [YOLOE GitHub](https://github.com/THU-MIG/yoloe)

### Inferences
- For a causal, live-camera, text-prompted tracker, the realistic candidates are Grounded-SAM-2 (detector every N frames plus SAM 2 memory), SAM 3 / 3.1 (detector every frame plus tracker), and YOLOE or YOLO-World with ByteTrack/BoT-SORT. MLLM RVOS models like Sa2VA can be made "streaming" by re-running the MLLM periodically, but nobody publishes live-camera numbers for them.
- Grounded-SAM-2's camera script uses SAM 2.1 *Large* and Grounding DINO *tiny*. On consumer GPUs, the SAM 2 Large per-frame cost will probably be the bottleneck. Swapping in sam2.1_hiera_tiny or small is the obvious speed lever. This is my inference, not something measured.

### Gaps
- No per-paper fetch was done for MTTR, ReferFormer, SgMg, SOC, MUTR, DsHmp, VD-IT, VideoGLaMM, VISA, VideoLISA, ViLLa, DEVA, CTVIS, OpenVIS, GLEE, UNINEXT, SAM-Track, or Lang-SAM. Their orgs, venues, and online status are not independently verified here; only the ReferDINO and Sa2VA tables were used. UNVERIFIED-THIS-SESSION recollections:
  - MTTR (Tel Aviv Univ.) is a clip-level (windowed) model.
  - ReferFormer (HKU/ByteDance) is offline (whole clip).
  - DEVA (UIUC/Adobe, ICCV 2023) is a decoupled image-model-plus-propagation tracker, has a text-prompt mode using Grounded-SAM, and is semi-online.
  - UNINEXT (CVPR 2023) and GLEE (CVPR 2024, HUST/ByteDance) are unified "object foundation" models that support category and referring prompts, with online video inference.
  - SAM-Track (Zhejiang Univ.) combines Grounding DINO, SAM, and DeAOT, and has a text mode.
  - Lang-SAM is Grounding DINO + SAM; its video use comes from community scripts.
- SAM 3.1 Object Multiplex speed numbers: the release note returned 503.
- CVPR 2026 streaming-RVOS paper: the PDF returned 403, so its method name, FPS, and benchmark numbers are unknown.

## Q2. Per-frame latency / FPS with exact hardware

### Takeaway
Hardware-specific speed numbers are scarce. SAM 3 is the best documented: 30 ms per image on H200, and multi-H200 parallelism for 30 FPS video. YOLOE reports TensorRT T4 numbers. Most RVOS papers report FPS without naming the GPU.

### Cited Findings
- SAM 3, author numbers:
  - Image: "On an H200 GPU, SAM 3 runs in 30 ms for a single image with 100+ detected objects." — [SAM 3 paper](https://arxiv.org/html/2511.16719)
  - Video: "near real-time performance for ~5 concurrent objects". Cost "scales linearly with the number of objects being tracked". — [SAM 3 paper](https://arxiv.org/html/2511.16719)
  - Video at 30 FPS, from the paper's limitations appendix, which says inference was parallelized "to support real-time inference (30 FPS)":

    | GPUs (H200) | Max concurrent objects |
    |---|---|
    | 2 | 10 |
    | 4 | 28 |
    | 8 | 64 |

    — [SAM 3 paper](https://arxiv.org/html/2511.16719)
- Grounded-SAM-2 camera script: no FPS or hardware is stated. — [script](https://raw.githubusercontent.com/IDEA-Research/Grounded-SAM-2/main/grounded_sam2_tracking_camera_with_continuous_id.py)
- 3rd-party: Grounded-SAM2 runs at 6.1 FPS in an RVOS setting, GPU unstated. — [ReferDINO](https://arxiv.org/html/2501.14607)
- ReferDINO, author numbers, GPU not stated:
  - Speed:

    | Setting | FPS |
    |---|---|
    | Swin-T, Ref-YouTube-VOS at 360p | 51.0 |
    | Swin-T, MeViS | 28.0 |
    | Swin-B, MeViS | 26.6 |

  - Query pruning took it from 4.9 to 51.0 FPS (about 10x), with 40.6% fewer FLOPs and 41.3% less memory. — [ReferDINO](https://arxiv.org/html/2501.14607)
- Other RVOS speeds from the same ReferDINO speed table, GPU unstated:

  | Method | FPS |
  |---|---|
  | SgMg | 50.3 |
  | MUTR | 41.4 (Ref-YTVOS 64.0, 34.0 GB training memory) |
  | G-DINO+DH baseline | 50.2 |

  — [ReferDINO](https://arxiv.org/html/2501.14607)
- Sa2VA, author numbers, one 5-frame call with 1280 tokens on an NVIDIA H100:

  | Model | Latency |
  |---|---|
  | Sa2VA-1B | 0.123 s |
  | Sa2VA-4B | 0.282 s |
  | Sa2VA-8B | 0.201 s |
  | Sa2VA-26B | 0.463 s |

  The SAM 2 part runs at about 39.5 FPS, and the MLLM dominates the cost. — [Sa2VA paper](https://arxiv.org/html/2501.04001)
- ORVOS: no FPS reported; it was trained on 8x RTX 4090. — [ORVOS](https://arxiv.org/html/2604.11411v1)
- OVFormer: no FPS reported. — [OVFormer](https://arxiv.org/html/2407.07427)
- YOLOE, author numbers: the README says FPS was measured on T4 with TensorRT and on iPhone 12 with CoreML, without clearly mapping each number to a device. Text-prompt FPS:

  | Model | FPS |
  |---|---|
  | YOLOE-v8-S | 305.8 |
  | YOLOE-v8-M | 156.7 |
  | YOLOE-v8-L | 102.5 |
  | YOLOE-11-S | 301.2 |
  | YOLOE-11-M | 168.3 |
  | YOLOE-11-L | 130.5 |

  - With visual prompts, FPS drops to 27-73.
  - Prompt-free mode runs at 25.3-95.8 FPS on T4 with PyTorch.
  - YOLOE-v8-S claims a 1.4x inference speedup over YOLO-Worldv2-S, with +3.5 AP on LVIS at 3x lower training cost. — [YOLOE GitHub](https://github.com/THU-MIG/yoloe)
- StreamDAM (arXiv 2608.03912) is a streaming VOS tracker targeting 30 FPS real time. It is mask-prompted, not text-prompted; including it is relevant only if pairing it with a text detector. — [StreamDAM](https://arxiv.org/abs/2608.03912)

### Inferences
- A rough budget for a live text-prompted tracker on one consumer GPU: a YOLOE-class detector at more than 100 FPS (TensorRT), plus a SAM 2-class tracker at about 40 FPS on H100-class hardware according to Sa2VA. That makes detector-every-N-frames plus mask propagation the practical design, which is exactly what Grounded-SAM-2's camera script does with N=20.
- Running full SAM 3 video on one consumer GPU is unlikely to reach 30 FPS with more than a handful of objects, given that Meta needed 2 H200s for 10 objects at 30 FPS.

### Gaps
- No author FPS figures were retrieved for Grounded-SAM-2, SAM-Track, DEVA, GLEE, UNINEXT, CTVIS, or OV2Seg. UNVERIFIED-THIS-SESSION: the MTTR abstract claims 76 FPS. That should be verified at https://arxiv.org/abs/2111.14821 before use.
- No published laptop or Jetson numbers were found for SAM 3 or Grounded-SAM-2.

## Q3. Benchmarks (Ref-YouTube-VOS, Ref-DAVIS17, MeViS, LV-VIS, SA-Co/VEval)

### Takeaway
On RVOS, specialized Grounding-DINO-based ReferDINO (Swin-B: 69.3 / 68.9 / 49.3) and MLLM-based Sa2VA (8B: 70.7 Ref-YTVOS, 75.2 Ref-DAVIS, 46.9 MeViS) lead among the verified numbers. On open-vocabulary video, SAM 3 is far ahead: 36.3 LV-VIS test mAP versus 20.8 for GLEE, and SA-Co/VEval pHOTA reaches over 80% of human.

### Cited Findings
- RVOS J&F table, taken from ReferDINO Tables 1, 2, 6, and 7 (3rd-party except for ReferDINO's own rows). The MeViS split is not specified. — [ReferDINO](https://arxiv.org/html/2501.14607)

  | Method | Backbone | Ref-YTVOS | Ref-DAVIS17 | MeViS |
  |---|---|---|---|---|
  | ReferFormer | Swin-T | 59.4 | 59.6 | 31.0 |
  | ReferFormer | Swin-B | 62.9 | 61.1 | – |
  | MTTR | Swin-T | – | – | 30.0 |
  | HTML | Swin-B | 63.4 | – | – |
  | SgMg | Swin-T | 62.0 | 61.9 | – |
  | SgMg | Swin-B | 65.7 | 63.3 | – |
  | SOC | Swin-T | 62.4 | 63.5 | – |
  | SOC | Swin-B | 66.0 | 64.2 | – |
  | LoSh | Swin-B | 67.2 | 64.3 | – |
  | DsHmp | Swin-T | 63.6 | 64.0 | 46.4 |
  | DsHmp | Swin-B | 67.1 | 64.9 | – |
  | MUTR | ? | 64.0 | – | – |
  | ReferDINO | Swin-T | 67.5 | 66.7 | 48.0 |
  | ReferDINO | Swin-B | 69.3 | 68.9 | 49.3 |

  ReferDINO's text says 66.4 for Swin-T Ref-YTVOS, while its table says 67.5: an internal inconsistency.
- OnlineRefer, author numbers: Swin-L, Ref-YTVOS 63.5 and Ref-DAVIS17 64.8 J&F. — [arXiv](https://arxiv.org/abs/2307.09356)
- MLLM RVOS J&F, from Sa2VA's comparison table. Sa2VA rows are author numbers; the others are as reported by Sa2VA. — [Sa2VA](https://arxiv.org/html/2501.04001)

  | Method | MeViS | Ref-YTVOS | Ref-DAVIS17 | ReVOS |
  |---|---|---|---|---|
  | VISA-13B | 44.5 | 63.0 | 70.4 | 50.9 |
  | VideoLISA-3.8B | 44.4 | 63.7 | 68.8 | – |
  | VideoGLaMM | 45.2 | – | – | – |
  | HyperSeg-3B | – | – | 71.2 | 55.7 |
  | Sa2VA-1B | 41.7 | 65.3 | 72.3 | 47.6 |
  | Sa2VA-4B | 46.2 | 70.0 | 73.8 | 53.2 |
  | Sa2VA-8B | 46.9 | 70.7 | 75.2 | 57.6 |
  | Sa2VA-26B | 46.2 | 70.1 | 77.0 | 58.4 |

  Sa2VA's ablations report MeViS val_u, where Sa2VA-8B scores 57.0, so check which split a number comes from before comparing.
- Sa2VA key-frame sampling on MeViS val_u: uniformly sampling 5 frames gives 62.9, versus 58.9 for the first 5 frames. — [Sa2VA](https://arxiv.org/html/2501.04001)
- ORVOSB (causal benchmark), overall J&F:

  | Method | J&F |
  |---|---|
  | VISA | 33.3 |
  | VRS-HQ | 43.4 |
  | GLUS | 45.2 |
  | LISA | 46.6 |
  | VideoLISA | 50.3 |
  | READ | 51.5 |
  | ORVOS | 61.3 |

  On ReVOS, ORVOS scores 54.3, below VRS-HQ at 59.1. The authors attribute the gap to VRS-HQ's use of global (non-causal) video context. — [ORVOS](https://arxiv.org/html/2604.11411v1)
- Open-vocabulary VIS on LV-VIS (mAP val / test), author numbers from OVFormer:

  | Method | Backbone | Val | Test |
  |---|---|---|---|
  | OV2Seg | R50 | 14.2 | 11.4 |
  | OV2Seg | Swin-B | 21.1 | 16.4 |
  | OVFormer | R50 | 21.9 | 15.2 |
  | OVFormer | Swin-B | 24.7 | 19.5 |
  | Detic-XMem | Swin-B | 16.3 | 13.1 |

  YTVIS19 mAP: OVFormer Swin-B 44.3, OV2Seg Swin-B 37.6. OVIS: 21.3 versus 17.5. — [OVFormer](https://arxiv.org/html/2407.07427)
- SAM 3 paper, Table 4 (column headers inferred from a hard-to-parse table):

  | Method | LV-VIS test mAP | BURST test HOTA | YTVIS21 mAP | OVIS mAP |
  |---|---|---|---|---|
  | SAM 3 | 36.3 | 44.5 | 57.4 | 60.5 |
  | GLEE (all NPs) | 20.8 | 28.4 | 62.2 | 38.7 |
  | LLMDet + SAM 3 Tracker | 15.2 | 33.3 | – | – |
  | SAM 3 Detector + tracking-by-detection | 35.9 | 39.7 | – | 55.1 |

  — [SAM 3 paper](https://arxiv.org/html/2511.16719)
- SA-Co/VEval, cgF1 / pHOTA (SAM 3 reaches over 80% of human pHOTA):

  | Method | SA-V | YT-Temporal-1B | SmartGlasses |
  |---|---|---|---|
  | SAM 3 | 30.3 / 58.0 | 50.8 / 69.9 | 36.4 / 63.6 |
  | Human | 53.1 / 70.5 | 71.2 / 78.4 | 58.5 / 72.3 |
  | SAM 3 Detector + T-by-D | 25.7 / 55.7 | 47.6 / 68.2 | 29.7 / 60.0 |
  | GLEE | ≤2.2 / ≤18.9 | – | – |

  — [SAM 3 paper](https://arxiv.org/html/2511.16719)
- SAM 3 tracker on VOS (stage-4 ablation): DAVIS17 J&F 91.5-91.6 and SA-V test 77.1-78.0. — [SAM 3 paper](https://arxiv.org/html/2511.16719)
- SAM 3 Agent on ReasonSeg (gIoU val / test), zero-shot:

  | MLLM | Val | Test |
  |---|---|---|
  | Gemini 2.5 Pro | 77.0 | 74.0 |
  | Qwen2.5-VL-72B | 74.6 | 70.8 |
  | Prior SOTA | 65.0 | 61.3 |

  These columns were read from a hard-to-parse table. — [SAM 3 paper](https://arxiv.org/html/2511.16719)
- YOLOE on LVIS minival with text prompts (fixed AP):

  | Model | AP |
  |---|---|
  | v8-S | 27.9 |
  | v8-M | 32.6 |
  | v8-L | 35.9 |
  | 11-L | 35.2 |

  Seg APm ranges from 17.6 to 23.5. These are image benchmarks only, with no video tracking benchmark. — [YOLOE GitHub](https://github.com/THU-MIG/yoloe)

### Inferences
- SAM 3's own paper reports no RVOS numbers (Ref-YTVOS, MeViS) in the sections read here. Ranking SAM 3 against ReferDINO or Sa2VA on RVOS would need third-party numbers.
- The "SAM 3 Detector + T-by-D" row (detect every frame, then associate) comes within a few points of full SAM 3. That suggests a detect-and-associate pipeline loses only modest accuracy, which supports cheaper live pipelines.

### Gaps
- Verified numbers are missing for:
  - VD-IT, ViLLa, MeViS-specific SOTA from 2025-26 (e.g., SaSaSa2VA, VRS-HQ, GLUS on MeViS), UNINEXT, GLEE RVOS, DEVA, CTVIS, OpenVIS, SAM-Track, and Lang-SAM.
  - MeViS valid (online server) versus valid_u disambiguation.
- Papers with Code leaderboards were not used; the site has been sunset and its badges render without values.
- SA-Co/VEval video and NP counts were not extracted.

## Q4. Live camera / edge / laptop demonstrations and streaming (latency-aware) evaluation

### Takeaway
Only detect+track systems have a documented live-webcam path: Grounded-SAM-2's camera script, and Ultralytics-style YOLO-World/YOLOE with a tracker. None of the RVOS or MLLM papers retrieved reports live-camera, laptop, or edge numbers. No paper found evaluates text-prompted video segmentation under a latency-aware streaming protocol (one that skips frames when inference is too slow). "Online" papers (OnlineRefer, ORVOS, CVPR 2026 streaming RVOS) enforce causality only.

### Cited Findings
- Grounded-SAM-2 ships a webcam script: `cv2.VideoCapture(0)`, re-detection every 20 frames, a 300-frame cap, CUDA required. It gives no FPS figure. — [script](https://raw.githubusercontent.com/IDEA-Research/Grounded-SAM-2/main/grounded_sam2_tracking_camera_with_continuous_id.py)
- SAM 3's "real-time 30 FPS" video operation needs 2 to 8 H200s depending on the object count. That is a datacenter demonstration, not edge. — [SAM 3 paper](https://arxiv.org/html/2511.16719)
- The SAM 3 GitHub README says nothing about edge or real-time use. — [GitHub](https://github.com/facebookresearch/sam3)
- YOLOE quotes T4 TensorRT and iPhone 12 CoreML as its measurement platforms. It is the only system here with a mobile-device speed claim, though the per-device split is unclear. — [YOLOE GitHub](https://github.com/THU-MIG/yoloe)
- ORVOS defines a causal protocol (no future frames) but reports no latency. — [ORVOS](https://arxiv.org/html/2604.11411v1)
- The CVPR 2026 streaming RVOS paper uses streaming inference and re-invokes the MLLM based on mask consistency. Whether it measures latency is unknown because the PDF was blocked. — [CVF](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_Towards_Streaming_Referring_Video_Segmentation_via_Large_Language_Model_CVPR_2026_paper.pdf)
- OnlineRefer is online (frame-by-frame query propagation), with no reported FPS. — [arXiv](https://arxiv.org/abs/2307.09356)

### Inferences
- A latency-aware streaming evaluation of text-prompted trackers, in the style of "Towards Streaming Perception" (Li et al., ECCV 2020) where the output at wall-clock time t is scored against frame t, appears to be an open gap. It would be a novel angle for a course project. This conclusion rests only on the searches done here.
- The Grounded-SAM-2 detection interval (N=20) is effectively a manual frame-skip policy for the detector. Sweeping N against accuracy and FPS would be a natural ablation.

### Gaps
- Not verified this session:
  - Ultralytics docs for `model.track()` with YOLO-World/YOLOE plus ByteTrack/BoT-SORT, and their FPS.
  - The Ultralytics SAM 3 integration.
  - Any third-party laptop or Apple-Silicon or Jetson benchmarks for SAM 2/3 or Grounded-SAM-2.
- No independent (3rd-party) measurement of SAM 3 video FPS on a single consumer GPU was found.
