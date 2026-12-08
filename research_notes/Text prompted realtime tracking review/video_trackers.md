# Promptable Video Object Trackers / Segmenters and Efficient SAM Variants (fact sheet, as of Nov 2026)

Legend: "[verified]" = number read from the primary source this session. "[not re-verified]" = well-known fact from the cited paper ID but the page was not fetched this session; check before publishing. Author numbers unless marked "third-party".

## Year, venue, organization of each model

### Takeaway
The SAM 2 family (Meta, 2024) is the backbone of almost every 2024-2026 promptable tracker. EdgeTAM (CVPR 2025) and EfficientTAM (arXiv) are Meta's efficient versions. SAMURAI, DAM4SAM/SAM2.1++ and SAM2Long are training-free memory add-ons from universities. XMem, Cutie and DEVA are the pre-SAM2 UIUC/Adobe line. SAM 3 (Nov 2025) and SAM 3.1 (Mar 2026) are the first Meta models that take text prompts.

### Cited Findings
- **SAM 2**: released Jul 29, 2024 by Meta FAIR. **SAM 2.1**: checkpoints released Sep 29/30, 2024 (the README gives both dates). On 12/11/2024 the video predictor gained full-model `torch.compile` (`vos_optimized=True`) and per-object independent inference [verified] — [facebookresearch/sam2](https://github.com/facebookresearch/sam2). SAM 2 was published at ICLR 2025 — [ICLR proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2025/file/45c1f6a8cbf2da59ebf2c802b4f742cd-Paper-Conference.pdf)
- **EdgeTAM**: CVPR 2025, from Meta Reality Labs with NTU S-Lab, HKU and Feeling AI [verified] — [facebookresearch/EdgeTAM](https://github.com/facebookresearch/EdgeTAM); paper [arXiv 2501.07256](https://arxiv.org/html/2501.07256)
- **EfficientTAM** (Efficient Track Anything): arXiv 2411.18933 (Nov 2024). The repo lists no venue. Authors are from Meta AI, some also at NTU [verified] — [arXiv 2411.18933](https://arxiv.org/html/2411.18933); [yformer/EfficientTAM](https://github.com/yformer/EfficientTAM)
- **SAMURAI**: arXiv 2411.11922 (Nov 2024), University of Washington IPL. The repo names no venue [verified] — [yangchris11/samurai](https://github.com/yangchris11/samurai)
- **DAM4SAM, which the paper calls "SAM2.1++"**: CVPR 2025, with an extended IJCV 2026 version (arXiv 2509.13864). University of Ljubljana (Videnović, Lukežič, Kristan) [verified] — [jovanavidenovic/DAM4SAM](https://github.com/jovanavidenovic/DAM4SAM); the abstract names the tracker "SAM2.1++" — [arXiv 2411.17576](https://arxiv.org/abs/2411.17576)
- **SAM2Long**: ICCV 2025 (accepted Jun 2025), arXiv 2410.16268. CUHK and Shanghai AI Lab [verified] — [Mark12Ding/SAM2Long](https://github.com/Mark12Ding/SAM2Long)
- **Cutie**: CVPR 2024 Highlight. UIUC and Adobe. A follow-up to XMem [verified] — [hkchengrex/Cutie](https://github.com/hkchengrex/Cutie)
- **SAM 3** (Segment Anything with Concepts): announced Nov 19, 2025, with weights, demo and the SA-Co benchmark. ICLR 2026 poster. Meta (Superintelligence Labs) — [Meta AI blog](https://ai.meta.com/blog/segment-anything-model-3/); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10007181); [arXiv 2511.16719](https://arxiv.org/abs/2511.16719v1). **SAM 3.1**: dated Mar 27, 2026, a drop-in replacement for SAM 3 that adds "object multiplexing" (up to 16 objects per forward pass). Source: a WebSearch summary of Meta pages, so verify — [Meta AI blog](https://ai.meta.com/blog/segment-anything-model-3)
- **EdgeSAM**: arXiv 2312.06660 (2023). NTU S-Lab and Shanghai AI Lab [verified] — [chongzhou96/EdgeSAM](https://github.com/chongzhou96/EdgeSAM)
- **RepViT-SAM**: arXiv 2312.05760 (2023). Tsinghua THU-MIG [verified] — [THU-MIG/RepViT sam](https://github.com/THU-MIG/RepViT/tree/main/sam)
- **EfficientViT-SAM**: arXiv 2402.05008 (2024). MIT Han Lab [verified] — [mit-han-lab/efficientvit EfficientViT-SAM README](https://github.com/mit-han-lab/efficientvit/blob/master/applications/efficientvit_sam/README.md)
- **XMem**: ECCV 2022, UIUC (Cheng & Schwing) [not re-verified] — [arXiv 2207.07115](https://arxiv.org/abs/2207.07115). **XMem++**: ICCV 2023, adds a "permanent memory" for annotated frames [not re-verified]. Cutie's GUI uses XMem++'s permanent memory option [verified] — [Cutie repo](https://github.com/hkchengrex/Cutie); [arXiv 2307.15958](https://arxiv.org/abs/2307.15958)
- **DEVA** (Tracking Anything with Decoupled Video Segmentation): ICCV 2023, UIUC/Adobe [not re-verified] — [arXiv 2309.03903](https://arxiv.org/abs/2309.03903). Cutie points to DEVA for automatic and detector-integrated video segmentation [verified] — [Cutie repo](https://github.com/hkchengrex/Cutie)
- **Track-Anything** (SAM + XMem, interactive): arXiv 2304.11968, 2023, SUSTech [not re-verified] — [arXiv 2304.11968](https://arxiv.org/abs/2304.11968). **SAM-Track / Segment-and-Track-Anything** (SAM + DeAOT + Grounding-DINO text): arXiv 2305.06558, 2023, Zhejiang Univ. ReLER [not re-verified] — [arXiv 2305.06558](https://arxiv.org/abs/2305.06558)
- **MobileSAM**: arXiv 2306.14289, 2023, Kyung Hee Univ. [not re-verified] — [arXiv 2306.14289](https://arxiv.org/abs/2306.14289). **EfficientSAM**: CVPR 2024, Meta (SAMI masked-image pretraining) [not re-verified] — [arXiv 2312.00863](https://arxiv.org/abs/2312.00863). **SAM-Lightening**: arXiv 2403.09195, 2024 [not re-verified] — [arXiv 2403.09195](https://arxiv.org/abs/2403.09195)
- **SAM2MOT** (SAM 2 as a tracking-by-segmentation multi-object tracker): arXiv 2504.04519, 2025 [not re-verified] — [arXiv 2504.04519](https://arxiv.org/abs/2504.04519). **MedSAM2**: a medical 3D/video fine-tune of SAM 2. Skipped as irrelevant.

### Inferences
- For a live laptop demo, the relevant lineage is SAM 2.1 and its efficient Meta variants (EdgeTAM, EfficientTAM). The memory add-ons (SAMURAI, DAM4SAM, SAM2Long) target accuracy, not speed.

### Gaps
- XMem++, DEVA, Track-Anything, SAM-Track, MobileSAM, EfficientSAM, SAM-Lightening, SAM2MOT: venue and org details were not re-fetched this session (tool budget).

## Prompt types (points / box / mask / text)

### Takeaway
SAM 2.x, EdgeTAM and EfficientTAM accept points, boxes or masks on any frame. SAMURAI and DAM4SAM take a first-frame box. XMem, Cutie and DEVA take a first-frame mask. Text comes only from SAM 3/3.1 natively, or from pipelines that put a detector such as Grounding-DINO in front (SAM-Track, DEVA).

### Cited Findings
- SAM 2 video: point or box prompts via `add_new_points_or_box`, plus refinement clicks and multi-object tracking. Since Dec 2024, objects can be added after tracking starts — [sam2 README](https://github.com/facebookresearch/sam2)
- EdgeTAM: points, boxes and masks (CoreML prompt encoder), click and box prompts on video, multi-object tracking — [EdgeTAM README](https://github.com/facebookresearch/EdgeTAM)
- SAMURAI: first-frame bounding box (`x,y,w,h` .txt). The mask-prompt demo is "Incoming" — [samurai README](https://github.com/yangchris11/samurai)
- DAM4SAM: the user draws an initial box, which SAM2 turns into a mask — [DAM4SAM README](https://github.com/jovanavidenovic/DAM4SAM)
- Cutie: first-frame mask (PNG). The GUI uses RITM for interactive clicks — [Cutie README](https://github.com/hkchengrex/Cutie)
- segment-anything-2-real-time: points and, since 20/08/2024, bbox prompts on the first frame — [Gy920/segment-anything-2-real-time](https://github.com/Gy920/segment-anything-2-real-time)
- SAM 3: short noun-phrase text and/or image-exemplar prompts. It finds, segments and tracks all instances in images or short videos (≤30 s) — [SAM 3 arXiv](https://arxiv.org/html/2511.16719v2); [Meta blog](https://ai.meta.com/blog/segment-anything-model-3/)

### Inferences
- For a text-prompted real-time tracker, there are two choices. One is text detector (e.g., Grounding-DINO, OWL, or SAM 3's detector) → box → SAM2.1/EdgeTAM tracker (the SAM-Track pattern). The other is SAM 3 end to end, which needs a large GPU (see speed).

### Gaps
- Exact prompt interfaces of SAM2MOT and SAM-Track were not verified this session.

## Online/streaming vs offline

### Takeaway
SAM 2's architecture is causal ("streaming memory"), but the official `SAM2VideoPredictor` loads a whole video or frame folder into `init_state`. Live-camera use needs a community camera predictor (Gy920 fork). SAMURAI's code is explicitly offline. XMem and Cutie step frame by frame.

### Cited Findings
- SAM 2 uses "streaming memory for real-time video processing" — [sam2 README](https://github.com/facebookresearch/sam2)
- The segment-anything-2-real-time API is `build_sam2_camera_predictor` → `load_first_frame(frame)` → `add_new_prompt(...)` → `track(frame)` per `cv2.VideoCapture` frame. It supports SAM 2.1 (since 13/12/2024) and ships a 512×512 tiny config (`sam2.1_hiera_t_512.yaml`) — [Gy920 repo](https://github.com/Gy920/segment-anything-2-real-time)
- SAMURAI FAQ on live/streaming video: "Not yet. The existing code doesn't support live/streaming video" — [samurai README](https://github.com/yangchris11/samurai)
- Cutie's scripting demo processes frames one at a time with `processor.step()` — [Cutie README](https://github.com/hkchengrex/Cutie)
- SAM2Long keeps several segmentation hypotheses in a memory tree and prunes weaker paths as the video progresses. This is causal, but costs more compute per frame — [SAM2Long README](https://github.com/Mark12Ding/SAM2Long)
- A pip package `samv2-webcam` exists. Third-party, details not checked — [PyPI samv2-webcam](https://pypi.org/project/samv2-webcam/)

### Inferences
- SAMURAI's motion model (a Kalman filter) and DAM4SAM's memory policy are causal in principle, so a camera loop could be ported. Neither ships one.

### Gaps
- Whether the Hugging Face transformers `Sam2Video` / EdgeTAM classes support streaming frame-by-frame input was not verified this session.

## Memory mechanism (one line each)

### Takeaway
All SAM2 descendants keep a FIFO bank of recent frame memories plus prompted frames, with cross-attention. The variants change how they compress the memory (EdgeTAM, EfficientTAM) or select it (SAMURAI, DAM4SAM, SAM2Long).

### Cited Findings
- SAM 2: streaming memory bank of past-frame features and predictions, read through memory attention — [sam2 README](https://github.com/facebookresearch/sam2)
- EdgeTAM: a "2D Spatial Perceiver" compresses dense frame memories into learnable queries, some assigned to local patches to keep spatial structure, which cuts memory-attention cost — [EdgeTAM paper](https://arxiv.org/html/2501.07256)
- EfficientTAM: plain non-hierarchical ViT (ViT-Ti/S) image encoder plus an "efficient memory module". The "/2" variants pool memory 2×2 — [EfficientTAM paper](https://arxiv.org/html/2411.18933)
- SAMURAI: a Kalman filter predicts box location and scale, and is combined with motion-aware memory selection on SAM 2.1 weights. Zero-shot — [samurai README](https://github.com/yangchris11/samurai); [arXiv 2411.11922](https://arxiv.org/abs/2411.11922)
- DAM4SAM / SAM2.1++: a distractor-aware memory with an introspection-based update strategy — [arXiv 2411.17576](https://arxiv.org/abs/2411.17576)
- SAM2Long: a training-free memory tree over multiple hypotheses with pruning. No added parameters — [SAM2Long README](https://github.com/Mark12Ding/SAM2Long)
- Cutie: top-down object-level memory read with object queries and foreground-background masked attention, plus compact object memory. XMem: bottom-up pixel-level matching over multiple memory stores (sensory, working, long-term) — [Cutie paper](https://arxiv.org/html/2310.12982)
- SAM 3: detector plus tracker sharing a vision encoder. The tracker builds on SAM 2 — [SAM 3 arXiv](https://arxiv.org/html/2511.16719v2)

### Inferences
- EdgeTAM's and EfficientTAM's memory compression is what makes them mobile-viable. The memory-attention cost of SAM 2 grows with the size of the memory bank.

### Gaps
- One-line memory descriptions for DEVA, SAM-Track (DeAOT) and SAM2MOT were not verified this session.

## Reported speed with exact hardware

### Takeaway
**Correction: EdgeTAM is 16 FPS (15.7) on an iPhone 15 Pro Max, not 22 FPS.** "22×" is its speedup over SAM 2 (0.7 FPS on iPhone). EfficientTAM claims ">10 FPS on iPhone 15". Its paper reports per-frame latency on iPhone 15 of 261 ms (Ti/2) to 1011 ms (S), which conflicts with the README claim. SAM 2.1 tiny runs at about 91 FPS on an A100. I found no reliable author benchmark on Apple MPS for any SAM2-family video tracker.

### Cited Findings
**SAM 2 / 2.1 (A100, torch 2.5.1, CUDA 12.4, README table):** SAM 2.1 tiny 38.9M params, 91.2 FPS; small 46M, 84.8; base+ 80.8M, 64.1; large 224.4M, 39.5. SAM 2 tiny 91.5, small 85.6, base+ 64.8, large 39.7 — [sam2 README](https://github.com/facebookresearch/sam2)
- The original paper gave lower A100 speeds: 43.8 FPS for Hiera-B+ and 30.2 FPS for Hiera-L. Figures from a third-party summary of the paper; the README numbers reflect later optimizations — [SAM 2 arXiv](https://arxiv.org/html/2408.00714v1) (via search summary, verify)

**EdgeTAM:**
- 150.9 FPS on A100 (torch compile), 15.7 FPS on iPhone 15 Pro Max for video. 40.4 FPS on iPhone 15 Pro Max for image segmentation. Abstract: "16 FPS on iPhone 15 Pro Max" without quantization, "22× faster than SAM 2" — [EdgeTAM README](https://github.com/facebookresearch/EdgeTAM)
- SAM 2-B+ and SAM 2.1-B+ run at 0.7 FPS on iPhone, so 15.7/0.7 ≈ 22× — [EdgeTAM paper Table 2](https://arxiv.org/html/2501.07256)

**EfficientTAM:**
- Table 1 lists params, A100 FPS and iPhone 15 latency. Ti/2: 18M, 109.4 FPS, 261.4 ms. Ti: 18M, 96.2 FPS, 840.5 ms. S/2: 34M, 109.4 FPS, 450 ms. S: 34M, 85.0 FPS, 1010.8 ms. SAM 2 (81M): 43.8 FPS. The extracted columns were misaligned, so treat the mapping as best-effort; the paper is also inconsistent on SAM 2 speeds — [EfficientTAM paper](https://arxiv.org/html/2411.18933)
- README: ">10 frames per second … on iPhone 15" — [EfficientTAM README](https://github.com/yformer/EfficientTAM)
- The README's >10 FPS likely refers to a different setting than the per-frame latency in Table 1 (possibly image segmentation, or encoder-only timing).

**SAM 3:**
- 30 ms per image with 100+ objects on an H200. In video, latency scales with object count, and it is "near real-time" for about 5 concurrent objects on an H200 — [SAM 3 arXiv](https://arxiv.org/html/2511.16719v2); [Meta blog](https://ai.meta.com/blog/segment-anything-model-3/)

**Cutie:**
- Cutie-small (MOSE-trained) runs at 45.5 FPS. The paper times on YouTube-VOS with a V100 — [Cutie paper](https://arxiv.org/html/2310.12982)

**SAMURAI, DAM4SAM, SAM2Long:**
- SAMURAI's abstract says it "operates in real-time" with no FPS or hardware — [arXiv 2411.11922](https://arxiv.org/abs/2411.11922)
- DAM4SAM has a VOT2022 "real-time experiments" config but gives no FPS — [DAM4SAM README](https://github.com/jovanavidenovic/DAM4SAM)
- SAM2Long gives no overhead numbers — [SAM2Long README](https://github.com/Mark12Ding/SAM2Long)

**Efficient image SAMs:**
- EdgeSAM, encoder plus decoder with one prompt: 38.7 FPS on iPhone 14 and 164.3 FPS on RTX 2080 Ti. MobileSAM: 4.9 FPS (iPhone 14), 103.5 FPS (2080 Ti). SAM: 4.3 FPS (2080 Ti). Sizes: EdgeSAM 9.6M params / 22.1 GFLOPs, MobileSAM 9.8M / 38.2G, SAM 641.1M / 2734.8G — [EdgeSAM README](https://github.com/chongzhou96/EdgeSAM)
- RepViT-SAM, 1024×1024 via Core ML: image encoder 48.9 ms and decoder 11.6 ms on iPhone 12. On a MacBook M1 Pro, the encoder takes 44.8 ms against 482.2 ms for MobileSAM and 6249.5 ms for ViT-B-SAM. MobileSAM and ViT-B-SAM run out of memory on iPhone 12. Column mapping from a garbled table — [RepViT-SAM](https://github.com/THU-MIG/RepViT/tree/main/sam)
- EfficientViT-SAM, A100 with TensorRT fp16 at batch 16: L0 762 img/s, L1 638, L2 538, XL0 278, XL1 182. Jetson AGX Orin batch-1 latency runs from 8.2 ms (L0) to 37.2 ms (XL1). The paper claims a 48.9× TensorRT speedup over SAM-ViT-H — [EfficientViT-SAM README](https://github.com/mit-han-lab/efficientvit/blob/master/applications/efficientvit_sam/README.md)

### Compact speed table (author numbers)
| Model | Params | A100 FPS | Mobile |
|---|---|---|---|
| SAM 2.1-T | 38.9M | 91.2 | — |
| SAM 2.1-L | 224.4M | 39.5 | — |
| SAM 2.1-B+ | 80.8M | 64.1 | 0.7 FPS iPhone 15 PM (EdgeTAM paper) |
| EdgeTAM | — | 150.9 (compiled) | 15.7 FPS iPhone 15 Pro Max |
| EfficientTAM-Ti/2 | 18M | 109.4 | 261 ms/frame iPhone 15 |
| EfficientTAM-S | 34M | 85.0 | 1011 ms/frame iPhone 15 |
| Cutie-S | — | 45.5 (V100) | — |
| EdgeSAM (image) | 9.6M | 164.3 (2080 Ti) | 38.7 FPS iPhone 14 |
| SAM 3 | — | H200: 30 ms/img; ~5 objects near-real-time video | — |

### Inferences
- On an M-series Mac in PyTorch MPS, expect well below A100 numbers. SAM 2.1-tiny at 512 px or EdgeTAM is the realistic choice for interactive frame rates. EdgeTAM's CoreML export is the most direct Apple path.
- SAM 3 is unlikely to run in real time on a laptop GPU.

### Gaps
- No first-party MPS benchmarks exist for SAM 2.1, EdgeTAM or EfficientTAM.
- Third-party: a GitHub issue reports an MPS "Placeholder storage has not been allocated" RuntimeError for the SAM 2 image predictor on an M4 Mac — [sam2 issue #687](https://github.com/facebookresearch/sam2/issues/687) (via search summary, verify)
- FPS figures for XMem, DEVA, Track-Anything, SAM-Track, MobileSAM GPU and EfficientSAM were not fetched this session.

## Headline accuracy (DAVIS17, MOSE, SA-V, LVOS, YouTube-VOS)

### Takeaway
SAM 2.1-L leads the speed-focused models (SA-V test 79.5, MOSE 74.6, LVOS v2 80.6). EdgeTAM gives up about 5 points versus 2.1-B+ (MOSE 70.0 vs 76.6; DAVIS 87.7 vs 90.2). EfficientTAM-S is close to SAM 2-B+ on DAVIS and YouTube-VOS. Cutie and XMem are clearly weaker on MOSE (68-70 and 56-60).

### Cited Findings
**SAM 2.1** (J&F; SA-V test / MOSE val / LVOS v2) — [sam2 README](https://github.com/facebookresearch/sam2):

| Model | SA-V test | MOSE val | LVOS v2 |
|---|---|---|---|
| SAM 2.1 T | 76.5 | 71.8 | 77.3 |
| SAM 2.1 S | 76.6 | 73.5 | 78.3 |
| SAM 2.1 B+ | 78.2 | 73.7 | 78.2 |
| SAM 2.1 L | 79.5 | 74.6 | 80.6 |
| SAM 2 T | 75.0 | 70.9 | 75.3 |
| SAM 2 S | 74.9 | 71.5 | 76.4 |
| SAM 2 B+ | 74.7 | 72.8 | 75.8 |
| SAM 2 L | 76.0 | 74.6 | 79.8 |

**EdgeTAM vs SAM 2 B+ / SAM 2.1 B+** (MOSE val / DAVIS17 val / SA-V val / SA-V test / YTVOS19 𝒢) — [EdgeTAM paper Table 2](https://arxiv.org/html/2501.07256):
- EdgeTAM: 70.0 / 87.7 / 72.3 / 71.7 / 86.2
- SAM 2-B+: 75.8 / 90.9 / 73.6 / 74.1 / 88.4
- SAM 2.1-B+: 76.6 / 90.2 / 76.8 / 77.0 / 88.6
- The MOSE numbers here differ from the README's (e.g., 2.1-B+ 76.6 here vs 73.7). This is probably a different protocol or split; flag it.

**EfficientTAM** (MOSE val / DAVIS17 val / LVOS val / SA-V test / YTVOS19), column mapping best-effort — [EfficientTAM paper](https://arxiv.org/html/2411.18933):
- Ti/2: 68.4 / 88.4 / 66.1 / 70.8 / 87.1
- Ti: 69.3 / 89.1 / 69.6 / 70.7 / 86.7
- S/2: 70.8 / 88.6 / 72.1 / 74.0 / 87.2
- S: 71.4 / 89.2 / 73.4 / 74.5 / 87.2
- SAM 2 (81M): 72.8 / 88.9 / 76.2 / 74.7 / 87.9

**SAM2Long-L** (SAM 2.1 weights), SA-V val / SA-V test / LVOS v2 — [SAM2Long README](https://github.com/Mark12Ding/SAM2Long):
- 81.1 / 81.2 / 85.3, against 78.6 / 79.6 / 84.0 for the SAM 2.1-L baseline.
- About +3 J&F on average across 24 comparisons.

**DAM4SAM** on DiDi (Quality / Accuracy / Robustness) — [DAM4SAM README](https://github.com/jovanavidenovic/DAM4SAM):
- DAM4SAM 0.694 / 0.727 / 0.944, SAMURAI 0.680 / 0.722 / 0.930, SAM2.1 0.649 / 0.720 / 0.887.
- The paper claims it beats SAM2.1 on 7 benchmarks and sets SOTA on 6 — [arXiv 2411.17576](https://arxiv.org/abs/2411.17576)

**SAMURAI** — [arXiv 2411.11922](https://arxiv.org/abs/2411.11922):
- +7.1% AUC on LaSOT_ext and +3.5% AO on GOT-10k over existing trackers. "Competitive" with supervised trackers on LaSOT.

**Cutie / XMem / DEVA** (MOSE val / DAVIS17 val / DAVIS17 test-dev / YTVOS19 𝒢 / LVOS val, test) — [Cutie paper](https://arxiv.org/html/2310.12982):
- Cutie-base (with MOSE training): 68.3 / 88.8 / 85.3 / 86.5 / 63.5, 63.6
- Cutie-base (MEGA): 69.9 / 87.9 / 86.1 / 87.0 / 66.0, 66.7
- Cutie-small (with MOSE): 67.4 / 86.5 / 83.8 / 86.3
- XMem (with MOSE): 59.6 / 86.0 / 79.6 / 85.6
- DEVA (with MOSE): 66.0 / 87.0 / 82.6 / 85.4 / 55.9, 56.5

**Efficient image SAMs:**
- EdgeSAM COCO mask AP is 42.2 (3x: 42.7; 10x: 43.0), against MobileSAM 39.4 and SAM 46.1 — [EdgeSAM README](https://github.com/chongzhou96/EdgeSAM)
- RepViT-SAM COCO AP is 44.4, against MobileSAM 42.7, ViT-B-SAM 42.5 and ViT-H-SAM 46.8 — [RepViT-SAM](https://github.com/THU-MIG/RepViT/tree/main/sam)
- EfficientViT-SAM COCO/LVIS mAP with ViTDet box prompts: L0 45.7/41.8, L1 46.2/42.1, L2 46.6/42.7, XL0 47.5/43.9, XL1 47.8/44.4 — [EfficientViT-SAM README](https://github.com/mit-han-lab/efficientvit/blob/master/applications/efficientvit_sam/README.md)

### Inferences
- In accuracy per mobile FPS, EdgeTAM beats EfficientTAM. EfficientTAM-S is more accurate but about 1 s per frame on iPhone 15 in the paper's table.
- Test-time memory add-ons (SAM2Long, DAM4SAM, SAMURAI) give +1 to +3 J&F at extra compute cost and are box-tracking oriented.

### Gaps
- SAM 2/2.1 DAVIS17 and YTVOS numbers from the SAM 2 paper were not fetched this session.
- SAM 3 VOS numbers, SAM2MOT MOT metrics (DanceTrack/UAVDT) and Track-Anything/SAM-Track numbers were not fetched.

## Open weights, license, Hugging Face availability

### Takeaway
Almost all of these models have open weights. Most are Apache-2.0. The exceptions are SAM2Long (CC BY-NC 4.0), EdgeSAM (NTU S-Lab License) and Cutie (MIT). SAM 3 weights are released; its license was not checked here.

### Cited Findings
- **SAM 2 / 2.1:** Apache 2.0, with a BSD-3 component. On HF as `facebook/sam2-hiera-*` via `from_pretrained` — [sam2 README](https://github.com/facebookresearch/sam2)
- **EdgeTAM:** Apache 2.0. HF Space demo `facebook/EdgeTAM`; checkpoints on GitHub; CoreML export — [EdgeTAM README](https://github.com/facebookresearch/EdgeTAM)
- **EfficientTAM:** Apache 2.0. HF `yunyangx/efficient-track-anything` (released Dec 22, 2024) — [EfficientTAM README](https://github.com/yformer/EfficientTAM)
- **SAMURAI:** Apache-2.0, uses SAM 2.1 weights — [samurai](https://github.com/yangchris11/samurai)
- **DAM4SAM:** Apache-2.0 — [DAM4SAM](https://github.com/jovanavidenovic/DAM4SAM)
- **SAM2Long:** CC BY-NC 4.0 (non-commercial) — [SAM2Long](https://github.com/Mark12Ding/SAM2Long)
- **Cutie:** MIT — [Cutie](https://github.com/hkchengrex/Cutie)
- **EdgeSAM:** NTU S-Lab License 1.0. PyTorch, CoreML and ONNX checkpoints in its HF Space — [EdgeSAM](https://github.com/chongzhou96/EdgeSAM)
- **RepViT-SAM:** HF Space `jameslahm/repvit-sam`. License not stated in the fetched text — [RepViT-SAM](https://github.com/THU-MIG/RepViT/tree/main/sam)
- **EfficientViT-SAM:** HF `mit-han-lab/efficientvit-sam`. License not stated in the fetched text — [EfficientViT-SAM README](https://github.com/mit-han-lab/efficientvit/blob/master/applications/efficientvit_sam/README.md)
- **segment-anything-2-real-time:** Apache-2.0 / BSD-3 — [Gy920 repo](https://github.com/Gy920/segment-anything-2-real-time)
- **SAM 3:** weights released Nov 2025 — [Meta blog](https://ai.meta.com/blog/segment-anything-model-3/)
- **Apple Neural Engine:** a Hugging Face fork of SAM 2 has models converted to run on the Apple Neural Engine. Relation to PyTorch MPS unverified — [huggingface/segment-anything-2](https://github.com/huggingface/segment-anything-2)

### Inferences
- For a course project, licensing is not a constraint except where commercial use matters (SAM2Long, EdgeSAM).

### Gaps
- SAM 3 license terms (it may be a custom SAM license) were not checked.
- HF transformers integration status for EdgeTAM, EfficientTAM and SAM 3 tracker classes was not verified this session.

## Demonstrated live-camera deployment

### Takeaway
No author-run live-camera FPS on a laptop GPU was found for any model. EdgeTAM has the strongest on-device evidence (16 FPS iPhone 15 Pro Max, on-device but not stated as live camera). Live webcam SAM 2.1 exists only as community code (Gy920) with no published FPS and CUDA-centric autocast.

### Cited Findings
- EdgeTAM: on-device iPhone 15 Pro Max at 15.7 FPS, with CoreML export for iOS/macOS. Its demo is a local Gradio app; a live-camera feed is not mentioned — [EdgeTAM README](https://github.com/facebookresearch/EdgeTAM)
- EfficientTAM: ">10 FPS on iPhone 15" claim; the demo is HF and Gradio — [EfficientTAM README](https://github.com/yformer/EfficientTAM)
- Gy920 segment-anything-2-real-time: a live `cv2.VideoCapture` loop with no FPS figures. Examples use `torch.autocast("cuda", bfloat16)` and say nothing about MPS. Compilation (`vos_inference`) has warm-up latency. The README snippet has bugs (undefined `checkpoint`, missing `cv2` import) — [Gy920 repo](https://github.com/Gy920/segment-anything-2-real-time)
- Third-party tutorial claims "30+ FPS" for real-time SAM 2 streaming without hardware detail. Unverified — [theneuralbase tutorial](https://theneuralbase.com/sam/learn/advanced/real-time-video-segmentation/)
- SAMURAI does not support live or streaming video — [samurai](https://github.com/yangchris11/samurai)
- Cutie: an interactive GUI (`interactive_demo.py`); a webcam is not mentioned — [Cutie](https://github.com/hkchengrex/Cutie)
- EdgeSAM is the first SAM variant over 30 FPS on iPhone 14 (image, per prompt) — [EdgeSAM](https://github.com/chongzhou96/EdgeSAM)

### Inferences
- For an M-series laptop, the practical recipe is Gy920-style camera predictor logic with SAM 2.1-tiny (512 config) or EdgeTAM weights, with the CUDA autocast replaced by MPS/fp16 or fp32. Expect single-digit to low-tens FPS (unmeasured; must benchmark).

### Gaps
- No measured MPS FPS from any reliable source for SAM 2.1, EdgeTAM or EfficientTAM live camera.
- Track-Anything and SAM-Track live-demo claims were not fetched.
