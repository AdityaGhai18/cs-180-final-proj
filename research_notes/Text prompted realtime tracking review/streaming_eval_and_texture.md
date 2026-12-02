# Streaming (Latency-Aware) Evaluation and Real-Time Text-Prompted Texture/Appearance Editing on Tracked Objects

Scope: (a) latency-aware and streaming evaluation protocols for detection, segmentation and VOS/RVOS; (b) real-time or offline video appearance editing and retexturing on tracked or segmented objects. Purpose: find the research gap for real-time, text-prompted, training-free texture wrapping on a laptop GPU. Research date: 2026-11-29.

## Key Question 1: Has anyone evaluated text-prompted segmentation/tracking under a streaming (latency-aware) protocol?

### Takeaway
Streaming evaluation is well developed for detection (Argoverse-HD sAP), and as of Aug 2026 it has been applied to mask-initialized VOS (StreamDAM: 30 fps clock, zero-order hold, single RTX 6000D). I found no work that evaluates text-prompted (RVOS or open-vocabulary, e.g. SAM 3) segmentation or tracking under a streaming protocol. Online RVOS benchmarks (OnlineRefer, ORVOSB) enforce causality only (no future frames) and do not charge for wall-clock latency. Nothing I found reports any streaming evaluation on a laptop-class GPU.

### Cited Findings

**Foundational protocol: Towards Streaming Perception (Li, Wang, Ramanan, ECCV 2020)**
- The paper proposes "streaming accuracy", a metric that combines latency and accuracy so that methods can be compared on a latency-accuracy Pareto curve. It applies to any single-frame task and is demonstrated on object detection and instance segmentation in urban video — [Project page](https://www.cs.cmu.edu/~mengtial/proj/streaming/); [ECCV paper](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123470460.pdf)
- Formal protocol: the data stream is {(x_i, y_i, t_i)}. The algorithm emits outputs (ŷ_j, s_j) at arbitrary times s_j. At each ground-truth timestamp t_i, the benchmark scores the most recent output, φ(t) = argmax_j s_j < t. The paper says this "is equivalent to the benchmark applying a zero-order hold" on the algorithm's outputs. In other words, frames that were skipped are scored with the latest stale prediction, not dropped from scoring — [arXiv 2005.10420](https://arxiv.org/pdf/2005.10420v2)
- The algorithm must decide how much of the incoming stream to ignore while it computes (input buffer holds only the most recent frame) — [arXiv 2005.10420](https://arxiv.org/pdf/2005.10420v2)
- Hardware: all output timing is measured on a single GeForce GTX 1080 Ti, and a Tesla V100 counterpart is in Appendix A.7 — [arXiv 2005.10420](https://arxiv.org/pdf/2005.10420v2)
- Dataset: Argoverse-HD is a high-frame-rate annotation of Argoverse 1.1 with 8 COCO-derived driving classes. The validation set has 24 videos of 15–30 s each, about 15k frames. Full resolution is 1920×1200 — [arXiv 2005.10420](https://arxiv.org/pdf/2005.10420v2)
- Key numbers: HTC (accurate detector, 700 ms/frame) gets 38.0 AP offline but only 6.2 AP streaming. Fast RetinaNet at 0.2 scale (36 ms) gets 5.5–6.0. The best detector-only setup is Mask R-CNN R50 at 0.5 scale plus dynamic scheduling, at 13.0 AP. Adding association and an asynchronous Kalman forecaster raises this to 16.7 AP. Lesson: running "under frame rate" is not optimal, and scheduling plus forecasting matter — [arXiv 2005.10420](https://arxiv.org/pdf/2005.10420v2)
- Streaming instance segmentation is shown as a generalization (Fig. 9), using offline pseudo ground truth and forecasting of masks. The full benchmark is in Appendix A.6 — [arXiv 2005.10420](https://arxiv.org/pdf/2005.10420v2)

**Detection follow-ups on Argoverse-HD**
- StreamYOLO ("Real-time Object Detection for Streaming Perception", CVPR 2022 oral) argues that the key is to give real-time models the ability to predict the future. It adds a DualFlow Perception module and a Trend-Aware Loss, with +4.9% AP over a strong baseline — [arXiv abs 2203.12338](https://arxiv.org/abs/2203.12338)
- StreamYOLO simplifies the streaming setting. If a detector's per-frame time is below the frame interval, it "avoids the shifting problem with a fixed pattern of matching the next frame to the current prediction". The task therefore becomes "predict the next frame", supervised with next-frame ground truth. Training used 8 GTX 2080 Ti GPUs. Ablation runtimes are about 18–26 ms (baseline 31.2 sAP at 18.23 ms; FPN-fusion variant 34.2 sAP) — [arXiv PDF 2203.12338](https://arxiv.org/pdf/2203.12338)
- The extended StreamYOLO version reports +4.7% sAP and introduces VsAP, a velocity-aware sAP (+8.2%) — [ADS abstract 2207.10433](https://ui.adsabs.harvard.edu/abs/2022arXiv220710433Y/abstract)
- LongShortNet reports 37.1% sAP at (600, 960) and 42.7% at (1200, 1920), at 20.2 ms vs. StreamYOLO's 20.1 ms — [arXiv 2210.15518](https://arxiv.org/pdf/2210.15518)
- DAMO-StreamNet (IJCAI 2023) reports 37.8% and 43.3% sAP at the same two sizes, building on StreamYOLO and LongShortNet — [arXiv 2303.17144](https://arxiv.org/pdf/2303.17144); [GitHub](https://github.com/zhiqic/DAMO-StreamNet); [IJCAI](https://ijcai.org/proceedings/2023/90.md)
- Transtreaming is an adaptive delay-aware transformer that compares against LongShortNet and DAMO-StreamNet — [arXiv 2409.06584](https://arxiv.org/pdf/2409.06584)
- Perspective-prior resampling work also evaluates against StreamYOLO on Argoverse-HD under a 33 ms (30 FPS) budget — [arXiv 2303.14311](https://arxiv.org/pdf/2303.14311)

**Latency-aware segmentation beyond detection**
- Latency-aware road anomaly segmentation (2024) proposes streaming AUROC and FPR95. Predictions made at T0 are scored against ground truth at T0+Δt, where Δt is the method's inference time — [arXiv 2401.04942](https://arxiv.org/html/2401.04942v1)

**Streaming VOS: StreamDAM (arXiv 2608.03912, Aug 2026). Closest to "streaming VOS evaluation"**
- Protocol: frames are released on a fixed 30 fps clock (about 33 ms). The tracker always processes the newest released frame. If compute misses a frame's deadline, the last completed mask is re-emitted (zero-order hold, "matching the VOT real-time rule"). Skipped frames are therefore scored with the stale mask. Offline (unclocked) numbers are also reported. Metric: single-object J&F, initialized from the first-frame ground-truth mask — [arXiv 2608.03912](https://arxiv.org/html/2608.03912)
- Hardware: a single NVIDIA RTX 6000D (Blackwell), PyTorch 2.11, CUDA 12.8, bf16 — [arXiv 2608.03912](https://arxiv.org/html/2608.03912)
- Datasets: DAVIS-2017 val, LVOS val, VOST val, and "MOSE-hard" (60 sequences curated from the MOSE train split, which the authors note is non-standard) — [arXiv 2608.03912](https://arxiv.org/html/2608.03912)
- Streamed mean J&F: StreamDAM 0.727 (offline DAM4SAM-L oracle 0.733), EdgeTAM 0.704, EfficientTAM 0.694, SAM2.1-L 0.669, Cutie 0.659, SAMURAI 0.635. Naive DAM4SAM-L with zero-order hold scores 0.546. p95 per-frame latency drops from about 38 ms to under 32 ms with bit-identical outputs — [arXiv 2608.03912](https://arxiv.org/html/2608.03912)
- Prompts are first-frame masks or boxes only. Text prompts are not addressed, and SAM 3 is not among the baselines — [arXiv 2608.03912](https://arxiv.org/html/2608.03912)
- It cites the VOT2017 and VOTS2023 real-time protocols as precedent for zero-order-hold real-time tracking evaluation — [arXiv 2608.03912](https://arxiv.org/html/2608.03912)

**General streaming video-understanding protocol**
- StreamingEval (2026) argues that reporting accuracy alone hides practical usability under strict online constraints, and proposes a unified realistic streaming protocol for video understanding (VLM-style tasks, not segmentation) — [arXiv 2603.21493](https://arxiv.org/pdf/2603.21493)

**Online RVOS and open-vocabulary tracking: causal but not latency-charged**
- OnlineRefer (ICCV 2023) is an online RVOS baseline that propagates queries frame by frame. It is evaluated on Refer-YouTube-VOS, Refer-DAVIS17, A2D-Sentences and JHMDB-Sentences, with Swin-L reaching 63.5 J&F on Refer-YouTube-VOS. Its evaluation is standard per-frame accuracy with no latency term — [arXiv 2307.09356](https://arxiv.org/html/2307.09356v1); [ICCV paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Wu_OnlineRefer_A_Simple_Online_Baseline_for_Referring_Video_Object_Segmentation_ICCV_2023_paper.pdf)
- ORVOSB (Online Reasoning VOS, 2026) requires a mask at every step from a streaming video and text query without future frames. It has 210 videos, 12,907 annotated frames, 512 queries, and referent-shift labels. The abstract describes "strictly causal, frame-by-frame decisions" under "bounded computation", but reports no latency, FPS or hardware protocol — [arXiv 2604.11411](https://arxiv.org/abs/2604.11411v1)
- GroPrompt uses foundation segmentation models with grounded prompting for RVOS and supports online settings — [arXiv 2406.12834](https://arxiv.org/pdf/2406.12834)
- Long-RVOS is a long-term referring benchmark, offline — [arXiv 2505.12702](https://arxiv.org/html/2505.12702v2)
- LVOS is a long-term VOS benchmark (semi-supervised, mask-initialized) used by StreamDAM under the streaming clock — [arXiv 2404.19326](https://arxiv.org/pdf/2404.19326); [arXiv 2608.03912](https://arxiv.org/html/2608.03912)
- SAM 3 / SAM 3.1 (Meta) accept open-vocabulary noun-phrase text prompts and track all instances. Meta says latency scales with object count and sustains "near real-time" for about 5 concurrent objects, on an H200 per a third-party breakdown. These are vendor throughput claims, not a streaming-protocol evaluation — [Meta AI blog](https://ai.meta.com/blog/segment-anything-model-3/); [TheoremPath breakdown](https://theorempath.com/papers/segment-anything-model)
- A Codecademy tutorial table calls SAM 3's real-time performance "not optimized". This conflicts with Meta's claim, but it is a tutorial, not a benchmark — [Codecademy](https://www.codecademy.com/article/sam-3-by-meta-text-prompted-image-segmentation-tutorial)
- SAM3-ASH evaluates zero-shot text-prompted MOT and segmentation (MOT17, DanceTrack) with chunked offline inference, not streaming — [arXiv 2610.01022](https://arxiv.org/pdf/2610.01022)

### Inferences
- The protocol needed for text-prompted tracking already exists and transfers directly. Li et al.'s zero-order-hold scoring of the most recent output works with any per-frame loss (J&F, IoU), and StreamDAM shows the VOS instantiation. The missing piece is applying it to a pipeline with a text-grounding stage (detector/VLM latency at initialization and re-detection) plus a propagator.
- One cost is specific to text prompting and is not measured by any surveyed work: grounding latency (time-to-first-mask after a prompt) and the cost of re-grounding after loss of track. Under zero-order hold, every frame before the first mask scores zero.
- Streaming results are hardware-specific (1080 Ti, 2080 Ti, RTX 6000D Blackwell). A laptop-GPU streaming study would make a new data point, because the ranking of methods can flip with hardware (Li et al. note that the optimal detector changes with compute, e.g. their "infinite GPU" simulation).
- StreamDAM's finding that a naive heavy model under zero-order hold falls from 0.733 to 0.546, while lighter models (EdgeTAM) hold up, suggests that laptop-scale constraints will strongly favor efficient trackers.

### Gaps
- I found no paper that evaluates text-prompted RVOS, open-vocabulary VOS, or SAM 3-style concept tracking under a latency-charged streaming protocol. This is absence of evidence from roughly 16 searches, not proof.
- I could not confirm the exact GPU used for StreamYOLO, LongShortNet or DAMO-StreamNet runtime measurements. Only StreamYOLO's training hardware (8× 2080 Ti) was verified.
- I found no streaming instance-segmentation follow-up on Argoverse-HD beyond Li et al.'s own appendix.
- I did not verify whether ORVOSB's full paper reports latency. Only its abstract page was read.
- I found no streaming or latency study on laptop or mobile GPUs for VOS.

## Key Question 2: Has anyone done live, text-prompted, training-free texture wrapping on a tracked object? Closest works?

### Takeaway
No surveyed system does all of: live input, a text prompt choosing the object, training-free tracking, and texture wrapped onto that object at interactive rates on a laptop GPU. The landscape splits three ways:
- Offline per-video-optimized atlas methods: LNA, Text2LIVE, Hashing-NVD and CoDeF, which take minutes to hours of per-video training and give the best temporal consistency through a canonical texture.
- Streaming diffusion editors that are fast but global or instruction-driven: StreamV2V, StreamDiffusionV2, RTR-DiT, SANA-Streaming, JoyAI-Video-Edit and LiveEdit. They need large or distilled models, data-center or RTX 5090-class GPUs, and are not texture-anchored to a tracked surface.
- AR systems: ShadAR (UIST 2026) is closest in spirit. It uses verbal prompts, YOLO26 segmentation masks and LLM-generated shaders that modify object pixels at about 44 fps. However, it relies on a closed-vocabulary detector, a desktop RTX 5090 plus a Quest 3, and shader effects rather than surface-consistent texture wrapping.

### Cited Findings

**Offline, per-video-trained baselines (canonical/atlas consistency)**
- Layered Neural Atlases (SIGGRAPH Asia 2021) decomposes video into layered 2D atlases. An edit applied once to an atlas propagates consistently. Training takes about 10 hours per video and reconstruction about 7 minutes on a Quadro RTX 6000 (70 frames, 768×432, about 5 GB VRAM) — [arXiv 2109.11418](https://arxiv.org/pdf/2109.11418)
- Text2LIVE (ECCV 2022 oral) does text-driven layered editing on top of neural atlases. It trains a generator per input, and the README suggests a 32 GB V100. No per-video time was found in the README — [arXiv 2204.02491](https://www.arxiv.org/pdf/2204.02491); [README](https://huggingface.co/spaces/SupermanxKiaski/text2live/raw/main/README.md)
- Hashing-NVD (ICCV 2023) uses coordinate hashing for layered neural video decomposition. It takes about 25 s per frame at 1080p, about 40 minutes for 100 frames on a 3090 Ti, versus more than 10 hours for LNA on a 100-frame 480p video — [ICCV paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Chan_Hashing_Neural_Video_Decomposition_with_Multiplicative_Residuals_in_Space-Time_ICCV_2023_paper.pdf); [GitHub](https://github.com/vllab/hashing-nvd)
- HyperNVD (2025) restates that these methods still need more than 40 minutes of training per video. It reports about 2.8 h for 1 video on an RTX 3090 for its own hypernetwork — [arXiv 2503.17276](https://arxiv.org/html/2503.17276v1)
- CoDeF (2023) represents a video as a canonical content field plus a temporal deformation field fit per video. Image-to-image translation is applied once to the canonical image, which "obviates the need for time-intensive inference models (e.g., diffusion) across all frames" — [arXiv 2308.07926](https://arxiv.org/html/2308.07926v2)
- Timing comparison by FlowVid (CVPR 2024; 4 s, 512×512, 30 fps clip, one A100-80GB): FlowVid takes 1.5 min, CoDeF 4.6 min, Rerender-A-Video 10.8 min and TokenFlow 15.8 min. These are FlowVid's own measurements — [FlowVid CVPR paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Liang_FlowVid_Taming_Imperfect_Optical_Flows_for_Consistent_Video-to-Video_Synthesis_CVPR_2024_paper.pdf); [FlowVid supplement](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Liang_FlowVid_Taming_Imperfect_CVPR_2024_supplemental.pdf)
- Rerender-A-Video is zero-shot (training-free) text-guided video translation. It renders keyframes with diffusion and propagates them to non-keyframes using the input video for interpolation guidance. It is offline — [arXiv 2306.07954](https://arxiv.org/pdf/2306.07954); [FlowVid supplement](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Liang_FlowVid_Taming_Imperfect_CVPR_2024_supplemental.pdf)
- TokenFlow is training-free but requires a 500-step DDIM inversion per video. It is offline — [HackerNoon summary of TokenFlow implementation](https://hackernoon.com/tokenflows-implementation-details-everything-that-we-used)

**Streaming and live diffusion video editing (fast, but global, heavy, or trained)**
- StreamDiffusion processes frames independently, which causes flicker on video according to StreamV2V — [arXiv 2405.15757](https://arxiv.org/html/2405.15757v3)
- StreamV2V (ICLR 2025, training-free on top of StreamDiffusion) runs at 20 FPS at 512×512 on one A100, 15× to 158× faster than FlowVid, CoDeF, Rerender and TokenFlow. Temporal consistency comes from a "feature bank" that looks back at past-frame features. It won over 70% of user-study comparisons against StreamDiffusion — [arXiv 2405.15757](https://arxiv.org/html/2405.15757v3)
- StreamDiffusionV2 (Nov 2025) does live-stream video diffusion at 58.28 FPS (14B) and 64.52 FPS (1.3B) on 4× H100, without TensorRT or quantization — [arXiv 2511.07399](https://arxiv.org/html/2511.07399v2); [GitHub](https://github.com/tonyabracadabra/streamdiffusionv2)
- Streaming Video Diffusion (SVDiff, 2024) does online editing at 15.2 FPS at 512×512 — [arXiv 2405.19726](https://arxiv.org/pdf/2405.19726)
- RTR-DiT (arXiv Apr 2026) does streaming text- or reference-guided stylization. A bidirectional teacher is distilled into a few-step autoregressive DiT using Self-Forcing and DMD. A reference-preserving KV cache keeps long videos consistent and lets prompts switch in real time. It is global stylization and requires training — [arXiv 2604.13509](https://arxiv.org/pdf/2604.13509)
- SANA-Streaming (2026) does real-time 1280×704 streaming V2V editing at 24 FPS end-to-end on a single RTX 5090 — [arXiv 2605.30409](https://arxiv.org/pdf/2605.30409)
- JoyAI-Video-Edit (Aug 2026) is a 16B autoregressive diffusion model. A user points a webcam, types an instruction, and gets 30 FPS at 720×1248 end-to-end. Edits are instruction-based rather than explicitly mask- or track-driven — [arXiv 2608.03974](https://arxiv.org/pdf/2608.03974); [GitHub](https://github.com/jd-opensource/JoyAI-Video-Edit)
- LiveEdit (ECCV 2026) is a causal streaming editor distilled from a bidirectional model in three stages. It supports region-specific control through an "AR-oriented mask cache" and reports 12.66 FPS. The GPU is not stated on the abstract page — [arXiv 2606.26740](https://arxiv.org/abs/2606.26740)
- EditCtrl (Feb 2026) runs diffusion only on masked local tokens, so compute scales with the edit region. It supports multi-region edits with distinct prompts. The abstract page gives no FPS or GPU — [arXiv 2602.15031](https://arxiv.org/abs/2602.15031)
- Meet-In-Style (IEEE CG&A 2025) does text-driven stylization of live video at about 30 fps using a patch-based training strategy (training per style) — [Kunz et al. PDF](https://dcgi.fel.cvut.cz/~sykorad/Kunz25-CGA.pdf)
- RelightVid edits the appearance of a foreground object (relighting) with temporal consistency. It is not real-time — [arXiv 2501.16330](https://arxiv.org/pdf/2501.16330)

**AR and classic retexturing (live, non-generative)**
- ShadAR (UIST 2026, TU Darmstadt):
  - The user speaks a request (e.g. "Turn the book into dark mode"). GPT-5.2 generates an HLSL shader, and a YOLO26 segmentation model on a desktop RTX 5090 segments objects in Quest 3 passthrough video, streamed every frame.
  - Masks are rasterized into a mask atlas on the headset, and the shader modifies only the passthrough pixels inside the mask. Shaders ran at 44.1 and 45.5 FPS.
  - End-to-end latency is dominated by LLM code generation (about 73–81% of total). Test prompts were restricted to YOLO's detectable classes.
  - Sources: [arXiv 2610.19998](https://arxiv.org/pdf/2610.19998)
- Classic single-view retexturing renders a new texture onto a moving, deforming surface (e.g. a shirt) in real time while preserving shading, without 3D reconstruction — [ResearchGate: Retexturing Single Views Using Texture and Shading](https://www.researchgate.net/publication/221304245_Retexturing_Single_Views_Using_Texture_and_Shading)
- Real-time semantic clothing segmentation targets retexturing athletes' shirts in broadcasts, using hue-based garment and print segmentation — [Springer](https://link.springer.com/chapter/10.1007/978-3-642-33179-4_27)
- Live texturing of AR characters from colored drawings maps a 2D drawing's texture onto a 3D character in real time on a tablet — [ResearchGate](https://www.researchgate.net/publication/281512361_Live_Texturing_of_Augmented_Reality_Characters_from_Colored_Drawings)
- LIME estimates material parameters live from a single image or video for transfer to virtual objects — [arXiv 1801.01075](https://arxiv.org/pdf/1801.01075)

### Inferences
Comparison of the four families on the dimensions the project cares about:

| Family | Online? | Per-video training? | Speed / hardware | Temporal-consistency mechanism | Object-localized via text? |
|---|---|---|---|---|---|
| LNA / Text2LIVE / Hashing-NVD / CoDeF | Offline | Yes (40 min to 10+ h) | Quadro RTX 6000 / 3090 Ti / V100 | Canonical atlas or deformation field | Text2LIVE text-targets layers; requires the atlas |
| Rerender / TokenFlow / FlowVid | Offline | No (training-free) but inversion or keyframes | 1.5–15.8 min per 4 s clip on A100 | Keyframe propagation / token correspondence / flow | Global edit |
| StreamV2V / StreamDiffusionV2 / SVDiff / RTR-DiT / SANA-Streaming / JoyAI / LiveEdit | Online | StreamV2V training-free; others distilled or trained | 12–65 FPS on A100 / 4× H100 / RTX 5090 | Feature bank, KV cache, causal AR diffusion | Mostly global; LiveEdit and EditCtrl support masks |
| ShadAR / classic retexturing | Online | No | 44 FPS on RTX 5090 + Quest 3 | Per-frame masks; no surface anchoring | Verbal prompt but closed-vocabulary YOLO |

- Gap statement: the combination of (1) open-vocabulary text grounding (e.g. SAM 3 or Grounding-DINO plus a SAM2-family tracker), (2) training-free per-frame mask propagation, (3) a cheap geometric or texture-coordinate mapping (optical flow, homography, or depth/normal-guided UV) that wraps a fixed texture onto the tracked surface instead of regenerating it with diffusion, and (4) evaluation under a streaming, zero-order-hold protocol on a laptop GPU, does not appear in any surveyed work.
- The closest neighbors on each axis:
  - ShadAR: live, prompted, mask-based pixel modification.
  - CoDeF and LNA: canonical-texture consistency, offline.
  - StreamV2V: training-free and streaming, but global and on an A100.
  - LiveEdit and EditCtrl: masked or region diffusion editing, but trained and heavy.
- The streaming diffusion editors all report throughput on A100, H100 or RTX 5090 hardware. None reports zero-order-hold streaming accuracy, so "real-time" claims in editing are throughput claims, not latency-charged quality.
- A non-generative texture-warping approach (atlas-like canonical texture, warped per frame from the tracked mask plus flow) could plausibly reach laptop real-time where diffusion cannot. This is an inference, not a measured result.

### Gaps
- I found no source for StableVideo's (ICCV 2023) runtime or training cost. It is an atlas-plus-diffusion method, but I did not retrieve its paper in this session.
- I did not verify RTR-DiT's FPS or GPU (the extracted PDF text was incomplete), EditCtrl's FPS or GPU, or LiveEdit's GPU.
- I found no specific depth-guided AR texture-mapping papers (ISMAR) or mobile AR object-retexturing systems from 2023–2026. The searches surfaced only older classic retexturing work and ShadAR.
- I found no editing or retexturing system benchmarked on a laptop GPU.
- I found no paper combining text-prompted segmentation, tracking and texture overlay with a quantitative temporal-consistency metric (e.g. warping error) under live conditions. This is absence of evidence.
