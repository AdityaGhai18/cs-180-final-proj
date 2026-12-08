# Diffusion-Based Video Editing for Consistent Object Retexturing (Offline and Real-Time), with Emphasis on Newly Visible Surfaces

Scope note: covers monocular-video diffusion editors (offline) and streaming or real-time video-to-video diffusion systems, as of Dec 2026. Facts marked "(abstract-level)" come from the paper's arXiv abstract or listing and were not re-checked against the full text in this pass. Real-time claims always give the hardware.

## Q1. Offline diffusion video editors: can they lock a specific texture (stripes, a logo) to a rotating surface, and how do they fill newly visible sides?

### Takeaway
No surveyed offline editor builds an explicit surface (UV or 3D) model of the object. Each one keeps texture consistent only through attention or feature correspondences to the source video, a keyframe, or the first frame. On surfaces that appear later, all of them fall back to what the diffusion model has learned (stochastic generation), so a specific pattern such as a logo is not guaranteed to continue correctly around a rotating object. The closest fit to "retexture an object from a texture image" is Refaçade (CVPR 2026), which is built on VACE/Wan2.1. Even Refaçade copies texture *statistics* from shuffled patches rather than a layout locked to the surface. The only work found that targets newly revealed content directly is "Beyond the Visible" (arXiv 2512.13392), and it handles the problem by having the user edit the final frame.

### Cited Findings

**First-generation (SD-1.5-era) zero-shot / one-shot editors, 2023–2024**
- Tune-A-Video (ICCV 2023): fine-tunes a text-to-image model on one video using spatio-temporal attention; a one-shot tuning approach (abstract-level). — [arXiv 2212.11565](https://arxiv.org/abs/2212.11565)
- FateZero (ICCV 2023): zero-shot editing that fuses the attention maps saved during DDIM inversion of the source video (abstract-level). — [arXiv 2303.09535](https://arxiv.org/abs/2303.09535)
- Pix2Video (ICCV 2023): training-free method that injects self-attention features from an anchor frame or the previous frame into each frame's edit (abstract-level). — [arXiv 2303.12688](https://arxiv.org/abs/2303.12688)
- Rerender-A-Video (SIGGRAPH Asia 2023, Yang/Zhou/Liu/Loy): two stages. (1) Keyframes are translated by an adapted diffusion model with "hierarchical cross-frame constraints" that keep shapes, textures and colours coherent. (2) The keyframes are propagated to all other frames by "temporal-aware patch matching and frame blending". Zero-shot, works with LoRA and ControlNet. The abstract does not discuss occlusion or new regions. — [arXiv 2306.07954](https://arxiv.org/abs/2306.07954)
- TokenFlow (ICLR 2024): alternates editing keyframes jointly with propagating the edited diffusion features to every frame through correspondences between the source video's features. It enforces consistency in diffusion-feature space and keeps the source layout and motion. It does not specifically target disoccluded regions. — [arXiv 2307.10373](https://arxiv.org/pdf/2307.10373); characterisation also from [search summary of TokenFlow PDF](https://arxiv.org/pdf/2307.10373)
- FLATTEN (ICLR 2024): adds optical-flow-guided attention to the diffusion U-Net, so patches on the same flow path attend to each other (abstract-level). — [arXiv 2310.05922](https://arxiv.org/abs/2310.05922)
- Ground-A-Video (ICLR 2024): training-free editing of several attributes at once, using grounding (boxes) and cross-frame gated attention (abstract-level). — [arXiv 2310.01107](https://arxiv.org/abs/2310.01107)
- VideoSwap (CVPR 2024): swaps the subject using semantic point correspondences. It "requires additional parameter tuning and video feature extraction (e.g. tracking, point correspondence, etc) to ensure appearance and temporal consistency" (as AnyV2V describes it). — [AnyV2V arXiv 2403.14468](https://arxiv.org/html/2403.14468v4)

**First-frame-propagation editors (image-to-video backbones), 2024–2026**
- AnyV2V (TMLR 2024): tuning-free. Edit the first frame with any image editor, then propagate the edit with an image-to-video model using DDIM inversion plus injection of spatial, attention and temporal features. — [arXiv 2403.14468](https://arxiv.org/html/2403.14468v4)
- I2VEdit (SIGGRAPH Asia 2024): first-frame-guided. Learns coarse motion with a per-clip LoRA and refines appearance with attention-difference masks. — [arXiv 2405.16537](https://arxiv.org/abs/2405.16537)
- VideoShop (ECCV 2024): training-free. Propagates an edited first frame with Stable Video Diffusion using noise extrapolation and latent normalisation (abstract-level). — [arXiv 2403.14617](https://arxiv.org/abs/2403.14617)
- LoRA-Edit (2025): makes first-frame propagation controllable with mask-aware LoRA fine-tuning. It states that first-frame-guided solutions provide "limited control of remaining frames" and that first-frame edits "may diffuse into unedited regions". — [arXiv 2506.10082](https://arxiv.org/html/2506.10082v2)
- FFP-300K (2026): a dataset for scaling first-frame propagation in video editing. — [arXiv 2601.01720](https://arxiv.org/html/2601.01720)
- Generative Video Propagation (CVPR 2025): propagates edits between frames, but is not centred on newly revealed content. — [CVF](https://openaccess.thecvf.com/content/CVPR2025/papers/Liu_Generative_Video_Propagation_CVPR_2025_paper.pdf)

**DiT / Wan-era unified, instruction and reference editors, 2025–2026**
- VACE (ICCV 2025, Alibaba Tongyi): all-in-one model on Wan2.1. Supports reference-to-video (R2V), video-to-video (V2V) and masked video-to-video (MV2V) editing, which can be composed. Adds "context tokens" to the Wan DiT. Checkpoints: Wan2.1-VACE-1.3B and 14B, plus an LTX-Video version. Code: github.com/ali-vilab/VACE. — [arXiv 2503.07598](https://arxiv.org/html/2503.07598v2); [GitHub](https://github.com/ali-vilab/VACE); [ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Jiang_VACE_All-in-One_Video_Creation_and_Editing_ICCV_2025_paper.pdf)
- **Refaçade (CVPR 2026; arXiv 2512.04534)**, the closest match to "retexture object X with texture image Y":
  - Task: "Object Retexture", which transfers a reference image's surface texture onto a target object in an image or video while keeping its shape and the background.
  - Base: Wan2.1-VACE-1.3B. A DMD2-distilled "Texture Remover" (also Wan2.1, 3 steps instead of 50) turns the source into untextured, geometry-only frames. It is trained on 576K paired renders of textured and grey-material meshes from 72K 3D meshes.
  - Inputs: source video, **object mask**, background video, and a reference texture that goes through a "jigsaw permutation". Foreground patches are cut, shuffled and flipped so the model copies texture rather than shape.
  - New-face handling: the paper says the jigsaw step helps when reference and source differ in "shape, size, or pose". It gives no explicit mechanism for hidden or unseen surfaces; texture on revealed sides comes from the generator. Its limitations section (H.1) was not readable in the fetch.
  - Speed: on one RTX 4090, about 6.5 s per 480×832 image (~12 GB) and about 150 s for an 81-frame video (~20 GB VRAM). Training used 96 A800 GPUs for ~120 h.
  - Baselines it beats on video: COCOCO, VACE, VideoPainter, AnyV2V, Ditto, FLATTEN, TokenFlow, ICVE, InsV2V, InsVIE, Lucy-Edit, Señorita. Video PSNR on the background is 36.48 vs VideoPainter's 32.89. Motion consistency is measured with EWarp.
  - Code: github.com/fishZe233/Refacade. — [arXiv HTML](https://arxiv.org/html/2512.04534); [CVPR 2026 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Huang_Refacade_Editing_Object_with_Given_Reference_Texture_CVPR_2026_paper.pdf)
- VINO (KAIST, arXiv 2506.12520): training-free editing of video objects guided by both text and a reference image. Uses a noise-map strategy and dilated dual masking to make appearance transfer smoother. — [arXiv 2506.12520](https://arxiv.org/html/2506.12520v2)
- RefVIE (arXiv 2603.02175): a dataset of ~477K quadruplets for editing with an instruction plus a reference image. It notes that few reference-guided editing works exist and most use proprietary data. It uses "hybrid latent injection" to keep the source structure while adding fine texture from the reference. — [arXiv 2603.02175](https://arxiv.org/html/2603.02175v1)
- Señorita-2M (2025): a dataset of ~2M video editing pairs with a family of instruction editors (abstract-level). Refaçade uses it as a baseline. — [arXiv 2502.06734](https://arxiv.org/abs/2502.06734); [Refaçade](https://arxiv.org/html/2512.04534)
- Lucy Edit Dev (Decart, released 2025-09-18): open-weight instruction video editor with ~5B parameters, built on Wan2.2-5B (keeps its VAE and DiT). Handles clothing changes, character swaps and object insertion from text, with no mask needed. Lucy Edit 1.1 Dev adds diffusers, ComfyUI and LoRA support. The license reportedly allows non-commercial use only (stated by a third party, not checked against Decart). Hosted versions work best on clips of about 81 frames. — [HF model card](https://huggingface.co/decart-ai/Lucy-Edit-Dev); [Lucy Edit 1.1 Dev mirror](https://hf-mirror.492719920.workers.dev/decart-ai/Lucy-Edit-1.1-Dev); [Wiro (license)](https://wiro.ai/models/decart-ai/lucy-edit-dev); [RunComfy](https://www.runcomfy.com/playground/decart/lucy-edit/fast)
- Runway Aleph / Aleph 2.0 (commercial, closed): Aleph 2.0 and Edit Studio launched May 21, 2026. It propagates one edited frame through the rest of the video and leaves untouched elements alone. Handles up to 30 s and multi-cut footage. Available only through paid Runway plans and the web app. No technical paper. — [Runway news](https://runwayml.com/news/introducing-aleph-2-and-edit-studio); [Aleph 2 product page](https://runwayml.com/product/aleph-2)
- Kling O1 (Kuaishou): only third-party listings describe it as a "full video rewrite" editor (e.g. Picsart). I found no primary technical source. — [Picsart](https://picsart.com/ai-models/runway-aleph-2-0/)

**Work that targets newly revealed or disoccluded content directly**
- "Beyond the Visible: Disocclusion-Aware Editing via Proxy Dynamic Graphs" (arXiv 2512.13392): argues that existing pipelines "entangle motion specification with appearance synthesis, leaving regions revealed under disocclusions to chance."
  - In the DaS (Diffusion-as-Shader) backbone, the object's motion "inevitably reveals disoccluded regions, which DaS inpaints based on its diffusion priors", and "users have no explicit control on it". Puppet-Master "relies on stochastic synthesis for newly revealed content".
  - Running generation forward versus backward reveals *different* plausible content. Text prompts for revealed content give objects that are "visually similar but not identical".
  - Their fix: build a part graph with SAM2 and MoGe, then let the user edit the revealed regions on the final frame. Those features are composited into the first 35 of 50 denoising steps without any training. Outputs converge only "near" the target.
  - Speed: ~3 min for a 49-frame 720×480 clip on one H100 NVL. Code is promised on acceptance. — [arXiv 2512.13392v2](https://arxiv.org/html/2512.13392v2)
- ORVE (arXiv 2605.23192, 2026): names "the absence of reliable visual anchors" under occlusion as a fundamental bottleneck in video editing. It picks an anchor keyframe and propagates it with bidirectional tracking to build masks for a diffusion editor. — [arXiv 2605.23192](https://arxiv.org/pdf/2605.23192)
- Synchronized multi-frame diffusion for stylisation (arXiv 2311.14343): another approach to temporally consistent, detailed video stylisation. — [arXiv 2311.14343](https://arxiv.org/pdf/2311.14343)

### Inferences
- Three families keep texture consistent in different ways:
  - Source-feature correspondence (TokenFlow, FLATTEN, Rerender's patch matching, FateZero) can only carry texture through what the source video shows.
  - First-frame propagation (AnyV2V, I2VEdit, VideoShop, Aleph) anchors on one edited frame.
  - Reference conditioning (VACE R2V, Refaçade, VINO, RefVIE) draws on a texture image.

  Under all three, the back side of an object that rotates into view has no anchor and is generated by the model's prior.
- For a striped or logo texture, the prior is likely to continue a periodic pattern plausibly, for example stripes that keep going. A logo is likely to be omitted, duplicated or distorted on revealed faces. This is inferred from the "visually similar but not identical" finding and from Refaçade deliberately shuffling the reference layout. No surveyed paper reports quantitative logo or pattern persistence under rotation.
- Refaçade's design (untextured geometry video + mask + jigsaw reference) is the closest published analogue to a "tracked mask + texture image → retextured object" pipeline. At ~150 s per 81 frames on an RTX 4090, it is far from real time.
- First-frame-propagation methods are a poor fit for objects that rotate to show new faces. The first frame shows only one side, and LoRA-Edit notes limited control over later frames.

### Gaps
- No surveyed paper gives a metric for "texture locked to surface under rotation" (for example, keypoint-tracked texture drift on revealed faces). The benchmarks use CLIP, DINO, warp error and PSNR.
- I could not read Refaçade's limitations section (H.1, truncated). It is unverified whether it reports failures on revealed sides.
- The TokenFlow PDF was too large to fetch, so its exact limitations quote was not retrieved. Its well-known limitation (it cannot make structural or shape edits) is not re-verified here.
- Kling O1 and Runway Aleph have no technical papers; their behaviour on new faces is undocumented.
- The FateZero, Tune-A-Video, Pix2Video, FLATTEN, Ground-A-Video, VideoShop and Señorita details are abstract-level and were not re-fetched in this pass.
- ObjCtrl and other named "material transfer in video" works were not specifically found in this pass.

## Q2. Real-time and streaming video-to-video diffusion: fps, resolution, hardware, consistency, mask constraints

### Takeaway
Real-time video-to-video diffusion is achievable on one consumer NVIDIA GPU only with small image-diffusion backbones:
- StreamDiffusion: up to ~91–94 fps img2img on an RTX 4090 with SD-Turbo at 1 step.
- Live2Diff: ~16 fps at 512² on an RTX 4090 with TensorRT.
- The Ootani 2026 pipeline: ~30 fps on a 3090 Ti, 55 fps on a 4090, 74 fps on a 5090.

These systems have weak long-range consistency: textures flicker and drift. Video-DiT streaming systems (Self-Forcing, StreamDiT, StreamDiffusionV2, MirageLSD) are more temporally coherent, but every headline number is on H100s, and StreamDiffusionV2 uses 4×H100. None of the streaming systems documents native mask-constrained editing. On Apple silicon the only real-time figure found is 22.7 fps for image-to-image (not video) on an M3 Ultra.

### Cited Findings

**Image-diffusion-based streaming (per-frame plus temporal tricks)**
- **StreamDiffusion** (arXiv 2312.12491; ICCV 2025):
  - Peak 91.07 fps img2img on one RTX 4090, 59.56× faster than Diffusers AutoPipeline.
  - The README benchmark (RTX 4090, i9-13900K) lists SD-Turbo at 1 step ≈ 93.9 fps img2img and LCM-LoRA + KohakuV2 at 4 steps ≈ 37.1 fps.
  - Techniques: stream batch, input-output queue, stochastic similarity filter, pre-computation, TensorRT.
  - Code: cumulo-autumn/StreamDiffusion, with a webcam demo.
  - This is per-frame img2img with no temporal model. — [arXiv 2312.12491](https://arxiv.org/html/2312.12491v2); [ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Kodaira_StreamDiffusion_A_Pipeline-level_Solution_for_Real-Time_Interactive_Generation_ICCV_2025_paper.pdf)
- **StreamV2V** ("Looking Backward: Streaming Video-to-Video Translation with Feature Banks", arXiv 2405.15757; ICLR 2025 slides exist):
  - Training-free add-on to image diffusion models that keeps a feature bank of past frames.
  - 20 fps on one A100. The README claims real time on one RTX 4090 but gives no number.
  - Code: github.com/Jeff-LiangF/streamv2v. — [arXiv](https://arxiv.org/html/2405.15757v3); [project](https://jeff-liangf.github.io/projects/streamv2v); [GitHub](https://github.com/Jeff-LiangF/streamv2v); [ICLR slides](https://iclr.cc/media/iclr-2025/Slides/32105.pdf)
- **Live2Diff** (arXiv 2407.08701):
  - A video diffusion model fine-tuned with uni-directional temporal attention for live streams.
  - 16 fps at 512×512 on an RTX 4090 with batch denoising. The model card lists 16.43 fps with TensorRT and 6.91 fps without, at 2 denoising steps. — [project](https://live2diff.github.io); [HF card](https://huggingface.co/Leoxing/Live2Diff)
- **"Inverting the Streaming-Diffusion Bottleneck"** (Ootani, arXiv 2606.05981, preprint, v2 July 2026):
  - A 0.39B distilled edit U-Net (DreamLite-mobile) conditioned by a Qwen3-VL text encoder (2.13B), using a warped previous frame as an extra input.
  - Speed at 512×512: ~27–30 fps on an RTX 3090 Ti, 54.9 fps on an RTX 4090, 74.1 fps on an RTX 5090. p50 latency is 0.5–1.0 s because of batching, so it targets throughput rather than interactivity.
  - Head-to-head on a 3090 Ti: 29.7 fps vs StreamV2V's 4.4 fps. However, StreamV2V has lower warp error (14.0 vs 19.8), i.e. it is smoother.
  - Its own re-run of StreamDiffusion: 9.3 fps on the 3090 Ti without TensorRT, and 3.6–9.9 fps on a 4090 with TensorRT for Kohaku + LCM-LoRA. These are far below the paper's 91 fps peak, which used SD-Turbo at 1 step.
  - No mask or region-constrained editing. — [arXiv 2606.05981](https://arxiv.org/html/2606.05981)

**Causal / autoregressive video-DiT streaming**
- **Self-Forcing** (Huang et al., Adobe and UT Austin; NeurIPS 2025): trains an autoregressive video diffusion model on its own rollouts with a KV cache. Uses few-step distillation and a rolling KV cache. 17 fps with sub-second latency on **one H100**. It is primarily text-to-video. — [arXiv 2506.08009](https://arxiv.org/html/2506.08009v2); [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f4823f831af67a3ef15e41a85434422a-Abstract-Conference.html)
- **StreamDiT** (Kodaira et al.; CVPR 2026):
  - 4B adaLN DiT trained with flow matching over a moving frame buffer.
  - 16 fps at 512p on **one H100**, distilled to 8 steps with chunk size 2. One step takes 482 ms per 2 latent frames, which gives 8 video frames.
  - Demonstrates 5-minute-plus streams, interactive prompting and video-to-video editing. — [arXiv 2507.03745](https://arxiv.org/html/2507.03745v3); [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Kodaira_StreamDiT_Real-Time_Streaming_Text-to-Video_Generation_CVPR_2026_paper.html)
- **StreamDiffusionV2** (Berkeley/MIT/Stanford/UT Austin et al.; MLSys 2026 Best Research Paper):
  - Causal Wan2.1 DiT (1.3B and 14B) built on CausVid, with a rolling KV cache inspired by Self-Forcing.
  - Without TensorRT or quantization: first frame in under 0.5 s, then 58.28 fps (14B) and 64.52 fps (1.3B) on **four H100s**, using pipeline parallelism across denoising steps and layers. Another listing gives 31.62 / 61.57 fps.
  - Supports 1–4 denoising steps. Examples use 480×832 and 2 steps.
  - Apache-2.0, pip-installable, Linux + NVIDIA only. Initial Blackwell support added 2026-05.
  - The README gives no consumer-GPU fps and no mask or inpainting support. — [arXiv 2511.07399](https://arxiv.org/html/2511.07399v1); [GitHub](https://github.com/chenfengxu714/StreamDiffusionV2); [MLSys 2026 PDF](https://proceedings.mlsys.org/paper_files/paper/2026/file/698cfaf72a208aef2e78bcac55b74328-Paper-Conference.pdf)

**Commercial live systems**
- **MirageLSD** (Decart, 2025):
  - Billed as the first "Live-Stream Diffusion" model: transforms live video from a text prompt with infinite length.
  - Claims 24 fps and under 40 ms latency, and "16× improvement in responsiveness" over prior autoregressive models. All figures are vendor-reported.
  - Tuned for **NVIDIA Hopper** GPUs with architecture-aware pruning. Served from the cloud, not run locally.
  - A later Decart API page says responses are "under 100 ms" and advertises "Lucy 2.0" realtime editing.
  - I found no independent latency measurement. — [Decart publication](https://decart.ai/publications/mirage); [Decart MirageLSD / Lucy 2.0 page](https://decart.ai/mirage-lsd); [The Decoder](https://the-decoder.com/decart-launches-miragelsd-an-ai-model-that-transforms-live-video-feeds-in-real-time); [eWeek](https://www.eweek.com/news/decart-mirage-ai-live-video-rea-time-changes/)

**Apple silicon**
- An M3 Ultra paper (Ochiai, 2026) reports 22.7 fps for live-camera img2img with SDXS-512 converted to CoreML. It notes that acceleration work has mostly targeted CUDA. — [alphaXiv 2605.16259](https://www.alphaxiv.org/abs/2605.16259)
- StreamDiffusion-Mac is a community fork supporting M1–M4 with a webcam demo, but it publishes no fps. mlx-video runs Wan2.1/2.2 and LTX-2 on MLX, but offline only, with no fps reported. — [GitHub StreamDiffusion-Mac](https://github.com/patrickhartono/StreamDiffusion-Mac); [mlx-video mirror](https://git.ddq.nl/n0p/mlx-video/src/commit/93da550f6530ebb4f8b5ce9fbb6328717a3345ec)

### Inferences
- **Consumer GPU, real time, small backbones only.** On one RTX 4090/5090, only SD-1.5/SD-Turbo-class backbones reach ≥15 fps: StreamDiffusion, Live2Diff, StreamV2V, and the Ootani pipeline. These have weak temporal memory (feature banks, warped previous frames), so a retextured surface will shimmer, and newly visible faces will be regenerated each frame with no persistence.
- **H100-class only for video DiTs.** Self-Forcing, StreamDiT, StreamDiffusionV2 and MirageLSD have better temporal coherence because of KV-cached causal attention, but none has a published real-time number on a consumer GPU or a laptop.
- **Laptop / Apple silicon.** Real-time video diffusion on these is not established. The best evidence is 22.7 fps img2img on an M3 Ultra desktop.
- **Inconsistent headline numbers.** StreamDiffusion's 91 fps peak and independent re-runs (3.6–9.9 fps for a 4-step LCM setup) differ by an order of magnitude. Results depend heavily on step count, model and TensorRT, so any project claim should name the exact setup.

### Gaps
- No StreamDiffusionV2, Self-Forcing or StreamDiT fps on an RTX 4090/5090 was found. The repos and papers report H100 numbers only.
- MirageLSD and Lucy 2.0 resolution, model size and consistency metrics are not published. All figures are vendor claims.
- I found no streaming system with a documented mask/region-conditioning input (inpainting-only edits). StreamDiffusion forks may support ControlNet or inpainting, but this was not verified.

## Q3. Work combining a tracked mask with diffusion inpainting for live or online retexturing

### Takeaway
I found no published system that combines a live tracker (e.g. SAM2) with streaming diffusion inpainting to retexture an object in real time. The pieces exist separately:
- Offline mask-conditioned editors: VACE MV2V, Refaçade, VINO, InVi.
- Disocclusion-aware offline pipelines that use SAM2 masks: Beyond the Visible, ORVE.
- Real-time non-diffusion video inpainting proofs of concept.

Practitioners report that diffusion was impractical for real-time inpainting.

### Cited Findings
- VACE supports masked video-to-video editing (MV2V). For example, its README runs MV2V inpainting with a bbox as the mask command. Refaçade builds on it, using an object mask plus a reference texture. — [VACE GitHub](https://github.com/ali-vilab/VACE); [Refaçade](https://arxiv.org/html/2512.04534)
- InVi: object insertion in videos with off-the-shelf diffusion models. Masks come from grounding detection plus SAM, followed by dilation and LaMa blending. It notes that inpainting is limited to a small region of interest at high resolution. Offline. — [arXiv 2407.10958](https://arxiv.org/pdf/2407.10958)
- Real_Time_Video_Inpainting_PoC: SiamMask tracking, HQ-SAM mask refinement, then a Deep Video Inpainting model (not diffusion). The author notes video inpainting "rarely achieves real time". — [GitHub](https://github.com/kaikaic1998/Real_Time_Video_Inpainting_PoC)
- Software Mansion blog: real-time use needs at least ~20 fps, and they concluded diffusion models were impractical for real-time video inpainting in their setting. — [blog](https://blog.swmansion.com/pushing-the-boundaries-with-real-time-video-inpainting-35cd82c624fb)
- Online memory-based transformer video inpainting adapted for real-time operation (non-diffusion). — [arXiv 2403.16161](https://arxiv.org/pdf/2403.16161)
- A student motion-aware editing project used SAM2 per-frame masks for diffusion replacement and observed temporal drift in later frames. It notes that SAM2 gives higher IoU than YOLOv8-seg on deformable objects but is slower. — [project page](https://narekmeliqsetyan.github.io/motion-aware-video-editing/method)
- Beyond the Visible uses SAM2 plus MoGe for part masks and a disocclusion mask, but runs offline (~3 min per clip on an H100). ORVE uses bidirectional tracking to build masks for a diffusion editor. — [arXiv 2512.13392](https://arxiv.org/html/2512.13392v2); [arXiv 2605.23192](https://arxiv.org/pdf/2605.23192)
- ROSE (object removal with side effects) is an offline diffusion-transformer removal model. — [arXiv 2508.18633](https://arxiv.org/html/2508.18633v1)

### Inferences
- A practical live pipeline would combine a tracked mask (SAM2 or similar) with a per-frame or streaming diffusion inpainter: StreamDiffusion-class img2img or inpaint, or a StreamV2V feature bank restricted to the mask. On a consumer GPU this could plausibly reach 15–30 fps at 512², but texture on newly visible faces would be re-hallucinated every frame and would flicker. The consistency evidence from Q1 and Q2 indicates no streaming method gives surface-locked texture.
- For surface-locked stripes or logos under rotation, a non-diffusion approach (geometry/UV or flow-based texture warping) for the visible regions, with diffusion used only to fill disoccluded faces, would be more reliable. Beyond the Visible's "edit the reveal explicitly" strategy points the same way. This is an inference; no surveyed paper implements this in real time.

### Gaps
- No peer-reviewed real-time "tracked mask + streaming diffusion inpainting" system was found. The USPTO result on "object in-painting in a video stream" was not examined.
- No fps measurements exist for SAM2 combined with StreamDiffusion inpainting on any hardware.

## Summary table (for the report writer)

| Method | Year / venue | Input | New-face handling | Real-time? | fps / hardware | Code |
|---|---|---|---|---|---|---|
| Tune-A-Video | 2023 ICCV | video + text, per-video tuning | prior only | no | n/a | yes |
| FateZero | 2023 ICCV | video + text, inversion attention | prior only | no | n/a | yes |
| Pix2Video | 2023 ICCV | video + text | anchor-frame attention; prior | no | n/a | yes |
| Rerender-A-Video | 2023 SIGGRAPH Asia | video + text (+ControlNet/LoRA) | keyframes + patch propagation; not addressed | no | n/a | yes |
| TokenFlow | 2024 ICLR | video + text | source-feature correspondence; structure fixed | no | n/a | yes |
| FLATTEN | 2024 ICLR | video + text | flow-guided attention | no | n/a | yes |
| Ground-A-Video | 2024 ICLR | video + text + grounding | prior | no | n/a | yes |
| VideoSwap | 2024 CVPR | video + subject + points | point correspondence + tuning | no | n/a | yes |
| AnyV2V / I2VEdit / VideoShop | 2024 TMLR / SIGGRAPH Asia / ECCV | edited first frame + video | I2V prior from first frame only | no | n/a | yes |
| VACE | 2025 ICCV | text / ref image / mask / video (Wan2.1) | prior, ref-conditioned | no | n/a | yes |
| Lucy Edit Dev | 2025 (Decart) | video + text instruction (Wan2.2-5B) | prior | no (hosted Pro faster) | n/a | open weights, non-commercial (reported) |
| Refaçade | 2026 CVPR | video + mask + texture image (VACE-1.3B) | jigsaw-shuffled texture stats; prior | no | ~150 s / 81 frames, RTX 4090, ~20 GB | yes |
| Beyond the Visible | 2025 arXiv | image + part graph (SAM2/MoGe) + edited last frame | **explicit user edit of revealed region** | no | ~3 min / 49 frames, H100 NVL | promised |
| Runway Aleph 2.0 | 2026 (commercial) | video + edited frame/text | undocumented | no | cloud | closed |
| StreamDiffusion | 2023 arXiv / 2025 ICCV | live frames + text (img2img) | per-frame, none | yes | up to 91–94 fps, RTX 4090, SD-Turbo 1-step | yes |
| StreamV2V | 2024 arXiv / ICLR 2025 | live video + text | feature bank | yes | 20 fps A100; 4.4 fps 3090 Ti (third-party) | yes |
| Live2Diff | 2024 arXiv | live video + text | uni-directional temporal attention | yes | 16 fps 512², RTX 4090 + TensorRT | yes |
| Ootani pipeline | 2026 arXiv | live video + instruction | warped previous frame | yes (throughput) | 30 / 55 / 74 fps on 3090 Ti / 4090 / 5090, 512² | unverified |
| Self-Forcing | 2025 NeurIPS | text (AR T2V) | KV cache | yes | 17 fps, 1×H100 | yes |
| StreamDiT | 2026 CVPR | text / video | moving buffer | yes | 16 fps 512p, 1×H100 | unverified |
| StreamDiffusionV2 | 2026 MLSys | live video + text (causal Wan2.1) | rolling KV cache | yes | 58–65 fps, 4×H100 | yes, Apache-2.0 |
| MirageLSD / Lucy 2.0 | 2025–26 (Decart) | live video + text | undocumented | yes | 24 fps, <40 ms claimed, Hopper (cloud) | closed |
