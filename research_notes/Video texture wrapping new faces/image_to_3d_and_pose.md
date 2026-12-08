# Single-image full-3D object completion + model-free 6D pose tracking, as a route to texturing the unseen sides of an object in live video

Scope note: these notes come from about 17 search and fetch calls made on 2026-12-07. Each claim has a source. Things I remember from training but could not check in this session are listed under **Gaps** and marked "unverified." Speeds are labeled with the hardware they were measured on. Almost all of them come from datacenter GPUs (A100, A800, H100) or desktop GPUs (RTX 3090, RTX 5000), not laptops.

---

## 1. Image-to-3D models that predict a complete mesh, including the back side, from one image

### Takeaway
SAM 3D Objects (Meta, Nov 2025) best fits "register to video." It takes image + mask (+ optional pointmap) and predicts shape, texture, **and layout (R, t, s) in camera coordinates**. Its drawback is speed: about 31 s per object on an A800 (about 11.6 s with Fast-SAM3D). The quick feed-forward options are TripoSR, SF3D, and SPAR3D, at about 0.5–0.7 s on datacenter GPUs. SF3D and SPAR3D have **experimental Apple-silicon MPS support** and produce UV-unwrapped textured GLBs, but their outputs sit in a canonical/normalized frame with no camera pose. TRELLIS.2 and Hunyuan3D 2.1 give the best asset quality, but they need CUDA with 24 GB or more of VRAM and are not real-time.

### Cited Findings

**SAM 3D Objects (Meta, released 2025-11-19; paper "SAM 3D: 3Dfy Anything in Images", arXiv 2511.16624)**
- Inputs are an RGB image plus a binary object mask. Optionally it can be conditioned on a coarse scene point map from a sensor (e.g. iPhone LiDAR) or from monocular depth estimation — [arXiv HTML](https://arxiv.org/html/2511.16624)
- It predicts rotation (6D), translation, and scale **in camera coordinates**. The text I read does not say clearly whether scale is metric — [arXiv HTML](https://arxiv.org/html/2511.16624)
- It predicts full 3D shape, occluded parts included. The decoder can output a mesh or 3D Gaussian splats — [arXiv HTML](https://arxiv.org/html/2511.16624)
- Human preference: at least a 5:1 win rate on real-world objects and scenes; 5:1 on shape for real images and 6:1 on scenes vs prior SOTA. Qualitative baselines: TRELLIS, Hunyuan3D-2.1, Direct3D-S2, Hi3DGen — [arXiv abs](https://arxiv.org/abs/2511.16624), [arXiv HTML](https://arxiv.org/html/2511.16624)
- SA-3DAO shape: F1@0.01 = 0.2344 vs 0.1629 (Hi3DGen); vIoU 0.2311 vs 0.1531; Chamfer 0.0400 vs 0.0844 (TripoSG). Layout: 3D IoU 0.4254 vs 0.2937; ADD-S@0.1 0.7232 vs 0.5396 — [arXiv HTML](https://arxiv.org/html/2511.16624). These are **low absolute F1 numbers on real images**. The invented geometry is plausible but not accurate.
- Distillation from 25 to 4 steps gives "sub-second shape and layout from the Geometry model." The hardware is not stated in the text I read — [arXiv HTML](https://arxiv.org/html/2511.16624)
- Undistilled latency on **one NVIDIA A800**: SS generator 4.09 s, SLaT generator 9.72 s, mesh decoder 13.82 s, other 3.37 s, for **about 31.0 s per object**. Fast-SAM3D (arXiv 2602.05293, training-free caching) cuts this to **11.6 s (2.67×)**. A full scene takes 462 s → 230 s — [Fast-SAM3D](https://arxiv.org/html/2602.05293v1)
- In a third-party benchmark on a desktop RTX 5000 at 512×512 input, generation took about 9–12 s — [Cross-platform benchmark arXiv 2608.26383](https://arxiv.org/pdf/2608.26383) (from a search snippet; I did not open the paper)
- License: "SAM License" covers checkpoints and code. The example exports Gaussian splat PLY. Encoder weights were added 2026-06-01. The repo gives no Mac/CPU notes — [GitHub facebookresearch/sam-3d-objects](https://github.com/facebookresearch/sam-3d-objects)

**TRELLIS.2 (Microsoft, 4B params, late 2025/Jan 2026)**
- On an **H100**, shape + PBR material takes about 3 s at 512³, about 17 s at 1024³, and about 60 s at 1536³ — [Project page](https://microsoft.github.io/TRELLIS.2), [HF model card](https://huggingface.co/microsoft/TRELLIS.2-4B), [CGWorld](https://cgworld.jp/flashnews/01-202601-TRELLIS2.html)
- Verified only on A100/H100. It **requires an NVIDIA GPU with 24 GB or more**, so it will not run on Apple silicon out of the box — [HF model card](https://huggingface.co/microsoft/TRELLIS.2-4B)
- The weights and code are MIT. The nvdiffrast/nvdiffrec dependencies are under the NVIDIA Source Code License (non-commercial) — [HF model card](https://huggingface.co/microsoft/TRELLIS.2-4B), [CGWorld](https://cgworld.jp/flashnews/01-202601-TRELLIS2.html)
- The output is a canonical-frame asset. I found no camera pose output.

**Hunyuan3D 2.x (Tencent)**
- 2.1 (June 2025) produces shape plus a PBR-material texture. It needs about 10 GB VRAM for shape, 21 GB for texture, and 29 GB for both. The README lists macOS/Windows/Linux — [Hunyuan3D-2.1 README](https://raw.githubusercontent.com/Tencent-Hunyuan/Hunyuan3D-2.1/main/README.md), [arXiv 2506.15442](https://arxiv.org/html/2506.15442v1)
- 2mini-Turbo (0.6B, step-distilled, 2025-03-19) — [HF Hunyuan3D-2mini](https://huggingface.co/tencent/Hunyuan3D-2mini). There is a community Mac port — [hunyuan3d-2.1-mac](https://raw.githubusercontent.com/VladimirTalyzin/hunyuan3d-2.1-mac/main/README.md)
- The Hunyuan3D Community License excludes the **EU, UK, and South Korea** — [LICENSE mirror](https://gitserver.onethingai.com/ai-models/Hunyuan3D-2.1/raw/branch/main/LICENSE)
- The 2.5 paper reports guidance/step distillation, but the snippet gives no numbers. A third-party page says 2.5 is API-only (unconfirmed) — [arXiv 2506.16504](https://web3.arxiv.org/pdf/2506.16504)

**Stable Fast 3D (SF3D, Stability, 2024)**
- It outputs a **UV-unwrapped textured GLB**, with optional quad/tri remesh and adjustable texture resolution. It uses about 6 GB VRAM per image. **MPS is experimental**, with custom Metal texture-baker kernels, tested on an M1 Max 64 GB. It needs `PYTORCH_ENABLE_MPS_FALLBACK=1`. The README recommends **CPU** on systems with less than 32 GB unified memory, and CPU is selected automatically when no GPU is present — [SF3D README](https://raw.githubusercontent.com/Stability-AI/stable-fast-3d/main/README.md)

**SPAR3D (Stability, CVPR 2025)**
- It uses a point-cloud diffusion stage and then a mesh stage. Inference takes about 0.7 s on an NVIDIA GPU and 10.5 GB VRAM by default. **MPS is experimental, tested on an M4 Max 36 GB**, and uses more memory than CUDA — [arXiv 2501.04689](https://arxiv.org/html/2501.04689v1), [CVPR paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Huang_SPAR3D_Stable_Point-Aware_Reconstruction_of_3D_Objects_from_Single_Images_CVPR_2025_paper.pdf), [project](https://spar3d.github.io), [README mirror](https://gitee.com/Images_3d_project/stable-point-aware-3d)
- Because the point cloud is explicit, the user can edit the back side before meshing — [project](https://spar3d.github.io)

**TripoSR (Stability + Tripo, 2024)**: about **0.5 s per mesh on an A100** — [arXiv 2403.02151](https://arxiv.org/abs/2403.02151), [Stability blog](https://stability.ai/news/triposr-3d-generation)

**LGM / InstantMesh (2024)**
- LGM makes Gaussians in under 2 s, but mesh extraction from those Gaussians takes about 2 min. GECO reports being more than 10× faster than InstantMesh, which runs 75 Zero123++ steps for multiview before reconstruction — [GECO arXiv 2405.20327](https://arxiv.org/pdf/2405.20327)

### Inferences
- To register to video, SAM 3D Objects is the only model I found that outputs camera-frame pose and scale together with complete geometry. Its run time of about 10–30 s on large GPUs means it must be a **one-time initialization step**, not a per-frame step. Given RGB-D or a monocular depth pointmap, it can plausibly place the mesh well enough for FoundationPose to refine.
- For a Mac-only project, SF3D and SPAR3D are the realistic local options. They have MPS support and give a UV-textured GLB, which is directly useful for painting a texture onto the back faces. Their output is in a normalized canonical frame, so pose and scale have to come from a separate step (e.g. FoundationPose scale-hypothesis search, see §3).
- Back sides are generated, not reconstructed. SAM 3D's best real-image F1@1cm is about 0.23, and the published metrics cover overall shape, not back-side texture. The invented texture should be treated as a placeholder that gets overwritten once those faces are actually observed in the video.

### Gaps
- I did not verify these in this session: SF3D's published speed (about 0.5 s on H100) and the Stability Community License (free under $1M revenue); CRM, Wonder3D, Zero123++ timings; TRELLIS v1 numbers; Hunyuan3D-2mini timings. I found no measured Apple-silicon seconds-per-object for any model.
- I found no quantitative evaluation of **back-side texture** fidelity in any paper.
- I could not read SAM 3D's limitations appendix (truncated) or its exact metric-scale semantics.

---

## 2. Pose tracking given a mesh or reference (model-free / novel object)

### Takeaway
FoundationPose (CVPR 2024) is the standard choice. With an RTX 3090 it does about 1.3 s per object for the initial pose estimate and **about 32 Hz tracking**, and it accepts a CAD/mesh or about 16 reference images. It **requires RGB-D**. RGB-only follow-ups exist, such as RGBTrack (IROS 2025), which builds on FoundationPose. Any6D (CVPR 2025) handles single-RGB-D-anchor model-free estimation through image-to-3D. The other methods are slower (SAM-6D takes 1.4–4.4 s per image) or are pose estimators rather than trackers.

### Cited Findings
- **FoundationPose** (NVIDIA, CVPR 2024): on an RTX 3090 + i9-10980XE, pose estimation takes about 1.3 s per object (refinement 0.88 s, selection 0.42 s) and **tracking runs at about 32 Hz**. It is RGB-D. In model-free mode it builds a neural object field from about 16 reference images in seconds. It ranked #1 on the BOP unseen-object model-based leaderboard at submission (mean AR 83.3 on LM-O/T-LESS/YCB-V). Its failure mode combines textureless surfaces, heavy occlusion, and weak edges, which gives wrong orientation. It needs an external detector (CNOS / Mask R-CNN). It handles only a single rigid object — [arXiv 2312.08344](https://arxiv.org/html/2312.08344v2), [NVIDIA](https://research.nvidia.com/publication/_foundationpose-unified-6d-pose-estimation-and-tracking-novel-objects)
- SuperPose lists FoundationPose at 100 ms per tracking frame and 1200 ms init. The GPU is unstated, which conflicts with the paper's 32 Hz figure (different hardware/settings) — [SuperPose arXiv 2409.19986](https://arxiv.org/pdf/2409.19986)
- **Any6D** (KAIST/NVIDIA, CVPR 2025): needs only **a single RGB-D anchor image**. It reconstructs a normalized shape with image-to-3D, then recovers pose **and size** with render-and-compare. It reports results on HO3D, YCB-Video, and LM-O. Code is on GitHub — [arXiv 2503.18673](https://arxiv.org/html/2503.18673v2), [GitHub](https://github.com/taeyeopl/Any6D)
- **RGBTrack** (IROS 2025): **RGB-only** and built on FoundationPose. It infers depth by binary search with render-and-compare and uses XMem, a Kalman filter, and a state machine for recovery. A scale-recovery module handles CAD models of unknown scale. It still needs a CAD/mesh. One snippet reports about 22 fps on an RTX 3090 at 640×480. The code is promised at GreatenAnoymous/RGBTrack — [arXiv 2506.17119](https://arxiv.org/abs/2506.17119)
- **SAM-6D** (CVPR 2024): on an RTX 3090 it takes about 1.43 s per image with FastSAM and about 4.37 s with SAM across BOP core datasets. It is a model-based estimator, not a tracker — [arXiv 2311.15707](https://arxiv.org/pdf/2311.15707)
- MegaPose's render-and-compare coarse stage is compute-heavy. FoundPose is about 15× faster and only slightly less accurate — [search snippet, Geo6DPose arXiv 2512.10674](https://arxiv.org/html/2512.10674v1). OnePose/OnePose++ are described as enabling real-time pose for low-texture objects, but no fps was given — [snippet, arXiv 2408.08234](https://arxiv.org/html/2408.08234v1)
- 2026 work I found but did not read: Point2Pose (2026; multi-object 6D tracking + reconstruction from RGB-D video via 2D point trackers, no CAD) — [arXiv 2604.10415](https://arxiv.org/html/2604.10415); GRC-Pose (prior-free tracking via generation–reconstruction correspondence) — [arXiv 2609.39116](https://arxiv.org/pdf/2609.39116); RoPT — [arXiv 2610.28962](https://arxiv.org/pdf/2610.28962); a robust tracker with recovery under occlusion/rapid motion — [arXiv 2607.23468](https://arxiv.org/pdf/2607.23468); 3PT (CVPR 2026) — [CVF](https://openaccess.thecvf.com/content/CVPR2026/papers/Kalra_3D-Object_Perception_Transformer_3PT_CVPR_2026_paper.pdf); "One View, Many Worlds" (single image-to-3D + generative domain randomization for one-shot 6D) — [arXiv 2509.07978](https://arxiv.org/html/2509.07978v1)

### Inferences
- FoundationPose tracking at about 32 Hz on an RTX 3090 is real-time on a desktop GPU. It depends on CUDA (nvdiffrast) and on depth. On a Mac with RGB-only video, an RGBTrack-style variant would be required, and real-time speed is unlikely without porting to CUDA.
- Symmetric and low-texture objects stay a weak point. They are fine for overlays, because ADD-S-style ambiguity is harmless when the texture is symmetric too. They are a problem for decal persistence, where pose ambiguity makes the decal flip or jump.

### Gaps
- I did not verify in this session: BundleSDF/BundleTrack speeds (BundleSDF is commonly cited as about 10 Hz tracking with slower background neural SDF optimization), Gen6D, OnePose++, and MegaPose fps. I found no Apple-silicon or CPU benchmarks for any 6D tracker.
- I did not check the FoundationPose code license here. The thesis fork says the original code is under the NVIDIA Source Code License, see §3.

---

## 3. Existing systems that combine single-image 3D completion + pose tracking (AR / retexturing)

### Takeaway
The "generate mesh, then track with FoundationPose" pipeline already exists. The clearest example is a 2026 Politecnico di Milano thesis: SAM 3D mesh on frame 1, then FoundationPose scale search, then about 33 fps tracking plus online mesh/color completion. It reaches 60.5 ADD AUC vs 69.0 with a GT CAD model on HO3Dv3. A 2025 paper uses Hi3DGen/Amodal3R plus FoundationPose to reconstruct manipulation. I found **no paper that specifically does texture/decal persistence on invented back faces for AR**.

### Cited Findings
- **MyFoundationPose (2026 thesis, Politecnico di Milano)**. Input is an RGB-D video plus a 2-point prompt on frame 1. VOS propagates the mask. SAM-3D generates the complete mesh from frame 1. A two-round scale-hypothesis search scored by FoundationPose takes about 20 s. FoundationPose then tracks at **about 33 fps** (GPU unstated). Every 10 frames, observed depth points update mesh vertex positions, **colors**, and per-vertex confidence, committing only consistent evidence. HO3Dv3 (4 YCB objects, 13 videos) ADD AUC: Any6D 38.2, ours 56.4, +completion 60.5, GT CAD 69.0. ADD-S: 70.6 / 80.3 / 82.0 / 84.5. Mesh 3D IoU: 78.8 / 86.2 / 86.2 / 91.6 — [GitHub Palpal16/MyFoundationPose](https://github.com/Palpal16/MyFoundationPose), [polimi thesis record](https://www.politesi.polimi.it/handle/10589/253527). The results are self-reported and not peer-reviewed.
- **Zero-shot Reconstruction of In-Scene Object Manipulation from Video** (arXiv 2512.19684). The first masked frame goes to Hi3DGen, or Amodal3R when the object is occluded. FoundationPose then gives per-frame 6D pose, with the textured shape treated as a rigid body for 2D feature matching — [arXiv 2512.19684](https://arxiv.org/html/2512.19684v1)
- **Shape-for-Motion** (2025): video editing with a 3D proxy, supporting rotation, scaling, texture modification, and composition. Its canonical mesh stores no color, so color comes from the first-frame mesh — [arXiv 2506.22432](https://arxiv.org/pdf/2506.22432)
- **Tracking by 3D Model Estimation of Unknown Objects in Videos** (ICCV 2023) jointly optimizes shape, texture, and 6DoF motion from RGB by differentiable re-rendering — [arXiv 2304.06419](https://arxiv.org/pdf/2304.06419)
- **RADI3N** (2026) does single-image 6-DoF part edits. For video, it renders mesh deformations and uses Diffusion-as-Shader — [arXiv 2610.40973](https://arxiv.org/pdf/2610.40973)

### Inferences
- A practical recipe for this project, built from these pieces: (1) run SAM 3D Objects, or SF3D/SPAR3D plus a separate scale/pose step, once on the first frame to get a complete UV mesh; (2) track the pose with FoundationPose (RGB-D) or RGBTrack (RGB); (3) paint the texture/decal in mesh UV space so it persists when unseen faces rotate into view; (4) gradually replace hallucinated back-face colors with observed pixels, as the thesis's per-vertex color/confidence update does.
- Expect pose accuracy to drop by about 8–9 ADD-AUC points vs a true CAD model, based on the thesis.

### Gaps
- I found no peer-reviewed paper that evaluates decal/texture persistence across rotation onto generated back faces. I found no published end-to-end timing of such a pipeline on laptop or Apple hardware.

---

## 4. Deformable objects (cloth): full garment / clothed-human shape from one image

### Takeaway
Single-image clothed-human methods do produce full back sides. ICON, SIFU, and D-IF take under 1 s for geometry. ECON takes about 15 s. PSHuman takes about 1 min. None of them are video-rate trackers, and they assume a human body (SMPL-X), not loose cloth. Garment-specific single-image methods from 2025–2026 (diffusion over sewing-pattern UVs, Dress-1-to-3) are offline.

### Cited Findings
- Geometry inference time on CAPE-NFP: ICON 0.36 s, D-IF 0.40 s, SIFU 0.65 s, GTA 0.68 s, **ECON 15.07 s**. SIFU's full coarse-textured mesh takes about 44 s — [SIFU arXiv 2312.06704](https://arxiv.org/pdf/2312.06704)
- **PSHuman** (CVPR 2025): cross-scale multiview diffusion + SMPL-X-initialized remeshing gives a full-body textured reconstruction from one image in **about 1 min**. Optimization methods like TeCH take about 6 h — [arXiv 2409.10141](https://arxiv.org/html/2409.10141v1)
- **FOF-X** aims at real-time single-image human reconstruction. Its comparisons were run on a single RTX 3090, except PSHuman — [arXiv 2412.05961](https://arxiv.org/pdf/2412.05961)
- **Single-view garment reconstruction via diffusion mapping over pattern coordinates** (arXiv 2504.08353, 2025): Implicit Sewing Patterns + UV-space diffusion prior. It **estimates back-side normals** with diffusion and jointly refines the 3D mesh and 2D patterns — [arXiv 2504.08353](https://arxiv.org/html/2504.08353v1). Its follow-up **DMap** (Feb 2026) handles images and video — [arXiv 2602.24043](https://arxiv.org/html/2602.24043v1)
- **Dress-1-to-3** (2025): single image → sewing pattern → multiview diffusion → differentiable-physics refinement, giving a simulation-ready outfit. Garment complexity is limited by the pattern predictor — [arXiv 2502.03449](https://arxiv.org/pdf/2502.03449)
- **GarmentCrafter / FabricDiffusion / OmniFabric** (CMU, 2025) handle single-view garment reconstruction and editing, and texture in sewing-pattern space — [CMU thesis](https://www.ri.cmu.edu/app/uploads/2025/05/Yuanhao-Wang-MSR-Thesis-Final.pdf), [OmniFabric](https://www.cmu.edu/cs/humansensing/assets/pdfs/omnifabric.pdf)

### Inferences
- For cloth, the rigid "generate once, track 6D" approach fails because the garment deforms. A body-driven approach (SMPL-X fit per frame, with the garment mesh skinned to it) or per-frame non-rigid tracking would be needed. Sewing-pattern UV methods give a natural UV space for decals that stays stable across deformation.

### Gaps
- I found no SiTH timing. ECON/ICON/SIFU timings come from SIFU's table, and the hardware was not stated in the snippet. I found no method that does real-time garment back-side completion with tracking.
