# Atlas / Canonical-Space and 4D-Representation Methods for Consistent Texture Editing in Monocular Video (with emphasis on newly visible surface)

Note on sourcing: facts with timings, hardware and limitations were verified by fetching the primary paper or arXiv page during this session. Items marked "(abstract-level)" cite the arXiv page for venue and core idea only. Numbers I recall but could not re-verify are in the Gaps sections, not the findings.

## Q1. 2D atlas / canonical-image methods (NLA, Deformable Sprites, Text2LIVE, Shape-aware, VidEdit, StableVideo, Hashing-NVD, CoDeF, INVE, 2024-2026 successors): how do they cover surface that appears later, and how do they fail on 3D rotation?

### Takeaway
Every atlas/canonical-image method is a whole-video, offline, per-video optimization. The atlas holds every surface point seen in any frame, so "later" surface does get atlas coordinates. That only helps if the edit is painted in atlas space, or covers the whole atlas or a generated layer. An edit made on one frame and projected back covers only what that frame sees, and unseen atlas texels stay unedited. Out-of-plane 3D rotation breaks the 2D disk-topology atlas. NLA's own paper says it "cannot represent an object repeatedly rotating in space" and shows distorted atlases and missing limbs for a person seen front and back. Fit times range from about 5 min (CoDeF) and 40 min (Hashing-NVD) to about 10 h (NLA). None is causal or online.

### Cited Findings

**Layered Neural Atlases (NLA), Kasten, Ofri, Wang, Dekel: SIGGRAPH Asia 2021 / ACM TOG 2021**
- Represents each pixel as a 2D UV coordinate into a foreground or background atlas plus an alpha value. Each atlas is "a unified representation of the appearance of an object (or background) over the video", and edits to an atlas or a frame are "automatically and consistently mapped back to the original video frames". No 3D geometry or camera pose is used. Code: github.com/ykasten/layered-neural-atlases. — [NLA project page](https://layered-neural-atlases.github.io/)
- Training takes about 10 h per video (70 frames, 768x432) on an NVIDIA Quadro RTX 6000 with about 5 GB memory, roughly 300k iterations with 10k-point batches. Reconstruction takes about 7 min. — [NLA paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2109.11418)
- Editing workflow: the atlas is rendered at 1000x1000 and edited in an image editor, then each pixel bilinearly samples the edited RGBA through its UV. Edits made on a frame are projected back into the atlas through the mapping networks and then propagated. — [NLA paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2109.11418)
- Atlas colors are time-invariant and mappings and alphas are time-varying. The whole video is fit jointly, and the background atlas visualization uses the maximum alpha over all frames, so it shows the entire background seen at any time. — [NLA paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2109.11418)
- Stated limitations:
  - The method is restricted to disk-topology objects and "cannot represent an object repeatedly rotating in space".
  - A single foreground layer struggles with "complex geometry, self-occlusions and extreme deformations". Their Fig. 11 example of a person seen front and back gives a distorted atlas with missing limbs.
  - Quality degrades beyond about 100 frames because of MLP capacity.
  - Results depend on random initialization.
  - Appearance changes over time are not modeled.
  — [NLA paper (ar5iv)](https://ar5iv.labs.arxiv.org/html/2109.11418)

**Hashing Neural Video Decomposition with Multiplicative Residuals in Space-Time (Hashing-NVD), Chan et al.: ICCV 2023** (not CVPR 2024 as the assignment listed)
- Training takes about 40 min for a 1080p, 100-frame video on one RTX 3090 Ti. The NLA baseline needs more than 10 h for a 100-frame 480p video. Rendering runs at 71 fps at 1080p, so edits can be previewed in real time once the model is trained. The time-varying multiplicative residual models lighting and appearance change. Code: github.com/vllab/hashing-nvd. — [ICCV 2023 paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Chan_Hashing_Neural_Video_Decomposition_with_Multiplicative_Residuals_in_Space-Time_ICCV_2023_paper.pdf); [GitHub](https://github.com/vllab/hashing-nvd)

**HyperNVD, 2025 arXiv preprint (successor that speeds up Hashing-NVD)**
- Hashing-NVD still needs "more than 40 minutes of training on one single video". HyperNVD trains a hypernetwork across videos:
  - About 2.8 h for one video trained alone, on an RTX 3090.
  - About 2 h of fine-tuning (80k iterations) for an unseen video starting from a 15-video metamodel.
  - Videos are 16 frames at 768x432.
  - Editing is restricted to the non-transparent atlas region.
  - Multi-video training loses about 3 dB PSNR.
  — [HyperNVD arXiv 2503.17276](https://arxiv.org/html/2503.17276v1)
- HyperNVD also cites RNA (ROI-based neural atlas, ACCV 2024) as another recent atlas variant. — [HyperNVD](https://arxiv.org/html/2503.17276v1)

**CoDeF: Content Deformation Fields, Ouyang et al.: CVPR 2024**
- Uses a canonical content field (a single canonical image) plus a temporal deformation field. Optimization takes about 300 s per video, against more than 10 h for the implicit layered (NLA) representation. The authors name per-scene optimization as a main open issue. — [CoDeF arXiv 2308.07926](https://arxiv.org/abs/2308.07926); [CVPR 2024 paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Ouyang_CoDeF_Content_Deformation_Fields_for_Temporally_Consistent_Video_Processing_CVPR_2024_paper.pdf)
- The VideoSPatS authors (CVPR 2025) argue that CoDeF produces detailed reconstructions but that its "canonical spaces are not suitable for editing", which points to a distorted or unnatural canonical image. — [VideoSPatS, via search summary of arXiv 2504.07146](https://arxiv.org/pdf/2504.07146)

**Shape-aware Text-driven Layered Video Editing, Lee et al.: CVPR 2023** (the arXiv page lists no venue; CVPR 2023 comes from the assignment)
- Prior layered methods "can only edit object appearance rather than object shape changes" because of their fixed UV mapping field. This method propagates the deformation field between the input and an edited keyframe to all frames. A pretrained text-conditioned diffusion model then refines shape distortion and **fills in unseen regions**. It is one of the few atlas papers that names unseen-region completion explicitly. Project page: text-video-edit.github.io. — [arXiv 2301.13173](https://arxiv.org/abs/2301.13173)

**VideoSPatS, CVPR 2025 (2025 successor)**
- Maps coordinates through spatial and color spline deformation fields for long-term temporally consistent flow. Separate branches split the latent video from a chosen occluder. It is evaluated on DAVIS, CoDeF clips and talking heads. The abstract makes no explicit claim about disocclusion or new surface. — [arXiv 2504.07146](https://arxiv.org/abs/2504.07146)

**Neural Atlas Graphs (NAGs), Princeton Computational Imaging, arXiv Sept 2025 (v3 Nov 2025; venue not shown)**
- A scene graph whose nodes are view-dependent neural atlases, allowing 2D appearance editing plus 3D ordering and placement. It is fit at test time. The authors state that 2D two-layer neural atlases "break down when multiple objects occlude and interact". They report about 5 dB PSNR gain on Waymo and more than 7 dB on DAVIS over matting and editing baselines. — [arXiv 2509.16336](https://arxiv.org/abs/2509.16336); [project](https://princeton-computational-imaging.github.io/nag/)

**Abstract-level entries** (venue and idea are well established; timings not re-verified this session)
- **Deformable Sprites** (Ye, Li, Tucker, Kanazawa, Snavely, CVPR 2022): each layer is a canonical texture ("sprite") plus a per-frame spline deformation. It is fit to the whole video with no 3D, so it carries the same disk-topology limits as NLA. — [arXiv 2204.07151](https://arxiv.org/abs/2204.07151)
- **Text2LIVE** (Bar-Tal et al., ECCV 2022): for video, it runs on pretrained NLA atlases and generates a CLIP-guided RGBA edit layer on the atlas. The edit covers the whole atlas, including texels that are visible only in other frames, but it inherits NLA's distortion and rotation failures. — [arXiv 2204.02491](https://arxiv.org/abs/2204.02491)
- **StableVideo** (Chai et al., ICCV 2023): diffusion edits keyframes, and an inter-frame propagation module aggregates the edited keyframes into the NLA atlas. It depends on NLA atlases fit beforehand. Code: github.com/rese1f/StableVideo. — [arXiv 2308.09592](https://arxiv.org/abs/2308.09592)
- **VidEdit** (Couairon et al., 2023): zero-shot text editing that runs a controlled diffusion model on NLA atlases. — [arXiv 2306.08707](https://arxiv.org/abs/2306.08707)
- **INVE: Interactive Neural Video Editing** (Huang et al., 2023): an NLA-style layered model with bidirectional (forward and inverse) mappings and faster hash-grid training, built for interactive edit propagation. — [arXiv 2307.07663](https://arxiv.org/abs/2307.07663)

### Inferences
- **New-face coverage.** Because the atlas is fit over all frames, a surface first seen at frame t still has texels in the atlas, so the coordinates exist. Whether an edit reaches those texels depends on where the edit is made:
  - **Atlas-space edits reach them.** These include painting the full atlas, Text2LIVE's atlas-wide generated layer, StableVideo's multi-keyframe aggregation, and diffusion fill of unseen regions in Shape-aware editing.
  - **Single-frame edits usually do not.** An edit made on one frame and back-projected through the mapping covers only the texels visible in that frame. Texels for later-visible faces stay at the original texture unless the user also edits the atlas or later keyframes.
- **Rotation failure.**
  - **Partial out-of-plane rotation** makes the 2D map stretch the atlas. Faces seen at grazing angles get few texels, and a texture painted there distorts when those faces later face the camera.
  - **Full rotation, front then back,** has no consistent disk-topology parameterization. Front and back can collide or fold, and "seams" appear where the mapping is discontinuous.
  - This is documented for NLA. Because Deformable Sprites, CoDeF, Hashing-NVD and VideoSPatS also map into a single 2D canonical image per layer, I infer they share the limitation.
- **Online use.** All of these require the full video before fitting, so none can run causally. After fitting, Hashing-NVD and similar hash-grid methods render fast (71 fps at 1080p), so edits can be previewed interactively, but the fit itself is offline.

### Gaps
- Could not verify per-video fit times and hardware this session for:
  - Deformable Sprites: I recall roughly 30 min to 1 h per video on one GPU.
  - Text2LIVE: I recall about 30 min to 1 h per edit, after NLA atlases are already fit.
  - StableVideo: I recall about 30 s of editing on top of a pre-fit NLA.
  - VidEdit: I recall about 1 min of editing on top of a pre-fit NLA.
  - INVE: I recall interactive editing at tens of fps with faster training.
  Treat these as unverified.
- The exact CVPR 2023 venue of Shape-aware editing is not shown on the arXiv page; it comes from the assignment.
- I found no paper that quantitatively evaluates atlas editing on disoccluded or newly visible surface. The evidence is qualitative only (NLA Fig. 11, Shape-aware's "unseen regions").
- CoDeF's 300 s figure: the GPU was not identified in what I retrieved.

## Q2. 4D dynamic NeRF / Gaussian-splatting editing of monocular video: do edits cover unseen surfaces?

### Takeaway
4D methods (deformable 3D Gaussians or NeRF with a canonical frame) give a real 3D canonical surface, so in principle they avoid the 2D-atlas rotation failure. Their edits come from 2D diffusion edits of rendered views, distilled back into the 4D model. Surface never observed in any frame is still poorly reconstructed from monocular input. Surface seen only at other timesteps gets edited only if those timesteps or views are also edited. Instruct-4DGS states outright that editing only first-timestep-visible Gaussians leaves hidden, unedited values that "appear later as artifacts". It relies on a score-distillation refinement pass to fix this. Fit plus edit costs range from about 40 min to several hours per scene, all offline.

### Cited Findings
- **Instruct 4D-to-4D** (Mou, Chen, Wang, CVPR 2024; arXiv 2406.09402):
  - Treats a 4D scene as a pseudo-3D scene in which each pseudo-view is a video.
  - Uses InstructPix2Pix with anchor-aware attention, plus flow-guided appearance propagation in a sliding window.
  - Iterates edit-then-refit on a dynamic NeRF.
  - Supports monocular and multi-camera scenes.
  - Project: immortalco.github.io/Instruct-4D-to-4D.
  — [arXiv 2406.09402](https://arxiv.org/html/2406.09402v1)
- **Instruct-4DGS** (Kwon, Cho, Kim; arXiv 2502.02091):
  - Stage 1 edits only the canonical static 3D Gaussians, using InstructPix2Pix edits of first-timestep multi-view images.
  - Stage 2 refines with Coherent-IP2P score distillation over random cameras and timesteps.
  - The deformation field is left unchanged.
  - The authors note that only surfaces visible at the first timestep get updated colors, so previously hidden unedited values appear later as artifacts, and Stage 2 is the fix.
  - Takes about 40 min on one A40, against about 2 h on 2 GPUs for Instruct 4D-to-4D.
  - Main experiments are multi-view (DyNeRF, Technicolor, 50-frame clips). Monocular results (DyCheck, HyperNeRF) appear only in the supplement and skip Stage 1.
  - Stated limitations: dependence on InstructPix2Pix, no motion editing, need for segmentation, possible motion artifacts.
  — [arXiv 2502.02091v3](https://arxiv.org/html/2502.02091v3)
- **Mono4DEditor** (arXiv 2510.09438): text-driven 4D scene editing from monocular video using point-level localization of language-embedded Gaussians. It compares against CTRL-D, which fine-tunes InstructPix2Pix on a reference image and then optimizes deformable 3D Gaussians in two stages. Timings could not be retrieved because the PDF was too large. — [arXiv 2510.09438 (search summary)](https://arxiv.org/pdf/2510.09438)
- **Shape of Motion** (Wang et al., 2024; arXiv 2407.13764):
  - Monocular 4D reconstruction with Gaussians driven by a compact set of SE(3) motion bases.
  - Takes about 2 h for a 300-frame 960x720 sequence on one A100, and renders at about 140 fps.
  - Infers motion of occluded points from nearby visible regions through the shared bases.
  - Relies on off-the-shelf depth, tracks, camera and user masks, with per-scene test-time optimization.
  - Unobservable regions are excluded from evaluation with covisibility masks, an implicit admission that they are not reliably reconstructed.
  - Appearance editing is not discussed.
  - Project: shape-of-motion.github.io.
  — [arXiv 2407.13764v2](https://arxiv.org/html/2407.13764v2)
- **Abstract-level entries:**
  - **4D Gaussian Splatting** (Wu et al., CVPR 2024): canonical 3D Gaussians plus a HexPlane deformation field, with real-time rendering. — [arXiv 2310.08528](https://arxiv.org/abs/2310.08528)
  - **MoSca** (Lei et al., CVPR 2025): 4D motion scaffolds for casual monocular video, built on foundation-model depth and tracks. — [arXiv 2405.17421](https://arxiv.org/abs/2405.17421)
  - **Control4D** (Shao et al., CVPR 2024): 4D portrait editing with GaussianPlanes and a 4D GAN that learns from a 2D diffusion editor. It targets multi-view captured portraits, not casual monocular video. — [arXiv 2305.20082](https://arxiv.org/abs/2305.20082)

### Inferences
- **Why 4D helps on rotation.** A 3D or 4D canonical representation gives each physical surface point a single persistent identity (a Gaussian), even across a 360-degree rotation. This avoids the atlas stretching and seam problem. If an edit is written into those Gaussians, it travels with the surface when that surface comes into view later.
- **Why coverage still depends on which views are edited.** If the edit is distilled only from the current frame's view, Gaussians for faces not visible in that frame are not updated. This is exactly the Instruct-4DGS artifact. Covering new faces therefore requires either:
  - editing many timesteps or viewpoints (the costly part of Instruct 4D-to-4D and Instruct-4DGS Stage 2), or
  - a generative or semantic prior that hallucinates the edit on unseen surfaces, such as diffusion score distillation or language-embedded Gaussian localization.
- **Monocular weakness.** Surface never observed at all is weakly constrained in reconstruction, so edited texture there may be blurry or wrong. Shape of Motion's use of covisibility masks implies this.
- **Speed.** These methods are far too slow for causal or real-time use. Fit plus edit takes about 40 min to hours. Rendering after fitting is real time (about 140 fps for Shape of Motion).

### Gaps
- No verified fit or edit time for:
  - MoSca: I recall tens of minutes per scene.
  - 4DGS: I recall about 20-40 min of training per scene and 82 fps rendering at 800x800 on an RTX 3090, which I could not re-verify.
  - Control4D.
  - Mono4DEditor.
  - CTRL-D.
- I found no 4D editing paper that evaluates edits on surfaces that are disoccluded or newly visible, as opposed to merely occluded in the edit frame, with a dedicated metric.
- I could not verify whether Instruct 4D-to-4D and Instruct-4DGS monocular results include scenes with large object rotation.

## Q3. Is any atlas / canonical-space / 4D method online, causal or real-time? Fit time per video and hardware

### Takeaway
I found none. Every atlas, canonical-deformation and 4D editing method retrieved is a per-video, whole-sequence, offline optimization:
- about 5 min (CoDeF)
- about 40 min (Hashing-NVD, Instruct-4DGS edit)
- about 2 h (Shape of Motion fit, Instruct 4D-to-4D edit, HyperNVD fine-tune)
- about 10 h (NLA)

"Real-time" claims in this family refer to rendering or preview after fitting (71 fps for Hashing-NVD, about 140 fps for Shape of Motion), not to causal fitting. The real-time streaming video editors found (for example LiveEdit, ECCV 2026) are diffusion-based and causal chunk-by-chunk, with no persistent canonical texture space.

### Cited Findings

| Method | Venue | Input | Fit / edit time | Hardware | Online? | Code |
|---|---|---|---|---|---|---|
| NLA | SIGGRAPH Asia 2021 (TOG) | mono video, 70 fr 768x432 | ~10 h fit | Quadro RTX 6000 | Offline | yes ([src](https://ar5iv.labs.arxiv.org/html/2109.11418), [page](https://layered-neural-atlases.github.io/)) |
| Hashing-NVD | ICCV 2023 | mono, 100 fr 1080p | ~40 min fit; 71 fps render | RTX 3090 Ti | Offline fit, real-time render | yes ([src](https://openaccess.thecvf.com/content/ICCV2023/papers/Chan_Hashing_Neural_Video_Decomposition_with_Multiplicative_Residuals_in_Space-Time_ICCV_2023_paper.pdf)) |
| HyperNVD | arXiv 2025 | mono, 16 fr 768x432 | ~2.8 h single; ~2 h fine-tune from metamodel | RTX 3090 | Offline | ([src](https://arxiv.org/html/2503.17276v1)) |
| CoDeF | CVPR 2024 | mono | ~300 s fit | not stated in retrieved text | Offline | yes ([src](https://arxiv.org/abs/2308.07926)) |
| Shape of Motion | 2024 (arXiv 2407.13764) | mono, 300 fr 960x720 | ~2 h fit; ~140 fps render | A100 | Offline | project page ([src](https://arxiv.org/html/2407.13764v2)) |
| Instruct 4D-to-4D | CVPR 2024 | mono and multi-view | ~2 h edit | 2 GPUs | Offline | yes ([src](https://arxiv.org/html/2502.02091v3)) |
| Instruct-4DGS | arXiv 2025 | multi-view main; mono in supp. | ~40 min edit | 1x A40 | Offline | ([src](https://arxiv.org/html/2502.02091v3)) |

- LiveEdit (ECCV 2026) performs causal chunk-by-chunk diffusion editing of streaming video while preserving non-edited regions. It is real-time-oriented but has no atlas or canonical space. — [LiveEdit GitHub](https://github.com/cp-cp/LiveEdit); [arXiv 2606.26740](https://arxiv.org/pdf/2606.26740)
- CoDeF's authors list per-scene optimization as a main open issue. — [CoDeF](https://arxiv.org/abs/2308.07926)
- HyperNVD's stated motivation is to cut per-video training cost through cross-video generalization. The result is still about 2 h of fine-tuning. — [HyperNVD](https://arxiv.org/html/2503.17276v1)

### Inferences
- **No causal canonical-texture editor exists yet.** For a causal, real-time system that must place texture on faces appearing later, I found no published canonical-texture method that does it. A practical design would have to grow a canonical texture or 3D representation incrementally. Examples are a texture map or Gaussian set extended as new surface is observed, with the edit synthesized into newly allocated texels by a generator or by rule-based extension of the pattern.
- **Hash-grid methods are the nearest building block.** Hashing-NVD, HyperNVD and INVE are the closest atlas-family pieces toward interactivity, because rendering and edit propagation run fast after fitting. Fitting still needs the full clip.

### Gaps
- I did not find an incremental or streaming neural atlas (fit causally frame-by-frame) in any venue. The absence is from a limited search of about 15 tool calls, not an exhaustive survey.
- Dynamic SLAM-style online Gaussian reconstruction of deforming objects was out of scope for the searches run here and is not covered.
- Unverified recollections:
  - INVE's interactive frame rates.
  - StableVideo's and VidEdit's edit times when atlases are pre-fit.
