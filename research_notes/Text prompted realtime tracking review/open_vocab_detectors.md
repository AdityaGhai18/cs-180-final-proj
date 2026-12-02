# Open-Vocabulary / Text-Prompted Object Detectors (text in, boxes out) for Real-Time Text-Prompted Tracking

Scope: detectors that take a text prompt and return boxes (some also masks), judged on whether they can drive live-video tracking on a laptop GPU. Notes compiled 2026-11-29. Unless marked "third-party", numbers come from the authors' own paper or README. "Not fetched" means the claim comes from background knowledge and was not checked against a source in this session, so the report writer should verify it or drop it.

## Q1. Identity: year, venue, organization, prompt types, outputs, license

### Takeaway
There are two families. The YOLO family (YOLO-World, YOLOE, YOLO-UniOW) is fast, takes category-style prompts, and is GPL/AGPL licensed. The DETR/grounding family (Grounding DINO, MM-GDINO, OV-DINO, LLMDet, T-Rex2, DINO-X) is more accurate, accepts phrases and sentences, and is mostly Apache-2.0. IDEA's strongest models (Grounding DINO 1.5/1.6 Pro, DINO-X) appear to be API-only. SAM 3 (Meta, Nov 2025) is a newer text-to-masks-plus-tracking model and belongs on any shortlist.

### Fact sheet table

| Model | Year / venue | Org | Prompt types | Output | Weights / license |
|---|---|---|---|---|---|
| GLIP | CVPR 2022 (oral, Best Paper finalist) | Microsoft | Category names, phrases (grounding formulation) | Boxes | Open, MIT |
| GLIPv2 | NeurIPS 2022 | Microsoft | Same as GLIP | Boxes (+ segmentation per paper; not verified) | Open, MIT (same repo) |
| OWL-ViT (v1) | ECCV 2022 | Google | Text queries, image-conditioned one-shot | Boxes | Open, Apache-2.0 (code and checkpoints) |
| OWLv2 | NeurIPS 2023 | Google | Text queries, image-conditioned | Boxes | Open, Apache-2.0 |
| Grounding DINO 1.0 | ECCV 2024 | IDEA Research | Period-separated category names, or caption plus token spans (phrase grounding) | Boxes | Open, Apache-2.0 |
| Grounding DINO 1.5 Pro / Edge | arXiv May 2024 (tech report) | IDEA Research | Text | Boxes | API ("hosted on DeepDataSpace", needs an API token); API repo is Apache-2.0 |
| Grounding DINO 1.6 Pro | 2024 release (API repo) | IDEA Research | Text | Boxes | API-only, as far as I can tell |
| MM-Grounding-DINO | arXiv Jan 2024 (2401.02361) | OpenMMLab | Categories, phrases, referring expressions (RefCOCO / gRefCOCO evaluated) | Boxes | Open (MMDetection; license not stated on config page) |
| OmDet-Turbo | arXiv Mar 2024 (2403.06892) | Om AI Lab | Text labels (language cache) | Boxes | Open, Apache-2.0; in HF transformers 4.45 |
| YOLO-World v1/v2/v2.1 | CVPR 2024 | Tencent AI Lab, ARC Lab (Tencent PCG), HUST | Text (offline vocabulary re-parameterized into the model); image prompts in v2.1 | Boxes; YOLO-World-Seg gives masks | Open, GPL-3.0 (commercial license on request) |
| APE | CVPR 2024 | Yunhang Shen et al. (affiliations not on README) | Category names and language descriptions; trained on RefCOCO / GQA / PhraseCut / Flickr30k | Boxes, instance masks, semantic seg (things and stuff) | Open, Apache-2.0 |
| T-Rex2 | arXiv Mar 2024 / ECCV 2024 | IDEA (with SCUT, HKUST, Tsinghua) | Text, visual (box or point, in-image or cross-image), both | Boxes | API; weights not confirmed |
| Florence-2 | arXiv Nov 2023 (2311.06242) | Microsoft (not fetched) | Task-token prompts: OD, phrase grounding, referring | Boxes (polygons for referring seg) | Open, MIT on HF (not fetched) |
| OV-DINO | arXiv Jul 2024 (2407.07844) | Sun Yat-sen U., Pengcheng Lab, Meituan, HIT-Shenzhen | Text category names | Boxes (OV-SAM demo pairs with SAM2 for masks) | Open, Apache-2.0 |
| DINO-X (Pro / Edge) | arXiv Nov 2024 (2411.14347) | IDEA Research | Text, visual, customized, plus a prompt-free "universal object prompt" | Boxes, masks, pose, captions, object QA | API platform, as far as I can tell |
| YOLO-UniOW | arXiv Dec 2024 (2412.20645) | THU-MIG (Tsinghua) | Text; "wildcard" embeddings for unknown objects (open-world) | Boxes | Open, GPL-3.0 |
| LLMDet | CVPR 2025 (highlight) | iSEE Lab, Sun Yat-sen U. | Text (Grounding-DINO style); trained with LLM-generated captions | Boxes | Open, Apache-2.0; in HF transformers 4.55 (Aug 2025) |
| YOLOE | ICCV 2025 | THU-MIG (Tsinghua) | Text (RepRTA), visual (SAVPE), prompt-free (LRPC) | Boxes and masks in one model | Open, AGPL-3.0 |
| SAM 3 (additional) | arXiv Nov 2025 (2511.16719) | Meta (facebookresearch) | Short noun phrases, image exemplars, points / boxes / masks | Masks plus instance IDs; built-in video tracker | Open, "SAM License"; 848M params |

### Cited Findings
- GLIP was at CVPR 2022 (oral, Best Paper finalist) and GLIPv2 at NeurIPS 2022. MIT license. — [microsoft/GLIP](https://github.com/microsoft/GLIP)
- OWL-ViT v1 was at ECCV 2022 and OWLv2 at NeurIPS 2023. Code and checkpoints are Apache 2.0. Both support image-conditioned one-shot detection. — [scenic/owl_vit](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit)
- OWLv2 authors: Minderer, Gritsenko, Houlsby (arXiv 2306.09683). — [arXiv](https://arxiv.org/abs/2306.09683)
- Grounding DINO 1.0 was at ECCV 2024 under Apache-2.0. Prompts are period-separated category names ("chair . person . dog ."), or a caption plus `token_spans` to ground specific phrases. — [IDEA-Research/GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)
- Grounding DINO 1.5 and 1.6 are "hosted on DeepDataSpace" and the demos need an API token. The API repo is Apache 2.0. — [Grounding-DINO-1.5-API](https://github.com/IDEA-Research/Grounding-DINO-1.5-API)
- YOLO-World was at CVPR 2024 (Tencent AI Lab, ARC Lab Tencent PCG, HUST). GPL-3.0, with a commercial license available. It has image prompts (V2.1) and segmentation (YOLO-World-Seg, Feb 2024). — [AILab-CVC/YOLO-World](https://github.com/AILab-CVC/YOLO-World)
- YOLOE was at ICCV 2025. It supports text (RepRTA), visual (SAVPE), and prompt-free (LRPC) modes and integrates detection and segmentation in one model. — [arXiv 2503.07465](https://arxiv.org/abs/2503.07465). AGPL-3.0, THU-MIG. — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe)
- YOLO-UniOW is arXiv 2412.20645 from THU-MIG, GPL-3.0. Its "wildcard" features handle open-world unknowns. — [THU-MIG/YOLO-UniOW](https://github.com/THU-MIG/YOLO-UniOW)
- OmDet-Turbo is arXiv 2403.06892 under Apache-2.0. It joined HF transformers 4.45.0 (Sep 2024) as `omlab/omdet-turbo-swin-tiny-hf`. — [om-ai-lab/OmDet](https://github.com/om-ai-lab/OmDet)
- MM-Grounding-DINO is arXiv 2401.02361, described as an "open-source, comprehensive" baseline in MMDetection. — [mmdetection mm_grounding_dino](https://github.com/open-mmlab/mmdetection/tree/main/configs/mm_grounding_dino)
- OV-DINO is arXiv 2407.07844 under Apache-2.0 (SYSU, Pengcheng Lab, Meituan, HIT-SZ). Multi-word category names use underscores. — [wanghao9610/OV-DINO](https://github.com/wanghao9610/OV-DINO)
- LLMDet was a CVPR 2025 highlight under Apache 2.0, merged into `transformers==4.55.0` in Aug 2025. — [iSEE-Laboratory/LLMDet](https://github.com/iSEE-Laboratory/LLMDet); arXiv 2501.18954 — [arXiv](https://arxiv.org/abs/2501.18954)
- APE was at CVPR 2024 under Apache-2.0. It outputs boxes, instance masks, and semantic segmentation, and takes category names and language descriptions. — [shenyunhang/APE](https://github.com/shenyunhang/APE)
- T-Rex2 is from IDEA (with SCUT, HKUST, Tsinghua). It takes text, visual (box/point), or both prompts. The paper says "Model API is now available." — [arXiv 2403.14610](https://arxiv.org/html/2403.14610v1); ECCV 2024 PDF — [ecva.net](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/04804.pdf)
- DINO-X (IDEA) supports text, visual, and customized prompts plus a prompt-free universal object prompt. Outputs include detection, segmentation, pose, object captioning, and object QA. — [arXiv 2411.14347](https://arxiv.org/abs/2411.14347)
- Florence-2 takes "text-prompt as task instructions" for captioning, detection, grounding, and segmentation (arXiv 2311.06242). — [arXiv](https://arxiv.org/abs/2311.06242)
- SAM 3 takes short noun phrases ("yellow school bus"), image exemplars, or both. It outputs masks plus identities for all matching instances in images and video, with a memory-based tracker. — [arXiv 2511.16719](https://arxiv.org/abs/2511.16719). It has 848M params under the SAM License and also accepts points, boxes, and masks. — [facebookresearch/sam3](https://github.com/facebookresearch/sam3)

### Inferences
- For a permissively licensed (Apache/MIT) real-time detector, the options are OmDet-Turbo, Grounding DINO 1.0, MM-GDINO, OV-DINO, LLMDet, OWL-ViT/OWLv2, and Florence-2. The YOLO variants are copyleft (GPL/AGPL), which is fine for a course project.
- Only the grounding family (Grounding DINO, MM-GDINO, APE, Florence-2, LLMDet) is trained on referring data and can parse full sentences. YOLO-World and YOLOE compress the prompt into one embedding per class.

### Gaps
- Florence-2's org (Microsoft), venue (CVPR 2024), sizes (0.23B / 0.77B), and MIT license come from background knowledge, not a page fetched here. Verify on [HF model card](https://huggingface.co/microsoft/Florence-2-large).
- I could not confirm whether DINO-X or Grounding DINO 1.5 Edge weights were ever released. Everything I found points to API-only.
- I found no official IDEA source for a "Grounding DINO 1.6 Edge".
- GLIPv2 mask output was not verified.

## Q2. Reported speed (exact hardware and resolution)

### Takeaway
YOLO-family models are the only ones with author-reported speeds of 50-300 FPS. Grounding DINO 1.5 Edge and OmDet-Turbo reach about 100+ FPS, but only with TensorRT on an A100. Grounding DINO 1.0 runs at about 9 FPS in PyTorch on an A100 and about 1 FPS on a Jetson Orin NX. Most other DETR-style models (T-Rex2, LLMDet, OV-DINO, APE, MM-GDINO) report no speed, or single-digit to low-double-digit FPS.

### Cited Findings
- **YOLO-World-L:** 35.4 AP on LVIS at 52.0 FPS on V100. — [arXiv 2401.17270](https://arxiv.org/abs/2401.17270)
- **YOLOE (640 px), FPS listed as text / visual prompt:**

  | Model | FPS (T / V) |
  |---|---|
  | v8-S | 305.8 / 64.3 |
  | v8-M | 156.7 / 41.7 |
  | v8-L | 102.5 / 27.2 |
  | 11-S | 301.2 / 73.3 |
  | 11-M | 168.3 / 39.2 |
  | 11-L | 130.5 / 35.1 |

  The README says FPS is measured "on T4 with TensorRT and iPhone 12 with CoreML, respectively", which most likely means the two numbers are T4-TRT and iPhone 12. The flattened page left the mapping ambiguous. Prompt-free mode on T4 in PyTorch: v8-S 95.8 FPS, 11-S 93.0 FPS. — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe)
- **YOLOE vs YOLO-Worldv2:** 1.4x inference speedup at 3x less training cost. — [arXiv 2503.07465](https://arxiv.org/abs/2503.07465)
- **YOLO-UniOW, FPS on V100:** S 98.3, M 86.2, L 64.8. — [THU-MIG/YOLO-UniOW](https://github.com/THU-MIG/YOLO-UniOW)
- **Grounding DINO 1.5 Edge** (EfficientViT-L1 backbone; text fused only with P5 features):
  - 640x640: 21.7 FPS PyTorch, 111.6 FPS TensorRT FP32 on A100, 10.7 FPS on Orin NX.
  - 800x1333: 18.5 / 75.2 FPS on A100, 5.5 FPS on Orin NX.
  - Source: [arXiv 2405.10300 HTML, Table 5](https://arxiv.org/html/2405.10300)
- **Grounding DINO-T 1.0 (800x1333):** 9.4 FPS PyTorch, 42.6 FPS TRT on A100, 1.1 FPS on Orin NX. Measured by IDEA, so third-party for 1.0. — [arXiv 2405.10300 HTML](https://arxiv.org/html/2405.10300)
- **YOLO-Worldv2 (640, A100 PyTorch, as reproduced by IDEA):** S 47.4, M 42.7, L 37.4 FPS. These are third-party numbers. — [arXiv 2405.10300 HTML](https://arxiv.org/html/2405.10300)
- **OmDet-Turbo-T (640):** 21.5 FPS PyTorch, 140.0 FPS TensorRT. The speed excludes the text encoder because of the language cache. Base is listed at 100.2 FPS on A100. — [om-ai-lab/OmDet](https://github.com/om-ai-lab/OmDet); caveat noted in [arXiv 2405.10300 HTML](https://arxiv.org/html/2405.10300)
- **T-Rex2 (RTX 3090, batch 1):**
  - Swin-T: about 10.41 FPS full pipeline, 33.33 FPS interactive.
  - Swin-L: about 3.62 FPS full pipeline, 19.96 FPS interactive.
  - Source: [arXiv 2403.14610](https://arxiv.org/html/2403.14610v1)
- **OWL-ViT / OWLv2:** the README gives no FPS. "Inference speed is dominated by the image and text encoders." With precomputed text embeddings, speed is close to a plain ViT. Resolution can be reduced by truncating position embeddings. OWLv2 checkpoints run at 960 px (B/16) and 1008 px (L/14). — [scenic/owl_vit](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit)
- No speed is reported for LLMDet, OV-DINO, APE, MM-GDINO, or GLIP in their READMEs. — [LLMDet](https://github.com/iSEE-Laboratory/LLMDet), [OV-DINO](https://github.com/wanghao9610/OV-DINO), [APE](https://github.com/shenyunhang/APE), [GLIP](https://github.com/microsoft/GLIP)

### Inferences
- On a laptop RTX-class GPU (a 3070-4070 mobile is roughly T4 to 3090-class), YOLOE-S/M and YOLO-World-S/M should comfortably run above 30 FPS at 640. Grounding DINO-T 1.0 in PyTorch will probably run in the low single digits to about 10 FPS. For DETR-style models, it makes sense to run the detector every N frames and let a tracker fill in between.
- YOLO-World and YOLOE get their speed from re-parameterizing text embeddings into the classifier. Changing the prompt then needs only a text-encoder pass, not a per-frame cross-modal fusion, which suits a fixed prompt over a live stream.
- Speed comparisons across papers are not apples-to-apples. They mix V100, A100, T4, and 3090, PyTorch and TRT, 640 and 800x1333 inputs, and with or without text-encoder cost.

### Gaps
- SAM 3 speed: neither the arXiv abstract nor the GitHub README fetched here gave per-image latency. The commonly quoted figure is about 30 ms per image with 100+ objects on an H200, but I did not verify it here.
- No author-reported speed was found for Florence-2, APE, LLMDet, OV-DINO, MM-GDINO, or DINO-X Edge.

## Q3. Headline accuracy (LVIS minival zero-shot AP, COCO, RefCOCO)

### Takeaway
On LVIS-minival zero-shot, closed or API models lead: DINO-X Pro 59.8, Grounding DINO 1.6 Pro 57.7, 1.5 Pro 55.7. The best open models are T-Rex2-L (54.9, text), LLMDet-L (51.1-52.4), OWLv2-L (about 44-49), and MM-GDINO-T (41.4). Real-time YOLO-class models reach about 26-36 AP.

### LVIS-minival zero-shot comparison (box AP)

| Model | LVIS-minival AP | APr | COCO zero-shot AP | Source |
|---|---|---|---|---|
| DINO-X Pro | 59.8 (val 52.4) | 63.3 (val 56.5) | 56.0 | [arXiv 2411.14347](https://arxiv.org/abs/2411.14347) |
| Grounding DINO 1.6 Pro | 57.7 (val 51.1) | – | 55.4 | [GDINO-1.5-API](https://github.com/IDEA-Research/Grounding-DINO-1.5-API) |
| Grounding DINO 1.5 Pro | 55.7 (val 47.6) | – | 54.3 | [arXiv 2405.10300](https://arxiv.org/html/2405.10300) |
| T-Rex2 Swin-L (text / visual-G) | 54.9 / 47.6 (val 45.8 / 45.3) | – | 52.2 / 46.5 | [arXiv 2403.14610](https://arxiv.org/html/2403.14610v1) |
| LLMDet Swin-L | 51.1 (52.4 with chunk 80) | 45.1 | n/r | [LLMDet](https://github.com/iSEE-Laboratory/LLMDet) |
| LLMDet Swin-B / Swin-T | 48.3 / 44.7 | 40.8 / 37.3 | n/r | [LLMDet](https://github.com/iSEE-Laboratory/LLMDet) |
| OWLv2 L/14 (ST+FT / ensemble) | 48.8 / 44.6 (LVIS AP, split not specified) | 44.0 / 42.6 | – | [owl_vit](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit) |
| T-Rex2 Swin-T (text) | 42.8 (val 34.8) | – | 45.8 | [arXiv 2403.14610](https://arxiv.org/html/2403.14610v1) |
| MM-GDINO-T (best data mix) | 41.4 | – | 48.5-50.6 (B 52.5, L 53.0) | [mmdet MM-GDINO](https://github.com/open-mmlab/mmdetection/tree/main/configs/mm_grounding_dino) |
| OV-DINO (O365+GoldG+CC1M) | 40.1 (val 32.9) | – | 50.2 | [OV-DINO](https://github.com/wanghao9610/OV-DINO) |
| Grounding DINO 1.5 Edge 800x1333 / 640 | 36.2 / 33.5 (val 29.3 / 27.3) | – | 45.0 / 42.9 | [arXiv 2405.10300](https://arxiv.org/html/2405.10300) |
| YOLOE-v8-L (text / visual) | 35.9 / 34.2 | 33.2 / 33.2 | – | [yoloe](https://github.com/THU-MIG/yoloe) |
| YOLO-World-X v2.1 @640 | 35.8 (val 28.6) | 22.0 (val) | 46.7 | [YOLO-World](https://github.com/AILab-CVC/YOLO-World) |
| YOLO-World-L (paper v1) | 35.4 | – | – | [arXiv 2401.17270](https://arxiv.org/abs/2401.17270) |
| YOLO-World-L v2.1 @640 | 33.8 (val 26.8) | 19.8 (val) | 44.9 | [YOLO-World](https://github.com/AILab-CVC/YOLO-World) |
| YOLOE-11-L (text) | 35.2 | 29.1 | – | [yoloe](https://github.com/THU-MIG/yoloe) |
| YOLO-UniOW-L | 34.6 | 30.0 | – | [YOLO-UniOW](https://github.com/THU-MIG/YOLO-UniOW) |
| OWL-ViT v1 L/14 | 34.6 (LVIS) | 31.2 | – | [owl_vit](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit) |
| OmDet-Turbo-T | 30.3 | – | 42.5 | [OmDet](https://github.com/om-ai-lab/OmDet) |
| Grounding DINO-T 1.0 | 27.4 (IDEA-measured) | – | 48.4 | [arXiv 2405.10300](https://arxiv.org/html/2405.10300); COCO from [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) |
| GLIP-L / GLIP-T | paper 26.9 (L) | 30.1 / 20.1 (best ckpt) | 49.8 paper (ckpt 51.4 multi-scale) / 46.6 | [GLIP](https://github.com/microsoft/GLIP) |
| YOLOE-v8-S / YOLO-UniOW-S | 27.9 / 26.2 | 22.3 / 24.1 | – | [yoloe](https://github.com/THU-MIG/yoloe), [UniOW](https://github.com/THU-MIG/YOLO-UniOW) |

### Cited Findings
- Grounding DINO-B reaches 56.7 COCO zero-shot. The README is internally inconsistent for -T: it claims 52.5 in the highlights and "should be 48.5" in the evaluation section. — [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)
- DINO-X's rare-class results improve the previous SOTA by 5.8 AP (minival) and 5.0 AP (val). — [arXiv 2411.14347](https://arxiv.org/abs/2411.14347)
- OWLv2 self-training raised LVIS rare AP from 31.2% to 44.6% with L/14 (paper abstract). The README table instead lists 44.6 as AP and 42.6 as APr for the ensemble, so the two sources conflict on the label. — [arXiv 2306.09683](https://arxiv.org/abs/2306.09683) vs [owl_vit README](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit)
- YOLOE-v8-S beats YOLO-Worldv2-S by 3.5 AP on LVIS. Transferred to COCO, YOLOE-v8-L gains 0.6 AP^b and 0.4 AP^m over closed-set YOLOv8-L. — [arXiv 2503.07465](https://arxiv.org/abs/2503.07465)
- YOLOE-v8-L beats T-Rex2 by 3.3 APr in the visual-prompt setting. This comes from the YOLOE authors, so it is third-party relative to T-Rex2. — [arXiv 2503.07465 HTML](https://arxiv.org/html/2503.07465v1)
- IDEA's reproduced YOLO-Worldv2 LVIS-minival numbers (third-party) are S 22.7, M 30.0, L 33.0. — [arXiv 2405.10300 HTML](https://arxiv.org/html/2405.10300)
- **RefCOCO, zero-shot MM-GDINO-T (O365+GoldG), Acc@1:**
  - RefCOCO: val 53.1, testA 59.7, testB 46.4
  - RefCOCO+: val 53.1, testA 58.9, testB 47.9
  - RefCOCOg: val 61.2, test 61.1
  - Source: [mmdet MM-GDINO](https://github.com/open-mmlab/mmdetection/tree/main/configs/mm_grounding_dino)
- **T-Rex2 interactive box prompt:** COCO 56.6 (Swin-T) and 58.5 (Swin-L). — [arXiv 2403.14610](https://arxiv.org/html/2403.14610v1)
- **SAM 3:** SA-Co/Gold cgF1 55.7 vs 74.0 for humans ("75-80% of human performance"). SA-V test video: 30.3 cgF1 and 58.0 pHOTA vs 53.1 and 70.5 for humans. — [facebookresearch/sam3](https://github.com/facebookresearch/sam3). The paper claims SAM 3 "doubles the accuracy of existing systems" on promptable concept segmentation. — [arXiv 2511.16719](https://arxiv.org/abs/2511.16719)

### Inferences
- LVIS AP is a large-vocabulary metric (1203 classes). For tracking a handful of prompted objects, the COCO-style AP on common classes matters more. There the gap between YOLO-World-L (about 45 COCO zero-shot) and Grounding DINO-T (about 48) is small.
- The "LVIS" columns mix minival, val, and unspecified splits, and some papers re-measure their competitors. Don't compare them without checking the split.

### Gaps
- No RefCOCO numbers were retrieved for Grounding DINO 1.0/1.5, Florence-2, APE, or LLMDet. (LLMDet and Florence-2 papers do report RefCOCO, but I did not fetch those numbers.)
- APE's LVIS numbers are only in a radar chart image on the README.
- GLIPv2 numbers and SAM 3's LVIS box/mask AP were not extracted.

## Q4. Demonstrated live-camera / edge deployment

### Takeaway
Author-reported edge numbers are scarce. Grounding DINO 1.5 Edge runs at 10.7 FPS on Jetson Orin NX at 640 px (TensorRT). YOLOE reports iPhone 12 CoreML numbers. YOLO-World ships TFLite INT8 and ONNX export, with TensorRT/C++ listed as "coming soon". I found no author-reported Apple Silicon (M-series) or laptop GPU numbers for any model.

### Cited Findings
- **Grounding DINO 1.5 Edge on Orin NX:** 10.7 FPS (640x640) and 5.5 FPS (800x1333). Grounding DINO-T 1.0 manages 1.1 FPS on the same device. The Orin NX results appear only in a demo figure, and the video results were processed offline. — [arXiv 2405.10300 HTML](https://arxiv.org/html/2405.10300)
- **YOLOE:** speed is reported on T4 TensorRT and iPhone 12 CoreML. — [THU-MIG/yoloe](https://github.com/THU-MIG/yoloe)
- **YOLO-World:** ONNX export, TFLite INT8 export, and a Gradio demo. TensorRT and C++ are "coming soon". — [AILab-CVC/YOLO-World](https://github.com/AILab-CVC/YOLO-World)
- **OmDet-Turbo:** TensorRT path at 140 FPS (Tiny), plus a language cache for fixed vocabularies. — [om-ai-lab/OmDet](https://github.com/om-ai-lab/OmDet)
- **OWL-ViT:** described as suitable for real-time use depending on resolution and hardware, with precomputed text embeddings. — [scenic/owl_vit](https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit)

### Inferences
- On Apple Silicon (MPS/CoreML), the YOLO family is the practical choice. YOLOE's iPhone 12 CoreML result suggests an M-series Mac would run real-time at 640. Deformable-attention DETRs such as Grounding DINO lean on custom CUDA ops (the README warns about `_C` compile issues), so they port poorly to MPS.
- Exporting YOLO-World or YOLOE with a fixed vocabulary bakes the prompt in. A prompt change then means re-exporting, or keeping the PyTorch path for the text encoder.

### Gaps
- No author-reported numbers on M1-M4 Macs or RTX laptop GPUs for any model.
- The Ultralytics docs pages for YOLO-World and YOLOE (export targets, CoreML/MPS) were not fetched in this session.
- DINO-X Edge speed and hardware were not found in the abstract.

## Q5. Known weakness for attributes and relations ("the white car on the left")

### Takeaway
All mainstream OVD models do well on object nouns but poorly on attributes (color, material), relationships, and negation. YOLO-World, YOLOE, and OmDet-style models treat the prompt as a class embedding with little compositional grounding. For "the white car on the left", the safest plan is to detect "car" with a fast OVD and resolve attributes and spatial relations with a separate step (CLIP or VLM re-ranking, or geometry rules), or to use a grounding-trained model (MM-GDINO, Florence-2, APE) at a lower rate.

### Cited Findings
- **OVDEval (AAAI 2024)** tests 6 aspects: object, proper noun, attribute, position, relationship, negation. Hard negatives include "person who is not wearing a black shirt". The authors find that "existing top OVD models all fail on the new tasks except for simple object types". Standard AP is inflated by conflicting labels on the same box, so they propose NMS-AP. — [arXiv 2308.13177](https://arxiv.org/abs/2308.13177v2); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/28485); [om-ai-lab/OVDEval](https://github.com/om-ai-lab/OVDEval)
- **Grounding DINO on OVDEval (NMS-AP, via the VLM-R1 paper, third-party):**
  - Celebrity 0.7, Logo 10.3, Landmark 15.1
  - Color 9.4, Material 9.0
  - Position 67.5, Relationship 10.7, Negation 52.5
  - Overall 25.30

  Verify against the original before quoting. — [VLM-R1 arXiv 2504.07615](https://arxiv.org/pdf/2504.07615)
- **MM-GDINO-T zero-shot on referring expressions:** RefCOCO testB is only 46.4 Acc@1. On gRefCOCO, precision is low (val 41.0, testA 26.1) and results depend heavily on the threshold. — [mmdet MM-GDINO](https://github.com/open-mmlab/mmdetection/tree/main/configs/mm_grounding_dino)
- **Prompt handling:** Grounding DINO's README notes that words can split into several tokens, and it recommends period-separated category lists, i.e. a category-list prompt style. — [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)
- **Fusion trade-off:** Grounding DINO 1.5 notes that early fusion (Pro) "can increase hallucinations". Edge fuses text only with P5 features. — [arXiv 2405.10300 HTML](https://arxiv.org/html/2405.10300)
- **T-Rex2:** visual prompts can interfere with text prompts on common objects, and reliable visual prompting can need up to 16 examples. — [arXiv 2403.14610](https://arxiv.org/html/2403.14610v1)
- **SAM 3:** designed for short noun phrases. The repo ships a separate "SAM 3 Agent" (with an LLM) "to segment complex text prompt". — [facebookresearch/sam3](https://github.com/facebookresearch/sam3); [arXiv 2511.16719](https://arxiv.org/abs/2511.16719)
- **Negation** is still an open problem; a dedicated 2025 paper targets negation-aware detection. — [arXiv 2510.13232](https://arxiv.org/pdf/2510.13232)

### Inferences
- YOLO-World and YOLOE pool the prompt into one embedding per class (RepRTA / re-parameterized vocabulary), so "white car on the left" is effectively a bag of words close to "car". Expect attribute-insensitive detections. No author source quantifies this, so it is an inference from the architecture.
- Grounding DINO's position score (67.5) far exceeds its color (9.4) and relationship (10.7) scores. A "left/right" cue might be handled partly, but attributes should be checked by a second stage.
- A practical real-time design: run a fast OVD (YOLOE/YOLO-World) on the head noun every frame, re-rank with CLIP or a VLM on attribute phrases at a low rate, apply rules for spatial words, and propagate with a tracker. SAM 3 is a turnkey alternative if a laptop GPU can sustain it.

### Gaps
- No quantitative OVDEval or attribute-benchmark results were found for YOLO-World, YOLOE, OWLv2, or LLMDet in this session.
- Florence-2 and APE referring-expression accuracy was not retrieved.
