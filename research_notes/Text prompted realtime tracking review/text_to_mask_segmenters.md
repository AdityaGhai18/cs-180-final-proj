# Text-Prompted Image Segmentation Models (text in, masks out): Fact Sheet for Real-Time Laptop Use

Scope: models that take text (category names, noun phrases, referring sentences, or reasoning queries) and return masks, judged on whether they could run on live video on a laptop GPU. Current as of 2026-11-29.

Legend: [AR] = author-reported. [3P] = third-party or community. [UNV] = recalled from the cited paper or repo but not re-checked in this session; check before quoting in the final report.

---

## Q1. SAM 3 (Meta) and SAM 3 Agent: verifying the 30 ms claim, the 2x claim, and the limitations

### Takeaway
The "30 ms per image on H200 with 100+ objects" claim is real and comes from the SAM 3 paper itself [AR]. The "~2x" claim is also real: the abstract says SAM 3 "doubles the accuracy of existing systems," and the introduction says "at least 2x" on SA-Co. Concretely, SAM 3 scores 54.1 cgF1 on SA-Co/Gold against 24.6 for the strongest baseline (fine-tuned OWLv2). The authors state that SAM 3 "is not designed for long referring expressions or queries requiring reasoning." SAM 3 Agent (an MLLM plus SAM 3) is their answer to that gap. SAM 3 is 848M parameters with gated weights. On Apple Silicon, community ports run at about 0.5 fps at 720p when detecting every frame, so SAM 3 is not real-time on a laptop without heavy changes.

### Cited Findings
**Identity and access**
- "Segment Anything Model (SAM) 3, a unified model that detects, segments, and tracks objects in images and videos" based on concept prompts (short noun phrases, image exemplars, or both). Submitted Nov 20, 2025; v2 Mar 28, 2026. 38 authors, first author Nicolas Carion (Meta) — [arXiv 2511.16719](https://arxiv.org/abs/2511.16719)
- Architecture: an image-level detector and a memory-based video tracker share one Perception Encoder backbone. A "presence head" separates recognition from localization — [arXiv 2511.16719](https://arxiv.org/abs/2511.16719); [arXiv HTML v2](https://arxiv.org/html/2511.16719v2)
- 848M parameters — [GitHub facebookresearch/sam3](https://github.com/facebookresearch/sam3). A community MLX write-up gives 873M for the SAM 3.1 bf16 checkpoint [3P] — [bluequbits blog](https://bluequbits.vercel.app/writing/sam-31-mlx). EfficientSAM3 gives the teacher's sub-modules as image encoder 461.84M and text encoder 353.72M — [HF EfficientSAM3](https://huggingface.co/Simon7108528/EfficientSAM3)
- License: "SAM License" (Meta's custom license, not Apache or MIT). Weights are gated: "please request access to the checkpoints on the SAM 3 Hugging Face repo," then `hf auth login` — [GitHub sam3](https://github.com/facebookresearch/sam3)
- SAM 3.1 "Object Multiplex" was released 03/27/2026. It adds "a shared-memory approach for joint multi-object tracking," with new checkpoints on HF — [GitHub sam3](https://github.com/facebookresearch/sam3)
- Output: all instances that match a concept (promptable concept segmentation, PCS), each with an instance mask and an ID in video. It is not a single-target referring segmenter — [arXiv 2511.16719](https://arxiv.org/abs/2511.16719)

**Speed (verified)**
- "On an H200 GPU, SAM 3 runs in 30 ms for a single image with 100+ detected objects." [AR] — [arXiv HTML v2, Introduction](https://arxiv.org/html/2511.16719v2)
- Video: "the inference latency scales with the number of objects, sustaining near real-time performance for ∼5 concurrent objects" [AR] — [arXiv HTML v2](https://arxiv.org/html/2511.16719v2)
- The GitHub README gives no speed figures — [GitHub sam3](https://github.com/facebookresearch/sam3)
- SAM 3 handles one text prompt per forward pass, so N categories cost N passes. The training-free DART paper shares the backbone across classes and adds TensorRT FP16. It reports 15.8 FPS with 4 classes at 1008x1008 on one RTX 4080 at 55.8 COCO AP, and a 5.6x speedup at 3 classes rising to 25x at 80 classes. An adapter-distilled variant reaches a 13.9 ms backbone at 38.7 AP [3P] — [arXiv 2603.11441](https://arxiv.org/abs/2603.11441)

**Accuracy (verified)**
- SA-Co/Gold cgF1: SAM 3 54.1, human 72.8, OWLv2 17.3, OWLv2* (fine-tuned) 24.6, DINO-X 21.3 (via API), Gemini 2.5 13.0. SAM 3 reaches "74% of human" [AR] — [arXiv HTML v2, Table 1](https://arxiv.org/html/2511.16719v2). The README says "75-80% of human performance" on SA-Co, which spans 270K unique concepts, "over 50 times more than existing benchmarks" — [GitHub sam3](https://github.com/facebookresearch/sam3)
- 2x claim: the abstract says "SAM 3 doubles the accuracy of existing systems in both image and video PCS," and the introduction says it beats baselines on SA-Co "by at least 2×." 54.1 / 24.6 = 2.2x [AR] — [arXiv 2511.16719](https://arxiv.org/abs/2511.16719); [arXiv HTML v2](https://arxiv.org/html/2511.16719v2)
- LVIS zero-shot mask AP: the paper text says 48.8 (previous best 38.5), but Table 1 shows 48.5. The README table also shows 48.5. This is an internal inconsistency [AR] — [arXiv HTML v2](https://arxiv.org/html/2511.16719v2); [GitHub sam3](https://github.com/facebookresearch/sam3)
- Video (cgF1 / pHOTA): SA-V test 30.3 / 58.0, YT-Temporal-1B test 50.8 / 69.9, SmartGlasses test 36.4 / 63.6 [AR] — [GitHub sam3](https://github.com/facebookresearch/sam3)
- These SA-Co numbers come from Meta's own benchmark, so they are not independent — [arXiv 2511.16719](https://arxiv.org/abs/2511.16719)

**Limitations (verified)**
- "SAM 3 is not designed for long referring expressions or queries requiring reasoning." Text prompts are limited to simple noun phrases (e.g., "red apple"). Vocabulary ambiguity (polysemy, subjective descriptors) is named as an inherent challenge. Video input is limited to "short video (≤30 secs)." Some RF100-VL domains have prompts "out of SAM 3's current scope" — [arXiv HTML v2](https://arxiv.org/html/2511.16719v2)
- Independent domain studies [3P], with figures taken from search snippets; the full papers were not read:
  - Surgical instruments: text prompting scored ~20 versus ~93 with box prompts — [arXiv 2512.07596](https://arxiv.org/html/2512.07596)
  - Histopathology: text-only prompts "poorly activate nuclear concepts" — [arXiv 2604.18225](https://arxiv.org/html/2604.18225)
  - Remote sensing: text-only prompting performed worst — [arXiv 2512.15564](https://arxiv.org/html/2512.15564v1)

**SAM 3 Agent**
- An MLLM drives SAM 3 as a tool, for complex text queries. The MLLMs tested are Qwen2.5-VL 7B, Qwen2.5-VL 72B, Llama 4 Maverick, and Gemini 2.5 Pro — [arXiv HTML v2, Table 7](https://arxiv.org/html/2511.16719v2)
- With Gemini 2.5 Pro: ReasonSeg 77.0 / 74.0 (likely the val/test gIoU columns; the extracted table was garbled), against a prior-SOTA row of 65.0 / 61.3. OmniLabel "descr" 45.3 against prior SOTA 36.5. The text says the agent "outperforms previous zero-shot results" on RefCOCO+/g [AR] — [arXiv HTML v2](https://arxiv.org/html/2511.16719v2)
- The repo ships a `sam3_agent.ipynb` notebook — [GitHub sam3](https://github.com/facebookresearch/sam3)

**Apple Silicon and edge (SAM 3) [3P]**
- SAM 3.1 bf16 in MLX on Apple Silicon (chip not named), 720p highway clip: ~0.5 fps detecting every frame, ~3.0 fps detecting every 5 frames, ~7.8 fps detecting every 15 frames. The author calls real-time at full HD "still aspirational" and suggests a ~224 px short side for "live-ish" use — [bluequbits blog](https://bluequbits.vercel.app/writing/sam-31-mlx)
- Ports that exist:
  - MLX: [mlx-community/sam3-image](https://huggingface.co/mlx-community/sam3-image), with [5-bit](https://huggingface.co/mlx-community/sam3-5bit/blob/main/README.md) and [8-bit](https://huggingface.co/mlx-community/sam3-8bit/blob/main/README.md) quantized variants
  - CoreML: [sdkv2/sam3.1-coreml](https://huggingface.co/sdkv2/sam3.1-coreml), whose card reports about 0.7 s/frame tracker steady state on CPU_AND_GPU according to a search snippet
  - LiteRT: [mlboydaisuke/SAM3-LiteRT](https://huggingface.co/mlboydaisuke/SAM3-LiteRT), reported at about 2 s/frame on M4 Max according to a search snippet
  - A news write-up of an MLX port demoed on M3 Max says the source "does not provide specific performance benchmarks" — [gentic.news](https://gentic.news/article/facebook-s-sam-3-vision-model)

### Inferences
- The H200 figure works out to roughly 30+ FPS for detection on a datacenter GPU. A laptop GPU (RTX 4060/4070 mobile or M-series) has several times less compute, so every-frame SAM 3 at full resolution will probably be in the low single-digit FPS. Detecting every N frames and letting the tracker propagate in between (as in the MLX blog), or using DART-style TensorRT batching, are the practical paths.
- For "the person in the red shirt on the left"-style prompts, SAM 3 alone is the wrong tool by its own authors' admission. You would need SAM 3 Agent (which runs an MLLM per query, so it is not real-time) or a referring segmenter such as EVF-SAM.

### Gaps
- I could not read the paper's Limitations appendix (the fetched page was truncated), and I found no exact SAM 3 Agent RefCOCO+/g numbers.
- I found no general-domain independent benchmark of SAM 3 text prompting; only domain-specific studies exist.
- I found no verified Apple Silicon FPS with chip, RAM, and resolution all stated.

---

## Q2. Efficient SAM 3 derivatives (EfficientSAM3, SAM3-LiteText, DART) and EdgeSAM

### Takeaway
EfficientSAM3 (Nov 2025, Apache-2.0) distills SAM 3 into small image encoders (0.68M to 22M parameters) and MobileCLIP text encoders. SAM3-LiteText keeps SA-Co/Gold within about 0.5 cgF1 of SAM 3 while cutting text-encoder size by up to 88%. No credible latency numbers on mobile or laptop hardware have been published, and CoreML/ONNX export is still marked "coming soon."

### Cited Findings
- EfficientSAM3 (arXiv 2511.15833) uses "Progressive Hierarchical Distillation" in three stages: encoder distillation, temporal memory distillation, and end-to-end fine-tuning. The paper's own status note says quantitative results will come later — [arXiv 2511.15833](https://arxiv.org/html/2511.15833v1)
- Student image encoders: RepViT 4.72M / 7.77M / 22.40M, TinyViT 5.07M / 10.55M / 20.62M, EfficientViT 0.68M / 4.64M / 14.98M. COCO val2017 mIoU ranges from 61.62% (ES-EV-S) to 66.30% (ES-EV-L). License Apache-2.0. CoreML/ONNX export is "Coming soon." The only timing is total COCO-eval "Test Time" of 407 to 467 s on an RTX 4070 Ti, not per-image latency — [HF EfficientSAM3](https://huggingface.co/Simon7108528/EfficientSAM3)
- SAM3-LiteText (arXiv 2602.12173, Feb 2026) replaces the 353.72M SAM 3 text encoder with distilled MobileCLIP models: S0 42.5M, S1 63.5M, L 123.8M, a cut of up to 88%. SA-Co/Gold average cgF1 is 53.61 / 53.80 / 53.95 against 54.1 for SAM 3 — [arXiv 2602.12173](https://arxiv.org/abs/2602.12173); [HF EfficientSAM3](https://huggingface.co/Simon7108528/EfficientSAM3)
- DART (training-free multi-class SAM 3 with TensorRT FP16) reaches 15.8 FPS with 4 classes at 1008² on RTX 4080 at 55.8 COCO AP — [arXiv 2603.11441](https://arxiv.org/abs/2603.11441)
- EdgeSAM (2023/24, S-Lab NTU) distills SAM into a CNN encoder. It is box/point-prompted only, so text needs a detector in front (the Grounded-Edge-SAM combination exists) — [Grounded-SAM repo](https://github.com/IDEA-Research/Grounded-Segment-Anything). [UNV] Authors report roughly 37x faster than SAM and over 30 FPS on iPhone 14 — [arXiv 2312.06660](https://arxiv.org/abs/2312.06660)

### Inferences
- The SAM 3 image encoder (about 462M parameters) dominates compute, and the text encoder runs once per prompt and can be cached. Text-encoder distillation like SAM3-LiteText therefore mainly saves memory, not per-frame latency. Image-encoder distillation (the EfficientSAM3 Stage 1 students) is what could make laptop real-time plausible, but it has not been benchmarked.

### Gaps
- I found no per-frame latency for any EfficientSAM3 student and no SA-Co numbers for the image-encoder students.
- I did not verify EdgeSAM's numbers this session.

---

## Q3. Detector + SAM pipelines: Grounded-SAM family, Lang-SAM, and Grounding DINO 1.5 Edge

### Takeaway
Grounded-SAM (IDEA Research, Apache-2.0, arXiv 2401.14159) chains Grounding DINO (text to boxes) with a SAM variant (boxes to masks). It is modular: you can swap in HQ-SAM, EfficientSAM, MobileSAM, EdgeSAM, or SAM 2 for tracking. Grounding DINO 1.5 Edge is the real-time-oriented detector, at about 10.7 FPS on Jetson Orin NX at 640², but it is API-only and not open weights.

### Cited Findings
- Variants: Grounded-SAM, Grounded-SAM-HQ (`--use_sam_hq`), Grounded-EfficientSAM, Grounded-FastSAM, Grounded-MobileSAM, Grounded-Light-HQSAM, Grounded-Edge-SAM, Grounded-RepViT-SAM, and Grounded-SAM 2 (with SAM 2, for tracking, in a separate repo). Repo license Apache-2.0. The README gives no speed numbers — [GitHub Grounded-Segment-Anything](https://github.com/IDEA-Research/Grounded-Segment-Anything)
- SegInW zero-shot mean AP: Grounding-DINO-L + SAM-ViT-H 46.0 (June 2023), Grounding-DINO-B + SAM-HQ 49.6 (July 2023) [AR] — [GitHub Grounded-SAM](https://github.com/IDEA-Research/Grounded-Segment-Anything)
- Grounding DINO 1.5 Edge: 36.2 AP zero-shot on LVIS-minival at 800×1333. About 10.7 FPS on Orin NX with TensorRT at 640×640 and 5.5 FPS at 800×1333. 75.2 FPS on A100 with TensorRT, which is not an edge number [AR] — [arXiv 2405.10300](https://arxiv.org/pdf/2405.10300); [arXiv HTML v2](https://arxiv.org/html/2405.10300v2). DeepLearning.AI reports 10.7 FPS against 1.1 FPS for the original Grounding DINO on Orin NX [3P] — [The Batch](https://www.deeplearning.ai/the-batch/grounding-dino-1-5-an-edge-device-model-built-for-faster-smarter-object-detection)
- Lang-SAM (luca-medeiros) is a thin GroundingDINO + SAM wrapper (current versions use SAM 2.1), Apache-2.0. Prompts are noun phrases and the output is instance masks — [GitHub lang-segment-anything](https://github.com/luca-medeiros/lang-segment-anything) [UNV for the SAM 2.1 detail]

### Inferences
- These pipelines return all instances of a phrase, like SAM 3, but accuracy is bounded by the detector: Grounding DINO is much weaker than SAM 3 on SA-Co, since SAM 3 beats every detector baseline by at least 2x. Speed is set by the detector plus a light SAM. Open-weights Grounding DINO (original) is slow, and the fast 1.5/1.6 Edge models are cloud/API gated.

### Gaps
- I found no verified end-to-end FPS for Grounded-SAM variants on laptop GPUs.
- I did not confirm the Grounding DINO 1.5/1.6 weights policy beyond its API-repo status.

---

## Q4. Real-time open-vocabulary detectors with mask heads: YOLOE (and YOLO-World)

### Takeaway
YOLOE (THU-MIG, ICCV 2025, AGPL-3.0) is the fastest text-to-instance-mask option found. Models range from 10M to 50M parameters and run at hundreds of FPS on T4 with TensorRT. Mask quality is far below SAM 3: LVIS mask AP is about 17 to 23.5, against SAM 3's 48.5. It is the strongest fit for live laptop video if moderate accuracy is acceptable.

### Cited Findings
- ICCV 2025. Supports text, visual, and prompt-free prompting. License AGPL-3.0 — [GitHub THU-MIG/yoloe](https://github.com/THU-MIG/yoloe)
- Parameters (text prompt): v8-S 12M, v8-M 27M, v8-L 45M, 11-S 10M, 11-M 21M, 11-L 26M — [GitHub yoloe](https://github.com/THU-MIG/yoloe)
- LVIS minival fixed AP (text): v8-S 27.9, v8-M 32.6, v8-L 35.9, 11-L 35.2. LVIS val mask AP (text): v8-S 17.7, v8-M 20.8, v8-L 23.5, 11-S 17.6, 11-M 21.1, 11-L 22.6 [AR] — [GitHub yoloe](https://github.com/THU-MIG/yoloe)
- Speed: the README pairs FPS values such as v8-S 305.8 / 64.3, v8-L 102.5 / 27.2, and 11-L 130.5 / 35.1, measured "on T4 with TensorRT and iPhone 12 with CoreML, respectively." The first number is presumably T4 and the second iPhone 12, but the extracted table does not label the columns. Prompt-free on T4 with PyTorch: 95.8 (v8-S) down to 25.3 (v8-L) [AR] — [GitHub yoloe](https://github.com/THU-MIG/yoloe)
- YOLOE-v8-S beats YOLO-Worldv2-S by 3.5 AP on LVIS with 3x less training cost and a 1.4x inference speedup [AR] — [GitHub yoloe](https://github.com/THU-MIG/yoloe)

### Inferences
- Text embeddings can be re-parameterized into the head ahead of time, so per-frame cost does not depend on the prompt. YOLOE is the only family here with author-reported real-time numbers on a phone (iPhone 12 via CoreML), which suggests well over 30 FPS on an M-series or RTX laptop.

### Gaps
- I found no third-party laptop benchmarks of YOLOE segmentation.

---

## Q5. Referring and reasoning segmentation: EVF-SAM, LISA/LISA++, GLaMM, PixelLM, OMG-LLaVA, Florence-2

### Takeaway
For referring sentences ("the dog on the left"), EVF-SAM (HUST, 2024, Apache-2.0) is the best accuracy and cost trade-off found. It reaches 82.4 / 76.5 / 78.2 cIoU on RefCOCO / RefCOCO+ / RefCOCOg val with 1.32B parameters and 0.283 s/image, beating 7B-13B MLLM segmenters (LISA, GLaMM, PixelLM). The MLLM-based models produce a single target or a few targets, need about 9 to 30 GB of VRAM, and run at seconds per frame, so they are not real-time.

### Cited Findings
- EVF-SAM (arXiv 2406.20076): a BEIT-3 multimodal early-fusion encoder prompting SAM.
  - Weights: EVF-SAM (SAM-H + BEIT-3-L) 1.32B; EVF-SAM2 (SAM-2-L) 898M; EVF-Effi-SAM-L 700M; EVF-Effi-SAM-B 232M. Multitask checkpoints add a "[semantic]" prefix for semantic, part, and background masks. License Apache-2.0. The repo describes "rapid inference in few seconds per image on a T4 GPU," with 8-bit and 4-bit loading options — [GitHub hustvl/EVF-SAM](https://github.com/hustvl/EVF-SAM)
  - cIoU: RefCOCO val / testA / testB 82.4 / 84.2 / 80.2, RefCOCO+ val 76.5, RefCOCOg val / test 78.2 / 78.3 [AR] — [arXiv HTML 2406.20076](https://arxiv.org/html/2406.20076)
  - Eval time 0.283 s/image against 0.772 s for LISA-7B-LoRA. Effi-EVF-SAM-S 0.129 s/image (hardware not stated in the extract) [AR] — [arXiv HTML 2406.20076](https://arxiv.org/html/2406.20076)
- Comparison rows from the same table (cIoU, RefCOCO val / RefCOCO+ val / RefCOCOg val) [AR] — [arXiv HTML 2406.20076](https://arxiv.org/html/2406.20076):

| Model | LLM / encoder | RefCOCO val | RefCOCO+ val | RefCOCOg val |
|---|---|---|---|---|
| LISA | Vicuna-7B | 74.1 | 62.4 | 66.4 |
| GLaMM | Vicuna-7B | 79.5 | 72.6 | 74.2 |
| PixelLM | LLaMA2-13B | 73.0 | 66.3 | 69.3 |
| UniRef++-L | BERT-B | 79.1 | 68.4 | 71.4 |

- LISA (CUHK / dvlab): CVPR 2024 Oral, 7B and 13B models, Apache-2.0. The 13B model needs about 30 GB (fp16), 16 GB (8-bit), or 9 GB (4-bit). LISA++ (arXiv 2312.17240) was released Dec 30, 2024 as `Senqiao/LISA_Plus_7b`. It handles reasoning queries ("what can hold water?") — [GitHub dvlab-research/LISA](https://github.com/dvlab-research/LISA)
- GLaMM (MBZUAI, CVPR 2024) does grounded conversation generation — [arXiv 2311.03356](https://arxiv.org/abs/2311.03356) [UNV]
- PixelLM (CVPR 2024) does multi-target reasoning segmentation — [arXiv 2312.02228](https://arxiv.org/abs/2312.02228) [UNV]
- OMG-LLaVA (NeurIPS 2024) pairs one OMG-Seg encoder with an LLM — [arXiv 2406.19389](https://arxiv.org/abs/2406.19389) [UNV]
- Florence-2 (Microsoft, CVPR 2024): 0.23B (base) and 0.77B (large), MIT license. Its `<REFERRING_EXPRESSION_SEGMENTATION>` task outputs polygons — [HF microsoft/Florence-2-large](https://huggingface.co/microsoft/Florence-2-large); [arXiv 2311.06242](https://arxiv.org/abs/2311.06242) [UNV for exact RefCOCO segmentation scores, not retrieved]
- SAM 3 Agent on ReasonSeg (77.0 with Gemini 2.5 Pro) beats the prior-SOTA row (65.0) — see Q1 — [arXiv HTML 2511.16719v2](https://arxiv.org/html/2511.16719v2)

### Inferences
- A practical live pipeline: run EVF-SAM, or SAM 3 Agent offline, once on a keyframe to resolve a long referring expression into a mask. Then hand that mask to a fast tracker (SAM 2/3 tracker or EfficientTAM), rather than running referring segmentation on every frame.
- Florence-2 is the smallest referring segmenter (0.23B, MIT) and the most portable to a laptop, but its polygon output is coarse [UNV].

### Gaps
- I did not retrieve LISA ReasonSeg gIoU (it is in an image in the README), the Florence-2 RES numbers, or the GLaMM/PixelLM/OMG-LLaVA parameter, speed, and license details.

---

## Q6. Open-vocabulary semantic and panoptic segmenters: CAT-Seg, SAN, ODISE, FC-CLIP, X-Decoder, SEEM, OpenSeeD, CLIPSeg

### Takeaway
These models take a list of category names and output semantic (or panoptic) masks for the whole image. On ADE20K-847 open-vocab mIoU, CAT-Seg-L (16.0) leads FC-CLIP (14.8), SAN-L (12.4), and ODISE (11.1). They are not built for "track this specific object," and most run at around 0.5 s/image or slower on desktop GPUs.

### Cited Findings
- Open-vocab mIoU (A-847 / PC-459 / A-150 / PC-59 / PAS-20) [AR] — [arXiv 2303.11797 CAT-Seg Table 1](https://arxiv.org/html/2303.11797):

| Model | Backbone | A-847 | PC-459 | A-150 | PC-59 | PAS-20 |
|---|---|---|---|---|---|---|
| CAT-Seg | CLIP ViT-B/16 | 12.0 | 19.0 | 31.8 | 57.5 | 94.6 |
| CAT-Seg | CLIP ViT-L/14 | 16.0 | 23.8 | 37.9 | 63.3 | 97.0 |
| SAN | CLIP ViT-B/16 | 10.1 | 12.6 | 27.5 | 53.8 | 94.0 |
| SAN | CLIP ViT-L/14 | 12.4 | 15.7 | 32.1 | 57.7 | 94.6 |
| ODISE | CLIP ViT-L/14 | 11.1 | 14.5 | 29.9 | 57.3 | – |
| OVSeg | CLIP ViT-L/14 | 9.0 | 12.4 | 29.6 | 55.7 | 94.5 |

- CAT-Seg cost: 433.7M total parameters (70.3M learnable), 0.54 s/image, 2,121 GFLOPs on RTX 3090, against OVSeg at 2.00 s [AR] — [arXiv 2303.11797](https://arxiv.org/html/2303.11797)
- FC-CLIP (ByteDance, NeurIPS 2023, Apache-2.0), ConvNeXt-L: A-150 PQ 26.8 / mIoU 34.1, A-847 14.8, PC-59 58.4, PC-459 18.2 (the repo table was garbled; values matched by order). It outputs panoptic masks (instances and stuff) — [GitHub bytedance/fc-clip](https://github.com/bytedance/fc-clip)
- Venues [UNV]:
  - SAN: CVPR 2023 — [arXiv 2302.12242](https://arxiv.org/abs/2302.12242)
  - ODISE (NVIDIA / UCSD, uses a Stable Diffusion backbone): CVPR 2023 — [arXiv 2303.04803](https://arxiv.org/abs/2303.04803)
  - X-Decoder (Microsoft): CVPR 2023 — [arXiv 2212.11270](https://arxiv.org/abs/2212.11270)
  - SEEM (Microsoft; text, point, box, scribble, and audio prompts; NeurIPS 2023) — [arXiv 2304.06718](https://arxiv.org/abs/2304.06718)
  - OpenSeeD: ICCV 2023 — [arXiv 2303.08131](https://arxiv.org/abs/2303.08131)
  - CLIPSeg (Göttingen, CVPR 2022): a lightweight CLIP decoder producing one low-resolution (352 px) heatmap per text or image prompt — [arXiv 2112.10003](https://arxiv.org/abs/2112.10003); [HF CIDAS/clipseg-rd64-refined](https://huggingface.co/CIDAS/clipseg-rd64-refined)
- X-Decoder and SEEM also support referring segmentation, and CLIPSeg's single-pass design makes it the cheapest per frame among these [UNV]

### Inferences
- For a laptop live demo, CLIPSeg is the only member of this group plausibly real-time out of the box, but its masks are blurry and semantic, not instance masks. CAT-Seg and FC-CLIP are accuracy references, not deployment candidates.

### Gaps
- I did not retrieve verified speed or parameter numbers for SAN, ODISE, X-Decoder, SEEM, OpenSeeD, or CLIPSeg, or RefCOCO numbers for SEEM/X-Decoder.

---

## Q7. Cross-model summary (for the comparison table)

### Takeaway
No model combines SAM 3-level open-vocabulary accuracy with verified laptop real-time speed. The fast end is YOLOE (hundreds of FPS on T4, LVIS mask AP of about 23 or less). The accurate end is SAM 3 (848M parameters, 30 ms on H200, about 0.5 fps on Apple Silicon at 720p every frame). Long referring and reasoning prompts need EVF-SAM (0.28 s/img) or MLLM agents (seconds per query).

### Cited Findings
| Model | Year / venue | Prompt | Output | Params | Speed (hardware) | Headline accuracy | License / gating |
|---|---|---|---|---|---|---|---|
| SAM 3 | 2025, Meta ([arXiv](https://arxiv.org/abs/2511.16719)) | noun phrase / exemplar | all instances + video IDs | 848M ([GH](https://github.com/facebookresearch/sam3)) | 30 ms, H200, 100+ objects [AR]; ~0.5 fps MLX 720p [3P] ([blog](https://bluequbits.vercel.app/writing/sam-31-mlx)) | SA-Co/Gold 54.1 cgF1; LVIS 48.5 (or 48.8) AP ([paper](https://arxiv.org/html/2511.16719v2)) | SAM License, gated HF |
| SAM 3 Agent | 2025, Meta | reasoning / long query | masks via MLLM | SAM 3 + MLLM | not reported | ReasonSeg 77.0 (Gemini 2.5 Pro) ([paper](https://arxiv.org/html/2511.16719v2)) | same as SAM 3 + MLLM terms |
| EfficientSAM3 / SAM3-LiteText | 2025-26 ([HF](https://huggingface.co/Simon7108528/EfficientSAM3)) | noun phrase | all instances | 0.68-22M image encoder; 42-124M text encoder | not reported per-frame | LiteText SA-Co/Gold 53.6-54.0 | Apache-2.0 |
| DART (SAM 3 wrapper) | 2026 ([arXiv](https://arxiv.org/abs/2603.11441)) | class list | instances | SAM 3 | 15.8 FPS, 4 classes, 1008², RTX 4080 | COCO 55.8 AP | n/a |
| Grounded-SAM family | 2023-24, IDEA ([GH](https://github.com/IDEA-Research/Grounded-Segment-Anything)) | noun phrase | instances | detector + SAM variant | GDINO 1.5 Edge ~10.7 FPS Orin NX 640² ([arXiv](https://arxiv.org/pdf/2405.10300)) | SegInW 46.0 / 49.6 (HQ) AP | Apache-2.0 (1.5 Edge API-only) |
| YOLOE | ICCV 2025 ([GH](https://github.com/THU-MIG/yoloe)) | class names / visual / prompt-free | instances | 10-50M | e.g. 305.8 FPS (v8-S, likely T4 TRT) | LVIS mask AP 17.6-23.5 | AGPL-3.0 |
| EVF-SAM | 2024 ([arXiv](https://arxiv.org/html/2406.20076)) | referring sentence | single target | 232M-1.32B | 0.283 s/img (1.32B) | RefCOCO / + / g val 82.4 / 76.5 / 78.2 cIoU | Apache-2.0 |
| LISA / LISA++ | CVPR 2024 ([GH](https://github.com/dvlab-research/LISA)) | reasoning query | single / few | 7B / 13B | 0.772 s/img (7B, per EVF paper) | RefCOCO val 74.1 | Apache-2.0 |
| GLaMM | CVPR 2024 | referring / conversation | grounded masks | 7B+ | n/a | RefCOCO val 79.5 ([EVF table](https://arxiv.org/html/2406.20076)) | [UNV] |
| PixelLM | CVPR 2024 | reasoning, multi-target | multiple | 13B | n/a | RefCOCO val 73.0 ([EVF table](https://arxiv.org/html/2406.20076)) | [UNV] |
| CAT-Seg | CVPR 2024 [UNV] ([arXiv](https://arxiv.org/html/2303.11797)) | category list | semantic | 433.7M | 0.54 s/img RTX 3090 | A-847 16.0 / A-150 37.9 (L) | open |
| FC-CLIP | NeurIPS 2023 ([GH](https://github.com/bytedance/fc-clip)) | category list | panoptic | n/a | n/a | A-847 14.8 / A-150 34.1 mIoU | Apache-2.0 |
| SAN | CVPR 2023 | category list | semantic | n/a | n/a | A-847 12.4 (L) ([CAT-Seg table](https://arxiv.org/html/2303.11797)) | open |
| ODISE | CVPR 2023, NVIDIA | category list | panoptic | n/a | n/a | A-847 11.1 ([CAT-Seg table](https://arxiv.org/html/2303.11797)) | open |

### Inferences
- For a laptop live-video project, a defensible architecture is:
  1. Use YOLOE-seg (or a distilled SAM 3 student) for per-frame text-prompted instance masks.
  2. Optionally run SAM 3 or EVF-SAM on sparse keyframes for higher-quality or referring masks.
  3. Propagate masks with a memory tracker between keyframes.

  This mirrors the "detect every N frames" result from the MLX blog.

### Gaps
- Rows marked n/a or [UNV] need verification.
- I found no apples-to-apples laptop GPU benchmark of these models in any third-party source.
