# Classical monocular video retexturing of cloth and deformable surfaces, and how each handles newly visible surface

Scope: classical (pre-deep-learning, roughly 2002-2013) methods that replace or overlay a texture on a deforming or moving surface in video, judged on whether they deal with surface not visible in the reference frame (disocclusion, self-occlusion, new faces as an object turns). Primary PDFs read in full: White & Forsyth TR 2005, Scholz & Magnor EGSR 2006, Pilet et al. IJCV 2007/08, Bradley/Roth/Bose GI 2005 poster, Hilsmann & Eisert ICVSS 2009 poster, Bradley et al. SIGGRAPH 2008. The Cushen & Nixon PDF and the Hilsmann MIRAGE/C&G full texts could not be retrieved: eprints.soton.ac.uk returned 403, Springer redirected to a login, and iphome.hhi.de is off limits. Claims about those papers come only from abstracts and project pages.

## Q1. Hilsmann & Eisert (ICIP 2008, CVPR-W NORDIA 2008, MIRAGE 2009, ICCV-W 2009, C&G 2010, EG 2012, CGF 2013): method, setup, speed, and occlusion / new-surface handling

### Takeaway
Hilsmann & Eisert track cloth purely in 2D. A triangle mesh is fit to optical flow, and each vertex also carries a multiplicative brightness (shading) parameter. The new texture is warped by that mesh, multiplied by the recovered shading map, and alpha-blended at the mesh border, with no 3D reconstruction. Occlusion is handled *subtractively*. External occluders are rejected as robust-estimator outliers and kept in front of the virtual texture. At self-occlusions the mesh is made to **shrink rather than fold**. The method never synthesises texture for surface that was absent from the reference/template. The surface is a fixed 2D template (a shirt front), so new faces are out of scope.

### Cited Findings
- MIRAGE 2009 paper: "Tracking and Retexturing Cloth for Real-Time Virtual Clothing Applications", A. Hilsmann & P. Eisert, Mirage 2009, Rocquencourt, France, pp. 94-105, DOI 10.1007/978-3-642-01811-4_9 — [Fraunhofer Publica / search summary](https://publica.fraunhofer.de/entities/publication/312d9cd6-678d-42b8-b282-18f5b5e8b5eb); [Scilit](https://www.scilit.net/publications/2934a8376d4606af67c1fa0b89649bba)
- The method estimates the cloth's elastic deformation in the 2D image plane from a single camera and recovers the shading of the shirt's textured surface in real time, for a "virtual mirror" that overlays a dynamic texture — [Sciweavers summary](https://sciweavers.org/subject/virtual-clothing); [HHI Virtual Clothing page](https://hhi.fraunhofer.de/en/departments/vit/research-groups/computer-vision-graphics/research-topics/virtual-clothing.html)
- HHI built a virtual-mirror prototype that changes a shirt's colour and printed logo. It was named a "Selected Landmark 2009" in Germany's "Land of Ideas" initiative — [HHI Virtual Clothing](https://hhi.fraunhofer.de/en/departments/vit/research-groups/computer-vision-graphics/research-topics/virtual-clothing.html) (via search summary)
- Lineage (from the ICVSS 2009 poster's reference list): CVPR NORDIA Workshop 2008 "Tracking Deformable Surfaces with Optical Flow in the Presence of Self-Occlusions in Monocular Image Sequences"; ICIP 2008 "Optical-Flow Based Tracking and Retexturing of Garments"; Mirage 2009 — [Hilsmann & Eisert ICVSS 2009 poster](https://icvss.dmi.unict.it/icvss2009/Poster/Hilsmann_2009-05-08-06-46-08_ICVSSPosterHilsmann.pdf)
- Formulation from the poster:
  - Joint motion and illumination estimation minimises a data term plus a smoothness term.
  - The data term is an optical-flow equation extended to allow *multiplicative* deviations from brightness constancy: I(x + D(x), t) = ψ(x)·I(x, t−1).
  - The displacement field D and the brightness-scale field ψ are parameterised by a mesh. Each pixel takes the barycentric combination of its three surrounding vertices' displacements and brightness-scale deviations.
  - The smoothness term penalises the discrete second derivative of motion and illumination parameters with a distance-weighted mesh Laplacian.
  - The result is a linear system solved in least squares.
  - [ICVSS poster](https://icvss.dmi.unict.it/icvss2009/Poster/Hilsmann_2009-05-08-06-46-08_ICVSSPosterHilsmann.pdf)
- Self-occlusion: "Foldings of the 2D mesh at self-occlusion boundaries cause inaccuracies during tracking. Self-occlusions are handled by weighting the smoothing constraints locally according to the self-occlusion of a region" — [ICVSS poster](https://icvss.dmi.unict.it/icvss2009/Poster/Hilsmann_2009-05-08-06-46-08_ICVSSPosterHilsmann.pdf)
- HU Berlin project page summary of the whole line:
  - The method is image-based and "does not require any 3-dimensional reconstruction".
  - It uses a 2D mesh deformation model regularised over an optical-flow field.
  - Photometric parameters give a shading map, which is applied to the warped texture.
  - The texture is alpha-blended into the video at the mesh borders.
  - External occlusions are outliers caught by a robust estimator. A dense occlusion map is built from local colour models of surface patches and a global colour model of the occluder, learned during tracking.
  - Self-occlusions are handled by weighting smoothness locally so the mesh *shrinks rather than folds* in occluded regions. Occlusion estimates are derived from those shrinking regions.
  - The page makes no real-time or hardware claims.
  - [HU Berlin Visual Computing: Retexturing](https://informatik.hu-berlin.de/de/forschung/gebiete/viscom/res/retexturing)
- C&G 2010 journal paper: "Realistic Cloth Augmentation in Single View Video under Occlusions", A. Hilsmann, D. C. Schneider, P. Eisert, Computers & Graphics 2010. From the abstract:
  - Occluding objects must be handled because they affect parameter estimation and should also occlude the virtual texture.
  - 3D reconstruction from monocular video is avoided.
  - Deformation and photometric parameters are estimated directly from the image with a robust estimator that treats occluded pixels as outliers.
  - [Sciweavers abstract (truncated)](https://sciweavers.org/node/246330); [HU Berlin](https://informatik.hu-berlin.de/de/forschung/gebiete/viscom/res/retexturing)
- Also listed: "Joint Estimation of Deformable Motion and Photometric Parameters in Single View Video", ICCV Workshop NORDIA, Kyoto 2009 — [HU Berlin](https://informatik.hu-berlin.de/de/forschung/gebiete/viscom/res/retexturing)
- Later image-based / pose-space work:
  - "Image-based Animation of Clothes" (Eurographics 2012) is a pose-dependent image-based rendering approach. It combines body-pose-dependent geometry and appearance, with appearance split into albedo, shading and texture distortion so the garment can be retextured.
  - "Pose Space Image Based Rendering" (Computer Graphics Forum 2013) synthesises garment images from a database by interpolating image warps and intensities in pose space.
  - The DFG project IRCON (2011-2014), "Image-based Representation of Clothes for Realistic Virtual Try-On", produced Hilsmann's 2014 dissertation.
  - [EG Digital Library: Image-based Animation of Clothes](https://diglib.eg.org/items/6bca6987-a1ff-42e8-8de5-324ece377083/full); [HU Berlin IRCON](https://www.informatik.hu-berlin.de/de/forschung/gebiete/viscom/proj/ircon)
  - Note: this description comes from a search summary. I did not open the full EG 2012 or CGF 2013 papers.
- A later paper's critique (search summary) says image-based methods like these are limited to 2D static images and a fixed camera position — [search result referencing HU Berlin/IRCON work](https://www.informatik.hu-berlin.de/forschung/gebiete/viscom/proj/ircon) (weak attribution; the citing paper was not identified)

### Inferences
- **New surface is NOT handled.** The tracker registers each frame to a 2D template of one visible garment region. When surface disappears into a fold, the mesh compresses (shrinks) there. When it reappears, the mesh re-expands. That is the only path by which "new" surface regains texture, and it only works because the texture is a parametrisation of a known 2D template. No mechanism adds surface that was outside the template (for example the back or side of a shirt as the person turns).
- In the pose-space work (2012-13), unseen views are covered by *pre-captured* image databases indexed by pose. That is the classical answer to new faces: capture them in advance.
- Setup implied by the "virtual mirror": a fixed camera facing a person wearing a shirt with a known pattern or region, roughly frontal.

### Gaps
- MIRAGE 2009 fps, resolution and hardware were not verified. The full text was unreachable: Springer needs a login and iphome.hhi.de was off limits. The "real-time" claim is confirmed only at abstract level.
- Whether MIRAGE 2009 requires a specially textured shirt or works with arbitrary prints was not verified from primary text.
- The C&G 2010 abstract is truncated after "Additionally, we exploit ...". The rest, likely the shrinking-mesh self-occlusion handling, comes from the HU Berlin page.
- No public code found.

## Q2. Other methods: Cushen & Nixon, Pilet/Lepetit/Fua, Bradley et al., Salzmann/Fua, White & Forsyth, Scholz & Magnor, Guskov

### Takeaway
Every classical monocular retexturing method relies either on (a) a **printed pattern that encodes surface coordinates** (Guskov, Bradley/Roth, White & Forsyth's triangle shirt, Scholz & Magnor's colour-coded dots), or on (b) a **known textured template** registered to each frame (Pilet, Hilsmann, White & Forsyth's frontal-view mode, Salzmann). Only the coded-pattern approaches handle newly visible surface robustly. They do so because any patch that comes into view identifies its own texture coordinates, with no tracking history needed. Template-registration methods handle only surface inside the template, and treat folds and occlusions as regions to interpolate across or shrink.

### Cited Findings

**White & Forsyth: "Retexturing Single Views Using Texture and Shading" (UC Berkeley TR UCB/EECS-2005-4, Oct 2005; ECCV 2006, LNCS 3954, pp. 70-81)**
- Venue/DOI: ECCV 2006, LNCS 3954, pp. 70-81, DOI 10.1007/11744085_6 — [Berkeley TR page](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2005/EECS-2005-4.html); [mlanthology](https://mlanthology.org/eccv/2006/white2006eccv-retexturing)
- The method retextures non-rigid objects from a single viewpoint "without reconstructing 3D geometry". At a coarse scale, a 2D track of the deforming surface lets them erase the old texture and overwrite it. At a fine scale, local irradiance estimates add the shading — [TR PDF](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2005/EECS-2005-4.pdf)
- Input requirement: the pattern must be **screen-printed** (a small set of flat dye colours) and must sit next to a reference colour. Pixels are classified by dye, then a per-dye lookup gives "what the reference colour would look like" at that pixel. That is the irradiance/shading map, and it needs no pixel-accurate correspondence. The classifier was trained by the user clicking each colour — [TR PDF](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2005/EECS-2005-4.pdf)
- Unclassified or edge pixels are filled by Gaussian-weighted interpolation, and hue/saturation of the irradiance are heavily smoothed — [TR PDF](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2005/EECS-2005-4.pdf)
- Two correspondence modes — [TR PDF](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2005/EECS-2005-4.pdf):
  1. A **custom shirt printed with uniquely coloured triangles**, so neighbourhoods are unique. Each triangle is detected independently. Typical error is under 1/3 pixel.
  2. **Frontal appearance** for arbitrary screen prints: a 4×4×C colour-histogram search, then coarse-to-fine gradient descent on a mesh refined to only 13 vertices / 16 triangles. This mode is "not robust to occlusions and subject to local minima … partial views of the surface may not be retextured properly."
- "There is no elastic model of the material and no dynamical model of correspondence — the video is handled frame by frame." — [TR PDF](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2005/EECS-2005-4.pdf)
- Missing triangles are filled by a linear estimate from detected neighbours. When a triangle is re-detected in a different position, this causes a visible "pop" between frames. The authors say "the local method does not interpolate missing triangles well" and that "a 2D elastic model has difficulty managing the very large apparent strains created by folds and occlusions" — [TR PDF](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2005/EECS-2005-4.pdf)
- Demonstrated on T-shirts and plastic bags. No timing is reported in the TR — [TR PDF](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2005/EECS-2005-4.pdf)
- Pilet et al. compare against this method: White & Forsyth register a texture of a few colours (typically 3 or 4) by colour histograms. Pilet avoid that colour limit by smoothing irradiance, which "yields real-time performance" — [Pilet et al. IJCV preprint](https://infoscience.epfl.ch/record/128417/files/PiletLF07.pdf)

**Scholz & Magnor: "Texture Replacement of Garments in Monocular Video Sequences" (Eurographics Symposium on Rendering 2006, pp. 305-312; MPI-INF tech report "Garment texture editing in monocular video sequences based on color-coded printing patterns")**
- Pipeline:
  - A colour-coded dot pattern printed on the garment encodes texture coordinates within a local neighbourhood.
  - A time-coherent texture interpolation uses 3D (x, y, t) radial basis functions.
  - Shading maps are recovered with a surface reconstruction technique and applied to the new texture.
  - The target use is film/TV post-production.
  - [EGSR 2006 PDF](https://diglib.eg.org/bitstream/handle/10.2312/EGWR.EGSR06.305-312/305-312.pdf?sequence=1); [EG DL record](https://diglib.eg.org/items/273f3491-be05-408a-847e-baafddc08c63)
- Setup: garments made by a professional tailor from fabric digitally printed with the pattern. Multi-panel garments are handled: a dress has 3 panels, a skirt has 2. Garment segmentation needs **user interaction** (rotoscoping) — [EGSR 2006 PDF](https://diglib.eg.org/bitstream/handle/10.2312/EGWR.EGSR06.305-312/305-312.pdf?sequence=1)
- **New/hidden surface:** "By encoding texture coordinates in our color code, our method can also deal with folding topologies where parts of the fabric are hidden by self-occlusion." Tracking is "reinitialized at every frame".
  - KLT tracking fills in missing features. A forward-backward consistency check with a 1-pixel threshold detects occlusion.
  - Tracking runs "forward and backward in time in order to take feature occlusions and disocclusions into account".
  - Seams between panels are located from known boundary dots, and RBF fitting is done per panel. Self-occlusion between panels (for example between two trouser legs) is therefore "not a problem".
  - [EGSR 2006 PDF](https://diglib.eg.org/bitstream/handle/10.2312/EGWR.EGSR06.305-312/305-312.pdf?sequence=1)
- Limitation: the "RBF model handles discontinuities at self-occlusions only in an approximate way (the discontinuities are smoothed). For very loose garments the results might not be visually satisfactory." — [EGSR 2006 PDF](https://diglib.eg.org/bitstream/handle/10.2312/EGWR.EGSR06.305-312/305-312.pdf?sequence=1)
- Speed: **offline**. On a Pentium IV 3.2 GHz with 2 GB RAM, unoptimised MATLAB takes about 60 s per 1004×1004 frame, of which 45 s is the shading map. Labelling, RBF evaluation, texture lookup and optical flow are in C++ — [EGSR 2006 PDF](https://diglib.eg.org/bitstream/handle/10.2312/EGWR.EGSR06.305-312/305-312.pdf?sequence=1)
- Extended in Scholz's 2007 Saarland dissertation (cloth capture and texture replacement, monocular and multi-camera) — [Dissertation PDF](https://jahrbib.sulb.uni-saarland.de/bitstream/20.500.11880/25942/1/Dissertation_2460_Scho_Volk_2007.pdf)

**Pilet, Lepetit & Fua: "Fast Non-Rigid Surface Detection, Registration and Realistic Augmentation" (IJCV 76(2):109-122, 2008; earlier CVPR 2005 "Real-time non-rigid surface detection")**
- Method:
  - Wide-baseline keypoint matching between a single **reference (frontal) image** of a textured surface and each input frame.
  - A 2D triangulated deformable mesh with smoothness constraints, plus a robust estimator with a coarse-to-fine schedule.
  - Tolerates more than 90% erroneous matches (the preprint says up to 95%).
  - [IJCV preprint](https://infoscience.epfl.ch/record/128417/files/PiletLF07.pdf); [Springer DOI](https://link.springer.com/doi/10.1007/s11263-006-0017-9)
- Speed: "10 frames per second on a 2.8 GHz PC" (detection in under 100 ms including acquisition), and 8-10 fps on a 2.3 GHz laptop — [IJCV preprint](https://infoscience.epfl.ch/record/128417/files/PiletLF07.pdf)
- Because each frame is processed independently, "we can find objects as soon as they become visible". The method is robust to partial occlusion "as long as enough [features] are found and matched" — [IJCV preprint](https://infoscience.epfl.ch/record/128417/files/PiletLF07.pdf)
- Relighting: a Lambertian ratio model, I_r = L_r·A and I_i = L_i·A, compares the registered reference image with the input to estimate per-pixel irradiance. The original pattern is then erased to a "blank but correctly shaded" surface, and the virtual pattern is warped and relit. RGB channels are processed independently — [IJCV preprint](https://infoscience.epfl.ch/record/128417/files/PiletLF07.pdf)
- Self-occlusion: computations use 2D meshes. The authors state that extending to 3D "should be key to handling even more severe self-occlusions than the ones shown in this paper" — [IJCV preprint](https://infoscience.epfl.ch/record/128417/files/PiletLF07.pdf)
- White & Forsyth criticise this approach:
  - Few reliable keypoints exist on flat-colour prints, especially in oblique views.
  - Boundaries are not tracked, so they oscillate.
  - The surface-energy smoothing is stiff.
  - Correspondence is not accurate enough for albedo-based irradiance.
  - [White & Forsyth TR](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2005/EECS-2005-4.pdf)
- EPFL CVLab hosts an "Augmenting Deformable Surfaces" project page — [EPFL CVLab](https://www.epfl.ch/labs/cvlab/research/surface/augmenting-deformable-surfaces)

**Bradley, Roth & Bose: "Augmented Clothing" (Graphics Interface 2005 poster) and "Augmented reality on cloth with realistic illumination" (Machine Vision and Applications 20, 2009 per Crossref DOI 10.1007/s00138-007-0108-9)**
- Setup: a live camera and a cloth or T-shirt with **circular coded fiducials**. Each has a black centre, a white ring and a 10-bit ring code, after Naimark & Foxlin. The cloth is **white**. Each target is one mesh vertex with known topology, and the mesh is rebuilt every frame from detected targets. "If a target is not found then the mesh is interpolated at that location, preventing holes." — [GI 2005 poster](https://www.cs.ubc.ca/~van/GI2005/Posters/gi_arcloth.pdf)
- Illumination: because the cloth is white, the grayscale input image *is* the shadow/shading texture. Markers are removed by online inpainting, and the result is multiplied over the augmentation in a second OpenGL pass. This reproduces self-shadows in wrinkles and cast shadows of a hand — [GI 2005 poster](https://www.cs.ubc.ca/~van/GI2005/Posters/gi_arcloth.pdf)
- Described as "real-time 2D augmentations on non-rigid objects". The poster gives no fps or hardware — [GI 2005 poster](https://www.cs.ubc.ca/~van/GI2005/Posters/gi_arcloth.pdf)
- The journal version's title and authors (with Bose) come from the Crossref listing — [Crossref](https://api.crossref.org/works/10.1007%2FS00138-007-0108-9)
- Distinct work: Bradley, Popa, Sheffer, Heidrich & Boubekeur, "Markerless Garment Capture" (SIGGRAPH 2008), is **not monocular**. It uses sixteen consumer HD cameras in a 360° ring, multi-view stereo per frame, temporally coherent parameterisation across incomplete geometries, and **template-based hole filling**. Its motivating application is changing a garment's texture in post-production — [Markerless Garment Capture PDF](https://www.cs.ubc.ca/labs/imager/tr/2008/MarkerlessGarmentCapture/MarkerlessGarmentCapture.pdf)

**Guskov: "Efficient tracking of regular patterns on non-rigid geometry" (ICPR 2002); Guskov & Zhukov "Direct pattern tracking on flexible geometry" (WSCG 2002); Guskov, Klibanov & Bryant "Trackable Surfaces" (SCA 2003)**
- ICPR 2002 tracks a regular grid pattern on cloth-like surfaces from single-camera video. It keeps the grid intact over long periods with little user interaction, and was tested on an actor in a specially marked T-shirt. It handled self-occlusion, self-shadowing and folding. DOI 10.1109/ICPR.2002.1048487 — [Unpaywall/IEEE record](https://unpaywall.org/10.1109%2FICPR.2002.1048487); [Sciweavers](https://www.sciweavers.org/node/25925)
- In WSCG 2002, individual squares are switched active or inactive by their own confidence values, which helps with self-occlusion — [WSCG paper PDF](https://otik.uk.zcu.cz/bitstream/11025/5979/1/E19.pdf) (via search summary)
- SCA 2003 proposes real-time non-rigid surface acquisition from **colour-identified quad markers**, which allow automatic correspondence and tracking initialisation — [EG DL: Trackable Surfaces](https://diglib.eg.org/items/239e92fe-5c0d-4178-98d6-3f1448a8ea7e)
- Bradley et al. note that Guskov's system targets motion capture and 3D recovery, not real-time augmentation with correct illumination — [GI 2005 poster](https://www.cs.ubc.ca/~van/GI2005/Posters/gi_arcloth.pdf)

**Salzmann, Moreno-Noguer, Lepetit & Fua: "Closed-Form Solution to Non-Rigid 3D Surface Registration" (ECCV 2008, pp. 581-594)**
- Recovers 3D shape of an inextensible surface from 3D-to-2D correspondences with a **reference configuration (template)**. Deformation is expressed as a linear combination of modes so that a closed-form solution is tractable — [mlanthology](https://mlanthology.org/eccv/2008/salzmann2008eccv-closed); [Springer](https://link.springer.com/chapter/10.1007/978-3-540-88693-8_43)

**Cushen & Nixon: "Markerless Real-Time Garment Retexturing From Monocular 3D Reconstruction" (IEEE ICSIPA 2011, Kuala Lumpur, Nov 2011)**
- The method combines AR with monocular 3D reconstruction and proposes a **hue-based segmentation** of garment cloth and printed texture. It is shown in an AR framework for real-time visualisation of a virtual garment in a real scene — [Southampton ePrints record](https://eprints.soton.ac.uk/273103) (via search summary; page 403 on direct fetch)
- Motivation: prior work "only recover[s] the 2D cloth layout" and "is less robust because it needs a special T-shirt colour" (this likely refers to Hilsmann/Bradley). The aim is to be consumer-practical, "unlike most related work which utilizes high-end cameras". Stated future work: "extending our global model and quantitative analysis" — [Southampton ePrints PDF](https://eprints.soton.ac.uk/273103/1/ICSIPA2011-Cushen-IEEEcertified.pdf) (via search snippet)

### Summary table (from the findings above; "?" = not verified)

| Method | Year / venue | Input requirements | Object | New / hidden surface | Speed / HW |
|---|---|---|---|---|---|
| Guskov | ICPR 2002, WSCG 2002, SCA 2003 | Printed grid / colour-coded quads | T-shirt / cloth | Per-square confidence on/off at self-occlusion; quads self-identify on reappearance | SCA 2003 "real-time" (fps ?) |
| Bradley, Roth (+Bose) | GI 2005 poster; MVA 2009 | Coded circular fiducials on **white** cloth | T-shirt | Missing markers are interpolated. Coded IDs re-acquire reappearing markers. Nothing outside the marker grid | "real-time" (fps/HW ?) |
| Pilet, Lepetit, Fua | CVPR 2005; IJCV 2008 | Textured surface + one frontal reference image | Shirt logo, paper, cloth | Per-frame detection re-finds parts as they become visible. Only the template area. 2D mesh, limited self-occlusion | 10 fps @ 2.8 GHz PC; 8-10 fps @ 2.3 GHz laptop |
| White & Forsyth | TR 2005; ECCV 2006 | Screen print (few flat colours) or custom triangle shirt; user-trained colour classifier | T-shirts, plastic bags | Coded triangles self-identify. Missing ones are linearly interpolated (causes pops). Frontal mode is not robust to occlusion | Timing not reported |
| Scholz & Magnor | EGSR 2006 | Tailored garment with printed colour-coded dots; manual segmentation | Dress, skirt, multi-panel | **Yes (best classical case):** codes give absolute texture coords per frame, plus forward/backward tracking for disocclusions and per-panel seams. Fold discontinuities are smoothed | Offline: ~60 s/frame (1004²), P4 3.2 GHz, MATLAB |
| Hilsmann & Eisert (+Schneider) | ICIP 2008 … C&G 2010 | Monocular; shirt region with texture template | Shirt (virtual mirror) | **No** new surface. External occluders are robust outliers; self-occlusion handled by mesh shrinking | "real-time" (fps/HW ?) |
| Hilsmann & Eisert pose-space | EG 2012; CGF 2013 | Pre-captured multi-pose image database | Garments | Unseen views come from database images interpolated in pose space | ? |
| Cushen & Nixon | ICSIPA 2011 | Markerless; consumer camera; hue segmentation | Garment / T-shirt | ? (abstract does not say) | "real-time" (fps/HW ?) |
| Bradley et al. (markerless capture) | SIGGRAPH 2008 | **16 cameras** (not monocular) | Garments | Template-based hole filling of unseen geometry | Offline |
| Salzmann et al. | ECCV 2008 | Textured template + correspondences | Paper/cloth sheets | Template only | ? |

### Inferences
- **No classical monocular method synthesises appearance for surface that was never observed.** "Handling new faces" in this literature means one of two things:
  - (i) Coded patterns let reappearing or newly visible patches identify their own UV coordinates: Guskov, Bradley/Roth, White & Forsyth's triangle shirt, Scholz & Magnor. Here the *new texture* is defined over the whole garment in UV space, so disoccluded surface gets correct texture immediately.
  - (ii) Per-frame template detection re-finds regions of a known 2D template as they come into view (Pilet). The template still bounds what can be textured.
- Methods that track by frame-to-frame flow without codes (Hilsmann) can only stretch or shrink an existing mesh. A region that enters from outside the template, such as the side of a torso as the person turns, gets no texture.
- Coded-pattern methods sidestep the "new faces" problem entirely. That benefit does not carry over to arbitrary unmarked video, which is why later work turned to 3D templates (Bradley 2008, multi-view) or learned priors.

### Gaps
- Cushen & Nixon fps, hardware, reconstruction model and occlusion handling were not verified (PDF blocked with 403).
- Bradley/Roth MVA journal fps and hardware were not verified. The Crossref listing was seen only via search results.
- Guskov SCA 2003 fps was not verified.
- Salzmann/Fua retexturing and occlusion specifics were not checked. Their later "sharply folding surfaces" and template-free work was not reviewed for time reasons.
- White, Crane & Forsyth "Capturing and animating occluded cloth" (SIGGRAPH 2007) appeared in searches ([CMU RI](https://www.ri.cmu.edu/publications/capturing-and-animating-occluded-cloth); [Keenan Crane project](https://www.cs.cmu.edu/~kmcrane/Projects/ClothCapture/)). It is directly about filling occluded cloth regions but was not opened. My understanding is that it is multi-camera, so it is likely out of monocular scope; this is unverified.
- TU Braunschweig "Monocular video augmentation" project page ([TU-BS](https://www.graphics.tu-bs.de/projects/monocular-video-augmentation)) was not opened.
- Code availability: no public code was found for any of these methods. Absence was not exhaustively confirmed.

## Q3. Which techniques transfer to a modern pipeline with learned masks?

### Takeaway
The most transferable ideas are:
1. **Multiplicative shading maps**: reference-ratio (Pilet), per-pixel brightness-scale parameters fit jointly with flow (Hilsmann), and grayscale-as-shading on light-coloured cloth (Bradley).
2. **Robust outlier/occlusion maps** that keep occluders in front of the inserted texture (Hilsmann C&G 2010).
3. **Mesh shrinking at self-occlusion boundaries** instead of folding (Hilsmann).
4. **Per-frame re-detection against a template**, which avoids drift and re-acquires surface as it reappears (Pilet, Scholz).
5. **Forward-backward consistency** for occlusion and disocclusion, plus spatio-temporal RBF smoothing (Scholz).

None of these supplies appearance for never-seen surface. For that, the classical answer is a UV-complete texture (coded patterns) or pre-captured views (pose-space IBR).

### Cited Findings
- Shading as a multiplicative field fit jointly with motion: I(x+D, t) = ψ(x)·I(x, t−1), mesh-parameterised and Laplacian-smoothed — [Hilsmann ICVSS poster](https://icvss.dmi.unict.it/icvss2009/Poster/Hilsmann_2009-05-08-06-46-08_ICVSSPosterHilsmann.pdf)
- Lambertian ratio relighting against a registered reference image, with RGB handled independently — [Pilet IJCV](https://infoscience.epfl.ch/record/128417/files/PiletLF07.pdf)
- Grayscale image used directly as the shadow texture on white cloth, with markers inpainted out — [Bradley GI 2005](https://www.cs.ubc.ca/~van/GI2005/Posters/gi_arcloth.pdf)
- Colour-classified irradiance that does not need pixel-accurate correspondence, because correspondence errors would otherwise ruin albedo-based irradiance — [White & Forsyth TR](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2005/EECS-2005-4.pdf)
- Robust estimator and dense occlusion map from local surface-patch colour models plus a global occluder colour model. Occluded pixels are excluded from estimation and occlude the virtual texture — [HU Berlin](https://informatik.hu-berlin.de/de/forschung/gebiete/viscom/res/retexturing); [Sciweavers C&G abstract](https://sciweavers.org/node/246330)
- Locally weighted smoothness makes the mesh shrink at self-occlusions, and the shrinkage itself yields an occlusion estimate — [HU Berlin](https://informatik.hu-berlin.de/de/forschung/gebiete/viscom/res/retexturing)
- Forward-backward KLT check (1 px) and bidirectional tracking over the whole sequence for occlusions and disocclusions; spatio-temporal thin-plate RBF for temporally smooth UVs — [Scholz & Magnor EGSR 2006](https://diglib.eg.org/bitstream/handle/10.2312/EGWR.EGSR06.305-312/305-312.pdf?sequence=1)
- Frame-by-frame detection finds the surface "as soon as [it] become[s] visible" — [Pilet IJCV](https://infoscience.epfl.ch/record/128417/files/PiletLF07.pdf)
- A 2D elastic model "has difficulty managing the very large apparent strains created by folds and occlusions" — [White & Forsyth TR](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2005/EECS-2005-4.pdf)

### Inferences
These are my synthesis for a pipeline that already has learned per-frame object masks (e.g. a SAM-style tracker):
- **Shading-map estimation (high transfer).** Inside the learned mask, estimate a smooth multiplicative luminance field. Options are the ratio to a reference-frame albedo along the flow (Pilet/Hilsmann), or simply low-passed luminance on light or uniform objects (Bradley). Multiply it onto the warped new texture. This gives most of the perceived 3D realism even with coarse geometry, which is White & Forsyth's central claim.
- **Learned masks replace colour models.** The Hilsmann occlusion map (colour models of patch and occluder) and the Scholz/Cushen manual or hue segmentation are exactly what a learned mask now supplies. The mask boundary also gives the alpha-blend border.
- **Mesh shrinking versus new surface.** With a 2D mesh warped by flow, use Hilsmann's locally reduced smoothness so the mesh compresses at the mask's occluding contour instead of folding over itself. But when the mask *grows* (new faces entering), a shrink-only mesh leaves those pixels untextured. A modern pipeline must add something classical monocular methods lacked:
  - (a) extend the UV map into new mask pixels by extrapolation (for example Scholz's global-support RBF, which the authors chose precisely for its "extrapolation and hole filling" capability);
  - (b) define the texture procedurally or as a UV-complete/tileable pattern so any new UV has a value (the analogue of the coded-pattern trick); or
  - (c) use 3D or pose priors (the Bradley 2008 template hole filling, or Hilsmann's pose-space database idea).
- **Per-frame re-registration against a keyframe/template** (Pilet, Scholz) limits drift and lets reappearing regions snap back to their correct UV. This argues for anchoring to a reference frame rather than only chaining frame-to-frame flow.
- **Forward-backward flow consistency** is a cheap, drop-in occlusion and disocclusion detector to flag pixels that need UV extrapolation rather than flow propagation.

### Gaps
- No classical paper found that quantitatively evaluates texture quality specifically on disoccluded or newly visible regions in monocular video.
- Learned-mask transfer suggestions are my inference, not reported results.
