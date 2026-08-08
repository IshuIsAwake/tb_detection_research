/**
 * Appendices A–D.
 *
 * Receives the block helpers from build_docx.js, like the chapter modules, so
 * there is one definition of each helper and one place to change formatting.
 *
 * report/*.md has no drafting copy of the appendices — they were written
 * straight into this module on 2026-08-08, because their content is a
 * transcription of files in the repository rather than argued prose.
 *
 * ⚠ The reserved-identifier listing in Appendix B was generated from the
 * frozen partition file, not typed:
 *
 *   ~/miniconda3/envs/ai_env/bin/python -c "
 *   import json
 *   d=json.load(open('yolo_datasets/splits.json'))
 *   for k in ['sick','healthy']:
 *       ids=sorted(d['blackbox_negative_ids'][k])
 *       for i in range(0,len(ids),10): print('  '.join(ids[i:i+10]))"
 *
 * It is pasted here rather than read at build time on purpose: yolo_datasets/
 * is declared rebuildable and safe to delete, and the report must still build
 * from a clean checkout. If the two ever disagree, splits.json is the
 * authority and this listing is the stale copy.
 *
 * Numbered-list instances: Chapter 1 uses 0–2, Chapter 3 uses 20+, Chapter 2
 * uses 30–31, Chapter 5 uses 40. This module uses none.
 */

module.exports = function appendices({ H2, H3, P, BULLET, TABLE, MONO, SPACER }) {
  return [
    // ── APPENDIX A ───────────────────────────────────────────────────────────
    H2("Appendix A: Dataset Description"),
    P("Section 3.4.1 gives the decision-relevant summary of the dataset survey. This appendix is the survey itself, in the form it was written before any model was trained. It is included because the choice of dataset determined the shape of the entire project, and because two of the eight entries were rejected for reasons that a reader may reasonably want to check.", { lead: true }),
    P("Eight public chest radiograph sources were examined. For each, the questions asked were the same: does it carry tuberculosis labels, does it carry spatial annotation, who produced the annotation, and can it be obtained without a data use agreement."),

    H3("A.1  TBX11K — the Primary Dataset"),
    P("11,200 frontal chest radiographs distributed at 512 × 512, split by the authors into 6,600 training, 1,800 validation and 3,302 test images. The test ground truth is withheld for an online competition server, so the 8,400 images with public labels are all that this work could use.", { lead: true }),
    P("Roughly 800 images carry a tuberculosis diagnosis and 1,211 lesion boxes are annotated across 799 of them. Annotation was performed by two radiologists and double-checked."),
    // ⚠ The class names are set as a MONO block rather than run into the prose.
    // "ObsoletePulmonaryTuberculosis" is 29 characters and cannot hyphenate, so
    // in a justified line it stretches the spaces around it into a river.
    P("The annotation file declares three lesion categories and populates two of them:"),
    ...MONO([
      "0   ActiveTuberculosis",
      "1   ObsoletePulmonaryTuberculosis",
      "    PulmonaryTuberculosis      declared, never populated",
    ]),
    P("**This is the only public dataset that carries both bounding boxes and tuberculosis subtype labels.** Every other source below offers one or the other. That single fact is why this project studies detection at all, and why no amount of dissatisfaction with TBX11K could be answered by changing dataset."),
    P("Two properties of the distribution are recorded in Section 3.4.2 because they are traps rather than statistics: the box coordinates must be read from the COCO annotation file rather than the VOC XML, and one tuberculosis image carries no boxes and is therefore not a detection positive."),

    H3("A.2  Shenzhen Hospital Chest X-ray Set"),
    P("336 tuberculosis images and a comparable number of normals, collected at Shenzhen No. 3 People's Hospital and released by the U.S. National Library of Medicine. The original release carries an image-level tuberculosis or normal label and nothing spatial.", { lead: true }),
    P("Pixel-level masks covering 19 lesion types were added later by a separate research group, which makes this the first public source with pixel-level tuberculosis annotation. Those masks were not used here: the task is detection, the masks cover a different image set than the one bundled with TBX11K, and the bundled copy is what could be verified disjoint from the frozen partition."),
    P("**Used here as an external test set.** Its value for this project turned out to be higher than expected, for a reason that had nothing to do with its annotation: it carries tuberculosis and normal images from a single hospital, so the image-level label cannot be predicted from acquisition provenance. Section 4.11 explains why that property is what makes the principal result of this study measurable at all."),

    H3("A.3  Montgomery County Chest X-ray Set"),
    P("58 tuberculosis images and 80 normals from a tuberculosis screening programme in Montgomery County, Maryland, also released by the National Library of Medicine, at approximately 4,000 × 4,900 pixels in the original release. It carries an image-level label and hand-drawn lung field masks, but no lesion annotation.", { lead: true }),
    P("It is the conventional external test set in the tuberculosis literature and the reference set for lung field segmentation. It is small enough that a result on it alone would not carry much weight, which is why the external evaluation in Section 4.11 reports it alongside two other sources rather than on its own."),

    H3("A.4  NIAID TB Portals"),
    P("More than 5,000 chest radiographs and computed tomography studies, with genomic data, drug resistance profiles and clinical records attached. Approximately 22 per cent carry finding-level manual annotation; the remainder are image-level. Human and machine-generated annotations are stored separately, which is good practice and unusual.", { lead: true }),
    P("**Not used — access.** It requires a data use agreement that could not be obtained inside this project's timeline. This is the richest source surveyed and its exclusion is a limitation of the work rather than a judgement about the data. Section 5.4 lists obtaining it as the first thing a continuation should do."),

    H3("A.5  NIAID TB Lesion Segmentation Repository"),
    P("Approximately 6,328 pixel-level tuberculosis lesion masks derived from the TB Portals collection, making it by a wide margin the largest tuberculosis segmentation dataset available. Pretrained weights are distributed freely even though the underlying images sit behind the same data use agreement as A.4.", { lead: true }),
    P("**Not used — access, and one annotator.** Beyond the agreement, the masks were produced by a single annotator. For a dataset whose entire purpose is to define where a lesion is, a single reader gives no way to separate lesion boundaries from that reader's habits, and there is no inter-annotator agreement figure to quote."),

    H3("A.6  NIH ChestX-ray14"),
    P("112,120 frontal radiographs at 1024 × 1024 with image-level labels for 14 thoracic findings. Approximately 880 images carry boxes. **It has no tuberculosis label at all.**", { lead: true }),
    P("Its labels are extracted from free-text radiology reports by a natural-language pipeline rather than read from the images, with an estimated 5 to 10 per cent label noise, and the published partitions have documented patient-level overlap."),
    P("**Used here for self-supervised pretraining only, where the labels are never read.** That is the whole justification. A self-supervised objective consumes pixels and ignores annotation, so both defects — label noise and label-based partition leakage — are irrelevant to the use it is put to. It should not be read as an endorsement of the labels, and no result in this report depends on them."),

    H3("A.7  VinDr-CXR"),
    P("18,000 radiographs with radiologist-drawn bounding boxes for 14 abnormality classes. Three radiologists annotated each training image and a five-reader consensus was used for the test set. This is the highest annotation quality of any public chest radiograph dataset examined.", { lead: true }),
    P("It carries no tuberculosis label, but the findings it does carry — consolidation, nodule, infiltration, pleural thickening — are the radiographic manifestations through which tuberculosis is read."),
    P("**Used here for supervised detection pretraining.** The 3,000 test images have no public annotation and were dropped rather than treated as negatives, which leaves 15,000 images, of which 4,394 carry boxes. Section 4.12 records the concern that pretraining on generic abnormality may teach a model to find any lesion and not to judge that a lesion is tuberculosis, and reports it as an underpowered hypothesis rather than a finding."),

    H3("A.8  Rahman / Kaggle Tuberculosis Database"),
    P("3,500 tuberculosis and 3,500 normal images with image-level labels only, of which 700 are freely downloadable and the remainder require the NIAID agreement.", { lead: true }),
    P("**Not used — it is compiled rather than collected.** Its tuberculosis images come from NIAID TB Portals, the Belarus programme, and the two National Library of Medicine sets already described; its normals come from those sets and the RSNA pneumonia challenge. It introduces no annotation type and no images that the constituent sources do not already provide, so including it would have counted the same data twice. It is also commonly described in the literature as the NIAID dataset, which is misleading — roughly 56 of its images come directly from NIAID."),
    SPACER(),
    P("**One conclusion from the survey is load-bearing and is repeated in Section 3.4.3.** No public source carries tuberculosis images and sick-but-not-tuberculosis images from a single acquisition pipeline. Every free source pairs tuberculosis against normal. That is why the external evaluation in Section 4.11 can only test the easier of the two contrasts, and it is stated as a limitation rather than worked around."),

    // ── APPENDIX B ───────────────────────────────────────────────────────────
    H2("Appendix B: Composition of the Frozen Partition"),
    P("The partition described in Section 3.4.4 is stored as a single file, yolo_datasets/splits.json, which is written once and never regenerated. This appendix gives its contents in full so that any number in Chapter 4 can be checked against the exact images it was computed on.", { lead: true }),

    H3("B.1  Counts"),
    ...TABLE("B.1", "The frozen partition in full. The 799 positives are the TBX11K images that carry at least one lesion box; the 240 negatives are reserved from the roughly 3,800 available in each group.",
      ["Partition", "Group", "Images", "Role"],
      [
        ["Train", "TB positives", "559", "Detector training"],
        ["Validation", "TB positives", "119", "Checkpoint selection only"],
        ["Sealed test", "TB positives", "121", "All reported detection AP"],
        ["Sealed test", "Sick, not TB", "120", "Screening specificity"],
        ["Sealed test", "Healthy", "120", "Screening specificity"],
        ["**Sealed test total**", "", "**361**", "**Never trained on**"],
      ], [2.2, 2.2, 1.4, 3.2]),
    P("The positives are split 70 / 15 / 15, stratified by lesion composition — whether an image carries active lesions, obsolete lesions, or both — so that all three partitions contain each combination in proportion.", { lead: true }),
    P("**The validation set selects a checkpoint and does nothing else.** No model in this report is compared against another on validation. Section 3.6.7 states the reason: with 119 images the validation figure moves by more than the effect sizes being measured, so choosing between models on it would be choosing on noise."),

    H3("B.2  The Leakage Rule"),
    P("The following rule is stored inside the partition file itself, as a string field, so that it travels with the data rather than living only in documentation:", { lead: true }),
    ...MONO([
      "blackbox_negative_ids are RESERVED. Any future experiment",
      "adding negatives to TRAINING must exclude these 240 ids",
      "(draw from the other ~3680 sick / ~3680 healthy). Reusing",
      "them in training leaks the sealed test set.",
    ]),
    P("The rule exists because the detector in this work trains on positives only, so the 240 negatives are currently unused by training and would be an obvious place for a later experiment to draw from. Drawing from them would put sealed test images into training without any error being raised and without any obvious symptom, and every specificity figure in Chapter 4 would silently become invalid."),

    H3("B.3  Reserved Negative Identifiers"),
    P("The 240 reserved identifiers are listed here in full. An identifier beginning with s comes from the sick-but-not-tuberculosis folder and one beginning with h from the healthy folder; both are TBX11K stem names.", { lead: true }),
    P("**120 sick, not tuberculosis:**"),
    ...MONO([
      "s0006  s0023  s0058  s0081  s0133  s0162  s0166  s0204  s0312",
      "s0331  s0347  s0358  s0390  s0507  s0543  s0557  s0565  s0587",
      "s0608  s0640  s0648  s0681  s0828  s0836  s0871  s1063  s1087",
      "s1124  s1134  s1139  s1148  s1166  s1228  s1229  s1243  s1244",
      "s1340  s1433  s1446  s1523  s1528  s1610  s1622  s1704  s1756",
      "s1776  s1829  s1845  s1866  s1925  s1942  s1943  s2008  s2034",
      "s2035  s2061  s2110  s2137  s2140  s2158  s2163  s2211  s2310",
      "s2461  s2543  s2571  s2585  s2595  s2600  s2601  s2923  s2929",
      "s2935  s2983  s2997  s3049  s3053  s3059  s3070  s3122  s3246",
      "s3303  s3340  s3463  s3493  s3553  s3584  s3641  s3673  s3736",
      "s3760  s3763  s3780  s3789  s3833  s3841  s3914  s3943  s3995",
      "s4008  s4044  s4079  s4226  s4233  s4238  s4248  s4251  s4272",
      "s4383  s4421  s4447  s4542  s4634  s4654  s4681  s4696  s4701",
      "s4821  s4832  s4923",
    ]),
    P("**120 healthy:**"),
    ...MONO([
      "h0012  h0041  h0042  h0046  h0053  h0104  h0234  h0246  h0319",
      "h0356  h0357  h0387  h0408  h0426  h0430  h0454  h0503  h0517",
      "h0530  h0600  h0715  h0748  h0867  h0909  h0958  h0961  h0998",
      "h1004  h1009  h1078  h1129  h1288  h1310  h1418  h1443  h1459",
      "h1490  h1505  h1536  h1559  h1564  h1573  h1702  h1723  h1763",
      "h1781  h1783  h1827  h2117  h2124  h2179  h2195  h2217  h2229",
      "h2246  h2309  h2349  h2369  h2404  h2406  h2434  h2466  h2467",
      "h2505  h2565  h2577  h2592  h2625  h2665  h2683  h2732  h2741",
      "h2762  h2904  h2959  h2993  h3016  h3082  h3101  h3132  h3152",
      "h3222  h3231  h3285  h3316  h3381  h3483  h3510  h3576  h3583",
      "h3609  h3652  h3757  h3837  h3845  h3850  h3920  h3955  h4046",
      "h4057  h4068  h4144  h4162  h4211  h4260  h4287  h4335  h4361",
      "h4381  h4434  h4612  h4720  h4768  h4821  h4828  h4841  h4864",
      "h4865  h4870  h4958",
    ]),
    P("The 799 positive identifiers are not listed here, because at that length a printed list is not something a reader can usefully check. They are in the partition file in the repository (Appendix D)."),

    H3("B.4  Why the File Is Never Regenerated"),
    P("Section 3.4.4 states that the partition file must never be rebuilt. The reason is worth stating precisely, because it looks like a matter of convention and is not.", { lead: true }),
    P("The stratified split seeds its shuffle from the hash of a stratum name, and Python randomises string hashing per process unless the seed is fixed before the interpreter starts. Measured on three consecutive runs on one machine, the same key hashed to 186, 201 and 516. A rebuild therefore deals a different partition, and images sealed on one machine become training data on another. Nothing raises an error when this happens."),
    P("The build path guards against it with an explicit halt rather than a comment, enabled by an environment variable that is set on every remote run:"),
    ...MONO([
      "if os.environ.get(\"TB_REQUIRE_SPLITS\") == \"1\":",
      "    raise SystemExit(",
      "        \"TB_REQUIRE_SPLITS=1 and no splits.json ...\"",
      "        \"Refusing to build one: a rebuild does NOT \"",
      "        \"reproduce the frozen split, so this run would \"",
      "        \"use a different sealed test set than every \"",
      "        \"recorded result.\")",
    ]),
    P("This is the pattern used throughout the codebase: where a mistake would be silent, the code stops rather than continuing with a plausible-looking wrong answer."),

    // ── APPENDIX C ───────────────────────────────────────────────────────────
    H2("Appendix C: Source Code Excerpts"),
    P("Three excerpts, chosen because each one is a place where a plausible alternative implementation would have produced different numbers throughout Chapter 4. They are lightly reformatted to fit the page and are otherwise as they run.", { lead: true }),

    H3("C.1  The Scoring Path"),
    P("Section 3.6.2 states that average precision here is the 101-point interpolated convention used by the COCO evaluation tools and by the TBX11K paper, and Section 4.2 shows that the alternative convention shifts scores by a model-dependent amount that cannot be corrected by subtracting a constant. This is the loop that makes the difference:", { lead: true }),
    ...MONO([
      "tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)",
      "rec  = tp_c / npos",
      "prec = tp_c / np.maximum(tp_c + fp_c, 1e-12)",
      "",
      "ap = 0.0",
      "for t in np.linspace(0, 1, 101):",
      "    p = prec[rec >= t].max() if np.any(rec >= t) else 0.0",
      "    ap += p / 101",
    ]),
    P("The behaviour that matters is on the last line of the loop body. Where a model never reaches recall t, the precision contributed is zero. The library convention used by the other detector framework in this study instead interpolates out to recall 1.0 with sentinel values, which pays a model a nonzero contribution over recall it never achieved. That systematically flatters low-recall models, which is why the gap between the two conventions is larger for the weaker detectors than for the stronger ones."),
    P("**Every number compared against published work in this report is produced by this function**, on cached predictions, so that a comparison between two models is never also a comparison between two scoring implementations."),

    H3("C.2  Partition Construction"),
    P("The stratified deal described in Section 3.4.4 and Appendix B.4:", { lead: true }),
    ...MONO([
      "for sig in sorted(stems_by_sig):",
      "    bucket = sorted(stems_by_sig[sig])",
      "    random.Random(",
      "        seed * 31 + hash(sig) % 997",
      "    ).shuffle(bucket)",
    ]),
    P("Both the outer iteration and the bucket are sorted before anything random happens, so the only source of run-to-run variation is the hash term inside the seed — which is exactly the term that is not stable across processes. The negatives are drawn by a separate path that does not hash, seeding from a fixed integer instead, which is why the negative selection would reproduce and the positive deal would not."),
    P("The file is written through a temporary path and moved into place, so a partition file that exists is always complete:"),
    ...MONO([
      "tmp = S.SPLITS_JSON.with_suffix(\".json.tmp\")",
      "tmp.write_text(json.dumps(out, indent=2))",
      "tmp.replace(S.SPLITS_JSON)          # atomic",
    ]),

    H3("C.3  The Learnable Photometric Front-End"),
    P("Section 3.5.2 describes the front-end as three scalar parameters trained by the detection loss. The parameterisation is the part worth showing, because it is what makes the measured result in Section 4.7 interpretable:", { lead: true }),
    ...MONO([
      "self.raw_gamma    = nn.Parameter(torch.zeros(()))",
      "self.raw_contrast = nn.Parameter(torch.zeros(()))",
      "self.raw_sharpen  = nn.Parameter(torch.zeros(()))",
      "",
      "@property",
      "def gamma(self):",
      "    return torch.exp(",
      "        GAMMA_LOG_MAX * torch.tanh(self.raw_gamma))",
    ]),
    P("Two properties follow from those eight lines. Because a hyperbolic tangent of zero is zero and the exponential of zero is one, **all three parameters initialised at zero make the module exactly the identity**, so a run with the front-end attached and a run without it start from the same transform and any difference between them is something the front-end learned. And because the tangent bounds the exponent, the transform cannot run away to a degenerate setting during training — gamma and contrast stay inside a factor of 1.5 either way."),
    P("**That is what allowed Section 4.7 to report a null cleanly rather than as a failure to converge.** The learned values settled within one per cent of the identity at a stationary point, which is a measurement that the module found nothing to gain, and not a measurement that it diverged or was still moving when training stopped."),
    P("One implementation detail is recorded in the source with a warning marker because it cost a training run. The gamma adjustment raises the image to a power, and the derivative of that with respect to the exponent is undefined at zero, so the input is clamped away from zero before the power is applied and not after:"),
    ...MONO([
      "# clamp BEFORE the pow: d/dgamma at x == 0 is NaN",
      "x = kornia.enhance.adjust_gamma(",
      "        x.clamp(min=_EPS, max=1.0), self.gamma)",
    ]),
    P("Chest radiographs have large exactly-black borders, so this is not an edge case on this data. It is the common case."),
  ];
};
