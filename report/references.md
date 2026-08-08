# References

IEEE numbered style. **The numbering is global across the whole report.** Chapter 1 cites
[1]–[5]; Chapter 2 introduces [21]–[46]; Chapter 3 cites the architecture and software
entries. When a chapter is edited, renumber here first and then fix the in-text markers,
never the other way round.

⚠ **This file is the drafting copy. The list that ships is the `references` array in
`build_docx.js`** — an edit has to be made in both.

**All entries were verified against the publisher record on 2026-08-08 and no [VERIFY]
markers remain.** The six that carried one are annotated below with what was found. One of
them, [17], turned out to hold a wrong author list rather than a missing detail — so a
[VERIFY] marker is not only a note about incompleteness, and any future one should be
cleared by checking, not by assuming.

`node build_docx.js` has no cross-check for this, so after any change run:

```bash
cd report && node -e "
const fs=require('fs');
const all=['ch2_content.js','ch3_content.js','ch4_content.js','appendix_content.js'].map(f=>fs.readFileSync(f,'utf8')).join('')
  + fs.readFileSync('build_docx.js','utf8').split('const references')[0];
const cited=new Set([...all.matchAll(/\[(\d+)\]/g)].map(m=>+m[1]).filter(n=>n>0&&n<100));
const n=fs.readFileSync('build_docx.js','utf8').match(/^  REF\(/gm).length;
const missing=[];for(let i=1;i<=n;i++) if(!cited.has(i)) missing.push(i);
console.log('refs:',n,'| never cited:',missing.join(', ')||'none',
            '| dangling:',[...cited].filter(x=>x>n).join(', ')||'none');
"
```

An IEEE reference list must contain only works actually cited, so **"never cited" must
come back empty**, and a dangling marker means a citation points past the end of the list.

---

## [1]–[20] — introduced in Chapter 1, and the architectures and software of Chapter 3

[1] World Health Organization, "Tuberculosis," *WHO Health Topics*. [Online]. Available:
https://www.who.int/health-topics/tuberculosis. [Accessed: Aug. 2026].

[2] World Health Organization, "Tuberculosis," *WHO Fact Sheets*, 2024 reporting year,
published in the *Global Tuberculosis Report 2025*. [Online]. Available:
https://www.who.int/news-room/fact-sheets/detail/tuberculosis. [Accessed: Aug. 2026].

[3] Centers for Disease Control and Prevention, "Combating Global Tuberculosis."
[Online]. Available:
https://www.cdc.gov/global-hiv-tb/php/our-approach/combatingglobaltb.html.
[Accessed: Aug. 2026].

[4] World Health Organization, *High priority target product profiles for new tuberculosis
diagnostics: report of a consensus meeting, 28–29 April 2014, Geneva, Switzerland*. Geneva,
Switzerland: WHO, 2014, document WHO/HTM/TB/2014.18. — the triage-test profile, whose
minimal requirement is 90% sensitivity at 70% specificity. ✅ **Verified 2026-08-08** —
this is the edition that sets the criterion Chapter 1 quotes. Note the WHO record spells
the title "High priority", unhyphenated.

[5] Y. Liu, Y.-H. Wu, Y. Ban, H. Wang, and M.-M. Cheng, "Rethinking Computer-Aided
Tuberculosis Diagnosis," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition
(CVPR)*, 2020, pp. 2646–2655. — **the TBX11K dataset paper.**

[6] Y. Liu, Y.-H. Wu, S.-C. Zhang, L. Liu, M. Wu, and M.-M. Cheng, "Revisiting
Computer-Aided Tuberculosis Diagnosis," *IEEE Trans. Pattern Analysis and Machine
Intelligence*, vol. 46, no. 4, pp. 2316–2332, 2024. — the extended journal version, and
**the source of SymFormer**. ✅ **Verified 2026-08-08** — author list, volume, issue and
page range all confirmed against the publisher record (DOI 10.1109/TPAMI.2023.3330825).

> ⚠⚠ **These are two different papers and conflating them is a real hazard.** The SymFormer
> results and the Table 7 benchmark that Chapters 2 and 4 quote come from **[6]**, not [5].
> A secondary summary consulted during this project attributed them to the CVPR paper *and*
> transcribed the `ALL` rows while labelling them without the evaluation setting — which
> would have understated every published baseline by 5–15 points. The numbers now in the
> report were read from [6]'s Table 7 directly. **Do not re-source them from a summary.**
> ⚠ The chapter text said "TPAMI 2023" in four places against this entry's 2024; corrected
> to 2024 on 2026-08-07. Volume 46 issue 4 is April 2024.

[7] S. Jaeger, S. Candemir, S. Antani, Y.-X. J. Wáng, P.-X. Lu, and G. Thoma, "Two public
chest X-ray datasets for computer-aided screening of pulmonary diseases," *Quantitative
Imaging in Medicine and Surgery*, vol. 4, no. 6, pp. 475–477, 2014. — Shenzhen and
Montgomery, used here as external test data.

[8] X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri, and R. M. Summers, "ChestX-ray8:
Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification
and Localization of Common Thorax Diseases," in *Proc. CVPR*, 2017, pp. 2097–2106. — the
NIH ChestX-ray14 corpus, and the source of the NLP-derived label caveat.

[9] H. Q. Nguyen *et al.*, "VinDr-CXR: An open dataset of chest X-rays with radiologist's
annotations," *Scientific Data*, vol. 9, no. 429, 2022.

[10] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal Loss for Dense Object
Detection," in *Proc. IEEE Int. Conf. Computer Vision (ICCV)*, 2017, pp. 2980–2988. —
RetinaNet.

[11] T.-Y. Lin, P. Dollár, R. Girshick, K. He, B. Hariharan, and S. Belongie, "Feature
Pyramid Networks for Object Detection," in *Proc. CVPR*, 2017, pp. 2117–2125.

[12] S. Ren, K. He, R. Girshick, and J. Sun, "Faster R-CNN: Towards Real-Time Object
Detection with Region Proposal Networks," in *NeurIPS*, 2015.

[13] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition,"
in *Proc. CVPR*, 2016, pp. 770–778.

[14] Ultralytics, "YOLOv8." [Online]. Available: https://github.com/ultralytics/ultralytics.
— ⚠ **YOLOv8 has no peer-reviewed paper.** It is a software release. Cite the repository
for the implementation and [26] for the methodology; do not cite a "YOLOv8 paper".

[15] J.-B. Grill *et al.*, "Bootstrap Your Own Latent: A New Approach to Self-Supervised
Learning," in *NeurIPS*, 2020. — BYOL.

[16] H. Sowrirajan, J. Yang, A. Y. Ng, and P. Rajpurkar, "MoCo-CXR: MoCo Pretraining
Improves Representation and Transferability of Chest X-ray Models," in *Proc. MIDL*, 2021.
— the grayscale-augmentation argument that ruled SimCLR out for this data.

[17] H. Sheng, L. Ma, J.-F. Samson, and D. Liu, "BarlowTwins-CXR: enhancing chest X-ray
abnormality localization in heterogeneous data with cross-domain self-supervised learning,"
*BMC Medical Informatics and Decision Making*, vol. 24, art. no. 126, 2024.
DOI: 10.1186/s12911-024-02529-9. — ⚠ **the single most important related work for this
project**; see Section 2.2.2.

> ⚠ **The author list was WRONG until 2026-08-08.** Both surfaces said "H. Sun *et al.*";
> the first author is **Haoyue Sheng**, and there are four authors, not enough for an
> *et al.* Corrected against PubMed 38755563 and the BMC record. This is the one entry
> where the [VERIFY] marker was hiding an actual error rather than a missing detail.

[18] P. Lakhani and B. Sundaram, "Deep Learning at Chest Radiography: Automated
Classification of Pulmonary Tuberculosis by Using Convolutional Neural Networks,"
*Radiology*, vol. 284, no. 2, pp. 574–582, 2017. — the 2017 result that ended the
hand-designed-feature era for TB CAD.

[19] E. Riba, D. Mishkin, D. Ponsa, E. Rublee, and G. Bradski, "Kornia: an Open Source
Differentiable Computer Vision Library for PyTorch," in *Proc. WACV*, 2020, pp. 3674–3683.
✅ **Verified 2026-08-08** — page range added from the CVF open-access proceedings.

[20] A. Paszke *et al.*, "PyTorch: An Imperative Style, High-Performance Deep Learning
Library," in *NeurIPS*, 2019.

---

## [21]–[46] — introduced in Chapter 2, in the order the chapter presents them

Added 2026-08-07. Bibliographic details were confirmed against the publisher or the
primary record for every entry, **including [38], which was located on 2026-08-08** — see
the note on that entry.

### §2.1.1 — history

[21] K. Murphy, S. S. Habib, S. M. A. Zaidi, S. Khowaja, A. Khan, J. Melendez, E. T.
Scholten, F. Amad, S. Schalekamp, M. Verhagen, R. H. H. M. Philipsen, A. Meijers, and
B. van Ginneken, "Computer aided detection of tuberculosis on chest radiographs: An
evaluation of the CAD4TB v6 system," *Scientific Reports*, vol. 10, art. no. 5492, 2020.
— an independent evaluation rather than the vendor page, as Section 2.1.1 needed.

### §2.1.2 — datasets

[22] C. Pan, G. Zhao, J. Fang, B. Qi, J. Liu, C. Fang, D. Zhang, J. Li, and Y. Yu,
"Computer-aided Tuberculosis Diagnosis with Attribute Reasoning Assistance," in *Proc.
MICCAI*, 2022. — the TBX-Att attribute dataset. Also arXiv:2207.00251.

[23] S. Kozlovski, V. Dicente Cid, V. Kovalev, and H. Müller, "Overview of
ImageCLEFtuberculosis 2022 — CT-based Caverns Detection and Report," in *CLEF 2022 Working
Notes*, CEUR Workshop Proceedings, vol. 3180, 2022.

### §2.1.3 — detector architectures

[24] R. Girshick, J. Donahue, T. Darrell, and J. Malik, "Rich Feature Hierarchies for
Accurate Object Detection and Semantic Segmentation," in *Proc. CVPR*, 2014, pp. 580–587.
— R-CNN.

[25] R. Girshick, "Fast R-CNN," in *Proc. ICCV*, 2015, pp. 1440–1448.

[26] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You Only Look Once: Unified,
Real-Time Object Detection," in *Proc. CVPR*, 2016, pp. 779–788.

[27] W. Liu, D. Anguelov, D. Erhan, C. Szegedy, S. Reed, C.-Y. Fu, and A. C. Berg, "SSD:
Single Shot MultiBox Detector," in *Proc. ECCV*, 2016, pp. 21–37.

[28] W. Yang, S. Gao, H. Zhang, H. Yu, M. Xu, P. Chong, W. Zhang, H. Wang, W. Zhang, and
A. Qian, "PtbNet: Based on Local Few-Shot Classes and Small Objects to Accurately Detect
PTB," *IEEE Trans. Medical Imaging*, vol. 43, no. 12, pp. 4331–4343, 2024.

[29] D. Capellán-Martín, J. J. Gómez-Valverde, D. Bermejo-Peláez, and M. J.
Ledesma-Carbayo, "A Lightweight, Rapid and Efficient Deep Convolutional Network for Chest
X-Ray Tuberculosis Detection," in *Proc. IEEE Int. Symp. Biomedical Imaging (ISBI)*, 2023.
— LightTBNet. Also arXiv:2309.02140.

### §2.1.4 — transformer and state-space lines

[30] A. Dosovitskiy *et al.*, "An Image is Worth 16×16 Words: Transformers for Image
Recognition at Scale," in *Proc. ICLR*, 2021. — the Vision Transformer.

[31] Z. Liu, Y. Lin, Y. Cao, H. Hu, Y. Wei, Z. Zhang, S. Lin, and B. Guo, "Swin
Transformer: Hierarchical Vision Transformer using Shifted Windows," in *Proc. ICCV*,
2021, pp. 10012–10022.

[32] N. Carion, F. Massa, G. Synnaeve, N. Usunier, A. Kirillov, and S. Zagoruyko,
"End-to-End Object Detection with Transformers," in *Proc. ECCV*, 2020, pp. 213–229. —
DETR.

[33] X. Zhu, W. Su, L. Lu, B. Li, X. Wang, and J. Dai, "Deformable DETR: Deformable
Transformers for End-to-End Object Detection," in *Proc. ICLR*, 2021.

[34] A. Gu, K. Goel, and C. Ré, "Efficiently Modeling Long Sequences with Structured State
Spaces," in *Proc. ICLR*, 2022. — S4.

[35] A. Gu and T. Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces,"
arXiv:2312.00752, 2023.

[36] L. Zhu, B. Liao, Q. Zhang, X. Wang, W. Liu, and X. Wang, "Vision Mamba: Efficient
Visual Representation Learning with Bidirectional State Space Model," in *Proc. ICML*,
2024.

[37] Y. Liu, Y. Tian, Y. Zhao, H. Yu, L. Xie, Y. Wang, Q. Ye, and Y. Liu, "VMamba: Visual
State Space Model," in *NeurIPS*, 2024.

[38] J. Huang, G. Jiao, S. Wu, Y. Yang, S. Luo, and Y. Wu, "TB-YOLO-Mamba: a lightweight
deep learning framework based on state space models for Mycobacterium tuberculosis
detection," *Physica Scripta*, vol. 100, no. 10, art. no. 105029, 2025.
DOI: 10.1088/1402-4896/ae116d. — a state-space detector for bacilli in sputum smear
images, **not radiographs**; Section 2.1.4 says so explicitly.

> ✅ **SOURCED 2026-08-08 — the 08-07 "unsourceable" verdict was wrong, and so was the
> plan to delete it.** Web search kept describing the method without ever returning the
> paper; a **Crossref bibliographic query** found it immediately. Worth remembering: when
> a search engine can describe a work but never links it, query Crossref or the DOI
> registry directly before concluding it does not exist.
>
> All three figures the report quotes were then checked **against the publisher's own
> abstract** and are correct: average accuracy **87.2%**, parameters **−20%**, FLOPs
> **−13%**, and the C2f-Faster / TB-YOLO-VSS / Coordinate-Attention design is as described.
> So `docs/new_notes/` was **right** here — its SymFormer error did not propagate to this
> entry. Section 2.1.4 and the Table 2.4 row both stand.

### §2.1.5 — self-supervised pretraining

[39] T. Chen, S. Kornblith, M. Norouzi, and G. Hinton, "A Simple Framework for Contrastive
Learning of Visual Representations," in *Proc. ICML*, 2020. — SimCLR.

[40] K. He, H. Fan, Y. Wu, S. Xie, and R. Girshick, "Momentum Contrast for Unsupervised
Visual Representation Learning," in *Proc. CVPR*, 2020, pp. 9729–9738. — MoCo.

[41] J. Zbontar, L. Jing, I. Misra, Y. LeCun, and S. Deny, "Barlow Twins: Self-Supervised
Learning via Redundancy Reduction," in *Proc. ICML*, 2021.

### §2.2.3 — comparative table

[42] D. Musinguzi, A. Katumba, and S. Murindanyi, "PaliGemma-CXR: a multi-task multimodal
model for tuberculosis chest X-ray interpretation," *BMC Artificial Intelligence*, vol. 1,
art. no. 7, 2025. DOI: 10.1186/s44398-025-00008-3. Also arXiv:2503.00171.
✅ **Verified 2026-08-08** — volume 1 (the journal's first), article 7. It is an
article-numbered journal, so there is no page range to give.

### §2.3 — research gap 4

[43] W. Chokchaithanakul, P. Punyabukkana, and E. Chuangsuwanich, "Adaptive Image
Preprocessing and Augmentation for Tuberculosis Screening on Out-of-Domain Chest X-Ray
Dataset," *IEEE Access*, vol. 10, pp. 132144–132152, 2022. — **the nearest prior art to
the learnable photometric front-end.** It fixes an adaptive pipeline in advance; ours is
trained by gradient descent on the detection loss. Citing it is what keeps the novelty
claim in Section 2.3 narrow and defensible.

[44] E. D. Cubuk, B. Zoph, D. Mané, V. Vasudevan, and Q. V. Le, "AutoAugment: Learning
Augmentation Strategies from Data," in *Proc. CVPR*, 2019, pp. 113–123.

[45] Y. Li, G. Hu, Y. Wang, T. Hospedales, N. M. Robertson, and Y. Yang, "DADA:
Differentiable Automatic Data Augmentation," in *Proc. ECCV*, 2020.

[46] R. Hataya, J. Zdenek, K. Yoshizoe, and H. Nakayama, "Faster AutoAugment: Learning
Augmentation Strategies Using Backpropagation," in *Proc. ECCV*, 2020.

---

## Not cited — deliberately

These are in the reading list and are **not** in the shipped list, because nothing in the
report names them. Full details are in [docs/literature.md](../docs/literature.md). Add an
entry only together with an in-text citation.

Attention Is All You Need (Vaswani et al. 2017) · VGG (Simonyan & Zisserman 2015) ·
Batch Normalization (Ioffe & Szegedy 2015) · EfficientNet (Tan & Le 2019) ·
ConvNeXt (Liu et al. 2022) · Mask R-CNN (He et al. 2017) · YOLOv2/v3/v4/v7 ·
FCOS (Tian et al. 2019) · DINO (Caron et al. 2021) · MAE (He et al. 2022) ·
CheXNet (Rajpurkar et al. 2017).

⚠ **FCOS appears in Table 2.1 as a transcribed row of the published benchmark, not as a
work this report discusses.** That is why it carries no citation. If Chapter 2 ever
discusses it, it needs one.
