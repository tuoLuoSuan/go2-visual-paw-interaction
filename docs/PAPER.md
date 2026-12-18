# Published paper and author materials

## Bibliographic information

**Constrained Monocular Vision-Guided Handshake Interaction for Quadruped Robots**

Liangbin Wu¹†, Shouchen Chen²†, Yihuang Zheng², Hongxin Chen² and Xiaowei Chen³*.

1. School of Information Engineering, Fujian Polytechnic of Water Conservancy and Electric Power, Fujian, China.
2. College of Computer and Cyber Security, Fujian Normal University, Fujian, China.
3. Fujian Provincial Key Laboratory of Network Security and Cryptology, College of Computer and Cyber Security, Fujian Normal University, Fujian, China.

† Liangbin Wu and Shouchen Chen contributed equally and share first authorship. * Corresponding author: Xiaowei Chen, chenxw@fjnu.edu.cn.

**Published in the CCICS 2026 proceedings** (manuscript CC178), *Journal of Physics: Conference Series*, **3366**(1), article 012011 (2026), IOP Publishing. DOI: [10.1088/1742-6596/3366/1/012011](https://doi.org/10.1088/1742-6596/3366/1/012011). EI Compendex and CPCI indexing for this article have not been verified.

The repository preserves the nine-page author version and its LaTeX source in [`docs/manuscript/`](manuscript/). The publisher’s version of record is separate. The acceptance letter, reviewer correspondence, registration materials and raw videos remain private.

## Paper versions

- [Published version of record (DOI)](https://doi.org/10.1088/1742-6596/3366/1/012011)

- [CC178 expanded nine-page PDF (author version)](manuscript/CC178_Expanded_JPCS_9pages.pdf)
- [LaTeX source package](manuscript/CC178_Expanded_LaTeX_Source.zip)

The expanded version adds implementation details, archived training settings, endpoint decision rules and a descriptive MLP/GRU distance figure. It does not add robot trials or change the ten-trial denominators. Cite the publisher’s version of record rather than the archived author PDF.

## What the paper reports

A GO2 EDU uses its built-in monocular RGB camera to detect a hand in a constrained interaction region. Image-space information drives a prone front-paw interaction controller, with execution gates and withdrawal handling. Ten consecutive prone attempts yielded observer-rated contact and a hold of at least 0.6 s in 10/10 segments, while logs support 9/10 clean executions and one tracking-error abort after observed contact. A separate standing demonstration and descriptive MLP/GRU checkpoint evaluation provide supplementary engineering context.

These observations do not establish unrestricted 3D reaching, stability improvement, contact-force accuracy, cross-user generalization or a general MLP-versus-GRU ranking.

## Result-to-material index

| Manuscript content | Public material | Interpretation |
|---|---|---|
| Prone observer contact / hold, 10/10 | [Observer annotation](../data/formal02/FORMAL-02_ANNOTATION.md) | One non-operator observer; not sensor ground truth |
| Prone clean execution, 9/10; trial 2 abort | [Raw records and logs](../data/formal02/README.md), [correction](../data/formal02/CORRECTION_RECORD.md) | Raw JSON error retained; correction sidecar governs derived status |
| Paw selection | [Observer annotation](../data/formal02/FORMAL-02_ANNOTATION.md) | Not measured from lateral view |
| MLP/GRU distance table | [Evaluation dataset](../data/policy_comparison/README.md), [checkpoint cards](../models/prone_comparison/MODEL_CARD.md) | Single training seed per architecture; unequal training origins |
| Standing extension | [FORMAL-03](../data/formal03_standing/README.md) | Separate qualitative execution evidence |
| Representative experiment photos | [Photo provenance](../figures/figure_photo_provenance.md) | Existing public frames, not a substitute for complete trial evidence |

The public figures and structured records support the claims in the manuscript. The PDF and source package above are the exact author-prepared nine-page build; repository figures remain separately indexed for code/data inspection.

## Citation

Wu, L., Chen, S., Zheng, Y., Chen, H., and Chen, X. (2026). *Constrained Monocular Vision-Guided Handshake Interaction for Quadruped Robots*. *Journal of Physics: Conference Series*, 3366(1), 012011. [https://doi.org/10.1088/1742-6596/3366/1/012011](https://doi.org/10.1088/1742-6596/3366/1/012011).

The machine-readable [CITATION.cff](../CITATION.cff) separates software attribution from the paper's author list. Its preferred citation describes the published proceedings paper.
