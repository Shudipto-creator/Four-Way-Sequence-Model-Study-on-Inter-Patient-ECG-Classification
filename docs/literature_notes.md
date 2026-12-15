# Literature notes

Only references with a stable bibliographic record or primary dataset documentation are listed here. Claims are restricted to what each source supports.

## ECG data and inter-patient evaluation

### De Chazal, O'Dwyer, and Reilly (2004)
**Citation:** Philip de Chazal, Maria O'Dwyer, Richard B. Reilly. "Automatic Classification of Heartbeats Using ECG Morphology and Heartbeat Interval Features." IEEE Transactions on Biomedical Engineering 51(7), 1196-1206, 2004. DOI: 10.1109/TBME.2004.827359.
**Use:** Source for the commonly used MIT-BIH DS1/DS2 record partition and AAMI five-class heartbeat framing. The abstract reports an independent test set of 22 recordings and approximately 50,000 beats.
**Important qualification:** the conventional record split is not strictly subject-disjoint because records 201 and 202 are from one subject. See protocol amendment A1.
**Verification:** PubMed record and DOI metadata. https://pubmed.ncbi.nlm.nih.gov/15248536/

### Moody and Mark (2001)
**Citation:** George B. Moody and Roger G. Mark. "The impact of the MIT-BIH Arrhythmia Database." IEEE Engineering in Medicine and Biology Magazine 20(3), 45-50, 2001. DOI: 10.1109/51.932724.
**Use:** Background on the MIT-BIH database and its role as an ECG benchmark.
**Verification:** bibliographic metadata should be rechecked before final submission.

### Goldberger et al. (2000)
**Citation:** Ary L. Goldberger et al. "PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals." Circulation 101(23), e215-e220, 2000. DOI: 10.1161/01.CIR.101.23.e215.
**Use:** Dataset repository and access context.
**Verification:** PubMed/PhysioNet references should be rechecked before final report.

### Wagner et al. (2020)
**Citation:** Patrick Wagner et al. "PTB-XL, a large publicly available electrocardiography dataset." Scientific Data 7, 154, 2020. DOI: 10.1038/s41597-020-0495-6.
**Use:** Source for PTB-XL record count, 10-second 12-lead recordings, metadata, and patient identifiers.
**Verification:** Nature Scientific Data article. https://www.nature.com/articles/s41597-020-0495-6

### Strodthoff et al. (2021)
**Citation:** Nils Strodthoff et al. "PTB-XL, a large publicly available electrocardiography dataset." (Benchmarking study / reference implementation, exact bibliographic title and venue must be confirmed before final citation.)
**Use:** Reference implementation for superclass aggregation and benchmark splits. Do not cite this note as a final verified reference until the exact publication record is confirmed.
**Status:** bibliographic details require verification.

## Sequence models

### Hochreiter and Schmidhuber (1997)
**Citation:** Sepp Hochreiter and Jürgen Schmidhuber. "Long Short-Term Memory." Neural Computation 9(8), 1735-1780, 1997. DOI: 10.1162/neco.1997.9.8.1735.
**Use:** LSTM cell and gating background.

### Vaswani et al. (2017)
**Citation:** Ashish Vaswani et al. "Attention Is All You Need." Advances in Neural Information Processing Systems 30, 2017.
**Use:** Transformer self-attention and the quadratic sequence-length cost of naive full attention.

### Gu and Dao (2023)
**Citation:** Albert Gu and Tri Dao. "Mamba: Linear-Time Sequence Modeling with Selective State Spaces." arXiv:2312.00752, 2023.
**Use:** Input-dependent selective state-space layer and hardware-aware scan. This study implements a reference fallback and optionally uses the official CUDA package.
**Verification:** arXiv primary record. https://arxiv.org/abs/2312.00752

### Dao and Gu (2024)
**Citation:** Tri Dao and Albert Gu. "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality." Proceedings of ICML 2024, PMLR 235, 10041-10071. arXiv:2405.21060.
**Use:** Mamba-2 and the connection between attention and structured state-space models.
**Verification:** PMLR proceedings. https://proceedings.mlr.press/v235/dao24a.html

### Lieber et al. (2024)
**Citation:** Opher Lieber et al. "Jamba: A Hybrid Transformer-Mamba Language Model." arXiv:2403.19887, 2024.
**Use:** Evidence that hybrid SSM-attention architectures already exist. The project must not claim the general hybrid idea is novel.
**Verification:** arXiv primary record. https://arxiv.org/abs/2403.19887

## Citation policy

The final bibliography must include only sources whose authors, title, year, venue, and DOI/arXiv identifier have been checked against a primary record. Mark unverified citations as pending and keep them out of the submitted report.
