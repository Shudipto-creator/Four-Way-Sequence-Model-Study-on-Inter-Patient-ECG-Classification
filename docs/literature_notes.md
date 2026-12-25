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


## Additional literature audit, 2024 to 2026

### Xia, Xiong, and Wang (2023)
**Citation:** Yong Xia, Yueqi Xiong, Kuanquan Wang. "A transformer model blended with CNN and denoising autoencoder for inter-patient ECG arrhythmia classification." Biomedical Signal Processing and Control 86, Part C, 105271 (2023). DOI: 10.1016/j.bspc.2023.105271.
**Relevance:** Directly studies sequences of consecutive heartbeats, with local CNN or denoising autoencoder embeddings and a Transformer that attends to adjacent beats. It rules out novelty claims based merely on adding temporal context or Transformer attention to inter-patient ECG classification.
**Reported result:** CNN-Transformer variants report 97.66% and 97.93% overall accuracy under the paper's stated inter-patient protocol. These are not directly comparable to this project's strict subject split or macro-F1 endpoint.
**Verification:** Publisher abstract and bibliographic record.

### Zhou, Sun, and Wang (2024)
**Citation:** Fei-yan Zhou, Yu-hao Sun, Ya-wen Wang. "Inter-patient ECG arrhythmia heartbeat classification network based on multiscale convolution and FCBA." Biomedical Signal Processing and Control 90, 105789 (2024). DOI: 10.1016/j.bspc.2023.105789.
**Relevance:** Includes multiscale convolution and RR interval features in an inter-patient MIT-BIH beat classifier. A simple convolutional and timing feature baseline is therefore necessary. Accuracy alone must not be compared across different splits and label policies.
**Verification:** Publisher abstract and bibliographic record.

### Scarpiniti (2024)
**Citation:** Michele Scarpiniti. "Arrhythmia Detection by Data Fusion of ECG Scalograms and Phasograms." Sensors 24(24), 8043 (2024). DOI: 10.3390/s24248043.
**Relevance:** Investigates morphology representations and magnitude/phase fusion using CNNs on MIT-BIH. This supports including conventional CNN morphology baselines and cautions against treating a sequence model comparison as a broad comparison against ECG deep learning.
**Verification:** Full open article inspected.

### Qin et al. (2026)
**Citation:** Shuguang Qin, Liming Han, Xin Zhang, Yanling Zhang, Ning Li. "ECG beat classification based on dilated multi-scale ResNet and BiLSTM." Measurement Science and Technology 37(28), 285701 (2026). DOI: 10.1088/1361-6501/ae8615.
**Relevance:** A recent model combines multiscale residual convolutions and BiLSTM, with patient-wise internal evaluation and external INCART validation. The current project's BiLSTM and CNN baselines must be designed so their conclusions are not framed as the first study of recurrent temporal modeling or CNN/RNN combinations.
**Qualification:** The abstract reports high overall accuracy; this does not resolve rare-class precision, calibration, or patient-level uncertainty. The complete protocol and metrics must be checked before making direct numerical comparisons.
**Verification:** Publisher metadata and abstract.

### Park et al. (2026)
**Citation:** Hyun Mok Park, Woojin Cho, Seok-Oh Bang, Hyun-Seok Choi, Ki-Tae Kwon, Jin-Sung Roh, Sang-Wuk Shin, Jong-Min Lim. "Patient and database shift in lightweight ECG arrhythmia classification: a controlled evaluation of noise, quantization, and embedded inference." Medical Engineering & Physics 147, 105013 (2026). DOI: 10.1088/1873-4030/aeb4bc.
**Relevance:** Directly addresses the shared 201/202 subject, corrected subject separation, external INCART evaluation, five fixed seeds, noise, quantization, and embedded inference. It reports that including record 201 in development changes DS2 S recall, and finds very weak pooled S-class discrimination despite apparently strong within-record ranking. This is a major direct comparator and must be discussed.
**Verification:** PubMed record and publisher metadata/abstract, published 28 October 2026.

### Sanil Kumar et al. (2026)
**Citation:** S. S. Sreyas Sanil Kumar, A. T. Amirthalakshmi T. M., K. N. Kishore N., D. R. Rahul S. G., V. K. Venkatasubramanian. "Patient-Grouped Deep Learning for ECG Beat Classification: Explainability Components and External Evaluation on INCART." Frontiers in Medical Technology 8 (2026). DOI: 10.3389/fmedt.2026.1870743.
**Relevance:** Uses patient-grouped five-fold MIT-BIH evaluation and external INCART testing with CNN, CNN-LSTM-attention and Conv-Transformer models. It reports low five-class macro-F1 and poor S/F precision, as well as substantial cross-dataset degradation. This reinforces that rare-class precision and external generalization matter more than headline accuracy.
**Qualification:** The page states that the final formatted version will be published soon. Treat detailed interpretation as based on the currently available article abstract until the final version is checked.
**Verification:** Full publisher abstract inspected. Accepted 26 November 2026.

### Heo et al. (2026)
**Citation:** Junyeong Heo, Jaebin Cha, Youngcheol Park, Sung Pil Cho, Minwoo Kim. "Patient-conditioned ECG beat classification via self-supervised embeddings for robust inter-patient arrhythmia detection." Expert Systems with Applications 331, 133149 (2026). DOI: 10.1016/j.eswa.2026.133149.
**Relevance:** A current Mamba-based ECG paper combines morphology, patient conditioning from unlabeled calibration, and rhythm descriptors, and reports 30 independent runs. The general use of Mamba for ECG is not a defensible novelty claim. Distinguish this project's non-personalized sequence-family comparison from patient-conditioned adaptation.
**Qualification:** Its 60-second unlabeled patient calibration changes the deployment setting. Do not compare its results directly with a no-calibration population model.
**Verification:** Publisher metadata and abstract, dated 15 December 2026.

### HAT-ECG (2026)
**Citation:** "HAT-ECG: Hybrid autoencoder-transformer architecture for ECG arrhythmia classification." Physiological Reports (2026). DOI: 10.14814/phy2.70990.
**Relevance:** Reports MIT-BIH, INCART and PTB diagnostic dataset experiments and explicitly distinguishes beat-wise benchmark results from patient-wise results. The paper's abstract reports a substantially lower patient-wise result than its beat-wise results. It is another reason not to cite beat-wise accuracy as evidence of unseen-patient generalization.
**Verification:** PubMed and publisher abstracts. Verify final author list, issue and pages before bibliography submission.

### Park et al. (2026), patient-independent federated baseline
**Citation:** "Lightweight adaptive split federated learning for patient-independent ECG arrhythmia classification." Scientific Reports (2026). DOI: 10.1038/s41598-026-77757-2.
**Relevance:** Reports patient-independent evaluation and exposes class concentration, weak fusion-beat detection and class imbalance in MIT-BIH. It is relevant background but its federated learning objective differs from this project's centralized architecture benchmark.
**Verification:** Publisher search record and abstract. Confirm authors, volume and article number before final submission.

### Reporting guidance
**Citation:** Collins et al. "TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods." BMJ 385 (2024), e078378. DOI: 10.1136/bmj-2023-078378.
**Relevance:** Use the checklist for transparent reporting of intended use, participants, data sources, model development, evaluation, missing data, fairness and limitations. This project is a retrospective methods benchmark, not a clinical prediction model validation; apply relevant reporting items without claiming clinical readiness.


## Directly overlapping 2026 journal studies identified in the final audit

### Diao et al. (2026), multi-beat sequential ECG model
**Citation:** Lisong Diao, Zhen Zhang, Hongpeng Tian, Yinpu Ma, Youhao Li, Weitao Huang, Junjie Zhang, Shengli Pei. "A SE-attention-guided multi-scale sequential model for multi-beat sequence ECG classification." *Biomedical Signal Processing and Control* 123, Part A, 110581 (1 September 2026). DOI: 10.1016/j.bspc.2026.110581.
**Relevance:** This is a direct 2026 competitor to a context and sequence study. It uses a multi-scale convolutional module, squeeze-and-excitation channel attention, and focal loss with label smoothing. The publisher abstract reports 99.64% MIT-BIH accuracy, 95.6% S-class F1 and 93.5% S precision, and an INCART evaluation with 99.61% accuracy and macro F1 0.990 for a three-superclass task. The paper highlights 365K parameters and T-to-T segmentation.
**Important non-comparability:** Its conclusion describes an N/S/V task. The present protocol includes N/S/V/F. The segmentation unit and model input are also different from fixed R-peak-centred 0.8 to 12 second single-lead windows. The reported percentages must not be compared as if they came from the same task, label mapping, split, or prediction unit. The full split details and cross-dataset label harmonization must be checked before relying on the headline scores.
**Research implication:** A single-scale generic 1D CNN is not a sufficiently strong morphology baseline. Add a multi-scale convolutional baseline, preferably with a documented SE or channel-attention variant, and provide parameter and compute budgets. Treat this paper as a required direct comparator in the related work.
**Verification:** Elsevier publisher record and abstract.

### Movassaghpour, Kargar, and Bayani (2026), HAT-ECG
**Citation:** Shahin Sharbaf Movassaghpour, Masoud Kargar, Ali Bayani. "HAT-ECG: Hybrid autoencoder-transformer architecture for ECG arrhythmia classification." *Physiological Reports* 14(12), e70990 (2026). DOI: 10.14814/phy2.70990.
**Relevance:** This is a journal article with beat-wise MIT-BIH, INCART and PTB diagnostic evaluations, and a separate purported patient-wise MIT-BIH experiment. It reports 90.81% accuracy and 92.61% F1 in that patient-wise experiment. The article also reports a 5-class beat-wise MIT-BIH result, and three-class AAMI performance on INCART.
**Critical split audit:** The article's Table 12 labels record identifiers as patient IDs and places record 201 in the training set while record 202 is in the test set. PhysioNet's MIT-BIH database documentation explicitly states that records 201 and 202 originate from the same subject. Thus, using the official database identity, the published Table 12 appears to split one person across training and testing despite the article's claim of disjoint subjects. This discrepancy must be disclosed when discussing its patient-wise score. Do not call the published patient-wise partition definitively independent without clarification from the authors or a documented alternative subject mapping.
**Research implication:** The present split's explicit grouping of records 201 and 202 is an important design feature. A strict-split comparison should publish the exact record-to-subject mapping, not just two lists of record numbers. The HAT-ECG patient-wise score is not directly comparable anyway because the project's primary task is four classes, and its precise label support and split need to be harmonized.
**Verification:** PubMed and Wiley publisher abstract, full-text Table 12 text, and PhysioNet MIT-BIH database description.



### Alforja and Aban (2026), waveform, RR and context feature stages
**Citation:** Edmayelle Villavicencio Alforja and Janus Capellan Aban. "Timing and Context Features in Machine Learning Classification of Inter-Patient ECG Heartbeats on the MIT-BIH Benchmark." medRxiv preprint, posted 6 October 2026. DOI: 10.64898/2026.10.04.26364683.
**Status:** Not peer reviewed as of 25 December 2026. Do not cite it as a journal paper or use it as clinical evidence.
**Design:** Compares logistic regression, random forest, XGBoost and a 1D CNN in four cumulative stages. S1 uses a 255-sample beat waveform. S2 adds six RR features: preceding RR, following RR, a median of recent historical RR intervals, preceding and following intervals normalized by that median, and the preceding to following interval ratio. S3 adds three rhythm history and four waveform context features. S4 adds eight waveform summary descriptors. The CNN backbone uses three convolution blocks with 32, 64 and 128 channels and kernel sizes 7, 5 and 3.
**Reported result:** On the conventional 22-record evaluation partition, adding six RR features increased macro F1 by 0.025 to 0.093 across model families, with paired record-bootstrap intervals excluding zero. The study reports 50,992 development beats and 49,686 evaluation beats in four classes.
**Important limitations:** Five record-grouped development folds were used for model selection, but the final DS1-fitted model for each model-stage condition used one final training seed. The reported DS2 bootstrap resamples the 22 evaluation recordings and therefore quantifies evaluation-record variability, not variation across independent final training seeds. F beats were heavily concentrated in record 208, and the authors report substantial minority-class instability. The future RR interval and reference annotation locations make the experiment offline and annotation assisted. Hyperparameter search budgets differed across model families, and the S3 context additions were introduced together.
**Relevance:** This is a direct warning that waveform-only CNN and RR-context controls are necessary. It is not a clean strict-subject multi-seed comparator, and its published numbers are not directly comparable to this project's patient-disjoint four-class protocol.
**Verification:** medRxiv full text, DOI landing page. https://doi.org/10.64898/2026.10.04.26364683

### Sanil Kumar et al. (2026), patient-grouped CNN and external INCART evaluation
**Citation:** S. S. Sreyas Sanil Kumar, A. T. Amirthalakshmi T. M., K. N. Kishore N., D. R. Rahul S. G., and V. K. Venkatasubramanian. "Patient-Grouped Deep Learning for ECG Beat Classification: Explainability Components and External Evaluation on INCART." *Frontiers in Medical Technology* 8 (2026). DOI: 10.3389/fmedt.2026.1870743.
**Status:** The publisher page labels it an original research article and records acceptance on 26 November 2026, while also stating that the final formatted version will be published soon. Recheck the final version before submission.
**Design:** Patient-grouped five-fold MIT-BIH evaluation across 48 recordings and 47 patients, with three model families: a 1D CNN, a CNN-LSTM with channel and spatial attention, and a Conv-Transformer. The paper also applies the models without retraining to the independent INCART database.
**Reported result:** The selected CNN-LSTM model reports 0.483 five-class macro F1 (95% patient-cluster interval 0.406 to 0.538), while the CNN and Conv-Transformer report 0.432 and 0.456. Paired intervals include zero, so the authors do not claim one model is superior. The selected model's S and F precision are reported as 5.6% and 2.3%; external INCART macro F1 across N, S, V and F is 0.293 for that model.
**Important non-comparability:** The study uses five-class targets, wavelet denoising, resampled windows and class balancing. It is not numerically comparable to this project's four-class N/S/V/F, single-lead, per-record standardized, fixed-window protocol. Its external results are valuable evidence that patient-grouped internal evaluation does not guarantee transfer.
**Relevance:** It establishes a recent patient-grouped CNN baseline and external evaluation. The present study should include a strong morphology baseline, report S and F precision, and evaluate an independently locked external dataset rather than relying on internal scores alone.
**Verification:** Frontiers publisher abstract and article metadata. https://doi.org/10.3389/fmedt.2026.1870743
