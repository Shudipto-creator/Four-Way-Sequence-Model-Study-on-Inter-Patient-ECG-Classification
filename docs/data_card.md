# Dataset card and handling notes

## MIT BIH Arrhythmia Database
- Provider: PhysioNet.
- Source database identifier: mitdb.
- Sampling rate: 360 Hz.
- Signals: two channels per recording; lead is selected by name, MLII.
- Unit of annotation: beat annotation sample and symbol.
- Task labels: five AAMI superclasses N, S, V, F, Q.
- Exclusions and record lists: configs/base.yaml.
- Data license and access terms: follow the current PhysioNet terms and citation requirements.
- Known subject detail: 48 recordings from 47 subjects, with 201 and 202 from the same subject.
- Primary protocol: strict subject split. Sensitivity protocol: canonical record split.

## PTB XL
- Provider: PhysioNet.
- Source release: 1.0.3, verify against the live database page before final submission.
- 12 lead, 10 second recordings.
- Sampling resolutions: 100 Hz and 500 Hz.
- Multi label diagnostic superclass task.
- Folds 1 to 8 train, 9 validation, 10 test.

## Data protection and repository policy
Raw signal data and downloaded database metadata are not committed. The repository stores only code, configs, documentation, and result summaries. Predictions and model checkpoints are generated locally and are ignored by Git. Do not upload identifiable patient records or private institutional data.
