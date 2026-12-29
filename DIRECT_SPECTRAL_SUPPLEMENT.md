# Direct Spectral Prediction — Reproduction Supplement


This extension predicts one hop (12.5 ms at 16 kHz) from the observed waveform. Each origin receives the preceding second of real audio. Only complete predicted hops after the initial second are concatenated and scored, with no gain matching to the target or additional delay. The 200 ms autoregressive token benchmark uses a different forecast horizon.

## Signal representation and output

The feature bank uses six consecutive 200-point real FFTs and five overlapping 400-point Hann-windowed spectra restricted to the same 101 frequencies. It includes complex components, magnitudes, level, frequency, spectral changes, and two phase extrapolators. Let q and r denote the latest and next-most-recent normalized complex coefficients. The phase estimate is q² conj(r) / (|q|² + 0.05). Twelve residual layers of width 192 mix frequency and time through shifted channel groups and pointwise projections. From 27 observed hops the model predicts a complex residual and two real coefficients for the phase estimates. The inverse FFT yields 200 samples. For the gain filter, the three quietest of 20 four-hop groups in the past second estimate background power at each frequency. The filter smooths this estimate and applies a frequency-dependent gain, bounded below by 0.22.

## Training and controls

The initial AdamW stage uses 30,000 updates at learning rate 0.00065 and batch size 16 with random crops. Training uses waveform, multiresolution magnitude, Bark loudness and band-envelope losses, followed by period critics, a differentiable PESQ proxy and frozen FACodec feature matching. Two branches from common ancestry emphasize pitch autocorrelation (lags 32–287) or augment half of training inputs with colored noise. The selected model combines moving-average weights from two and four shuffled passes over the training set, respectively, at weights 0.35 and 0.65. This produces one 1.79M-parameter network at inference. The recipe records each stage's configuration and parent checkpoint.

On the 40-utterance development panel, the gain filter changes STOI from 0.8667 to 0.8649, PESQ-WB from 2.707 to 2.586 and DNSMOS OVR from 2.743 to 2.858. A 21.49M-parameter attention model retrieves observed continuations using three 12-head layers. Its development PESQ rises from 2.648 to 2.926 between passes four and twenty while OVR falls from 2.756 to 2.478. The comparison changes architecture and training trajectory together.

The 200-utterance confirmation and 651-utterance test means are 0.8697 / 2.6448 / 2.8856 and 0.8532 / 2.5852 / 2.8894 (STOI / PESQ-WB / OVR). The earlier comparison system corrects a harmonic estimate using the error on the previous observed hop, with its correction network trained on 2,048 utterances. Because the two systems use different training methods, their gain estimates compare complete predictors. Test and confirmation include all scored utterances, including the 14 test utterances and three confirmation utterances whose strongest nonnegative-lag correlation peak lay more than two samples from zero.

### Numerical reproduction

Run `python waveform/analyze_wave.py` from the code root with NumPy. Under waveform/evidence, control.csv contains matched development predictions scored with and without the filter. select.csv covers the seven candidates. reserve.csv and test.csv contain the fixed system. The earlier feedback baseline supplies the paired prior columns. Read speaker and utterance IDs as strings. system.json identifies the original checkpoint and source hashes. Formatting and packaging change source digests.

We screened on 40 development items, then used a single ranking of seven candidates on 60 additional items. The latter panel had been used in earlier research. The criterion minimizes the maximum of one minus the ratio of each mean to 0.849, 3.221 and 3.558, breaking ties by the average. At least 57 absolute correlation peaks must occur at lags 0 to 2 in a search from 0 to 1,200 samples. The criterion is an experimental choice. We fixed the weights before the 200-item confirmation. At least 95% must align and average zero-lag correlation must exceed that at 200. Confirmation shares validation speakers and was withheld from waveform development. The second reserve was unused. Existing codec experiments had already evaluated the same test split. We retained all test utterances. Bootstrap intervals here use 20,000 draws of whole speakers (seed 611). The three primary metrics are STOI, PESQ-WB and DNSMOS P.835 overall. SIG, BAK and P.808 are supplementary.

### Rebuilding the selected system

Follow the [environment and preparation steps](REPRODUCING.md) through `bash scripts/reproduce.sh prepare` first. The direct model requires data/manifests/wsjcam0.json, the original ZIP, the metric models and the FACodec encoder for one training objective. It does not use the trained token LMs. Install the additional loss dependency and inspect the commands before a full run. See the [reproduction guide](REPRODUCING.md) for the shared environment.

```bash
python -m pip install torch-pesq==0.1.2 torchtyping==0.1.5 typeguard==2.13.3
python -m pip check
python waveform/rebuild.py waveform/recipe.json --device cuda
python waveform/rebuild.py waveform/recipe.json --device cuda --execute
export PYTHONPATH=.
python waveform/evaluate.py --device cuda --split dev --output dev.jsonl
python waveform/evaluate.py --device cuda --split select --output select.jsonl
python waveform/evaluate.py --device cuda --split reserve --output confirmation.jsonl
python waveform/evaluate.py --device cuda --split test --output test.jsonl
```

Run the last command only after independently checking confirmation. Use new output filenames. Use --limit 2 with dev for a quick check. The supplied recipe fixes the decision, so do not retune using these outputs. To score existing weights, pass --weights PATH to evaluate.py. The default path after training is `runs/spectral/final.pt`. For the [released weights](docs/ARCHIVE.md), add `--weights checkpoints/spectral.pt` to each evaluation command.

The recipe retains the original cosine schedules, batch sizes, seeds and intermediate checkpoint choices. Even if the next stage takes an early checkpoint, the full schedule is run. The original workflow mixed CUDA and Apple MPS stages and scored on MPS. Omit --device for the recorded training devices and use --stage PATH with each output key in JSON order to run one stage at a time on the appropriate host, copying the required checkpoints between hosts. Device changes and nondeterministic kernels can change results. Use a clean checkout for retraining. The [training modules](waveform/training) produce a shared checkpoint and then average the pitch and noise branches. Noise augmentation applies to training inputs only. Archived evidence retains the original run identifiers for traceability. At evaluation the filter uses history and the forecast only. The loss from [torch-pesq](https://pypi.org/project/torch-pesq/0.1.2/) is distinct from the evaluation PESQ implementation. The period critics draw on [HiFi-GAN](https://arxiv.org/abs/2010.05646).

The distributed training code covers the selected system's ancestry. The other screening candidates and earlier feedback comparison are supplied as per-utterance scores for numerical analysis. The final [inference weights](docs/ARCHIVE.md) are available separately. Third-party assets, intermediate checkpoints, audio and unrelated exploratory branches are omitted.

### Attention comparison on development data

The optional larger network takes the shared checkpoint. The five snapshots in waveform/evidence/attention.csv correspond to 4, 8, 12, 16 and 20 passes. After producing `runs/spectral/shared.pt`, run the following commands in the same environment. The train script writes the five moving-average checkpoints. Keep this comparison on development only.

```bash
export PYTHONPATH=.
python -m waveform.training.stages.attention runs/spectral/attention --init runs/spectral/shared.pt --frames 64 --steps 31940 --every 6388 --bs 8 --lr .000095 --gan .130 --seed 12207
for i in 6388 12776 19164 25552 31940
do
    python waveform/evaluate.py --device cuda --weights "runs/spectral/attention/$i.pt" --split dev --output "attention_$i.jsonl"
done
```
