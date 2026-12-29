# Spectral training

The [recipe](../recipe.json) lists the training stages in execution order. Run commands from the repository root. The default command prints the plan without training.

```bash
python waveform/rebuild.py waveform/recipe.json
```

For dependencies, authorized data preparation and execution, see the [spectral experiment guide](../../DIRECT_SPECTRAL_SUPPLEMENT.md).

| Location | Contents |
| --- | --- |
| [models](models) | Spectral forecaster, attention comparison and adversarial discriminators |
| [losses](losses) | Spectral, perceptual, pitch, modulation, background and codec feature objectives |
| [stages](stages) | Training entry points, each callable as a Python module |
| [data.py](data.py) and [panels.json](../panels.json) | Training records and fixed evaluation subsets |
| [augmentation.py](augmentation.py) | Noise augmentation during training |

The base model first trains with spectral losses, then with adversarial feedback. Fine-tuning leads to the long-context checkpoint. Feature matching and contrast training branch from this checkpoint. A weighted average of the three produces `runs/spectral/shared.pt`.

The final predictor combines the pitch branch (35%) and the noise branch (65%) in `runs/spectral/final.pt`. The attention model is a separate development comparison. Its weights never enter the final average.

The recipe preserves the original run digests for provenance. Renaming output paths changes checkpoint metadata, so new file hashes can differ even when the tensors match. Use the [release digests](../../docs/SHA256SUMS) to verify downloaded models.
