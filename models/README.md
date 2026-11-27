# Models

`thermal_net.pt`: ThermalNet (21 input features) trained on 300 **synthetic** flights (`cheminee synth-igc`,
seed 0) over the sample DEM. It validates the training pipeline; replace it with a model trained on real tracks
before any practical use. Reproduce it with:

```bash
cheminee synth-igc data/dem/sample/output_hh.asc --out data/igc_synthetic -n 300
cheminee train data/dem/sample/output_hh.asc data/igc_synthetic --out models/thermal_net.pt \
  --features base --background map --background-ratio 0.5 --background-weight 0.03 --glide-weight 1
```

`local/` (ignored by git) holds the networks trained on your own tracks (`data/igc/`), which must not be
committed.
