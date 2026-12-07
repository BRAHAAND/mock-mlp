# mock-mlp

A synthetic test bench for reading three sensors at once with a small neural network (MLP).
It simulates a temperature sensor, a UV photodiode and a Hall (magnetic-field) sensor, converts their
outputs to 12-bit ADC codes, and trains an MLP to recover the true temperature, UV irradiance and
magnetic field from the three codes. This tests whether the MLP can undo cross-talk between channels
and get close to the physical noise floor, including on regions it never saw in training.

## Files

| File | What it is |
|---|---|
| `multisensor_data.py` | Forward model and dataset generator (`generate`, `feasibility`, `anchors`) |
| `ai_studio_code.py` | Streamlit dashboard for training and inspecting the MLP |
| `multisensor_dataset.csv` | Generated dataset (38,368 rows) |
| `multisensor_dataset.npz` | Same data plus clean/noisy voltages and per-device variation |
| `requirements.txt` | Python dependencies |

## Setup

```bash
pip install streamlit plotly pandas torch numpy scipy
```

(`numpy` and `scipy` are needed by the generator and are not yet listed in `requirements.txt`.)

## Usage

Generate the dataset:

```bash
python multisensor_data.py generate --out . --bits 12 --seed 7 --hall-offset compensated
```

Print the theoretical error floor, or check the model against the reference-paper values:

```bash
python multisensor_data.py feasibility
python multisensor_data.py anchors
```

Launch the dashboard (expects `multisensor_dataset.csv` in the working directory):

```bash
streamlit run ai_studio_code.py
```

## The simulated sensors

| Quantity | Range | Sensor | ADC column |
|---|---|---|---|
| Temperature `T_C` | 25 to 500 °C | Diode-connected pMOS (4.35 mV/°C) | `code_T` |
| UV irradiance `UV_Wm2` | 0 to 100 W/m² | Photodiode and transimpedance amplifier | `code_UV` |
| Magnetic field `B_T` | -0.5 to 0.5 T | Hall plate and amplifier (sensitivity falls from 48 to about 25 V/AT with heat) | `code_H` |

Cross-talk is built in: UV heats the temperature sensor, B² shifts the temperature and UV readings,
temperature changes UV responsivity and Hall sensitivity, and dark current grows with temperature.
Each row also gets random device variation, readout noise and ADC gain, offset and nonlinearity errors
before 12-bit quantization at 3.3 V.

Coefficients marked `[paper]` in `CFG` are anchored to three reference papers. All others are
**assumed placeholders** and should be replaced with measured values.

## Dataset columns

| Column | Meaning |
|---|---|
| `id` | Row index |
| `split` | `train`, `val`, `test_iid` or `test_holdout` |
| `region` | 0 normal, 1 held-out T slab (300 to 350 °C), 2 held-out hot/bright/strong-field corner (T ≥ 420, UV ≥ 70, \|B\| ≥ 0.35) |
| `tag` | Sampling type: 0 Sobol core, 1 edge (1 or 2 coordinates pinned at a bound), 2 corner points |
| `T_C`, `UV_Wm2`, `B_T` | Ground-truth targets |
| `code_T`, `code_UV`, `code_H` | ADC codes (model inputs) |
| `v_T`, `v_UV`, `v_H` | `code × 3.3 / 4096` (redundant with the codes) |

Splits: regions 1 and 2 are all `test_holdout`. Region 0 is split 80/10/10 into train, val and test_iid.

## Dashboard

1. **Live training and feasibility floor**: loss and RMSE curves for train, val and both holdout regions, against the theoretical 1σ floor (about 2.95 °C, 3.17 W/m², 17.5 mT).
2. **OOD and cross-talk residuals**: parity and residual plots filterable by split, tag and channel, plus an RMSE table by split and region.
3. **Weights and interactive probe**: sliders that feed ADC codes to the trained model, and weight distributions per layer.

The MLP architecture (depth, width, activation, LayerNorm, dropout) and optimizer settings (AdamW with
cosine decay) are set from the sidebar.

## Notes

- The feasibility floors in the dashboard are hard-coded from `feasibility()`. Update them if you change the config.
- `--hall-offset raw` generates data without Hall offset compensation (a few mV of offset).
