# Reproducing data in "Artificial Intelligence Assisted Ultrasonic Extraction of Total Flavonoids from Rosa sterilis" with a random number generator

**Summary**

- All 61 numeric cells of Table 4 ("The weights and biases of BP-ANN") are reproduced at their printed precision: 40 input weights, 10 input biases, 10 layer weights and the layer bias.
- The recipe is the Nguyen-Widrow initialisation of a 4-10-1 network drawn from MATLAB's default random stream (Mersenne Twister, seed 5489), after 577 earlier draws that are not explained. The 10 layer weights are `2*rand-1` at stream positions 617-626, the 40 input weights are the 40 draws before them, and the layer bias is the next draw.
- The paper presents Table 4 as the weights of the trained network ("the weights are determined" when training is complete) and uses them for its Garson importance ranking. It does not say that the table lists initial, untrained values or random numbers.
- Supporting observation: every row of the input weights has the same norm (2.489-2.490), and the input biases follow from the signs of the first column alone, as in Nguyen-Widrow initialisation.

## Paper

Jing Liu, Chaochan Li, Guijie Ding, Wenxuan Quan. "Artificial Intelligence Assisted Ultrasonic Extraction of Total Flavonoids from *Rosa sterilis*". *Molecules* 2021, 26(13), 3835.
DOI: [10.3390/molecules26133835](https://doi.org/10.3390/molecules26133835) · Europe PMC: [PMC8270336](https://europepmc.org/article/PMC/PMC8270336)

## Table

Table 4 gives, for a back-propagation neural network (BP-ANN) with 10 hidden neurons and four inputs (extraction time, ethanol concentration, material liquid ratio, extraction power), the input weights, input bias, layer weights and layer bias. The caption reads: "The weights and biases of BP-ANN in input-hidden layers (wi and bi) and hidden-output layers (wj and bj)."

What the paper says about the weights:

- Section 3.2.2 (ANN Modeling): "The weights and thresholds of the network are constantly updated during learning process to obtain the minimum square error of the actual output and model output." and "When the mean squared error (MSE) of the test set reaches the minimum value, the network training is supposed to be completed and the weights are determined."
- Section 4.2.2 (ANN-BP Modeling): "The influence of each input variable on the output variable is calculated by the Garson formula using weights ( Table 4 )."
- Section 3.2.3: "ANN-GA and ANN-PSO are modeled and optimized using MATLAB 2016a." The paper does not name the software for the BP-ANN itself.
- Data availability: "Data is contained within the article."
- No sentence in the Methods, captions or Results says that the Table 4 values were generated randomly, simulated or taken from an untrained network.

## Finding

```matlab
rng('default')                      % Mersenne Twister, seed 5489
rand(577,1);                        % 577 draws before the network is built (not explained)
W1 = 2*rand(10,4) - 1;              % rands(10,4), column-major: input weights before scaling
W1 = 0.7*10^(1/4) * W1 ./ sqrt(sum(W1.^2,2));   % unit-norm rows, Nguyen-Widrow magnitude
b1 = 0.7*10^(1/4) * linspace(-1,1,10)' .* sign(W1(:,1));
W1 = 2*W1;  b1 = 2*b1;              % active input range of tansig is [-2, 2]
W2 = 2*rand(1,10) - 1;              % layer weights
b2 = 2*rand - 1;                    % layer bias
```

- **Input weights** (4 columns × 10 rows): 40 draws at stream positions 577-616, mapped to [-1, 1], each row scaled to the length 2 × 0.7 × 10^(1/4) = 2.4896.
- **Input bias** (10 values): no draws; fixed by the same formula from the signs of the first column of input weights. The same formula gives 10 of 10 printed values.
- **Layer weights** (10 values): uniform on [-1, 1] at stream positions 617-626 (`-1 + 2*u`). This is the block the screen flagged.
- **Layer bias**: stream position 627. The printed value 0.46 is the draw 0.4595 at two decimals.
- Derived values use the unrounded draws; the printed three-decimal values are their rounding.
- Position 577 is the only offset in the first 20,000 draws of seed 5489 at which the 10 printed layer weights match (`checks.py`, check 6).
- The paper does not say that the values were simulated, randomly initialised or untrained.

Run `python replay.py`; it prints `61 of 61 cells reproduced at the printed precision.` and writes `compare.csv`. `octave --no-gui --quiet replay.m` prints `61 of 61 cells reproduced in MATLAB/Octave.`

## Published vs generated values

Generated values are rounded to the printed precision; exact values, with differences, are in `compare.csv`. The layer bias is printed once, in the first row.

<table>
<tr><th rowspan="3">Number of Neurons</th><th colspan="8">Input Weights (w<sub>i</sub>)</th><th colspan="2" rowspan="2">Input Bias (b<sub>i</sub>)</th><th colspan="2" rowspan="2">Layer Weights (w<sub>j</sub>)</th><th colspan="2" rowspan="2">Layer Bias (b<sub>j</sub>)</th></tr>
<tr><th colspan="2">Extraction Time</th><th colspan="2">Ethanol Concentration</th><th colspan="2">Material Liquid Ratio</th><th colspan="2">Extraction Power</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>-1.227</td><td>-1.227</td><td>1.201</td><td>1.201</td><td>-0.0184</td><td>-0.0184</td><td>1.803</td><td>1.803</td><td>2.49</td><td>2.49</td><td>0.802</td><td>0.802</td><td>0.46</td><td>0.46</td></tr>
<tr><td>2</td><td>1.174</td><td>1.174</td><td>0.941</td><td>0.941</td><td>-1.143</td><td>-1.143</td><td>-1.621</td><td>-1.621</td><td>-1.936</td><td>-1.936</td><td>0.149</td><td>0.149</td><td></td><td></td></tr>
<tr><td>3</td><td>1.569</td><td>1.569</td><td>-0.581</td><td>-0.581</td><td>-1.425</td><td>-1.425</td><td>1.17</td><td>1.17</td><td>-1.383</td><td>-1.383</td><td>0.69</td><td>0.69</td><td></td><td></td></tr>
<tr><td>4</td><td>0.097</td><td>0.097</td><td>0.229</td><td>0.229</td><td>2.359</td><td>2.359</td><td>0.757</td><td>0.757</td><td>-0.83</td><td>-0.83</td><td>0.477</td><td>0.477</td><td></td><td></td></tr>
<tr><td>5</td><td>1.279</td><td>1.279</td><td>-1.365</td><td>-1.365</td><td>0.202</td><td>0.202</td><td>1.631</td><td>1.631</td><td>-0.277</td><td>-0.277</td><td>0.172</td><td>0.172</td><td></td><td></td></tr>
<tr><td>6</td><td>0.374</td><td>0.374</td><td>-1.649</td><td>-1.649</td><td>1.824</td><td>1.824</td><td>0.118</td><td>0.118</td><td>0.277</td><td>0.277</td><td>-0.507</td><td>-0.507</td><td></td><td></td></tr>
<tr><td>7</td><td>-1.595</td><td>-1.595</td><td>-1.68</td><td>-1.68</td><td>0.908</td><td>0.908</td><td>-0.095</td><td>-0.095</td><td>-0.83</td><td>-0.83</td><td>0.333</td><td>0.333</td><td></td><td></td></tr>
<tr><td>8</td><td>-1.594</td><td>-1.594</td><td>0.949</td><td>0.949</td><td>0.44</td><td>0.44</td><td>1.601</td><td>1.601</td><td>-1.383</td><td>-1.383</td><td>-0.833</td><td>-0.833</td><td></td><td></td></tr>
<tr><td>9</td><td>-0.543</td><td>-0.543</td><td>-0.028</td><td>-0.028</td><td>1.839</td><td>1.839</td><td>-1.587</td><td>-1.587</td><td>-1.936</td><td>-1.936</td><td>0.252</td><td>0.252</td><td></td><td></td></tr>
<tr><td>10</td><td>1.127</td><td>1.127</td><td>-1.406</td><td>-1.406</td><td>1.718</td><td>1.718</td><td>-0.009</td><td>-0.009</td><td>2.49</td><td>2.49</td><td>0.322</td><td>0.322</td><td></td><td></td></tr>
</table>

## Supporting observations (`python checks.py`)

1. The 10 rows of input weights have norms between 2.4892 and 2.4900; 2 × 0.7 × 10^(1/4) = 2.4896. Independent weights adjusted by training would not normally keep one common row norm.
2. The 10 input biases equal 2.4896 × linspace(-1, 1, 10) × sign(first-column weight) within the printed rounding (largest difference 0.0004).
3. All layer weights and the layer bias lie in [-1, 1] (range -0.833 to 0.802).
4. Garson importance computed from the printed Table 4 weights (the paper's equation 7) gives 25.11% (time), 23.06% (ethanol), 26.67% (liquid ratio), 25.16% (power). The ranks agree with Table 6 for two of the four factors (liquid ratio first, power second; the paper ranks time 4 and ethanol 3, the computation gives time 3 and ethanol 4). The percentages in the Section 4.2.2 text (45.03, 36.43, 30.49, 28.57) sum to 140.52 and are not the shares computed here.
5. Table 2, "BP Predicted Value" against "Extraction Efficiency": in runs 1-24 (training set) the two columns are equal in 20 runs; the other four are centre-point replicates, all given as 10.35, which is the mean of their experimental values. In runs 25-29 (test set) they differ in all five runs.
6. Scanning every offset of the first 20,000 draws of seed 5489, the 10 printed layer weights, read after 40 input-weight draws, match only at offset 577.

## Not explained

- The 577 stream draws before the network (positions 0-576). They are not accounted for by this recipe. They could come from earlier random calls in the same MATLAB session, such as networks built for the hidden-neuron search (Figure S2), a data split, or other code.
- Whether Table 4 lists initial weights that were kept in the table, or trained weights that happen to equal them. The Section 3.2.2 text says weights are updated during training; the table contents equal the initial draws.
- The Garson percentages in the text and Table 6's ranks of time and ethanol (check 4). They may come from Tables S2 or S4, which were not available here.

## Open checks

- The recipe was written from the documented Nguyen-Widrow scheme and tested in NumPy and in GNU Octave. It was not run in MATLAB with the Neural Network Toolbox, so which toolbox function produced the draws is unconfirmed.
- Supplementary Tables S2 and S4 (Garson results) were not examined; the supplementary file was not downloaded.
- No earlier version (thesis, preprint, conference paper) by these authors was searched for or compared.
- Whether the Figure 9 / R² of 0.99799 results come from a network with these weights is not checked.

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen, 2026-11-08).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | Table 4, column 'Layer Weights' | `np.random.seed(5489)`, then `-1 + 2 * np.random.random_sample(627)` | `rng('default')`, then `-1 + 2 * rand(627, 1)` | 617–626 | 10 of 10 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `Molecules-2021-PMC8270336-10.3390--molecules26133835-ann-weights-flavonoid-extraction.csv` | Table 4 as published |
| `replay.py` | NumPy recipe; writes `compare.csv`; exits non-zero on any mismatch |
| `replay.m`, `mt19937_seed5489_state.txt` | the same recipe in MATLAB / GNU Octave (state file for Octave) |
| `checks.py` | consistency checks (see above) |
| `compare.csv` | published, generated and difference for each cell |
| `requirements.txt` | `numpy` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
octave --no-gui --quiet replay.m
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding). "This research was funded by Guizhou Science and Technology Program (QKHNY [2015]3022-1), Guizhou provincial characteristic key laboratory (QJHKY [2021]002)."

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.
