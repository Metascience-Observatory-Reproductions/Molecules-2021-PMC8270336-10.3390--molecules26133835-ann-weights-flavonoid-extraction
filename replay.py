"""Regenerate Table 4 (BP-ANN weights and biases) of the paper from MATLAB's default random stream.

Recipe (MATLAB Neural Network Toolbox, Nguyen-Widrow initialisation of a 4-10-1 network,
tansig hidden layer, purelin output layer), written in plain NumPy:

    rng('default')                 % Mersenne Twister, seed 5489
    rand(577, 1);                  % 577 draws before the network is initialised (not explained)
    W1 = rands(10, 4);             % 40 draws, column-major  (= 2*rand(10,4) - 1)
    W1 = 0.7 * 10^(1/4) * W1 ./ sqrt(sum(W1.^2, 2));   % unit-norm rows, scaled
    b1 = 0.7 * 10^(1/4) * linspace(-1, 1, 10)' .* sign(W1(:,1));
    W1 = 2 * W1;  b1 = 2 * b1;     % tansig active input range is [-2, 2]
    W2 = rands(1, 10);             % 10 draws
    b2 = rands(1, 1);              % 1 draw

Writes compare.csv (published, generated, diff for every cell) and exits non-zero unless every
cell equals the printed value (within half of its last printed digit).
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED, SKIP = 5489, 577
S, R = 10, 4                       # hidden neurons, inputs

# --- the stream and the recipe ---------------------------------------------------------
u = np.random.RandomState(SEED).random_sample(SKIP + S * R + S + 1)   # MATLAB rand
pos = SKIP
W1 = (2 * u[pos:pos + S * R] - 1).reshape((S, R), order='F'); pos += S * R   # rands(10,4)
W2 = 2 * u[pos:pos + S] - 1; pos += S                                          # rands(1,10)
b2 = 2 * u[pos] - 1; pos += 1                                                  # rands(1,1)
wmag = 0.7 * S ** (1.0 / R)
W1 = wmag * W1 / np.linalg.norm(W1, axis=1)[:, None]
b1 = wmag * np.linspace(-1, 1, S) * np.sign(W1[:, 0])
W1, b1 = 2 * W1, 2 * b1                                                        # tansig range [-2, 2]

GEN = {
    'Input Weights: Extraction Time': W1[:, 0],
    'Input Weights: Ethanol Concentration': W1[:, 1],
    'Input Weights: Material Liquid Ratio': W1[:, 2],
    'Input Weights: Extraction Power': W1[:, 3],
    'Input Bias': b1,
    'Layer Weights': W2,
    'Layer Bias': np.array([b2]),
}

# --- compare with the published table ------------------------------------------------------
src = HERE / 'Molecules-2021-PMC8270336-10.3390--molecules26133835-ann-weights-flavonoid-extraction.csv'
rows = list(csv.DictReader(open(src, encoding='utf-8')))
cols = list(GEN)
out = [{'Number of Neurons': r['Number of Neurons']} for r in rows]
n = ok = 0
for c in cols:
    for i, r in enumerate(rows):
        txt = r[c].strip()
        if not txt:
            continue
        dec = len(txt.split('.')[1]) if '.' in txt else 0
        tol = 0.5 * 10 ** -dec + 1e-12
        pub, gen = float(txt), float(GEN[c][i])
        d = pub - gen
        out[i][c + '_published'] = txt
        out[i][c + '_generated'] = repr(gen)
        out[i][c + '_diff'] = '0' if d == 0 else f'{d:.2e}'
        n += 1
        if abs(d) <= tol:
            ok += 1
        else:
            print(f'MISMATCH {c}, neuron {r["Number of Neurons"]}: published {txt}, generated {gen!r}')
fields = ['Number of Neurons'] + [c + s for c in cols for s in ('_published', '_generated', '_diff')]
with open(HERE / 'compare.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fields, restval='')
    w.writeheader()
    w.writerows(out)
print(f'Table 4: {n} printed cells (40 input weights, 10 input biases, 10 layer weights, 1 layer bias).')
print(f'{ok} of {n} cells reproduced at the printed precision.')
sys.exit(0 if ok == n else 1)
