"""Consistency checks on Table 4 that need no random-number generator (except check 6, which
scans stream offsets). Run: python checks.py"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / 'Molecules-2021-PMC8270336-10.3390--molecules26133835-ann-weights-flavonoid-extraction.csv', encoding='utf-8')))
cols = ['Input Weights: Extraction Time', 'Input Weights: Ethanol Concentration',
        'Input Weights: Material Liquid Ratio', 'Input Weights: Extraction Power']
W1 = np.array([[float(r[c]) for c in cols] for r in rows])
b1 = np.array([float(r['Input Bias']) for r in rows])
W2 = np.array([float(r['Layer Weights']) for r in rows])
b2 = float(rows[0]['Layer Bias'])
S, R = W1.shape
wmag2 = 2 * 0.7 * S ** (1 / R)

print('1. Row norms of the printed input weights (Nguyen-Widrow initialisation scales every row to one norm)')
nr = np.linalg.norm(W1, axis=1)
print(f'   10 rows: norm min {nr.min():.4f}, max {nr.max():.4f}; 2*0.7*10^(1/4) = {wmag2:.4f}; '
      f'all within 0.001 of it: {bool(np.all(abs(nr - wmag2) < 1e-3))}')
print('   (random weights of a trained network would not normally share one row norm)')

print('2. Input biases against the Nguyen-Widrow formula, using only the signs of the printed first column')
bexp = wmag2 * np.linspace(-1, 1, S) * np.sign(W1[:, 0])
print(f'   max |printed - formula| = {abs(b1 - bexp).max():.4f}; '
      f'{int((abs(b1 - bexp) <= 0.0051).sum())} of 10 within the printed rounding')

print('3. Layer weights and layer bias against the range of rands(): all in [-1, 1]')
print(f'   layer weights min {W2.min()}, max {W2.max()}; layer bias {b2}; '
      f'all within [-1,1]: {bool(np.all(abs(W2) <= 1) and abs(b2) <= 1)}')

print('4. Garson importance computed from the printed Table 4 weights (the paper\'s equation 7)')
a = np.abs(W1)
share = (a / a.sum(1, keepdims=True) * np.abs(W2)[:, None]).sum(0)
share = 100 * share / share.sum()
names = ['Extraction Time', 'Ethanol Concentration', 'Material Liquid Ratio', 'Extraction Power']
rank = (-share).argsort().argsort() + 1
paper_rank = [4, 3, 1, 2]                                  # Table 6, 'Garson-formula' row
paper_pct = {'Extraction Time': 28.57, 'Ethanol Concentration': 30.49,
             'Material Liquid Ratio': 45.03, 'Extraction Power': 36.43}   # Section 4.2.2 text
for nme, s, r, pr in zip(names, share, rank, paper_rank):
    print(f'   {nme:24s} computed {s:5.2f}%  rank {r}   paper (Table 6) rank {pr}   paper text {paper_pct[nme]}%')
print(f'   the four percentages quoted in the text sum to {sum(paper_pct.values()):.2f}, not 100; '
      f'ranks agree for {sum(int(x == y) for x, y in zip(rank, paper_rank))} of 4 factors')

print('5. Table 2: "BP Predicted Value" against "Extraction Efficiency" (published columns)')
eff = [9.31, 3.39, 2.6, 3.19, 9.51, 6.35, 3.98, 7.93, 5.56, 9.71, 6.35, 6.35, 3.98, 9.89, 5.96, 2.2, 6.75, 5.76,
       10.3, 7.54, 10.5, 2.4, 10.89, 4.57, 5.56, 6.94, 9.12, 6.94, 10.1]
bp = [9.31, 3.39, 2.6, 3.19, 9.51, 6.35, 3.98, 7.93, 5.56, 10.35, 6.35, 6.35, 3.98, 9.89, 5.96, 2.2, 6.75, 5.76,
      10.35, 7.54, 10.35, 2.4, 10.35, 4.57, 4.33, 4.65, 11.73, 10.19, 10.35]
eff, bp = np.array(eff), np.array(bp)
eq = eff == bp
print(f'   runs 1-24 (training set): BP value equals the experimental value in {int(eq[:24].sum())} of 24 runs')
rep = [10, 19, 21, 23]                                     # centre-point replicates (30 min, 60 %, 10, 120 W); run 29 is a fifth one in the test set
print(f'   the other runs of 1-24 are the centre replicates {rep}: BP value {sorted(set(float(x) for x in bp[[r-1 for r in rep]]))}, '
      f'mean of their experimental values {eff[[r-1 for r in rep]].mean():.4f}')
print(f'   runs 25-29 (test set): BP value equals the experimental value in {int(eq[24:].sum())} of 5 runs')

print('6. How specific is the stream position? Scan every offset of the first 20,000 draws of seed 5489')
u = np.random.RandomState(5489).random_sample(20000)
hits = []
for s in range(0, 20000 - 51):
    L = 2 * u[s + 40:s + 50] - 1
    if np.all(abs(L - W2) <= 0.0051):
        hits.append(s)
print(f'   offsets whose next-10 draws (after 40 input draws) match the 10 printed layer weights: {hits}')
