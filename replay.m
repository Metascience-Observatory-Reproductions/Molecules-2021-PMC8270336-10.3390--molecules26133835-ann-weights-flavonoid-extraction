% Regenerate Table 4 (BP-ANN weights and biases) from MATLAB's default random stream.
% Runs in MATLAB (rng('default')) and GNU Octave (state loaded from mt19937_seed5489_state.txt).
% Same recipe as replay.py; Neural Network Toolbox functions (rands, initnw) are written out.

if exist('OCTAVE_VERSION', 'builtin')
  rand('state', load('mt19937_seed5489_state.txt'));
else
  rng('default');
end
S = 10; R = 4; skip = 577;
u = rand(skip + S*R + S + 1, 1);
pos = skip;
W1 = reshape(2*u(pos+1:pos+S*R) - 1, S, R); pos = pos + S*R;   % rands(10,4), column-major
W2 = (2*u(pos+1:pos+S) - 1)';              pos = pos + S;      % rands(1,10)
b2 = 2*u(pos+1) - 1;
wmag = 0.7 * S^(1/R);
W1 = wmag * W1 ./ repmat(sqrt(sum(W1.^2, 2)), 1, R);           % Nguyen-Widrow
b1 = wmag * linspace(-1, 1, S)' .* sign(W1(:,1));
W1 = 2*W1; b1 = 2*b1;                                          % tansig active range [-2, 2]

pub_W1 = [-1.227 1.201 -0.0184 1.803; 1.174 0.941 -1.143 -1.621; 1.569 -0.581 -1.425 1.17;
          0.097 0.229 2.359 0.757; 1.279 -1.365 0.202 1.631; 0.374 -1.649 1.824 0.118;
          -1.595 -1.68 0.908 -0.095; -1.594 0.949 0.44 1.601; -0.543 -0.028 1.839 -1.587;
          1.127 -1.406 1.718 -0.009];
pub_b1 = [2.49 -1.936 -1.383 -0.83 -0.277 0.277 -0.83 -1.383 -1.936 2.49]';
pub_W2 = [0.802 0.149 0.69 0.477 0.172 -0.507 0.333 -0.833 0.252 0.322];
pub_b2 = 0.46;

% tolerance: half of the last printed digit (0.0005; 0.00005 for -0.0184; 0.005 for 2.49, 0.69, 0.46)
tolW1 = 0.0005 * ones(S, R); tolW1(1,3) = 0.00005;
tolb1 = 0.0005 * ones(S, 1); tolb1([1 10]) = 0.005;
tolW2 = 0.0005 * ones(1, S); tolW2(3) = 0.005;
k1 = abs(pub_W1 - W1) <= tolW1;
k2 = abs(pub_b1 - b1) <= tolb1;
k3 = abs(pub_W2 - W2) <= tolW2;
k4 = abs(pub_b2 - b2) <= 0.005;
ok = nnz(k1) + nnz(k2) + nnz(k3) + nnz(k4);
n = numel(k1) + numel(k2) + numel(k3) + numel(k4);
fprintf('\n%d of %d cells reproduced in MATLAB/Octave.\n', ok, n);
