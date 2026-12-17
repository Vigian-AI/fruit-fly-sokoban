# Methodology

Sokoban is modeled as a deterministic episodic MDP. The state contains the player and
all box coordinates; actions are up, down, left, and right. A transition moves the
player, optionally pushing one box. A solved state has every box on a target. A
deadlocked corner, repeated state loop, or the step limit terminates an unsuccessful episode.

The retina uses four channels per board cell: walls, targets, boxes, and player, sized
dynamically from each level's `Board.Width` and `Board.Height` rather than statically
fixed at network initialization. In lightweight mode, the frozen network generates
deterministic seeded synaptic weights indexed by `(neuron, channel, row, col)` and scaled
by `1 / sqrt(width * height * 4)`, integrating them with leaky integrate-and-fire neurons
from resting potential for several ticks. In connectome mode, the R1-R6 and R8 photoreceptor
pools are split into four disjoint interleaved sub-pools (one per board channel) and
partitioned dynamically according to the active board's cell count. In both modes,
spike frequency is the fixed-dimensional feature vector, allowing a single policy to train
and evaluate across multiple levels of different dimensions.

The policy is `z = W x + b` (or an optional one-hidden-layer ReLU MLP readout when
`hidden_dim > 0`), followed by a numerically stable temperature-scaled masked softmax.
When feature normalization is enabled (`normalize_features`), observed states maintain
per-dimension Welford mean/variance statistics saved in `checkpoint.json`: silent or
constant neurons are zeroed out (with optional `top_k_features` variance selection) and
varying neurons are standardized before reaching the readout head. The connectome wiring
and synaptic weights remain frozen; optional temporal windowing (`feature_windows`),
stimulus current, and LIF threshold controls enrich the readout activity vector.

The baseline is a separate value head `V(x)`. When potential-based distance shaping is
enabled (`shaping_scale > 0`), each step adds `gamma * Phi(s') - Phi(s)` where
`Phi(s) = -shaping_scale * MinBoxTargetDistance(s)`, preserving the optimal policy.
For each on-policy episode:

`G_t = r_t + gamma r_(t+1) + ...`

`A_t = G_t - V(x_t)`

Transitions can be batched across multiple episodes (`batch_episodes`) with per-batch
advantage normalization (`normalize_advantage`) and entropy regularization (`entropy_coef`).
The policy parameters are updated in the direction that increases
`A_t log pi(a_t | x_t) + entropy_coef * H(pi)`, while the baseline updates along
`(G_t - V(x_t)) grad V(x_t)` to minimize squared return error `0.5 * (V(x_t) - G_t)^2`.
