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

The policy is `z = W x + b`, followed by a numerically stable masked softmax. The
baseline is a separate linear value head `V(x)`. For each on-policy episode:

`G_t = r_t + gamma r_(t+1) + ...`

`A_t = G_t - V(x_t)`

The policy parameters are updated in the direction that increases
`A_t log pi(a_t | x_t)`, while the baseline updates along `(G_t - V(x_t)) grad V(x_t)`
to minimize squared return error `0.5 * (V(x_t) - G_t)^2`.
Adam-compatible optimizer state can be added without changing the frozen network;
the minimal implementation uses a deterministic gradient step.
