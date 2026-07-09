import os
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
import collections
import warnings
warnings.filterwarnings("ignore")

# set seeds so results are reproducible
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# hyperparameters - tuned these through trial and error
STATE_DIM = 34
N_ACTIONS = 5
HIDDEN = 256
LR = 1e-3
GAMMA = 0.95
EPS_START = 1.0
EPS_MIN = 0.05
EPS_DECAY = 0.995
BUFFER_SIZE = 10000
BATCH_SIZE = 64
TARGET_UPDATE = 20
N_EPISODES = 200
EP_LEN = 30
EVAL_EPS = 50
DATA_PATH = "/mnt/user-data/uploads/DQN1_Dataset.xlsx"
OUT_DIR = "/mnt/user-data/outputs"

# prioritized experience replay params
# alpha controls how much prioritization is used (0 = uniform, 1 = full priority)
# beta starts low and anneals to 1 to correct for the sampling bias PER introduces
PER_ALPHA = 0.6
IS_BETA_START = 0.4
IS_BETA_END = 1.0
PER_EPS = 1e-6  # small constant added to priorities so nothing is ever sampled with prob 0

# regularization params
DROPOUT_RATE = 0.2   # fraction of neurons randomly zeroed during each training forward pass
WEIGHT_DECAY = 1e-4  # L2 penalty coefficient on network weights in the Adam optimizer

# ensemble params
N_ENSEMBLE = 2        # number of independent Q-networks in the ensemble
MASK_PROB  = 0.8      # probability a transition is included in each network's bootstrap mask


def load_data(path):
    df = pd.read_excel(path)

    # separate features from the target column
    target = "healthRiskScore"
    features = [c for c in df.columns if c != target]

    X = df[features].copy()
    y = df[target].values

    # convert boolean to int so the scaler doesn't complain
    if "isWeekend" in X.columns:
        X["isWeekend"] = X["isWeekend"].astype(int)

    # normalize features - important for neural network training
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)

    # bin the continuous health risk score into 5 intervention tiers
    # thresholds based on the distribution of scores in the dataset
    # min=8.49, max=11.49, mean=9.73
    tiers = np.digitize(y, bins=[9.0, 9.5, 10.0, 10.5]).astype(np.int64)

    print(f"Loaded {len(df)} records, {len(features)} features")
    print(f"Score range: {y.min():.2f} - {y.max():.2f}, mean: {y.mean():.2f}")
    print("Tier counts:", {t: int((tiers == t).sum()) for t in range(N_ACTIONS)})
    print()

    return X_scaled, tiers, y


class AirQualityEnv:
    # simulates the environment using the dataset
    # each episode is a random window of days from the data

    def __init__(self, states, tiers):
        self.states = states
        self.tiers = tiers
        self.n = len(states)
        self.start = 0
        self.step_count = 0

    def _get_reward(self, action, true_tier):
        # reward shaping based on how far off the action is from the true tier
        # under-responding is penalized more heavily than over-responding
        # because missing a high-risk day is worse than being overly cautious
        delta = action - true_tier
        rewards = {
            0:  1.5,   # exact match
            1:  0.5,   # one tier over
           -1:  0.5,   # one tier under
            2: -0.5,
           -2:  0.0,
            3: -1.0,
           -3: -0.5,
            4: -1.0,
           -4: -1.0,
        }
        return rewards.get(delta, -1.0)

    def reset(self):
        self.start = random.randint(0, self.n - EP_LEN - 1)
        self.step_count = 0
        return self.states[self.start].copy()

    def step(self, action):
        idx = self.start + self.step_count
        true_tier = int(self.tiers[idx])
        reward = self._get_reward(action, true_tier)

        self.step_count += 1
        done = self.step_count >= EP_LEN

        next_idx = idx + 1 if not done else self.start
        next_state = self.states[next_idx].copy()

        return next_state, reward, done, {"true_tier": true_tier}


class QNetwork(nn.Module):
    # neural network to approximate Q(s, a)
    # takes state as input and outputs Q-values for each action
    # dropout layers are included for regularization - they only fire during training

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, HIDDEN),
            nn.ReLU(),
            nn.Dropout(p=DROPOUT_RATE),
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
            nn.Dropout(p=DROPOUT_RATE),
            nn.Linear(HIDDEN, HIDDEN // 2),
            nn.ReLU(),
            nn.Linear(HIDDEN // 2, N_ACTIONS)
        )

    def forward(self, x):
        return self.net(x)


# named tuple to store transitions in the replay buffer
Transition = collections.namedtuple("Transition",
    ["state", "action", "reward", "next_state", "done"])

class SumTree:
    # binary tree where leaf nodes hold priorities and internal nodes
    # hold the sum of their children - makes priority-weighted sampling O(log n)

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float32)
        self.data = [None] * capacity
        self.write = 0
        self.size = 0

    def _propagate(self, idx, change):
        # walk up the tree updating ancestor sums (iterative to avoid recursion limit)
        parent = (idx - 1) // 2
        while True:
            self.tree[parent] += change
            if parent == 0:
                break
            parent = (parent - 1) // 2

    def update(self, idx, priority):
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def push(self, priority, data):
        leaf_idx = self.write + self.capacity - 1
        self.data[self.write] = data
        self.update(leaf_idx, priority)
        self.write = (self.write + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def get(self, value):
        # walk down the tree to find the leaf whose cumulative priority covers value
        idx = 0
        while idx < self.capacity - 1:
            left = 2 * idx + 1
            right = left + 1
            if value <= self.tree[left]:
                idx = left
            else:
                value -= self.tree[left]
                idx = right
        data_idx = idx - (self.capacity - 1)
        # safety: if we somehow land on an unfilled slot, return the first filled one
        if self.data[data_idx] is None:
            data_idx = 0
            idx = self.capacity - 1
        return idx, self.tree[idx], self.data[data_idx]

    def total(self):
        return float(self.tree[0])


class PrioritizedReplayBuffer:
    # replay buffer that samples transitions proportional to their TD error
    # high-error transitions get sampled more often so the network focuses
    # on experiences it has the most to learn from

    def __init__(self, capacity=BUFFER_SIZE, alpha=PER_ALPHA):
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.max_priority = 1.0   # new transitions start with max priority

    def push(self, state, action, reward, next_state, done):
        t = Transition(state, action, reward, next_state, done)
        # new transitions get max priority so they're always sampled at least once
        self.tree.push(self.max_priority ** self.alpha, t)

    def sample(self, batch_size, beta):
        indices = []
        transitions = []
        weights = []

        # divide the total priority into batch_size equal segments and
        # sample one transition uniformly from each segment
        segment = self.tree.total() / batch_size
        for i in range(batch_size):
            lo = segment * i
            hi = segment * (i + 1)
            value = random.uniform(lo, hi)
            idx, priority, data = self.tree.get(value)
            indices.append(idx)
            transitions.append(data)
            # importance sampling weight corrects for the non-uniform sampling bias
            prob = priority / self.tree.total()
            weights.append((self.tree.size * prob) ** (-beta))

        # normalize weights by the max weight in the batch
        weights = np.array(weights, dtype=np.float32)
        weights /= weights.max()

        states      = torch.FloatTensor(np.array([t.state      for t in transitions]))
        actions     = torch.LongTensor( np.array([t.action     for t in transitions]))
        rewards     = torch.FloatTensor(np.array([t.reward     for t in transitions]))
        next_states = torch.FloatTensor(np.array([t.next_state for t in transitions]))
        dones       = torch.FloatTensor(np.array([t.done       for t in transitions]))
        weights_t   = torch.FloatTensor(weights)

        return states, actions, rewards, next_states, dones, indices, weights_t

    def update_priorities(self, indices, td_errors):
        for idx, err in zip(indices, td_errors):
            priority = (abs(err) + PER_EPS) ** self.alpha
            self.max_priority = max(self.max_priority, priority)
            self.tree.update(idx, priority)

    def __len__(self):
        return self.tree.size


class DQNAgent:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        print(f"Ensemble size: {N_ENSEMBLE} networks")

        # ensemble technique 1: multiple independent Q-networks and target networks
        # averaging their Q-value predictions reduces variance compared to a single network
        self.q_nets     = [QNetwork().to(self.device) for _ in range(N_ENSEMBLE)]
        self.target_nets = [QNetwork().to(self.device) for _ in range(N_ENSEMBLE)]
        for q, t in zip(self.q_nets, self.target_nets):
            t.load_state_dict(q.state_dict())
            t.eval()

        # each network gets its own optimizer with L2 weight decay
        self.optimizers = [
            optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            for net in self.q_nets
        ]

        self.buffer  = PrioritizedReplayBuffer()
        self.epsilon = EPS_START
        self.beta    = IS_BETA_START

    def select_action(self, state, training=True):
        # epsilon-greedy exploration
        eps = self.epsilon if training else EPS_MIN
        if random.random() < eps:
            return random.randint(0, N_ACTIONS - 1)

        # average Q-values across all ensemble members for a lower-variance estimate
        # eval mode disables dropout so each network's output is deterministic
        for net in self.q_nets:
            net.eval()
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_vals = torch.stack([net(state_t) for net in self.q_nets]).mean(dim=0)
        for net in self.q_nets:
            net.train()
        return int(q_vals.argmax(dim=1).item())

    def store(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    def update(self):
        if len(self.buffer) < BATCH_SIZE:
            return None

        states, actions, rewards, next_states, dones, indices, weights = \
            self.buffer.sample(BATCH_SIZE, self.beta)

        states      = states.to(self.device)
        actions     = actions.to(self.device)
        rewards     = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones       = dones.to(self.device)
        weights     = weights.to(self.device)

        # compute Q-values for taken actions through each online network
        # each network uses its own dropout pattern, adding further diversity
        all_q_currents = [
            net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            for net in self.q_nets
        ]

        # double DQN bellman targets using averaged ensemble Q-values
        # averaging across all members before argmax gives a more stable action selection
        with torch.no_grad():
            avg_online_q = torch.stack([net(next_states) for net in self.q_nets]).mean(0)
            best_actions = avg_online_q.argmax(dim=1, keepdim=True)
            avg_target_q = torch.stack([net(next_states) for net in self.target_nets]).mean(0)
            q_next   = avg_target_q.gather(1, best_actions).squeeze(1)
            q_target = rewards + GAMMA * q_next * (1.0 - dones)

        # ensemble technique 2: bootstrapped masks
        # each network trains on a different random subset of the batch
        # this is analogous to bagging - diversity comes from seeing different experiences
        total_loss = 0.0
        for net, opt, q_current in zip(self.q_nets, self.optimizers, all_q_currents):
            # bernoulli mask: each transition included independently with prob MASK_PROB
            mask = torch.bernoulli(
                torch.full((BATCH_SIZE,), MASK_PROB)
            ).bool().to(self.device)
            if mask.sum() == 0:
                continue

            loss = (weights[mask] * (q_current[mask] - q_target[mask]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            opt.step()
            total_loss += loss.item()

        # use mean TD error across ensemble members to update PER priorities
        with torch.no_grad():
            avg_q_current = torch.stack([qc.detach() for qc in all_q_currents]).mean(0)
        td_errors = (avg_q_current - q_target).cpu().numpy()
        self.buffer.update_priorities(indices, td_errors)

        return total_loss / N_ENSEMBLE

    def decay_epsilon(self):
        self.epsilon = max(EPS_MIN, self.epsilon * EPS_DECAY)

    def anneal_beta(self, episode):
        # linearly anneal beta from IS_BETA_START to IS_BETA_END over training
        fraction = min(1.0, episode / N_EPISODES)
        self.beta = IS_BETA_START + fraction * (IS_BETA_END - IS_BETA_START)

    def sync_target(self):
        # sync all target networks from their corresponding online networks
        for net, target in zip(self.q_nets, self.target_nets):
            target.load_state_dict(net.state_dict())


def train(agent, env):
    ep_rewards = []
    ep_losses = []
    epsilons = []

    print("Starting training...")
    for ep in range(1, N_EPISODES + 1):
        state = env.reset()
        total_reward = 0.0
        losses = []

        for _ in range(EP_LEN):
            action = agent.select_action(state, training=True)
            next_state, reward, done, _ = env.step(action)
            agent.store(state, action, reward, next_state, done)

            loss = agent.update()
            if loss is not None:
                losses.append(loss)

            state = next_state
            total_reward += reward
            if done:
                break

        agent.decay_epsilon()
        agent.anneal_beta(ep)

        if ep % TARGET_UPDATE == 0:
            agent.sync_target()

        ep_rewards.append(total_reward)
        ep_losses.append(np.mean(losses) if losses else 0.0)
        epsilons.append(agent.epsilon)

        if ep % 50 == 0:
            avg = np.mean(ep_rewards[-50:])
            print(f"  Episode {ep}/{N_EPISODES} | Avg Reward: {avg:.2f} | "
                  f"Epsilon: {agent.epsilon:.3f} | Loss: {ep_losses[-1]:.4f}")

    print("Training done.\n")
    return ep_rewards, ep_losses, epsilons


def evaluate(agent, env):
    print("Evaluating...")
    eval_rewards = []
    all_actions = []
    all_true = []

    for _ in range(EVAL_EPS):
        state = env.reset()
        ep_reward = 0.0

        for _ in range(EP_LEN):
            action = agent.select_action(state, training=False)
            next_state, reward, done, info = env.step(action)

            all_actions.append(action)
            all_true.append(info["true_tier"])
            ep_reward += reward
            state = next_state
            if done:
                break

        eval_rewards.append(ep_reward)

    all_actions = np.array(all_actions)
    all_true = np.array(all_true)

    # metric 1: average episode reward
    avg_reward = float(np.mean(eval_rewards))
    std_reward = float(np.std(eval_rewards))
    max_reward = EP_LEN * 1.5

    # metric 2: classification accuracy vs ground truth tiers
    accuracy = float(np.mean(all_actions == all_true)) * 100.0
    random_baseline = 100.0 / N_ACTIONS

    tier_names = ["No Action", "Advisory", "Caution", "Warning", "Emergency"]
    per_tier = {}
    for t in range(N_ACTIONS):
        mask = all_true == t
        n = int(mask.sum())
        correct = int((all_actions[mask] == t).sum()) if n > 0 else 0
        per_tier[t] = {
            "name": tier_names[t],
            "n": n,
            "correct": correct,
            "accuracy": correct / n * 100.0 if n > 0 else 0.0
        }

    # confusion matrix
    conf = np.zeros((N_ACTIONS, N_ACTIONS), dtype=int)
    for a, t in zip(all_actions, all_true):
        conf[t, a] += 1

    print("=" * 55)
    print("EVALUATION RESULTS")
    print("=" * 55)
    print(f"Metric 1 - Avg Episode Reward: {avg_reward:.3f} +/- {std_reward:.3f}")
    print(f"           Max possible:        {max_reward:.1f}")
    print(f"           % of max achieved:   {avg_reward/max_reward*100:.1f}%")
    print()
    print(f"Metric 2 - Classification Acc: {accuracy:.2f}%")
    print(f"           Random baseline:     {random_baseline:.1f}%")
    print(f"           Gain over random:    +{accuracy - random_baseline:.2f}%")
    print()
    print("Per-tier breakdown:")
    for t, v in per_tier.items():
        print(f"  Tier {t} ({v['name']:12s}): {v['correct']}/{v['n']}  {v['accuracy']:.1f}%")
    print("=" * 55)

    return {
        "avg_reward": avg_reward,
        "std_reward": std_reward,
        "max_reward": max_reward,
        "accuracy": accuracy,
        "random_baseline": random_baseline,
        "per_tier": per_tier,
        "eval_rewards": eval_rewards,
        "conf_matrix": conf,
        "tier_names": tier_names
    }


def plot_results(ep_rewards, ep_losses, epsilons, results):
    os.makedirs(OUT_DIR, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("DDQN + PER + Regularization + Ensemble Results - Urban Air Quality Health Risk Optimization",
                 fontsize=13, fontweight="bold")

    def smooth(arr, w=30):
        return np.convolve(arr, np.ones(w)/w, mode="valid")

    eps_axis = np.arange(1, N_EPISODES + 1)
    w = 30

    # training reward
    ax = axes[0, 0]
    ax.plot(eps_axis, ep_rewards, alpha=0.2, color="steelblue")
    ax.plot(eps_axis[w-1:], smooth(ep_rewards, w), color="steelblue", lw=2,
            label=f"{w}-ep avg")
    ax.set_title("Training Reward per Episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.legend()
    ax.grid(alpha=0.3)

    # training loss
    ax = axes[0, 1]
    ax.plot(eps_axis, ep_losses, alpha=0.2, color="coral")
    ax.plot(eps_axis[w-1:], smooth(ep_losses, w), color="crimson", lw=2)
    ax.set_title("Training Loss per Episode")
    ax.set_xlabel("Episode")
    ax.set_ylabel("MSE Loss")
    ax.grid(alpha=0.3)

    # epsilon decay
    ax = axes[0, 2]
    ax.plot(eps_axis, epsilons, color="green", lw=2)
    ax.axhline(EPS_MIN, color="gray", ls="--", label=f"min epsilon={EPS_MIN}")
    ax.set_title("Epsilon Decay")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Epsilon")
    ax.legend()
    ax.grid(alpha=0.3)

    # eval reward distribution
    ax = axes[1, 0]
    ax.boxplot(results["eval_rewards"], patch_artist=True,
               boxprops=dict(facecolor="steelblue", alpha=0.5))
    ax.axhline(results["avg_reward"], color="navy", ls="--",
               label=f"mean={results['avg_reward']:.2f}")
    ax.set_title("Evaluation Reward Distribution\n(Metric 1)")
    ax.set_ylabel("Total Episode Reward")
    ax.set_xticks([])
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    # per-tier accuracy
    ax = axes[1, 1]
    names = [v["name"] for v in results["per_tier"].values()]
    accs  = [v["accuracy"] for v in results["per_tier"].values()]
    colors = ["green" if a >= 50 else "orange" if a >= 25 else "red" for a in accs]
    bars = ax.bar(names, accs, color=colors, edgecolor="white")
    ax.axhline(results["random_baseline"], color="red", ls="--",
               label=f"random ({results['random_baseline']:.0f}%)")
    ax.axhline(results["accuracy"], color="navy", ls="-.",
               label=f"overall ({results['accuracy']:.1f}%)")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{acc:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_title("Per-Tier Accuracy\n(Metric 2)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8)
    ax.tick_params(axis="x", labelrotation=15, labelsize=8)
    ax.grid(alpha=0.3, axis="y")

    # confusion matrix
    ax = axes[1, 2]
    cm = results["conf_matrix"]
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    for i in range(N_ACTIONS):
        for j in range(N_ACTIONS):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.6 else "black",
                    fontsize=9)
    ticks = np.arange(N_ACTIONS)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([f"T{i}" for i in range(N_ACTIONS)])
    ax.set_yticklabels([f"T{i}" for i in range(N_ACTIONS)])
    ax.set_xlabel("Predicted Tier")
    ax.set_ylabel("True Tier")
    ax.set_title("Confusion Matrix")

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "ensemble_results.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved to {out_path}")


def main():
    print("DDQN + PER + Regularization + Ensemble - Urban Air Quality Health Risk Optimization\n")

    states, tiers, raw_scores = load_data(DATA_PATH)

    env   = AirQualityEnv(states, tiers)
    agent = DQNAgent()

    ep_rewards, ep_losses, epsilons = train(agent, env)
    results = evaluate(agent, env)

    # save model
    model_path = os.path.join(OUT_DIR, "ensemble_qnetwork.pt")
    # save all ensemble network weights
    for i, net in enumerate(agent.q_nets):
        torch.save(net.state_dict(), os.path.join(OUT_DIR, f"ensemble_qnetwork_{i}.pt"))
    print(f"Ensemble models saved to {OUT_DIR}")

    plot_results(ep_rewards, ep_losses, epsilons, results)

    # save training log
    pd.DataFrame({
        "episode": range(1, N_EPISODES + 1),
        "reward":  ep_rewards,
        "loss":    ep_losses,
        "epsilon": epsilons,
    }).to_csv(os.path.join(OUT_DIR, "ensemble_training_log.csv"), index=False)

    # save evaluation summary
    pd.DataFrame([
        {
            "metric":   "Average Episode Reward",
            "value":    round(results["avg_reward"], 4),
            "std":      round(results["std_reward"], 4),
            "baseline": "N/A",
            "notes":    f"Max possible = {results['max_reward']:.1f}"
        },
        {
            "metric":   "Risk-Tier Classification Accuracy (%)",
            "value":    round(results["accuracy"], 2),
            "std":      "N/A",
            "baseline": f"{results['random_baseline']:.1f}% (random)",
            "notes":    f"+{results['accuracy'] - results['random_baseline']:.2f}% above random"
        }
    ]).to_csv(os.path.join(OUT_DIR, "ensemble_evaluation_metrics.csv"), index=False)

    print("Done.")


if __name__ == "__main__":
    main()
