############################################################################
############################################################################
# THIS IS THE ONLY FILE YOU SHOULD EDIT
#
#
# Agent must always have these five functions:
#     __init__(self)
#     has_finished_episode(self)
#     get_next_action(self, state)
#     set_next_state_and_distance(self, next_state, distance_to_goal)
#     get_greedy_action(self, state)
#
#
# You may add any other functions as you wish
############################################################################
############################################################################

import numpy as np
import torch


class Network(torch.nn.Module):

    def __init__(self, input_dimension, output_dimension):
        super(Network, self).__init__()
        self.layer_1 = torch.nn.Linear(in_features=input_dimension, out_features=128)
        self.layer_2 = torch.nn.Linear(in_features=128, out_features=128)
        self.output_layer = torch.nn.Linear(in_features=128, out_features=output_dimension)

    def forward(self, input):
        layer_1_output = torch.nn.functional.relu(self.layer_1(input))
        layer_2_output = torch.nn.functional.relu(self.layer_2(layer_1_output))
        return self.output_layer(layer_2_output)

class DQN:

    def __init__(self):
        #input: state x and y coordinates
        # output: 3 actions (right, up, down) since agent never has to go left
        self.q_network = Network(input_dimension=2, output_dimension=3)
        self.target_q_network = Network(input_dimension=2, output_dimension=3)
        self.target_q_network.load_state_dict(self.q_network.state_dict())

        self.optimiser = torch.optim.Adam(self.q_network.parameters(), lr=5e-4)
        self.gamma = 0.99
        self.train_steps = 0
        self.update_steps = 200

    def train_q_network(self, buffer):
        if len(buffer.buffer) < buffer.batch_size: 
            return

        self.optimiser.zero_grad()
        loss = self._calculate_loss(buffer)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0) #to avoid exploding gradients
        self.optimiser.step()

        self.train_steps += 1

        # Update target network
        if self.train_steps % self.update_steps == 0:
            self.target_q_network.load_state_dict(self.q_network.state_dict())

    def _calculate_loss(self, buffer):
        indices, is_weights = buffer.get_minibatch(buffer.batch_size)
        batch = [buffer.buffer[i] for i in indices]

        states      = torch.tensor(np.array([t[0] for t in batch]), dtype=torch.float32)
        actions     = torch.tensor(np.array([t[1] for t in batch]), dtype=torch.int64)
        rewards     = torch.tensor(np.array([t[2] for t in batch]), dtype=torch.float32)
        next_states = torch.tensor(np.array([t[3] for t in batch]), dtype=torch.float32)
        dones       = torch.tensor(np.array([t[4] for t in batch]), dtype=torch.float32)
        weights     = torch.tensor(is_weights, dtype=torch.float32)

        predicted_q = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Double DQN
            next_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_q_network(next_states).gather(1, next_actions).squeeze(1)
            target_q = rewards + self.gamma * next_q * (1.0 - dones) #because if done => last action in episode

        td_errors = (target_q - predicted_q).abs().detach().cpu().numpy()
        element_loss = torch.nn.functional.smooth_l1_loss(predicted_q, target_q, reduction='none') #works better than mse loss
        loss = (weights * element_loss).mean() #scale down the loss contribution of sampled transition with high error

        buffer.update_priorities(indices, td_errors)

        return loss


class ReplayBuffer:

    def __init__(self, max_size=50000, batch_size=64, alpha=0.6, beta=0.5):
        self.buffer = []
        self.priorities = np.array([], dtype=np.float64) #for priority replay buffer
        self.max_size = max_size
        self.batch_size = batch_size
        self.alpha = alpha
        self.beta = beta
        self.epsilon = 1e-4

    def append(self, transition):
        max_p = float(self.priorities.max()) if len(self.priorities) > 0 else 1.0
        if len(self.buffer) >= self.max_size:
            self.buffer.pop(0)
            self.priorities = self.priorities[1:]
        self.buffer.append(transition)
        self.priorities = np.append(self.priorities, max_p)

    def get_minibatch(self, size): #get mini batch based on priorities
        scaled = self.priorities ** self.alpha
        probs = scaled / scaled.sum()
        indices = np.random.choice(len(self.buffer), size=size, replace=False, p=probs)
        # to correct for the sampling bias
        weights = (len(self.buffer) * probs[indices]) ** (-self.beta) 
        weights /= weights.max() #normalize the weights [0,1]
        return indices, weights.astype(np.float32)

    def update_priorities(self, indices, td_errors):
        for i, idx in enumerate(indices):
            self.priorities[idx] = float(td_errors[i]) + self.epsilon


class Agent:

    # Action definitions: right, up, down
    ACTIONS = np.array([
        [0.02,  0.0],   # 0: right
        [0.0,    0.02],   # 1: up
        [0.0,   -0.02],   # 2: down
    ], dtype=np.float32)

    def __init__(self):
        self.dqn = DQN()
        self.buffer = ReplayBuffer(max_size=50000, batch_size=64)

        # 200-step episodes => short enough for fast resets, long enough to reach the goal
        self.episode_length = 200
        self.num_steps_taken = 0
        self.steps_this_episode = 0 #replaced steps/num_episode by this variable
        self.iteration = 0

        self.state = None
        self.action_discrete = None
        self.action = None
        self.reached_goal = False

        # Exploration schedule.
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.9999
        self.warmup_steps = 300   # Pure random steps to seed the replay buffer

    def has_finished_episode(self):
        if self.steps_this_episode >= self.episode_length or self.reached_goal:
            self.iteration += 1
            self.steps_this_episode = 0
            self.reached_goal = False
            print(f"Ep {self.iteration:4d}")
            return True
        return False

    def get_next_action(self, state):
        # During warmup (first 300 steps) or with a probability less than epsilon, explore
        # highest probability to explore right since the goal is to the right
        if self.num_steps_taken < self.warmup_steps or np.random.random() < self.epsilon: #random number between 0 and 1
            # probabilities not set by epsilon-greedy algorithm (it is based on the enviornment)
            discrete_action = np.random.choice(3, p=[0.70, 0.15, 0.15])
        else:
            with torch.no_grad():
                q_vals = self.dqn.q_network(torch.tensor(state, dtype=torch.float32))
                # take the action that maximizes q 
                discrete_action = int(torch.argmax(q_vals).item()) 

        if self.num_steps_taken >= self.warmup_steps:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        self.state = state
        self.action_discrete = discrete_action
        self.action = self.ACTIONS[discrete_action].copy()
        self.num_steps_taken += 1
        self.steps_this_episode += 1

        return self.action

    def set_next_state_and_distance(self, next_state, distance_to_goal):
        done = 0.0

        # The closer to the goal the higher the reward
        # Negative reward to punish long steps until reaching goal
        reward = -distance_to_goal

        if distance_to_goal < 0.03:
            # Large bonus for reaching goal
            reward += 10.0
            # to terminate episode
            self.reached_goal = True
            done = 1.0
            print(f"  *** GOAL reached at episode step {self.steps_this_episode} ***")
        elif np.array_equal(self.state, next_state):
            # Wall collision => negative reward
            reward -= 0.5

        transition = (self.state, self.action_discrete, reward, next_state, done)
        self.buffer.append(transition)

        if self.num_steps_taken > self.warmup_steps:
            self.dqn.train_q_network(self.buffer)

    def get_greedy_action(self, state):
        with torch.no_grad():
            q_values = self.dqn.q_network(torch.tensor(state, dtype=torch.float32))
            discrete_action = int(torch.argmax(q_values).item())
        return self.ACTIONS[discrete_action].copy()