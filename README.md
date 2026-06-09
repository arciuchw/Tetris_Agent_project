# Tetris Agent

## Project overview

This repository contains two Jupyter notebooks for training a Tetris-playing actor-critic agent using the `tetris_gymnasium` environment. This repository is forked from JakubNewadzi's repository as it was created as a team project. 

- `projekt_agent_critic_classic.ipynb` — classic actor-critic implementation with online updates.
- `projekt_agent_critic.ipynb` — alternative actor-critic version with replay buffer and batched training.

## Key concepts

- The environment is based on `gymnasium` and `tetris_gymnasium`.
- The agent uses 40 discrete placement actions: 4 rotation states × 10 horizontal positions.
- The board observation is preprocessed into a binary 20×10 playfield.
- The project extracts handcrafted features from the board:
  - total column height
  - holes
  - maximum column height
  - bumpiness
  - row transitions
  - column transitions
  - well sum

## Example game state

The attached screenshot presents a typical Tetris board state used for model evaluation. It shows:

- a partially filled 20×10 playfield with many colorful tetrominoes already placed,
- a dense lower region where the agent must avoid creating holes,
- a relatively open upper area where the next placement decision is still critical.

This view is useful for the PDF because it illustrates the kind of board geometry that the actor-critic agent must evaluate in order to balance line clears, height reduction and hole minimization.

## Screenshots

Classic actor-critic state. As can be seen, without the buffer the elements drop in 'designated' spots resulting in a small amount of time played.

![Classic actor-critic state](readme_images/actor_critic_classic.png)

Alternative actor-critic state. The added buffer and longer training turns out to significantly improve the end result, as well as the play of about 3 minutes.

![Alternative actor-critic state](readme_images/actor_critic_alternate.png)

## Neural network architecture

Both notebooks use convolutional feature extractors followed by fully connected layers:

- Actor network
  - 2 convolutional layers
  - flatten and dense projection to `action_dim`
  - softmax policy output
- Critic network
  - identical conv encoder
  - dense projection to a single state value

## Reward shaping and action execution

- `step_placement` performs piece rotation, horizontal movement, and hard drop.
- Base reward is taken from `info['lines_cleared']`.
- When lines are cleared, the reward is amplified with a squared multiplier.
- Additional dense rewards are applied based on board features:
  - height change
  - hole change
  - bumpiness change
  - row transition change
  - column transition change
  - well sum change

## Training details

### Classic notebook

- Uses the actor-critic loop with immediate training after each move.
- Actor and critic are updated every step.
- Entropy regularization is used to encourage exploration.
- The training loop runs until a line-cleared threshold is reached or a maximum epoch count is met.

Example online update from the classic actor-critic implementation:

```python
state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
next_state_t = torch.tensor(next_state, dtype=torch.float32, device=self.device).unsqueeze(0)
reward_t = torch.tensor(reward, dtype=torch.float32, device=self.device)
done_t = torch.tensor(float(done), dtype=torch.float32, device=self.device)

value = self.critic(state_t)
with torch.no_grad():
    next_value = self.critic(next_state_t)
target = reward_t + self.gamma * next_value * (1 - done_t)
advantage = target - value

critic_loss = F.mse_loss(value, target.detach())
actor_loss = -(log_prob * advantage.detach() + self.entropy_coeff * entropy)

self.actor_optimizer.zero_grad()
actor_loss.backward()
nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
self.actor_optimizer.step()

self.critic_optimizer.zero_grad()
critic_loss.backward()
nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
self.critic_optimizer.step()
```

### Alternative notebook

- Uses a replay buffer and batch updates.
- The agent collects transitions in memory and trains in batches.
- Training is performed with multiple update steps per epoch.
- The model saves progress to `actor_critic_alternative.pth`.

## Evaluation and logging

Both notebooks track:

- average reward per epoch
- total lines cleared per epoch
- delta statistics for horizontal placement behavior

The notebooks also include plots of:

- reward progress
- lines cleared progress

## Dependencies

Recommended packages:

- `python`
- `gymnasium`
- `tetris_gymnasium`
- `torch`
- `numpy`
- `matplotlib`
- `opencv-python`

## How to run

1. Install dependencies:

```bash
pip install gymnasium torch matplotlib opencv-python tetris-gymnasium
```

2. Open one of the notebooks in Jupyter Lab or Jupyter Notebook.
3. Execute the cells sequentially.
4. Use `agent.save_model(...)` and `agent.load_model(...)` to save or restore trained weights.

## Notes

- Both notebooks are designed for experimentation with reward shaping and actor-critic training.
- The classic notebook emphasizes online learning, while the alternative notebook uses experience replay and batched updates.
