from src.snake_game.agent import DQNAgent
from src.snake_game.replay_buffer import ReplayBuffer
from src.snake_game.env import SnakeEnv

env = SnakeEnv(seed=42)

agent = DQNAgent(batch_size=64)

memory = ReplayBuffer(capacity=1000)

state, info = env.reset()

print("Testing action selection...")

action = agent.select_action(state)

print("Selected action:", action)

print("\nCollecting experiences...")

for i in range(100):
    state, info = env.reset() if i % 20 == 0 else (state, info)

    action = agent.select_action(state)

    next_state, reward, terminated, truncated, info = env.step(action)

    done = terminated or truncated

    memory.push(state, action, reward, next_state, done)

    state = next_state

    if done:
        state, info = env.reset()

print("Experiences stored:", len(memory))

print("\nTesting neural network training...")

loss = agent.train_step(memory)

print("Training loss:", loss)

print("Training steps:", agent.training_steps)

print("\nTesting epsilon decay...")

old_epsilon = agent.epsilon

agent.decay_epsilon()

print("Old epsilon:", old_epsilon)
print("New epsilon:", agent.epsilon)

print("\nAll tests completed!")
