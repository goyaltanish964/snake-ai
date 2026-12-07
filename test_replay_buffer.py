from src.snake_game.replay_buffer import ReplayBuffer

buffer = ReplayBuffer(capacity=100)

for i in range(20):
    state = [0.1] * 9
    action = i % 3
    reward = 10.0
    next_state = [0.2] * 9
    done = False

    buffer.push(state, action, reward, next_state, done)

print("Buffer size:", len(buffer))

batch = buffer.sample(5)

print("Sample size:", len(batch))
print("One experience:", batch[0])
