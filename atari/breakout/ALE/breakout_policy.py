# breakout_policy.py
import numpy as np

def cell_index(c: int, y: int, x: int) -> int:
    """Map (channel, row, col) to flat index under Channel-Major (C, H, W) order."""
    return c * 256 + y * 16 + x

def _max_pool_16x16(mask: np.ndarray) -> np.ndarray:
    """Downsample a boolean/float mask of shape (H, W) into a (16, 16) binary float32 grid."""
    h, w = mask.shape
    grid = np.zeros((16, 16), dtype=np.float32)
    ys = np.linspace(0, h, 17, dtype=int)
    xs = np.linspace(0, w, 17, dtype=int)
    for r in range(16):
        for c in range(16):
            sub = mask[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
            if np.any(sub):
                grid[r, c] = 1.0
    return grid

def _centroid_cell_16x16(mask: np.ndarray, default_y: int = None) -> np.ndarray:
    """Collapse a detected object mask into a single active (1.0) cell at its center of mass."""
    grid = np.zeros((16, 16), dtype=np.float32)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return grid
    h, w = mask.shape
    mean_y = float(np.mean(ys))
    mean_x = float(np.mean(xs))
    gy = int(np.clip(np.floor(mean_y * 16.0 / h), 0, 15))
    gx = int(np.clip(np.floor(mean_x * 16.0 / w), 0, 15))
    if default_y is not None:
        gy = default_y
    grid[gy, gx] = 1.0
    return grid

def preprocess_obs(rgb_obs: np.ndarray, prev_state: dict = None):
    """
    Convert raw ALE RGB observation (210, 160, 3) into flattened (1024,) float32 vector.
    """
    obs = np.asarray(rgb_obs, dtype=np.uint8)
    playfield = obs[32:196, 8:152, :]  # shape (164, 144, 3)

    r = playfield[:, :, 0]
    g = playfield[:, :, 1]
    b = playfield[:, :, 2]

    is_red_orange = (r > 160) & (g < 110) & (b < 110)
    is_colored = ((r > 50) | (g > 50) | (b > 50)) & ~((r == g) & (g == b))

    paddle_region = np.zeros_like(is_red_orange)
    paddle_region[152:163, :] = is_red_orange[152:163, :]

    brick_region = np.zeros_like(is_colored)
    brick_region[24:90, :] = is_colored[24:90, :]

    # Isolate 2x4 ball across full playfield (0..152) while filtering out 8-pixel-wide red bricks
    ball_candidates = is_red_orange[0:152, :].copy()
    w = ball_candidates.shape[1]
    run5 = (
        ball_candidates[:, 0:w - 4]
        & ball_candidates[:, 1:w - 3]
        & ball_candidates[:, 2:w - 2]
        & ball_candidates[:, 3:w - 1]
        & ball_candidates[:, 4:w]
    )
    wide_red = np.zeros_like(ball_candidates)
    for shift in range(5):
        wide_red[:, shift:w - 4 + shift] |= run5

    ball_region = np.zeros_like(is_red_orange)
    ball_region[0:152, :] = ball_candidates & (~wide_red)

    ch0_paddle = _centroid_cell_16x16(paddle_region, default_y=15)
    ch1_bricks = _max_pool_16x16(brick_region)
    ch2_ball = _centroid_cell_16x16(ball_region)

    if prev_state is None or "ball_grid" not in prev_state:
        ch3_trail = np.zeros((16, 16), dtype=np.float32)
    else:
        ch3_trail = prev_state["ball_grid"].astype(np.float32).copy()

    missed_count = 0 if prev_state is None else int(prev_state.get("missed_count", 0))
    if np.sum(ch2_ball) == 0.0:
        missed_count += 1
        if (
            missed_count == 1
            and prev_state is not None
            and np.sum(prev_state.get("ball_grid", 0)) > 0.0
            and int(prev_state.get("ball_y", 15)) < 13
        ):
            ch2_ball = prev_state["ball_grid"].astype(np.float32).copy()
            ch3_trail = prev_state.get("prev_ball_grid", ch2_ball).astype(np.float32).copy()
    else:
        missed_count = 0

    ball_ys, ball_xs = np.nonzero(ch2_ball)
    pad_ys, pad_xs = np.nonzero(ch0_paddle)
    trail_ys, trail_xs = np.nonzero(ch3_trail)

    new_prev_state = {
        "ball_grid": ch2_ball.copy(),
        "prev_ball_grid": ch3_trail.copy(),
        "missed_count": missed_count,
        "ball_x": int(ball_xs[0]) if len(ball_xs) > 0 else None,
        "ball_y": int(ball_ys[0]) if len(ball_ys) > 0 else None,
        "prev_ball_x": int(trail_xs[0]) if len(trail_xs) > 0 else None,
        "prev_ball_y": int(trail_ys[0]) if len(trail_ys) > 0 else None,
        "paddle_x": int(pad_xs[0]) if len(pad_xs) > 0 else None,
    }

    tensor = np.stack([ch0_paddle, ch1_bricks, ch2_ball, ch3_trail], axis=0).astype(np.float32)
    obs_flat = tensor.reshape(1024)
    return obs_flat, new_prev_state

def build_weights() -> dict:
    """
    Construct hand-authored MLP weights for ALE/Breakout-v5.
    Architecture: 1024 -> 64 (tanh) -> 32 (tanh) -> 4 (logits).
    """
    W1 = np.zeros((1024, 64), dtype=np.float32)
    b1 = np.zeros((64,), dtype=np.float32)

    W2 = np.zeros((64, 32), dtype=np.float32)
    b2 = np.zeros((32,), dtype=np.float32)

    W3 = np.zeros((32, 4), dtype=np.float32)
    b3 = np.zeros((4,), dtype=np.float32)

    for y in range(16):
        y_norm = (y - 7.5) / 7.5
        for x in range(16):
            x_norm = (x - 7.5) / 7.5

            W1[cell_index(0, y, x), 0] = 0.5 * x_norm
            W1[cell_index(2, y, x), 1] = 0.5 * x_norm
            W1[cell_index(2, y, x), 2] = 0.5 * y_norm
            W1[cell_index(2, y, x), 3] = 10.0

            W1[cell_index(2, y, x), 4] = 0.5 * x_norm
            W1[cell_index(3, y, x), 4] = -0.5 * x_norm

            W1[cell_index(2, y, x), 5] = 15.0 * y_norm + 20.0
            W1[cell_index(3, y, x), 5] = -15.0 * y_norm + 20.0

            if x == 0:
                W1[cell_index(2, y, x), 6] = 10.0
                W1[cell_index(3, y, x), 6] = 10.0

            if x == 15:
                W1[cell_index(2, y, x), 7] = 10.0
                W1[cell_index(3, y, x), 7] = 10.0

            W1[cell_index(3, y, x), 8] = 10.0

    b1[3] = -5.0
    b1[5] = -39.0  # Fixed in Prompt 4D to prevent vertical quantization dropout
    b1[6] = -15.0
    b1[7] = -15.0
    b1[8] = -5.0

    c_gain = 150.0
    v_gain = 300.0
    dead_zone = 7.5

    W2[3, 0] = 20.0
    W2[5, 0] = 20.0
    W2[8, 0] = 20.0
    W2[1, 0] = c_gain
    W2[0, 0] = -c_gain
    W2[4, 0] = v_gain
    b2[0] = -60.0 - dead_zone

    W2[3, 1] = 20.0
    W2[5, 1] = 20.0
    W2[8, 1] = 20.0
    W2[1, 1] = -c_gain
    W2[0, 1] = c_gain
    W2[4, 1] = -v_gain
    b2[1] = -60.0 - dead_zone

    W2[3, 2] = 20.0
    W2[8, 2] = -20.0
    W2[6, 2] = 20.0
    W2[1, 2] = c_gain
    W2[0, 2] = -c_gain
    b2[2] = -20.0 - dead_zone

    W2[3, 3] = 20.0
    W2[8, 3] = -20.0
    W2[7, 3] = 20.0
    W2[1, 3] = -c_gain
    W2[0, 3] = c_gain
    b2[3] = -20.0 - dead_zone

    W2[3, 4] = 20.0
    W2[5, 4] = -20.0
    W2[8, 4] = 20.0
    W2[1, 4] = 0.5 * c_gain
    W2[0, 4] = -c_gain
    b2[4] = -60.0 - dead_zone

    W2[3, 5] = 20.0
    W2[5, 5] = -20.0
    W2[8, 5] = 20.0
    W2[1, 5] = -0.5 * c_gain
    W2[0, 5] = c_gain
    b2[5] = -60.0 - dead_zone

    W2[3, 6] = -20.0
    b2[6] = 0.0

    b3[0] = 2.0
    W3[6, 1] = 20.0
    b3[1] = 15.0

    W3[0, 2] = 20.0
    W3[2, 2] = 20.0
    W3[4, 2] = 20.0
    b3[2] = 58.0

    W3[1, 3] = 20.0
    W3[3, 3] = 20.0
    W3[5, 3] = 20.0
    b3[3] = 58.0

    return {
        "W1": W1,
        "b1": b1,
        "W2": W2,
        "b2": b2,
        "W3": W3,
        "b3": b3,
    }

def forward_with_activations(obs_flat: np.ndarray, weights: dict):
    x = np.asarray(obs_flat, dtype=np.float32)
    h1 = np.tanh(np.dot(x, weights["W1"]) + weights["b1"])
    h2 = np.tanh(np.dot(h1, weights["W2"]) + weights["b2"])
    logits = np.dot(h2, weights["W3"]) + weights["b3"]
    return logits, h1, h2

def forward(obs_flat: np.ndarray, weights: dict) -> np.ndarray:
    logits, _, _ = forward_with_activations(obs_flat, weights)
    return logits

def act(
    obs_flat: np.ndarray,
    weights: dict,
    deterministic: bool = False,
    rng: np.random.Generator = None,
) -> int:
    logits = forward(obs_flat, weights)
    if deterministic:
        return int(np.argmax(logits))
    shifted = logits - np.max(logits)
    exp_logits = np.exp(shifted)
    probs = exp_logits / np.sum(exp_logits)
    if rng is None:
        return int(np.random.choice(len(probs), p=probs))
    return int(rng.choice(len(probs), p=probs))
