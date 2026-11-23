# Zero-Training MLP for Atari Breakout (`ALE/Breakout-v5`)

![Atari Breakout - Weight Space Neural Network](https://github.com/aarayas2/models/blob/main/atari/breakout/ALE/breakout_episode_v14a.gif)


Welcome to the **Atari Breakout Zero-Training MLP** project! 

This project demonstrates how a hand-authored, 3-layer Multi-Layer Perceptron (MLP) can master `ALE/Breakout-v5` **without a single gradient update or Reinforcement Learning step**. By combining physical ball-trajectory math, bilinear sub-pixel spatial encoding, and action-delay compensation directly into network weights, our champion model (`v14a`) achieves a **148.57 average score** over 100 benchmark episodes!

---

## 🎯 The Challenge: Why ALE/Breakout-v5 Is Hard

Under standard Arcade Learning Environment (`ALE`) settings:
1. **Frameskip = 4:** The environment runs 4 physics steps per action call, meaning a single movement step moves the paddle by a large distance (~18–20 pixels).
2. **25% Sticky Actions (`repeat_action_probability = 0.25`):** 1 out of 4 actions repeats the previous frame's keypress regardless of what the agent outputs, creating control latency.
3. **Paddle Shrinkage:** Once the ball strikes the top wall, the paddle shrinks from **16 pixels** down to **8 pixels** ($\pm 4\text{ px}$ half-width), leaving zero room for overshooting.

---

## 🚀 Performance Progression

Every major iteration introduced isolated physics and control enhancements. Here is how our 100-episode benchmark scores progressed:

| Version | Core Change / Key Breakthrough | 100-Episode Mean | Max Score | Standout Feature |
| :--- | :--- | :---: | :---: | :--- |
| **`v4`** | Baseline reactive grid agent | `28.95` | `75.0` | Raw tracking without ball vector prediction. |
| **`v8a`** | Height-scaled lead field ($vx \cdot (9 - y)$) | `53.90` | `142.0` | Linear velocity extrapolation. |
| **`v11`** | Triangle-wave wall reflection & secant tracking | `93.60` | `210.0` | Projects landing point across side walls. |
| **`v12`** | 2-step secant velocity & $0.65 / 0.35$ upward center-bias | `135.93` | `365.0` | Smooth velocity estimates during brick hits. |
| **`v14a` (🏆 Champion)** | Calibrated $0.55 / 0.45$ upward center-bias | **`148.57`** | **`395.0`** | **15 episodes over 300+ score! Zero missed balls on trace.** |
| **`v15b`** | *A/B Test:* Contact row $14.5 \rightarrow 14.25$ | `85.75` | `321.0` | Reverted (cut off steep diagonal reflections early). |

---

## 🧠 How It Works: Key Technical Breakthroughs

Our architecture transforms raw Atari screen observations into accurate movement decisions through a 4-channel $16 \times 16$ spatial grid ($1024$ continuous inputs) fed into a `1024 -> 64 -> 32 -> 4` MLP architecture (67,812 parameters; 2,606 non-zero active weights).

```
Raw RGB Obs (210, 160, 3) 
   │
   ▼
Preprocessing & Object Tracking (Paddle, Bricks, Ball)
   │
   ▼
Sub-Pixel Bilinear Grid Splatting (4 Channels: CH0..CH3)
   │  ├── CH0: Paddle Centroid
   │  ├── CH1: Active Brick Grid
   │  ├── CH2: Reflected Landing Target (CH2_Ball)
   │  └── CH3: Ball Trail / Velocity Memory
   ▼
3-Layer Hand-Authored MLP (Tanh Activations)
   │
   ▼
Action Logits: [0: NOOP, 1: FIRE, 2: RIGHT, 3: LEFT]
```

### 1. Bilinear Sub-Pixel Grid Splatting
Rather than rounding the ball and paddle positions to whole integer grid cells (which creates spatial jitter), continuous sub-pixel coordinates $(f_x, f_y) \in [0, 15]$ are bilinearly distributed across adjacent grid cells. This maintains exact fractional precision while preserving unit-mass gating for activation thresholds.

### 2. Wall-Reflected Trajectory Projection (`_project_reflected_landing_x`)
When the ball moves downward ($vy > 0.15$), the system calculates its exact landing column at paddle height (`paddle_row = 14.5`). If the trajectory hits a side wall, it reflects the ball trajectory using a triangle-wave function across playfield boundaries $[0.0, 15.0]$ (period = $30.0$):
$$m = (bx + slope \cdot (14.5 - by)) \bmod 30.0$$
$$\text{Target } X = \begin{cases} m & \text{if } m \le 15.0 \\ 30.0 - m & \text{otherwise} \end{cases}$$

### 3. Upward Center-Biasing ($0.55 \cdot bx + 0.45 \cdot 7.5$)
When the ball flies upward into the brick field ($vy < -0.05$), predicting exact bounces off multiple bricks is noisy. Instead, the agent smoothly shadows the ball while drawing the paddle back toward the center column ($x = 7.5$). This keeps the paddle centered and ready for fast rebounds anywhere on the court.

### 4. Dual-Zone Hysteresis & Sticky Action Dead-Zones
To prevent paddle jitter caused by 25% ALE sticky action delays:
* **Far Distance Gate (`dead_zone_far = 12.5`):** Triggers aggressive movement when the target is far.
* **Near Catch Zone (`dead_zone_near = 10.5`):** Relaxes movement slightly near the paddle center to keep the paddle stable when tracking fine adjustments.

---

## 🛠️ Project Structure

```text
├── breakout_policy.py    # Preprocessing, trajectory projection, and MLP forward pass
├── generate_weights.py   # Hand-authored weight constructor for W1, b1, W2, b2, W3, b3
├── evaluate.py           # Evaluation pipeline for ALE/Breakout-v5 (scores, steps, lives)
├── breakout_weights.npz  # Saved model weights dictionary
└── requirements.txt      # Dependencies (gymnasium[atari], ale-py, numpy)
```

---

## 💻 Quick Start & Evaluation

### Installation
```bash
pip install -r requirements.txt
```

### Running Quick Benchmark (20 Episodes)
```bash
python evaluate.py --episodes 20
```

### Running Full Champion Benchmark (100 Episodes)
```bash
python evaluate.py --episodes 100
```

---

## 🌟 Summary & What's Next

With `v14a`, we established a state-of-the-art zero-training baseline for Atari Breakout (**148.57 mean score**). 

**Potential next steps:**
1. **Offensive Tunneling:** Incorporating `CH1` brick density into the target offset to carve side tunnels above the red row.
2. **Porting to `ALE/Pong-v5`:** Adapting this exact zero-training architecture (rotated 90°) to achieve dominant $+15$ to $+21$ shutout wins against the built-in Atari Pong AI!