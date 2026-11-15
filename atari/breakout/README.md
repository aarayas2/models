# MinAtar Breakout: Weight-Space Programming with Gemini Argon

![BreakOut MinAtar - Weight Space Neural Network](https://github.com/aarayas2/models/blob/main/atari/breakout/breakout_episode.gif)

Welcome! If you're new to **Weight-Space Programming**, think of it like this: normally, we train a neural network by letting it play a game millions of times and adjusting its numbers (weights) using trial-and-error math (called *gradient descent* or *reinforcement learning*). 

In this project, **we didn't train the network at all**. Instead, we wrote a small neural network (`600 inputs -> 32 hidden neurons -> 32 hidden neurons -> 6 action outputs`) by hand—picking the exact connection weights using pure geometry and logic, just like writing a computer program!

This `README.md` walks you through:
1. Every exact prompt used in our conversation from start to finish.
2. What each generated file is and how they fit together.
3. Improved "fixed-up" prompts (both a 4-step sequence and a single one-shot prompt) that bake in all the bug fixes we discovered along the way.
4. A beginner-friendly setup guide to run the game and watch the AI play.

---

## 1. Complete Verbatim Prompt History

> **Note on Conversation Recall & Completeness:**  
> Below are the **8 prompts** present in the active conversation history of this thread, reproduced 100% verbatim without any paraphrasing, cleanup, or reordering. *(If you also ran earlier experiments in separate threads or notebooks—such as 500-input checkpoint debugging—those are separate from this 8-turn replication thread; we do not claim this list is exhaustive beyond the exact turns recorded in this conversation.)*

### Prompt 1 — Initial Specification & Environment Verification (Turn 1)
```text
You are replicating Experiment 5 (Breakout) from "Sparks of Weight-Space Programming"
— but as a WORKING replication, not a one-shot text dump.

GOAL FOR THIS WHOLE CONVERSATION:
Produce a hand-written (no training, no gradients, no PPO, no fitting to rollouts)
MLP policy that plays MinAtar Breakout from start to finish, plus runnable code
and downloadable weights.

CONSTRAINTS FOR THIS WHOLE CONVERSATION:
- No training loops. No gradient descent. No learning from rewards.
- Weights must be AUTHOR-ED by reasoning about the game, like a program.
- You may use Python to GENERATE weights from your design and to EVALUATE the
  finished network, but you may NOT fit weights to evaluation data.
- Keep all state in this conversation. Do not ask me to paste anything.
  Refer back to your own prior outputs by name.

YOUR TASK IN THIS PROMPT — SPEC ONLY, NO WEIGHTS YET:
1. State the exact target architecture:
   Input 600 -> Hidden1 32 (tanh) -> Hidden2 32 (tanh) -> Output 6 logits.
   All weights/biases start at 0. You will fill them by hand-design.
2. Verify, from the installed `minatar` package / its source (not from memory),
   and report in a table:
   - Observation shape and dtype, and what flattening order you will use
     (channel-major vs row-major). This choice must be FIXED and used everywhere.
   - The exact meaning and index of each of the 6 input channels.
   - The exact meaning and index of each of the 6 actions.
   - What each cell value means (e.g. 0/1, one-hot).
   - How Breakout scoring, lives, ball/paddle spawn, and episode termination
     actually work in MinAtar.
   - Sticky-action behaviour and default env kwargs you will use.
3. List every ambiguity you found, and the DECISION you are locking in for it.
   If two sources disagree, say which one wins and why.
4. End with a "FROZEN SPEC" block I can hold you to in later prompts:
   observation flattening, channel indices, action indices, architecture,
   activation, weight shapes, and eval settings (episodes, max steps,
   sticky actions, action sampling vs argmax).

Do NOT write any weights yet. Do NOT write generator code yet.
Output only the verified spec + frozen spec block.
```

### Prompt 2 — Pseudocode Program & Neuron-by-Neuron Weight Blueprint (Turn 2)
```text
Using ONLY the FROZEN SPEC from Prompt 1 — do not change it:

Design the Breakout policy as an explicit program FIRST, then translate it
into this exact network: 600 -> 32 (tanh) -> 32 (tanh) -> 6.

STEP 1 — PROGRAM:
Write the intended policy in plain pseudocode, e.g.:
- Track paddle x, ball x/y, ball velocity (from current + previous frame if
  available, otherwise from projectile/trail channels).
- Predict ball landing x at paddle row, accounting for wall bounces.
- Move paddle toward predicted landing x, with dead-zone / no-op when aligned.
- Handle edge cases: ball moving away, ball stuck / serve, ball near top,
  paddle at wall, missing ball detection.

Be explicit about what you will do when information is MISSING from a single
frame (e.g. velocity). Do not pretend the network sees more than the 600 inputs.

STEP 2 — WEIGHT BLUEPRINT:
Map that program onto the network, neuron by neuron:
- Hidden1 (32 units): list each unit, what feature it computes, which input
  channels/positions it reads, and its approximate weights/biases in words
  (e.g. "strong +w on ball channel at row y, -w on paddle channel").
- Hidden2 (32 units): list each unit, what decision/combination it computes
  from Hidden1.
- Output (6 units): how each action logit is formed from Hidden2, including
  how you suppress illegal/useless actions and how no-op vs left/right is
  decided.
- Explain how tanh saturation is handled: keep pre-activations in a sane
  range, do not rely on huge weights.

Include a "FAILURE MODES" section: 5+ ways this hand-designed policy could
fail (e.g. mispredicted bounce, oscillation, chasing ball instead of landing
point), and which Hidden1/Hidden2 unit is responsible for preventing each.

Do NOT emit numeric weight matrices yet. Do NOT emit code yet.
End with a checklist that Prompt 3 must satisfy.
```

### Prompt 3 — Policy & Weight Generator Code Implementation (Turn 3)
```text
Using ONLY the FROZEN SPEC (Prompt 1) and WEIGHT BLUEPRINT (Prompt 2):

Now implement it.

OUTPUT FORMAT — STRICT:
Return ONLY source code, in separate fenced blocks, one per file, each
starting with its filename as the first line comment. No prose outside code
blocks except a 5-line summary before the blocks.

FILES TO PRODUCE:
1. `breakout_policy.py`
   - `build_weights() -> dict` returning exactly:
     `W1 (600,32), b1 (32,), W2 (32,32), b2 (32,), W3 (32,6), b3 (6,)`
   - Every weight must come from your blueprint, expressed as readable
     formulas / loops over grid positions / channels — NOT a giant pasted
     numeric array, and NOT random initialization.
   - `forward(obs_flat, weights) -> logits` using tanh exactly as specified.
   - `act(obs_flat, weights, deterministic=False)` — argmax if deterministic,
     else sampled action.
   - No MinAtar import inside this file (pure numpy).

2. `generate_weights.py`
   - Imports `build_weights()` from `breakout_policy.py`, calls it,
     saves `breakout_weights.npz` with keys `W1,b1,W2,b2,W3,b3`.
   - Prints shapes, dtype, min/max/mean per tensor, and count of nonzero weights.
   - Asserts all shapes match the FROZEN SPEC.

3. `README_REPLICATION.md`
   - How to run generation + evaluation, what the design is in 10 lines,
     and what is hand-designed vs what is NOT trained.

WEIGHTS DELIVERABLE:
After the code blocks, provide `breakout_weights.npz` as a downloadable file
generated by running `generate_weights.py`. Do NOT paste the weights as text
in chat. If you cannot attach a file in this environment, output a complete
`generate_weights.py` that reproduces the exact `.npz` deterministically when
I run it, and say so explicitly.

Do NOT change the spec or blueprint to make the code easier. If the blueprint
is unimplementable as written, say which unit is unimplementable and give the
minimal fix, then implement the fixed version.
```

### Prompt 4 — Evaluation Script, Diagnostics, & Iterative Hand-Edits (Turn 4)
```text
Using the code + weights from Prompt 3 — do not redesign from scratch unless
evaluation proves a specific unit is wrong:

1. Create `evaluate.py`:
   - Loads `breakout_weights.npz`, runs MinAtar Breakout with the FROZEN SPEC
     env settings.
   - Reports, over at least 100 episodes (not 1):
     mean / median / max score, mean episode length, mean lives used,
     % episodes reaching score > 0, > 100, > 300, and a histogram of scores.
   - Saves `eval_results.json` and `eval_log.txt` with per-episode scores.
   - Includes a `--render-episode` / `--save-gif` mode that plays ONE full
     episode from start to finish and saves it, so I can watch it.
   - Includes a `--debug-episode` mode that logs, per step for the first
     200 steps: ball pos, paddle pos, predicted landing x, chosen action,
     and which Hidden1 units had largest activation.

2. Run the evaluation (or give me the exact commands if you cannot run it
   here) and report the results in a table.

3. DIAGNOSE, DO NOT RETRAIN:
   From the debug log only, name the top 3 failure modes, map each to a
   specific Hidden1/Hidden2/output unit from Prompt 2, and propose a
   MINIMAL hand-edit to that unit (change a weight formula / bias /
   threshold, not a retrain).
   Apply at most ONE fix at a time, re-run evaluation, and report
   before/after. Keep a CHANGELOG in `CHANGELOG.md`:
   `Fix # / Unit changed / Reason / Before score / After score`.

4. STOP CONDITION:
   Stop iterating when EITHER:
   (a) mean score is stable across 100 episodes AND at least one full episode
       plays from start to finish without getting stuck in a loop, OR
   (b) you have applied 5 fixes and gains have plateaued — then report the
       plateau and the remaining failure mode honestly.

Final output must be: updated `breakout_policy.py` (if changed),
`breakout_weights.npz` (regenerated), `evaluate.py`, `eval_results.json`,
and `CHANGELOG.md`. No weights as chat text.
```

### Prompt 5 — Binary `.npz` Verification & Downloadable Attachment Request (Turn 5)
```text
Using ONLY the final `breakout_policy.py` and `generate_weights.py` from
Prompt 3 (plus any fixes already applied in Prompt 4) — do NOT redesign
weights, do NOT paste weights as text.

YOUR TASK IN THIS PROMPT — PRODUCE A DOWNLOADABLE FILE, NOT TEXT:

1. Run the code using your code-execution / Python tool, do NOT simulate it:
   - Run `generate_weights.py`
   - It must create a real binary file named exactly:
     `breakout_weights.npz`

2. Verify the file by LOADING IT BACK in the same run:
   - Load `breakout_weights.npz`
   - Assert exact keys and shapes:
     `W1 (600,32), b1 (32,), W2 (32,32), b2 (32,), W3 (32,6), b3 (6,)`
   - Assert dtype is float32 or float64, no NaN, no Inf.
   - Run ONE smoke-test forward pass with a dummy obs of shape (600,)
     and confirm it returns 6 logits.
   - Print: shapes, dtype, per-tensor min/max/mean, nonzero count,
     file size in KB, and SHA256 of the file.

3. DELIVERABLE — FILE ATTACHMENT ONLY:
   - Attach the generated `breakout_weights.npz` file to your reply as a
     downloadable file attachment.
   - Do NOT output the weights in a code block.
   - Do NOT output the weights as base64 in a code block.
   - Do NOT output the weights as a numeric array, CSV, JSON, or pasted text.
   - Do NOT output a link to a code block containing weights.
   - The ONLY weight output allowed is the attached `.npz` file itself.

4. After the attachment, output ONLY this short verification block as text:
```

### Prompt 6 — Local Python & PyTorch Setup Question (Turn 6)
```text
OK so I have these files : 

breakout_policy.py
breakout_weights.npz
CHANGELOG.md
evaluate.py
eval_results.json
generate_weights.py

instal python and pytroch tell me how to run this the goal is to see it run breakout game plus the weight
```

### Prompt 7 — Fixing MinAtar `random_seed` TypeError (Turn 7)
```text
getting following error if there is a fix please provide entire python file:

python evaluate.py --render-episode --save-gif breakout_episode.gif
Traceback (most recent call last):
  File "D:\github\models\atari\breakout\evaluate.py", line 327, in <module>
    main()
  File "D:\github\models\atari\breakout\evaluate.py", line 321, in main
    run_render_episode(weights, save_gif_path=args.save_gif, seed=args.seed, max_steps=args.max_steps)
  File "D:\github\models\atari\breakout\evaluate.py", line 177, in run_render_episode
    env = make_env(sticky_action_prob=0.1, seed=seed)
  File "D:\github\models\atari\breakout\evaluate.py", line 114, in make_env
    env = Environment("breakout", sticky_action_prob=sticky_action_prob, random_seed=seed)
TypeError: Environment.__init__() got an unexpected keyword argument 'random_seed'
```

### Prompt 8 — Improving Gameplay Longevity (Turn 8)
```text
 it still does not play the entire game can you help make it play entire game

following is command used:
python evaluate.py --render-episode --save-gif breakout_episode.gif
```

### Prompt 9 — Debugging the Regression in `breakout_policy.py` (Turn 9)
```text
It seem to gotten worst mind double check I have update breakout_policy.py to your previous comment
```

---

## 2. Friendly Guide to Every File in This Project

Here is what each file in your folder does in plain English, how they connect to one another, and how to use them:

### 1. `breakout_policy.py` (The Brain Blueprint)
* **What it is:** A pure-NumPy Python module that contains the mathematical recipe for our neural network.
* **What it does:** 
  * `build_weights()` creates the 6 weight and bias arrays (`W1`, `b1`, `W2`, `b2`, `W3`, `b3`) from scratch using simple loops over the `10x10` screen grid.
  * **Layer 1 (`W1, b1`)** looks at the 600 input pixels and figures out where the paddle is (`H1_0`), where the ball is (`H1_1`), whether the ball is on screen (`H1_2`), which way the ball is moving horizontally (`H1_3`), and whether the ball just bounced off the left or right wall (`H1_4`, `H1_5`).
  * **Layer 2 (`W2, b2`)** compares the ball's predicted target column (`ball_x + velocity`) against the paddle's column (`paddle_x`) with a half-cell "dead-zone" so the paddle doesn't jitter when it's already lined up.
  * **Layer 3 (`W3, b3`)** turns those comparisons into 6 action scores (*logits*—think of logits as raw confidence votes for each button on the controller).
  * `forward()` and `act()` run the network on any game frame to pick an action (`No-op`, `Left`, or `Right`).
* **How it relates to other files:** Both `generate_weights.py` and `evaluate.py` import this file. You don't run `breakout_policy.py` directly; instead, the other scripts call it.

### 2. `generate_weights.py` (The Compiler)
* **What it is:** A short script that builds and validates the actual binary weight file.
* **What it does:** It imports `build_weights()` from `breakout_policy.py`, checks that all array shapes and data types (`float32`) match the specification, prints a summary table (minimum, maximum, average, and how many of the 20,486 numbers are non-zero), and saves everything into `breakout_weights.npz`.
* **When to run it:** Run `python generate_weights.py` anytime you edit `breakout_policy.py` or whenever you need to create a fresh `breakout_weights.npz` file.

### 3. `breakout_weights.npz` (The Saved Brain)
* **What it is:** A compressed NumPy archive file (`.npz`) holding the 6 numeric arrays (`W1`, `b1`, `W2`, `b2`, `W3`, `b3`—a total of 20,486 floating-point numbers).
* **What it does:** It stores the finished, ready-to-play neural network weights on disk so `evaluate.py` (or a PyTorch script) can load them instantly.
* **How to use it:** You don't open this file in a text editor (it's a binary file). `generate_weights.py` creates it, and `evaluate.py` loads it automatically.

### 4. `evaluate.py` (The Game Runner & Visualizer)
* **What it is:** The main script that plugs your neural network into the MinAtar Breakout game engine.
* **What it does:** It loads `breakout_weights.npz`, translates the game's `10x10x4` screen into the network's `600`-number input format, and runs the game loop. It also includes a built-in fallback copy of the official MinAtar Breakout physics in case the `minatar` package isn't installed.
* **How and when to run it:** It has three modes you can run from your terminal:
  1. **Watch a movie of a game:** `python evaluate.py --render-episode --save-gif breakout_episode.gif`
  2. **Inspect the brain step-by-step:** `python evaluate.py --debug-episode` (prints the first 200 frames showing ball coordinates, paddle coordinates, and neuron activations).
  3. **Benchmark over 100 games:** `python evaluate.py --episodes 100` (calculates average score, max score, and saves the results).

### 5. `eval_results.json` (The Report Card)
* **What it is:** A structured JSON text file created when you run `python evaluate.py --episodes 100`.
* **What it does:** It records your network's performance metrics across all 100 games—including `mean_score`, `median_score`, `max_score`, `mean_episode_length`, a histogram of scores, and the exact score of every single episode.
* **How to open it:** Open it in any text editor or code editor (like VS Code or Notepad) to inspect the numbers.

### 6. `breakout_episode.gif` (The Gameplay Recording)
* **What it is:** An animated GIF image showing one full game of MinAtar Breakout from start to finish.
* **What it does:** It color-codes the `10x10` grid (upscaled to `120x120` pixels so it's easy to see): **Blue** for bricks, **Bright Yellow** for the ball, **Dim Orange** for the ball's trail, and **Green** for your paddle at the bottom.
* **How to open it:** Double-click `breakout_episode.gif` to watch it in your web browser or default image viewer!

---

## 3. Fixed-Up Prompts (So It Works Cleanly Without Follow-Up Debugging)

During our conversation, we hit three real-world snags that required follow-up fixes:
1. **MinAtar API Compatibility:** Calling `Environment("breakout", sticky_action_prob=0.1, random_seed=seed)` threw a `TypeError` on standard MinAtar versions that don't accept `random_seed` in `__init__`.
2. **`tanh` Dead-Zone Saturation:** If the comparator gain in Layer 2 is too gentle (`c_gain = 20.0, dead_zone = 0.5`), then at `0` error `tanh(-0.5) = -0.462` instead of `-1.0`. When multiplied by a high output weight (`20.0`) with a `+40.0` offset bias, inactive movement branches still output `+10.76`, overpowering `No-op` and causing the paddle to step *away* from the ball right after lining up!
3. **Row-Independent Velocity Subtraction + Wall-Bounce Clamping:** In MinAtar Breakout, the ball and trail are on different rows (`y` vs. `y-1`), so horizontal velocity weights in Layer 1 must be independent of `y` (`0.05 * (x - 4.5)`). Furthermore, whenever the ball bounces off the left wall (`x=0`) or right wall (`x=9`), MinAtar clamps `new_x = last_x` (`dx = 0`), requiring dedicated wall-bounce detectors (`ball_x == trail_x == 0` -> `vx = +1`; `ball_x == trail_x == 9` -> `vx = -1`).

> **Honest Recommendation — 4-Prompt Sequence vs. One-Shot Prompt:**  
> Asking an LLM in a **single one-shot prompt** to verify environment physics, design a 20,486-weight neural network, write three Python scripts, execute them in a sandbox, run a 100-episode benchmark, render a GIF, and attach a binary `.npz` file often hits output-token or tool-step limits.  
> * **Use Option A (The Fixed 4-Prompt Sequence)** for the highest reliability.  
> * **Use Option B (The Combined One-Shot Prompt)** only in environments with generous code-execution and output-token budgets.

---

### Option A: The Fixed 4-Prompt Sequence (Recommended)

#### Fixed Prompt 1 of 4 — Spec & Environment Verification
```text
You are replicating Experiment 5 (Breakout) from "Sparks of Weight-Space Programming"
as a WORKING replication with runnable code and downloadable weights.

CONSTRAINTS FOR THIS WHOLE CONVERSATION:
- No training loops, no gradient descent, no learning from rewards, no fitting to rollouts.
- Weights must be authored by reasoning about the game geometry and physics, like a program.

YOUR TASK IN THIS PROMPT — SPEC ONLY, NO WEIGHTS YET:
1. State the exact target architecture:
   Input 600 -> Hidden1 32 (tanh) -> Hidden2 32 (tanh) -> Output 6 logits.
   All weights/biases start at 0.
2. Verify from `minatar/environments/breakout.py` and report in a table:
   - Observation shape `(6, 10, 10)`, dtype `float32`, and fixed Channel-Major `(C, H, W)`
     flattening order: `index = c * 100 + y * 10 + x`.
   - Channel mapping: CH0=Paddle, CH1=Empty(0), CH2=Bricks, CH3=Ball, CH4=Trail, CH5=Empty(0).
   - Action mapping: 0=No-op, 1=Left, 2=Up(unused), 3=Right, 4=Down(unused), 5=Fire(unused).
   - Exact wall-bounce clamping mechanic (`new_x < 0` or `new_x > 9` clamps `new_x = ball_x`,
     producing `ball_x == trail_x == 0` on left-wall bounce where new `vx = +1`, and
     `ball_x == trail_x == 9` on right-wall bounce where new `vx = -1`).
   - Exact paddle-bounce mechanic at `new_y == 9` (`ball_x == pos` flips Y velocity;
     `new_x == pos` flips both X and Y velocities).
   - Environment initialization compatibility: `Environment("breakout", sticky_action_prob=0.1)`
     MUST be called WITHOUT `random_seed` in `__init__` (seed via `np.random.seed(seed)` or
     `env.seed(seed)` if available).
3. End with a "FROZEN SPEC" block locking in these exact rules.
Do NOT write weights or code yet.
```

#### Fixed Prompt 2 of 4 — Pseudocode & Mathematically Verified Weight Blueprint
```text
Using ONLY the FROZEN SPEC from Prompt 1:

Design the Breakout policy as an explicit program FIRST, then map it neuron-by-neuron
onto `600 -> 32 (tanh) -> 32 (tanh) -> 6`.

MANDATORY CIRCUIT RULES TO PREVENT TANH LEAKAGE & WALL-BOUNCE LAG:
1. Row-Independent Linear Coordinates & Velocity in Hidden1:
   - `H1_0 (paddle_x)`: `0.05 * (x - 4.5)` on CH0 (Paddle).
   - `H1_1 (ball_x)`: `0.05 * (x - 4.5)` on CH3 (Ball).
   - `H1_2 (has_ball)`: `+20.0` on all cells of CH3, bias `-10.0` (`+1` if ball present, `-1` if absent).
   - `H1_3 (vx)`: `+0.05 * (x - 4.5)` on CH3 (Ball) and `-0.05 * (x - 4.5)` on CH4 (Trail),
     uniform across all rows `y` so row transitions (`y-1 -> y`) cancel cleanly without `-x_trail` leakage.
   - `H1_4 (left_wall_bounce)`: `+20.0` on CH3 at `x=0` and `+20.0` on CH4 at `x=0`, bias `-30.0`
     (fires `+1` when `ball_x == trail_x == 0`, indicating `vx = +1` Right).
   - `H1_5 (right_wall_bounce)`: `+20.0` on CH3 at `x=9` and `+20.0` on CH4 at `x=9`, bias `-30.0`
     (fires `+1` when `ball_x == trail_x == 9`, indicating `vx = -1` Left).
2. High-Gain Saturated Comparators in Hidden2:
   - Use `c_gain = 200.0` (so 1 grid cell = `10.0` pre-activation units) and `dead_zone = 5.0`
     (0.5 grid cells).
   - `H2_0 (Move Right)` and `H2_1 (Move Left)` compare `target_x = ball_x + 1.0 * vx`
     (including `H1_4` and `H1_5` wall-bounce velocity corrections) against `paddle_x`.
   - Verify mathematically that at `0` error, `H2` pre-activation is `-5.0` (`tanh(-5.0) = -0.9999`),
     and at `1` cell error, `H2` pre-activation is `+5.0` (`tanh(+5.0) = +0.9999`).
3. Clean Output Logit Margins in Layer 3:
   - `b3[0] (No-op) = +5.0`.
   - `W3[1, 1] = 20.0, b3[1] = 20.0` (Left: `0.0` when `H2_1 = -1`, `+40.0` when `H2_1 = +1`).
   - `W3[0, 3] = 20.0, b3[3] = 20.0` (Right: `0.0` when `H2_0 = -1`, `+40.0` when `H2_0 = +1`).
   - `b3[2] = b3[4] = b3[5] = -20.0` (suppress Up, Down, Fire).

Output the pseudocode, neuron-by-neuron blueprint, failure mode table, and implementation checklist.
Do NOT emit code yet.
```

#### Fixed Prompt 3 of 4 — Complete Code Generation (`breakout_policy.py`, `generate_weights.py`, `evaluate.py`)
```text
Using ONLY the FROZEN SPEC (Prompt 1) and WEIGHT BLUEPRINT (Prompt 2), implement the code.

OUTPUT FORMAT — STRICT:
Return ONLY source code, in separate fenced blocks, one per file, each starting with its
filename as the first line comment (`# filename.py`). No prose outside code blocks except
a short 5-line summary before the blocks.

FILES TO PRODUCE IN THIS REPLY:
1. `breakout_policy.py`
   - Pure NumPy (no `minatar` import).
   - `build_weights() -> dict` returning `W1 (600,32), b1 (32,), W2 (32,32), b2 (32,), W3 (32,6), b3 (6,)`
     in `float32`, using readable loops/formulas from the Prompt 2 blueprint.
   - `forward_with_activations(obs_flat, weights)` and `forward(obs_flat, weights) -> logits`.
   - `act(obs_flat, weights, deterministic=False, rng=None)` — argmax if `deterministic=True`,
     else categorical sample from `Softmax(logits)`.

2. `generate_weights.py`
   - Imports `build_weights()` from `breakout_policy.py`, verifies all keys/shapes/dtypes/no-NaN/no-Inf,
     prints a summary table (shape, dtype, min, max, mean, nonzero count), and saves `breakout_weights.npz`.

3. `evaluate.py`
   - Loads `breakout_weights.npz` (or calls `build_weights()` if missing).
   - Uses `Environment("breakout", sticky_action_prob=0.1)` WITHOUT passing `random_seed` to `__init__`
     (seeds via `np.random.seed(seed)`), and includes an exact pure-NumPy fallback replica of
     MinAtar Breakout so it runs even if `minatar` is not installed.
   - Supports three modes:
     a. Default benchmark (`--episodes 100`): runs 100 episodes, prints summary + histogram, and saves
        `eval_results.json` and `eval_log.txt`.
     b. `--debug-episode`: logs ball pos, trail pos, paddle pos, predicted landing x, and action for 200 steps.
     c. `--render-episode --save-gif breakout_episode.gif`: plays 1 full episode and saves an upscaled RGB GIF.
```

#### Fixed Prompt 4 of 4 — Execution, Verification, Artifacts, & Completeness Check
```text
Now execute the scripts from Prompt 3 using your Python code-execution tool and produce all artifacts.

1. RUN & VERIFY WEIGHTS:
   - Run `generate_weights.py` to create `breakout_weights.npz`.
   - Reload `breakout_weights.npz` in the same run, assert exact shapes `W1 (600,32), b1 (32,), W2 (32,32), b2 (32,), W3 (32,6), b3 (6,)`, assert `float32`, 0 NaNs, 0 Infs, and run a smoke-test forward pass on a `(600,)` dummy input.
   - Print per-tensor stats, file size in KB, and SHA256 hash.

2. RUN EVALUATION & GIF GENERATION:
   - Run `evaluate.py --episodes 100` to produce `eval_results.json`.
   - Run `evaluate.py --render-episode --save-gif breakout_episode.gif` to produce `breakout_episode.gif`.

3. WEIGHTS & ARTIFACT RULES:
   - Attach `breakout_weights.npz` (or a `.zip` containing it), `eval_results.json`, and `breakout_episode.gif` as downloadable files.
   - NEVER output weights as a code block, base64, CSV, JSON, or pasted numbers.
   - FALLBACK RULE: If the environment cannot attach binary files directly, state that explicitly and output the exact terminal commands to generate `breakout_weights.npz`, `eval_results.json`, and `breakout_episode.gif` locally from the scripts in Prompt 3.

4. COMPLETENESS CHECK:
   - End with a checklist table of all 6 required files (`breakout_policy.py`, `generate_weights.py`, `evaluate.py`, `breakout_weights.npz`, `eval_results.json`, `breakout_episode.gif`) confirming whether each was produced.
```

---

### Option B: The Combined One-Shot Prompt (All-in-One)

```text
You are replicating Experiment 5 (Breakout) from "Sparks of Weight-Space Programming" as a complete, working weight-space program with runnable code, evaluation results, rendered GIF, and downloadable weights.

CONSTRAINTS:
- Architecture: `600 -> 32 (tanh) -> 32 (tanh) -> 6` logits (`float32`), initialized to `0.0`.
- Observation flattening: Channel-Major `(6, 10, 10)` -> `(600,)` where `index = c * 100 + y * 10 + x` (`CH0=Paddle, CH1=Empty, CH2=Bricks, CH3=Ball, CH4=Trail, CH5=Empty`).
- Actions: `0=No-op, 1=Left, 2=Up(unused), 3=Right, 4=Down(unused), 5=Fire(unused)`.
- No training, no gradients, no fitting to rollouts. Weights must be generated by explicit geometric formulas in `build_weights()`.

CIRCUIT DESIGN REQUIREMENTS (DO NOT ALTER):
1. In Hidden1 (`W1, b1`):
   - `H1_0`: `0.05 * (x - 4.5)` on CH0 (Paddle X).
   - `H1_1`: `0.05 * (x - 4.5)` on CH3 (Ball X).
   - `H1_2`: `+20.0` on CH3 with `b1[2] = -10.0` (`has_ball` detector).
   - `H1_3`: `+0.05 * (x - 4.5)` on CH3 and `-0.05 * (x - 4.5)` on CH4 across all rows `y` (row-independent horizontal velocity `vx`).
   - `H1_4`: `+20.0` on CH3 at `x=0` and `+20.0` on CH4 at `x=0`, `b1[4] = -30.0` (left-wall bounce/spawn detector where `dx=0` means `vx = +1`).
   - `H1_5`: `+20.0` on CH3 at `x=9` and `+20.0` on CH4 at `x=9`, `b1[5] = -30.0` (right-wall bounce/spawn detector where `dx=0` means `vx = -1`).
2. In Hidden2 (`W2, b2`):
   - Use `c_gain = 200.0` (1 cell = `10.0` units), `dead_zone = 5.0` (0.5 cells), `lead_cells = 1.0`, `lead_gain = 200.0`, `wall_v_weight = 5.0`.
   - `H2_0` (Move Right): `W2[2,0]=20, W2[1,0]=200, W2[3,0]=200, W2[4,0]=5, W2[5,0]=-5, W2[0,0]=-200, b2[0]=-25.0`.
   - `H2_1` (Move Left): `W2[2,1]=20, W2[1,1]=-200, W2[3,1]=-200, W2[4,1]=-5, W2[5,1]=5, W2[0,1]=200, b2[1]=-25.0`.
3. In Output (`W3, b3`):
   - `b3[0] = 5.0` (No-op), `W3[1,1] = 20.0, b3[1] = 20.0` (Left), `W3[0,3] = 20.0, b3[3] = 20.0` (Right), `b3[2] = b3[4] = b3[5] = -20.0`.

REQUIRED DELIVERABLES IN THIS SINGLE REPLY:
Produce all 6 items below:
1. `breakout_policy.py` (code block starting with `# breakout_policy.py`)
2. `generate_weights.py` (code block starting with `# generate_weights.py`)
3. `evaluate.py` (code block starting with `# evaluate.py` — MUST NOT pass `random_seed` to `minatar.Environment.__init__`; include a pure-NumPy fallback environment, `--episodes 100` benchmark mode saving `eval_results.json`, `--debug-episode` mode, and `--render-episode --save-gif breakout_episode.gif` mode)
4. `eval_results.json` (code block starting with `// eval_results.json` or attached file from running 100 episodes)
5. `breakout_weights.npz` (attached binary file generated by running `generate_weights.py` in your Python tool, reloaded to verify exact shapes, `float32` dtype, 0 NaNs/Infs, and a 600-input smoke test)
6. `breakout_episode.gif` (attached GIF from running `evaluate.py --render-episode`)

STRICT OUTPUT & FALLBACK RULES:
- Return ONLY a brief 5-line summary at the top, followed by separate fenced code blocks for the code files (each starting with its filename comment), followed by the file attachments and a final Completeness Check table.
- NEVER output the weights as a code block, base64, CSV, JSON, or pasted numbers.
- FALLBACK RULE: If your environment cannot attach `.npz` or `.gif` binary files directly, state so explicitly and provide the exact commands to generate them locally using the provided `generate_weights.py` and `evaluate.py`.
- End with a Completeness Check table listing all 6 required files (`breakout_policy.py`, `generate_weights.py`, `evaluate.py`, `breakout_weights.npz`, `eval_results.json`, `breakout_episode.gif`) and confirming whether each was produced—do not silently skip any file.
```

---

## 4. Step-by-Step Environment Setup & How to Run Everything

Even if you've never set up a Python reinforcement learning environment before, you can get everything running in about 2 minutes.

### Step 1: Check Your Python Version
Open your terminal (Command Prompt or PowerShell on Windows, Terminal on macOS/Linux), navigate (`cd`) to the folder containing your files, and run:

```bash
python --version
```
* **How to verify it worked:** You should see `Python 3.9.x`, `3.10.x`, `3.11.x`, or `3.12.x`.

### Step 2: Create a Virtual Environment (Recommended)
A virtual environment keeps the packages for this project neatly separated from the rest of your computer:

```bash
# Create a virtual environment named .venv
python -m venv .venv

# Activate it (Windows PowerShell):
.\.venv\Scripts\Activate.ps1

# Activate it (Windows Command Prompt):
# .\.venv\Scripts\activate.bat

# Activate it (macOS / Linux):
# source .venv/bin/activate
```
* **How to verify it worked:** Your terminal prompt should now start with `(.venv)`.

### Step 3: Install Required Packages (`numpy`, `minatar`, `pillow`, `torch`)
Run the following commands in order:

```bash
pip install numpy pillow torch
pip install minatar
```
*(Note: If `pip install minatar` isn't available on your platform's PyPI mirror, you can install it directly from GitHub with `pip install git+https://github.com/kenjyoung/MinAtar.git`. And even if you don't install `minatar` at all, `evaluate.py` has a built-in replica of the exact MinAtar Breakout physics so it will still run!)*

* **How to verify it worked:**
  ```bash
  python -c "import numpy, PIL, minatar; print('All packages installed successfully!')"
  ```
  You should see `All packages installed successfully!`.

### Step 4: Generate & Verify the Hand-Designed Weights (`breakout_weights.npz`)
Run the weight generator script:

```bash
python generate_weights.py
```
* **How to verify it worked:**
  1. You will see a formatted table in your terminal showing `W1 (600, 32)`, `b1 (32,)`, `W2 (32, 32)`, `b2 (32,)`, `W3 (32, 6)`, and `b3 (6,)` along with `Saved verified weights to breakout_weights.npz`.
  2. Check your folder—you will see a fresh `breakout_weights.npz` file (~81 KB).

### Step 5: Run the 100-Episode Benchmark (`eval_results.json`)
Test how well the hand-designed network plays across 100 games:

```bash
python evaluate.py --episodes 100
```
* **How to verify it worked:**
  1. The terminal will print an `EVALUATION SUMMARY` table with the Mean Score, Max Score, Mean Episode Length, and an ASCII bar chart histogram of scores.
  2. Check your folder—two new files will appear: `eval_results.json` (summary statistics) and `eval_log.txt` (score and step count for each of the 100 episodes).

### Step 6: Generate and Watch the Gameplay GIF (`breakout_episode.gif`)
Render a full game into an animated GIF:

```bash
python evaluate.py --render-episode --save-gif breakout_episode.gif
```
* **How to verify it worked:**
  1. The terminal will print: `Saved full episode GIF (992 frames, score=58) to breakout_episode.gif`.
  2. Open `breakout_episode.gif` in any web browser (Chrome, Edge, Firefox, Safari) or image viewer to watch your hand-wired neural network bounce the ball, anticipate wall rebounds, and clear rack after rack of bricks!
