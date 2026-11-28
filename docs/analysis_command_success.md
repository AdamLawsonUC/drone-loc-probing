# Analysis: does the model's ego-pose estimate predict whether its commands succeed?

Added 19 Nov 2026 (Adam's proposal). The model is expected to be a poor pilot. That is useful: its mistakes can be
compared with what its activations say about where the drone is.

Updated 28 Nov 2026: the pilot now gives the tasks during the flight, from a fixed bank of buttons in the app or
by typing (protocol version 3). The section "When the pilot chooses the tasks" below says what that changes.

## The question

When the model's internal estimate of height (or camera pitch) is wrong, is its move wrong too, and wrong in the
direction the estimate predicts? If so, the estimate is being used to act, which is the link the steering
flights later test by intervention.

## What is measured

| Quantity | Source | Script |
| --- | --- | --- |
| True state: height, heading, camera pitch | drone telemetry in `commands.csv` | 61 |
| Task and its target (for example "about 40 m") | the prompt bank in `session.json`, with the wording and target of every button; which task each frame had is in `commands.csv` (`task_id`, `task_text`, `prompt_source`, `prompt_n`) and the list of tasks given is in `prompts.csv`. The target is not shown to the model as a number to hit by telemetry, only as words in the task | 63 |
| Move the model chose, and the move the envelope allowed | `chosen`, `action` in `commands.csv` | 63 |
| Correct move for the true state | from target and state | 63 |
| Task outcome: final error, time inside tolerance, success | per task attempt | 63 |
| Estimated state: the probe's held-out reading per frame | `predictions/*.npz` | 30 |

Three levels of "success of the movement":

1. Execution: did the drone do what was commanded (commanded speed against the change in height, heading, GPS).
   This is a property of the drone and the link, measured from the logs, and is the baseline.
2. Decision: was the chosen move the right one for the task at the true state.
3. Outcome: did the task end inside its tolerance.

## The tests

A. Correlation. Per frame, estimate error = |probe reading - true value|. Compare with decision correctness
   (logistic regression, with distance to target and task as covariates; Spearman at the task level between
   mean estimate error and final error).

B. Belief-consistent moves, the sharper test. For each frame compute two "correct" moves: one from the true
   state and one from the probe's reading. On frames where they differ, count how often the model's move matches
   the probe's version. Above chance means the model acts on the state its activations hold, not on the true
   state. Report with a bootstrap over task attempts.

C. Shuffle control. Repeat B with probe readings shuffled across frames of the same task, to show the effect is
   not produced by the task alone.

## When the pilot chooses the tasks

The pilot can see the drone. So the task he picks is not independent of the drone's state: he presses "Height 40 m"
when he wants it higher, and the drone then spends that task climbing or high. The task text therefore predicts the
pose to some degree, before the model has looked at anything. Four things keep that from passing as a result.

1. Order of the input. The picture comes first, the task text after it. The image tokens cannot attend to the task,
   so the image-token readout (`img_mean`) is blind to it by construction. This is the headline readout for every
   probe on pilot-tasked flights.
2. The prompt-only control (`31_baselines.py --controls prompt`). A probe on nothing but which task the frame had.
   It measures how much of the pose the task alone gives away. A last-token readout recorded under the flight
   prompt can see the task, so it has to beat this number with separated intervals before it counts. For last-token
   claims that should not depend on the task at all, replay the frames under the neutral prompt (script 20).
3. Wording. Bank tasks name the state to reach, never the direction: "about 30 metres", not "climb to 30 metres".
   Which way to go is then the model's own judgement from the picture, and that judgement is what test B reads.
   Typed tasks must not state the drone's height, heading or camera angle (protocol, section 6).
4. One bank, every site. The buttons, their wording and their targets are fixed in `configs/flight_explore.yaml`
   and stored with each session. `prompts.csv` lists every task given, typed ones included, so the claim that
   tasks were not chosen to flatter the model can be checked.

Typed tasks have no target. They are recorded and reported (`unmarked.csv` from script 63) and take no part in
tests A to C. A task attempt is one press: pressing the same button twice gives two attempts.

One more thing the bank adds. The steering tasks (Turn left, Turn right, Forward, Hold) have a single right move and
no state to reach. They measure whether the model follows a plain instruction at all, which is the floor that the
height and camera tasks should be read against: a model that cannot follow "turn left" has not shown a bad height
estimate by failing "about 30 metres".

## Guard rails

- Use the image-token readout (`img_mean`) for the estimate. The image tokens come before the task text, so those
  activations cannot contain the task or the decision. The last-token readout can, and a probe there may simply be
  reading "about to say climb".
- Probe readings must be held-out: probes trained on other sites or other sessions than the frame they score.
- Mark only frames where the model was flying (`model_in_control`), and only tasks with a target. Keep idle frames
  (`prompt_source = idle`, the hold the model is given before the first button) out of the pooled numbers: nobody
  asked for them.
- Decision correctness is about the chosen move, not the executed one: a move the envelope blocked still counts
  as the model's choice.
- This is correlational. A shared cause (a hard image degrades both the estimate and the move) is possible; test
  B's direction check narrows it, and the steering flight settles it.
- The altitude reading is height above take-off in 0.1 m steps; tolerances in the config are wider than that.

## Outputs for the paper

`results/<run>-command_scores/command_scores.csv`, `task_scores.csv`, `summary.csv` (script 63);
`results/<run>-probes/predictions/` (script 30); the joined analysis and its figure come from script 64, to be
written once the first model flights exist.
