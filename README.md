# Agent logs

Complete conversations of the agent sessions reported in the paper. Each session is one agent (a Claude
model) diagnosing why a robot policy fails in a deployment environment and repairing it by editing the
policy's weights. Only the first run of each setting is included.

## File structure

```
sim2realwsp_logs/
├── lift/                          simulated task
│   ├── actuation/                 perturbation of the deployment environment
│   │   ├── opus-5.5/              one session per model
│   │   │   ├── t001_input.txt
│   │   │   ├── t001_reply.md
│   │   │   ├── t002_input.txt
│   │   │   └── ...
│   │   ├── fable-5.2/
│   │   ├── fable-5.1/
│   │   └── sonnet-5.5/
│   ├── perception/
│   ├── object/
│   └── grasp/
├── door/                          same layout as lift/
├── pick_place/
├── two_arm_lift/
└── sensitivity_study/
    └── lift_actuation/            Lift, Claude Opus 5.5 only
        ├── d0_kp050/              action delay of 0 steps, joint stiffness x0.50
        ├── d2_kp050/              action delay of 2 steps, joint stiffness x0.50
        └── ...
```

Each session folder holds one pair of files per turn:

| File | Content |
|---|---|
| `tNNN_input.txt` | What the agent received. Turn 1 is the full prompt; later turns are the output of the agent's code, or a restart message when the conversation was handed off to a fresh context. |
| `tNNN_reply.md` | The agent's reply: a one-line hypothesis, a short explanation and one code block. The last reply is the final answer. |

The prompts call the deployment environment the *target* environment.

## Example

`lift/actuation/opus-5.5/` is Claude Opus 5.5 repairing the Lift policy when actions arrive late and the
joints are softer. Read `t001_input.txt` for the task, then `t001_reply.md`, then `t002_input.txt` (the
output of the code in that reply), then `t002_reply.md`, and so on. The last file, `t070_reply.md`, is
the agent's final answer.
