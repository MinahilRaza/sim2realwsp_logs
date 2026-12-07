HYPOTHESIS: The target cube is about 3x heavier, so the arm sags under load in holds, and the cube is not pushed to the finger centre during grasping, leaving an off-centre clamp whose sideways-error reading (g2c_y, finger asymmetry) and tilt reading drive the hand down or freeze it.

The component breakdown is clean and physically sensible. The load feed-forward gives a uniform +2.0 mm in every target hold (1.7 to 2.5). The finger and y-offset reading gives +1.7 mm on average, strongly tied to how off-centre the cube sits between the fingers: +4.3 to +5.0 mm where the finger midpoint is -3 to -4 mm (ep1, ep2, ep4, ep14), and -6.5 mm in ep3 where it is +4.7 mm. So the original policy's hold height was biased by about 1.3 mm per mm of finger asymmetry, and the heavy cube leaves a systematic negative asymmetry (mean -1.4 mm). The tilt reading is nearly neutral in holds (+0.3 mm). Across all 88 training holds the edit never lowers a hold by more than 1.7 mm and raises them by +2.6 mm on average.

I have what I need. This last run records the findings in the notes and prints the alternatives table saved earlier, so that I can quote the comparison numbers accurately in the final answer; it changes no weights.

```python
import pandas as pd, numpy as np, os
alt = pd.read_csv('/work/alternatives.csv')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 60)
print(alt.to_string())
with open('/work/notes.md', 'a') as fh:
    fh.write('''
## Runs 83-90: final checks (no weight changes; submitted edit = /work/edited == /work/best_2)
- Fresh kinematics: Panda modified-DH geometry from memory + fitted base (-0.559, 0, 0.912) and tool offset 0.204 m: rms 0.09 mm vs recorded eef_pos in both envs.
- Tipped cube states: edited policy == original policy on equivalent upright cube (|d arm a| 0.04-0.06). Closed-hand frozen states (target ep15, 7 train eps): edit raises hand
  (vz +0.67 mm/step) and re-opens (a7 +0.55 -> -0.65) = start of the learned re-grasp cycle. Open-hand tipped states (train 37, 84, 86): idle -> strong motion; yaw sweep shows it is not
  a quaternion artefact; it is the policy's velocity feedback on a stalled arm (joint vel/acc = 0). Outcome of recovery unknown, cannot be worse than frozen.
- Hold actions alternate step to step (+-0.6 drive); always average drive over consecutive steps (both phases).
- Equilibrium model (20 consecutive late-hold steps, same grasp shifted vertically with orientation kept): load level target +0.057, train +0.023 (validates earlier 0.058 / 0.020).
  Edit shifts target holds +3.9 mm mean (min -3.7 ep3, max +7.2 ep1); ep1 43.1 -> 50.2 mm, ep2 43.7 -> 50.6 mm; min predicted end cube z 50.2 mm (was 43.1).
  Components (target holds): F2 +2.0 (1.7..2.5), G1+S1 +1.7 (+4.3..+5.0 when finger midpoint -3..-4 mm; -6.5 in ep3 with +4.7 mm), E1 +0.3 (-1.8..+2.9).
  Static extra load alone explains only -2 mm; rest of the ep1/ep2 deficit is the finger-asymmetry reading (about 1.3 mm hand height per mm midpoint offset; target mean midpoint -1.4 mm).
  Train holds (n=88): edit shift +2.6 mm mean, min -1.7, none lowered by more than 2 mm.
- First approach (t<70): mean |d arm a| 0.0004 train / 0.0005 target (max 0.004).
''')
print('notes updated; files in /work/edited:', sorted(os.listdir('/work/edited')))
```