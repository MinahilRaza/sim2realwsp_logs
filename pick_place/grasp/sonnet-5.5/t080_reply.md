HYPOTHESIS: The target gripper's command slews about 3x more slowly. The arm starts the carry about 5–7 steps after the close command, on arm-dynamics cues that probably include physical finger–carton contact, before the slow fingers have closed. Releases are delayed by the slow command unwind.

The surrogate fails validation. Started from the recorded states with the original weights, it predicts a steady 3.5–4.3 cm descent in every episode. It does not reproduce the early carry recorded in seeds 0, 2, 6, 8, 9, 10, 14, 15 and 18 (−4 to −6 cm along the finger axis plus lift). The real onset therefore depends on dynamics the fitted kinematics cannot capture, most plausibly forces from a single finger touching the carton, which feed back through joint velocities. I am dropping the surrogate rather than relying on it. A more reliable size for E1's sideways push comes from the training data: the same brake acts for ~4 fast-closing steps and moves the hand only ~0.5 cm along the finger axis, about 0.1 cm per braking step. Over the ~12–14-step target closing that suggests 1–2 cm rather than the 4–5 cm the open-loop model gave. Next I will evaluate the anticipatory-close alternative offline, as the second, fundamentally different fix. I route unit 215 (rises about 10 steps before the close command) into the gripper output, baselined to its late-carry value so release is not delayed. I then measure how many steps earlier the close command comes, whether release timing changes, and whether spurious closes appear elsewhere. A lead of about 6–10 steps at grasp, with no release delay and no extra closes during carry or after release, would make it a viable competitor to E1.

```python
open('/work/notes.md','a').write("""- Carry-onset trigger in target closing = joint velocities (swap test run 76-77), not gap (run 75).
- Surrogate closed-loop model (fitted joint dyn + local Jacobian + integrator gripper) FAILED validation (run 79): no early carry reproduced -> abandoned.
- Train brake push ~0.5cm finger-axis over ~6 closing steps -> E1 target push est. 1-2cm (not 4-5 from open-loop model).
- Unit 215 rises ~t0-10 before close cmd (candidate anticipation readout).
""")
# unit 215 traces around release
u=215; rel_=[]
for e in range(100):
    to=first_open_after_carry(tr,e)
    if to is None or to<35 or to>485: continue
    rel_.append(unit_trace(tr,e,u)[to-30:to+11])
print('unit215 around open cmd TRAIN median (t-30..t+10 step 2):',np.round(np.median(np.array(rel_),0)[::2],2))
rel_t=[]
for i in range(20):
    to=first_open_after_carry(tg,i)
    if to is None or to<35: continue
    rel_t.append(unit_trace(tg,i,u)[to-30:to+11])
print('unit215 around open cmd TARGET median:',np.round(np.median(np.array(rel_t),0)[::2],2))
cl_t=[]
for i in range(20):
    t0=first_close(tg,i)
    if t0 is None or t0<30: continue
    cl_t.append(unit_trace(tg,i,u)[t0-24:t0+7])
print('unit215 around close cmd TARGET median (t0-24..t0+6 step 2):',np.round(np.median(np.array(cl_t),0)[::2],2))
```