HYPOTHESIS: The target environment adds a ~2-step action delay and a joint servo about half as stiff. The policy's joint_vel and joint_acc readings, which it uses as fast feedback for the arm and as the "still travelling → keep the gripper open" cue, come out about 0.52× and 0.6× of what its training plant produces for the same actions. The policy therefore reads "arrived" too early, closes the gripper prematurely, and its arm feedback is miscalibrated.

The comparison separates the levers clearly. Shifting the a7 bias by −0.2 or −0.4 does not reduce narrow arrivals on the target plant (9 → 9/7, and median opening falls), so closing is not a simple threshold problem. Amplifying gripper_qvel does not help either (8–7), so a faster finger-motion reaction does not fix the delayed pulses. Recalibrating the arm-derivative readings by the measured plant ratios (vel ×1.9, acc ×1.7) cuts narrow (<55 mm) target arrivals from 9 to 4 and lifts median opening from 66 to 80 mm. It breaks the train plant (9/20 arrive), which is expected if it restores the policy's loop gain only where the plant gain is halved. Next I will run a dose-response over vel ∈ {1.4, 1.7, 1.9, 2.2} with acc ∈ {1, 1.7}, plus acc alone. This shows whether the benefit tracks the measured physical ratio and which of the two inputs carries it. A benefit that grows smoothly toward the measured ratio, with a flat region around it, supports the recalibration explanation. A sharp, narrow optimum would suggest a coincidental patch.

```python
C2 = OrderedDict()
for sv_, sa_ in [(1.0, 1.7), (1.4, 1.0), (1.4, 1.7), (1.7, 1.0), (1.7, 1.7), (1.9, 1.0), (1.9, 1.7), (2.2, 1.7), (1.9, 2.2)]:
    C2['vel%.1f acc%.1f' % (sv_, sa_)] = make_edit({'joint_vel': sv_, 'joint_acc': sa_})
for k, Wd_ in C2.items():
    m = arr_metrics(Wd_)
    print('%-16s TG arr %2d med %5.1f open %4.1f lt55 %d min10<50 %2d lat %.2f | TR arr %2d med %5.1f open %4.1f lt55 %d lat %.2f' % (
        k, m['tg']['arr'], m['tg']['med_step'], m['tg']['open_med'], m['tg']['lt55'], m['tg']['min10_lt50'], m['tg']['lat'],
        m['tr']['arr'], m['tr']['med_step'], m['tr']['open_med'], m['tr']['lt55'], m['tr']['lat']))
```