HYPOTHESIS: The target cube is larger (half side ~2.4–2.5 cm vs 2.0–2.2 cm) and heavier, so (1) the policy's untrained response to the wider/asymmetric finger readings plus impedance sag lets the held cube drift below the 4 cm threshold, and (2) the policy's lateral descent offset along the finger axis makes fingers land on top of the bigger cube in some approaches.

The helpers are intact (act/act_w/vz/shift_obs/with_edit, Jp Jacobian, onset tables). The remaining unaddressed failure mode is the top collision (target ep 2 failed; 6, 16, 18 recovered). Before designing a lateral fix I need to understand the collision/recovery dynamics in detail: for ep 2 and the recovered episodes, what the cube, eef, fingers and gripper command do step by step, and whether the 9 training failures are the same mode (which would tell me how the policy's own recovery behaviour works). I will print compact time series around the first grasp attempt for target eps 2, 6, 16, 18 and list the training failure episodes with their collision/recovery signatures.

```python
import pandas as pd
print(otr.shape, atr.shape, otg.shape, atg.shape)
print(type(dtr), getattr(dtr,'columns',None))
def trace(o,a,i,s,e,step=5):
    rows=[]
    for t in range(s,e,step):
        ob=o[i,t]; rows.append(dict(t=t, cz=round(ob[2],4), g2c_y=round(ob[8],4), g2c_z=round(ob[9],4), eefz=round(ob[47],4),
                 qs=round(ob[56]-ob[57],4), a7=round(a[i,t,7],2), vz=round(float(vz(a[i,t:t+1])[0]),5), d=round(np.linalg.norm(ob[7:10]),4)))
    return pd.DataFrame(rows).to_string(index=False)
for i in [2]:
    t0 = dtg.t[i]; print('target ep',i,'onset',t0, 'succ', succ_tg[i] if 'succ_tg' in globals() else '')
    print(trace(otg,atg,i,40,300,8))
```