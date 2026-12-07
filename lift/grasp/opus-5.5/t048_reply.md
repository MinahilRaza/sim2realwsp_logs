HYPOTHESIS: The target cube is about 3x heavier, so holding it needs nearly the full grip force. The policy's gripper output a7 often dips below zero while holding (harmless with the light training cube). Because the gripper integrates sign(a7) in large steps, each dip relaxes the finger target, and the grip force falls below what the heavy cube needs, so it slips out suddenly. Arm sag and weak lift effort are secondary.

The two post-lift drops examined are not sags but sudden slip-outs. In ep8 at t = 116-122 and ep0 at t = 146-152, the cube falls about 3.5 cm within about 3 steps while the gripper height stays at about 0.85-0.855. Only afterwards do the fingers close on nothing (w → 0.002), and the policy then re-opens, re-descends and re-grasps, which costs about 60-100 steps. In ep0 the step just before the slip shows a7 = -0.62. That suggests a gripper-relaxation trigger, which Fix A (an arm-only feed-forward) cannot address. To test this, I will reconstruct the gripper's internal closing command c(t) from the recorded a7 using the sign-integration model, first checking its fit to finger motion. Then I will compare c in the steps before each target drop with c during uninterrupted holds in both environments. If drops consistently follow c dips caused by a7 < 0, while long held periods keep c near +1, the grip-relaxation mechanism is confirmed and the fix belongs in the gripper output pathway.

```python
for s_ in [0.05,0.1,0.2,0.3,0.5]:
    print("sign step", s_, "coef,R2", np.round(fit_model('sign',s_),3))
def grip_c(a7, s_=0.2):
    c=0.0; out=np.zeros(len(a7))
    for t in range(len(a7)):
        c=np.clip(c+s_*np.sign(a7[t]),-1,1); out[t]=c
    return out
print("--- drops: c over last 12 steps before cube falls (cz drop >5mm/step) ---")
for nm,O,A,E in [('tg',Otg,Atg,range(20)),('tr',Otr,Atr,range(100))]:
    for i in E:
        cz=O[i,:,2]; c=grip_c(A[i,:,7])
        fall=np.where((cz[:-1]>0.835)&(np.diff(cz)<-0.004))[0]
        if len(fall)==0: continue
        tf=fall[0]
        print(f"{nm} ep{i:2d} fall@{tf} cz {cz[tf]:.3f} c[-12:]={np.round(c[tf-11:tf+1],1)} a7={np.round(A[i,tf-6:tf+1,7],2)}")
```