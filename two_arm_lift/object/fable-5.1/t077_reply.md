HYPOTHESIS: The pot body is 1.2× larger so the handle loop/rim is 2.8 cm higher; the policy's approach lands the fingertips on the loop/rim while still inboard, and its continued saturated downward push creates friction that stops the outward slide, so the hand never reaches the bar.

A ±0.6 mm/step stationarity window recovers most of arm0's stall coverage (74%, the remainder being states with rel_up > −1 cm that are excluded by design) while training activity stays minimal (2.2% of approach states, 0% during grasp/hold, ~6 gate-on steps per successful episode). I save this setting as candidate 2 and verify the gate's truth table on synthetic observations (sweeping rel_up, vertical velocity and pot height one at a time around a recorded stall state) so that each of the five conditions switches the gate exactly as intended, and record everything in the notes.

```python
Wc3=build_float(d0,d1,vthr=0.012)
for n in ['W0','b0','W1','b1','W2','b2']: save_edit(n, Wc3[n].astype(load_original(n).dtype))
if os.path.exists('/work/best_2'): shutil.rmtree('/work/best_2')
shutil.copytree('/work/edited','/work/best_2')
Ws=current_weights(); print('saved; max diff', max(np.abs(Ws[n]-Wc3[n]).max() for n in Ws))
# truth table around a stall state (seed 3 arm1 t=40): vary up (via handle/rel z), zdot (via joint vel along Jz), pot z
i=int(np.where(seeds_tg==3)[0][0]); base=o_tg[i,40].copy()
def gate_val(ob, which): 
    _,_,_,_,h1,_=policy_forward(Ws,ob[None]); return float(h1[0,G1 if which==1 else G0])
print('base state arm1: rel_up %.1f mm, zdot est %.2f mm/step, pot z %.3f -> gate %.2f'%(base[18]*1000, base[90:97]@Jz1m*50, base[2], gate_val(base,1)))
for du in [-0.035,-0.02,-0.01,0.0,0.005,0.01,0.02,0.03]:
    ob=base.copy(); ob[18]=du  # set rel_up directly
    print(f'  rel_up={du*1000:+.0f}mm -> gate {gate_val(ob,1):+.2f}', end=' |')
print()
for zd in [-3,-1.5,-0.8,-0.4,0,0.4,0.8,1.5,3]:   # mm/step
    ob=base.copy(); ob[90:97]=Jz1m/np.dot(Jz1m,Jz1m)*(zd/1000/0.05)   # velocity giving that zdot
    print(f'  zdot={zd:+.1f} -> gate {gate_val(ob,1):+.2f}', end=' |')
print()
for pz in [0.87,0.884,0.90,0.915,0.925,0.95,1.0]:
    ob=base.copy(); ob[2]=pz; print(f'  pot z={pz:.3f} -> gate {gate_val(ob,1):+.2f}', end=' |')
print()
with open('/work/notes.md','a') as f:
    f.write("""
## Candidate 2 'float' (saved /work/best_2, run 74-77) -- CURRENT BEST
Gate ON iff -3.8cm<rel_up<-1cm AND |zdot|<0.6mm/step (stationary) AND pot_z<0.92. Units: arm0 A0=7,B0=20,C0=230,Cp0=223; arm1 A1=88,B1=221,C1=118,Cp1=169; LU=124; gates G0=150,G1=155. K=400,Kv=200,Kp=300,G=4.
Output (clipping-robust, overrides policy's saturated down push on shoulder): arm0 joints (j1 -4.5, j5 +1.2), arm1 (j1 -2.5, j5 +0.8) when on (W2 col=d/2, b2+=d/2).
Rationale: pinv +z direction breaks under clipping (net up fell with v). Float = hand hovers at contact height with ~0 normal force, policy's own outward push slides fingers to bar; no hop travel problem.
Checks: stall coverage arm0 0.74 (rest mostly rel_up>-1), arm1 0.93; gate-on net up +25/+27 mm/step; train gate-on approach 2.2%, grasp 0%, hold 0%; succ train eps 5.9 on-steps avg; |da| gate-off ~0.03-0.04.
Hazards known: landing both fingers in loop interior (needs out 4.3-4.7cm & |side|<0.7) -> trapped; side servo bias of policy (equilibrium ~3cm off centre).
""")
```