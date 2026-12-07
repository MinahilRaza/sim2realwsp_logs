HYPOTHESIS: The target cube is larger and much heavier. Its unanticipated weight makes the policy's proportional height feedback sag ~0.9 cm during the carry, leaving the cube near or below the 0.84 m threshold. The fix is to supply the missing anticipatory torque through the network's own "carrying" representation.

Unit 218 does not read cube height or finger closure: moving the cube back to the table or opening the fingers leaves it at ~0.9 in carry states. Zeroing joint velocities in approach states raises it from −0.54 to 0.04. So it is a phase/arm-motion unit (≈"not descending toward the cube"), which also explains why it is high in closed-empty states. A gate that is safe for weight compensation should be off during the approach and missed-grasp recovery and on from lift-off through the carry. Next I will trace unit 218 and a few candidates over time in representative episodes. These are a normal grasp (train/target ep 4), the target collisions (ep 18, ep 2) and training failures with empty-gripper recovery (ep 37, 84). I want to see exactly when each unit switches on. If 218 switches on only at or after lift-off and stays off during approach and hovering, it is a usable gate despite the "empty" activation. Otherwise I need a combination that also requires the cube to be lifted.

```python
def trace(D,e,units,steps):
    o=D['obs'][e]
    H=h1_of(o)
    df=pd.DataFrame({'t':steps,'cz':o[steps,2],'eefz':o[steps,47],'sep':o[steps,56]-o[steps,57],'d':np.linalg.norm(o[steps,7:10],axis=1),'ga':D['actions'][e][steps,7]})
    for u in units: df[f'u{u}']=H[steps,u]
    return df
steps=[30,60,70,75,78,80,82,84,86,88,90,95,100,110,130,160,200,300,400,499]
for (D,e,lab) in [(tg,4,'tg4'),(tg,2,'tg2'),(tg,18,'tg18'),(tr,37,'tr37'),(tr,84,'tr84')]:
    print(lab); print(trace(D,e,[218,168,13,205,193],steps).round(3).to_string())
```