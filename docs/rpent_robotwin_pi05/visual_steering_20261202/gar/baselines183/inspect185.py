"""Make contact checks explicit without using seed, future images, outcome or simulated object state."""
import numpy as np
def focus(folder,kind,messages,compact=False):
    with np.load(folder/'visible.npz',allow_pickle=False)as z:
        xyz,uv,opening=(z[k] for k in ('xyz','uv','opening'))
    assert xyz.shape==(161,2,3) and uv.shape==(161,2,2)
    facts=[]
    for i,name in enumerate(('left','right')):
        p=xyz[:,i]
        h=opening[:,i].reshape(161)
        for step in np.nonzero(np.diff((h>.5).astype(int)))[0]+1:
            start,end=max(0,step-6),min(160,step+6)
            shift=np.linalg.norm(p[end]-p[start])*1000
            loc=uv[step,i]
            facts.append(f'{name} {"opens" if h[step]>.5 else "closes"} at slot {step}, projected center ({loc[0]:.1f},{loc[1]:.1f}); travels {shift:.1f} mm from slot {start} to {end}')
        if h[0]<.5:
            facts.append(f'{name} starts closed; verify actual grasp from both views. Commanded closure alone does not prove contact.')
    example=('draft.edit("v1", [{"arm":"left","slot":70,"opening":1.0}])' if kind=='fast' else
             '{"version":"v1","decision":"edit","arm":"left","slot":70,"opening":1.0}')
    messages[0]['content']+='\nBriefly state the strongest evidence of risk or alignment BEFORE the single final code block. Compare jaw center and object at closure, vertical clearance at carry, and jaw opening at release. If unsafe, correct a specific pose or jaw command. Choose the smallest useful change. Output syntax example only, not the requested answer: '+example+'. Do not call print or help.'
    if compact:
        if kind!='pear':raise ValueError('compact protocol is for PEAR')
        # Keep the observation, projected coordinates and syntax. No explanatory prefix.
        system=messages[0]['content'].split('\nBriefly state',1)[0]
        messages[0]['content']=system+'\nGive the decision first. Return only the JSON object, no prose. A valid edit format is '+example+'. Use the actual arm, slot and value for this draft.'
    messages[1]['content'][-1]['text']+='\nContact checks derived from this proposal only:\n'+'\n'.join(facts)
    return messages
