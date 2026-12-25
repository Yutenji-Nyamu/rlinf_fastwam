"""Keep instruction and observation in all branches. Extrapolate style and action constraints separately."""
SCALES=((1,1),(1,1.25),(1.25,1),(1.25,1.25),(1.5,1.5),(2,2))
def separated(u,style,goal,style_weight=1.,goal_weight=1.):
    return u+style_weight*(style-u)+goal_weight*(goal-u)
def modes(u,s,g,b):
    for x,y in SCALES:
        yield f'separate-{x:g}-{y:g}',separated(u,s,g,x,y)
    # Control outputs share the same predictions. No extra model calls.
    yield 'plain',u
    yield 'style',s
    yield 'goal',g
    for v in (1.,1.25,1.5,2.):
        yield f'joint-{v:g}',b if v==1 else u+v*(b-u)
    yield 'point-only-1.25',s+1.25*(b-s)
def primary(summary):
    return {style:[dict(style_weight=x,goal_weight=y,goal_deg=table['cfg'][f'separate-{x:g}-{y:g}'][0],
                       remainder_deg=table['cfg'][f'separate-{x:g}-{y:g}'][1]) for x,y in SCALES]for style,table in summary.items()}
