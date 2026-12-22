"""Second retiming trial. Reuse original results. Strong clock change tests sensitivity."""
from retime151 import *
def study():
    from cabinet_preview75 import api
    sim=api();data=np.load(H/'retimeinput151.npz')
    info=json.loads((H.parent/'train149a/mix143.json').read_bytes())['all']
    pairs=json.loads((H/'paired136.json').read_bytes())['rows']
    for row in pairs[int(sys.argv[2])::int(sys.argv[3])]:
        i=row['episode'];seed=row['seed'];out={'episode':i,'seed':seed}
        for style in ('fast','careful'):
            q,s=remap(data[str(i)],info[i]['events'],style,30/17)
            with contextlib.redirect_stdout(io.StringIO()):r=run(sim,seed,q,s)
            out[style]=r
            gc.collect()
        (H/f'boost151-{i}.json').write_text(json.dumps(out))
        print(i,[out[k]['steps'] if out[k]['success']else 'fail' for k in ('fast','careful')],flush=True)
    os._exit(0)
if __name__=='__main__':study()
