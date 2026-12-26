"""Dry CPU sampling on physics-verified controls. No camera reservations or training writes."""
from pool182 import *
def main():
    import tempfile,math
    sys.path.insert(0,str(G/'train174-32-12'))
    sys.path.append(str(G.parents[2]/'rlinf/docs/rpent_robotwin_pi05/visual_steering_20261202/gar'))
    with tempfile.TemporaryDirectory(dir=A) as sandbox:
        dst=Path(sandbox)
        info=build(dst,'joint',None)
        add=read(A/'study.json')['items']
        for r in add:
            info.append(dict(r,source='replayed',starts=list(range(r['cut'],r['stop']))))
        summary=read(dst/'population.json')
        summary['expanded']=NEW+sum((1+(r['style']not in ['recovery','follow']))*len(r['starts'])for r in info)
        summary['starts']=BASE+sum(len(r['starts'])for r in info)
        write(dst/'population.json',summary)
        event_catalog(dst,info)
        stats={}
        for width in [32,64]:
            drawing(dst,info,width,'joint')
            draw=np.load(dst/f'draws{width}.npy')
            state=read(dst/f'draws{width}.json')
            stats[width]={k:state[k]for k in ['mean_valid','distinct','cache_slots','max_gib','tasks']}
            stats[width]['sha']=hashlib.sha256(draw.tobytes()).hexdigest()
            for per in (500,1000,1500,2000):
                total=len(draw)//width
                counts=[len(np.unique(draw[a*width:(a+per)*width])) for a in range(0,total,per)]
                stats[width][per]=dict(max_gib=round(max(counts)*20987940/2**30,1),slots=sum(counts),
                   batches=sum(math.ceil(k/width)for k in counts))
        write(A/'sizing182.json',stats)
if __name__=='__main__':main()
