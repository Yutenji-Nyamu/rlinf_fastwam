"""Rebuild per-case diagnostics and class coverage from public receipts. No access to the training server."""
import csv,json
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent
def load(name):return json.loads((root/(name+'.json')).read_bytes())
def address(r):return r['t'],r['seed']
def build():
    data=load('recoverwide')
    full={address(v):v for v in load('failuremap186')['rows']}
    old={(int(v['task']),int(v['seed'])):v for v in csv.DictReader(
        (root/'xremedy186.csv').read_text(encoding='utf-8-sig').splitlines())}
    alerts={address(v):v['hits'].copy() for v in load('xremedy186_signals')['records']if v['policy']=='x'}
    for v in data['signals']['records']:
        if v['policy']=='x':
            for signal,j in v['hits'].items():
                if signal in ('scan_after_dual_lift','release_xy_outside','lost_dual_lift'):
                    alerts[address(v)][signal]=j
    rows=[];checks={}
    if (root/'recoverwide_verified.json').exists():
        checks={address(v):v for v in load('recoverwide_verified')['items']}
    ctr={}
    if (root/'recoverwide_control.json').exists():
        ctr={address(v):v for v in load('recoverwide_control')['items']}
    transfer={}
    if (root/'recoverwide_transfer.json').exists():
        transfer={address(v):v for v in load('recoverwide_transfer')['items']}
    def optional(stem):
        name='recoverwide_'+stem
        return {address(v):v for v in load(name)['items']}if (root/(name+'.json')).exists()else {}
    times,issued,terminal,origin,quality,clipped=map(optional,('timing','issued','terminal','origin','quality','clipped'))
    impulse={address(v):v for v in load('recoverwide_impulse')['items']if not v['old']}
    drops={address(v):v for v in load('recoverwide_drops')['items']if not v['old']}
    assert len(impulse)==124 and len(drops)==12
    prefix={address(v):v for v in load('recoverwide_prefix')['items']}
    for r in data['items']:
        ix=address(r)
        base=full[ix];o=old[ix]
        assert r['success']and r['stable']and r['valid']and not base['x']
        assert r['failure']==base['stage']==o['stage']
        cause=r['prefix_type']
        if cause=='original':assert r['original_error']<1e-5
        obs=alerts[ix];earliest=min(obs.values())if obs else None
        markers=sorted(obs.items(),key=lambda kv:(kv[1],kv[0]))
        cue='|'.join(k+'@'+str(v)for k,v in markers)
        entry=dict(t=r['t'],seed=r['seed'],failure=r['failure'],prefix=cause,branch=r['branch'],method=r['mode'],
            teacher=int(cause!='controller_only'),start=r['cut'],n=r['n'],starts=r['n']-r['cut'],
            original_error=r['original_error'],native_pi=int(base['native']),pi_gar_180=int(base['react180']),
            previous_185=int(o['prior185']),outside185=int(o['outside185']),earliest_native=earliest,
            native_alerts=cue,eligible_for_time_comparison=int(cause=='original' and earliest is not None),
            exact_after_alert=int(cause=='original'and earliest is not None and earliest<=r['cut']))
        seen=prefix[ix]
        assert seen['control']==r['control']and seen['cut']==r['cut']and seen['native_at']==earliest
        entry.update(cut_role=seen['role'],first_closure=seen['first_closure'],control_space=r['control_space'],
            retained_alerts='|'.join(k+'@'+str(v)for k,v in sorted(seen['used'].items(),key=lambda x:x[1])),
            object_delta_mm=round(seen['max_object_mm'],5),tcp_delta_mm=round(seen['max_tcp_mm'],5))
        if checks:
            m=checks[ix]
            assert m['control']==r['control']and m['drift']<1e-5
            assert entry['starts']==m['checked_windows']==m['checked_rgb']
            entry.update(rgb_groups=m['n'],replay_drift=m['drift'],q_step_max=m['dq_max'],rgb_sha256=m['sha256'])
        if ctr:
            c=ctr[ix]
            assert c['control']==r['control']
            if checks:assert c['encoded']==checks[ix]['registered_hash']
            for key in ('binary','held','ik_only','gripper_only'):
                a=c.get(key)
                if a:assert a['prefix_error']<1e-5
                entry[key]=int(a['ok']and a['stable'])if a else None
            if transfer:
                v=transfer[ix]
                assert v['control']==r['control'] and v['encoded']==c['encoded']
                for key in ('registered','registered_binary','precise','precise_binary'):
                    a=v[key]
                    assert a['prefix_error']<1e-5
                    entry[key]=int(a['ok']and a['stable'])
            if times:
                tt=times[ix]
                assert (tt['control'],tt['registered'])==(c['control'],c['encoded'])
                if checks:assert checks[ix]['state_hash']==tt['state']
                for side in ('left','right'):
                    v=tt[side]
                    assert v['nonterminal_flip']==0 and not v['terminal_flip']
                    entry[side+'_end_mm']=round(v['terminal_mm'],5)
                    entry[side+'_prior_max_mm']=round(v['nonterminal_mm'],5)
                entry.update(state_sha=tt['state'],next_sha=tt['registered'],command_sha=tt['issued'])
            if issued:
                v=issued[ix]
                assert (v['control'],v['observed'],v['encoded'],v['plain'])==(c['control'],tt['state'],tt['issued'],tt['registered'])
                if checks:assert checks[ix]['target']=='issued' and checks[ix]['action_hash']==v['encoded']
                assert v['mixed_steps']==(r['cut']if cause in ('original','recaptured')else 0)
                for side in ('left','right'):
                    assert v[side]['rows']==entry['starts'] and v[side]['grip_flip']==0
                for key in ('binary','ik_only','gripper_only','fine_binary','fine'):
                    a=v[key]
                    assert a['prefix_error']<1e-5
                    entry['issued_'+key]=int(a['ok']and a['stable'])
                assert c['gripper_only']['control']==v['gripper_only']['control']
                if terminal:
                    test=terminal[ix]
                    for source_case,mode,output in ((c,'registered','last_issued'),(v,'issued','last_registered')):
                        assert source_case['binary']['control']==test[mode]['original']
                        b=test[mode]['mixed']
                        assert b['prefix_error']<1e-5
                        entry[output]=int(b['ok']and b['stable'])
                if origin:
                    z=origin[ix]
                    assert z['control']==r['control'] and z['cmd']==r['suffix']
                    for field in ('last_issued','last_registered'):
                        entry['raw_'+field]=int(z[field]['ok']and z[field]['stable'])
                    e=z['issued_hold']
                    entry['issued_with_hold']=int(entry['issued_binary'] or (e and e['ok']and e['stable']) or 0)
                if quality:
                    a=quality[ix]
                    assert a['control']==r['control'] and a['action_hash']==tt['issued']
                    v=a['physical']
                    assert v['ok']and v['stable']and v['error']<1e-5 and v['n']==entry['n']
                    assert bool('binary'in a)==(not entry['issued_binary'])
                    entry.update(issued_replay_abs=v['error'],issued_max_rad=a['peak_joint'],
                                 step_mm=a['xyzw_step_mm'],step_deg=a['angle_step_deg'],
                                 limit_excess=a['joint_limit_excursion'],
                                 converted_stage=a['binary']['scene']['stage']if 'binary'in a else '')
                    for trial in ('continuous','round'):
                        entry['converted_'+trial]=int(a[trial]['ok']and a[trial]['stable'])if trial in a else ''
                    entry['converted_max_joint_diff']=a.get('ik_jump_rad','')
                if clipped:
                    p=clipped[ix]
                    assert p['control']==r['control'] and p['action_hash']==tt['issued']
                    entry['gripper_clip_change']=p['max_delta']
                    for key in ('clipped','open32'):
                        entry[key]=int(p[key]['ok']and p[key]['stable'])
        v=impulse[ix]
        assert v['control']==r['control']and v['max_endpoint_error']==0 and v['replay']['stable']
        step=drops.get(ix)
        if step:
            assert step['control']==r['control']and v['at']==step['at']and step['release'][0]<v['at']
            assert abs(step['peak']-v['peak_mm'])<1e-4
        entry.update(physical_steps=v['steps'],peak_object=v['object'],peak_action=v['at'],peak_mm_4ms=round(v['peak_mm'],4),
                     release_action=step['release'][0]if step else '',max_wrist_mm_at_peak=round(max(step['step']['tcp_mm']),4)if step else '',
                     disposition='replace_self_collision'if ix==(0,53)else'post_release'if step else'keep')
        rows.append(entry)
    assert sorted(map(address,rows))==sorted(k for k,v in full.items()if not v['x'])
    assert len(rows)==124 and sum(v['starts']for v in rows)==22226
    keys=sorted(set((r['t'],r['failure'])for r in rows))
    assert len(keys)==17
    for key in keys:
        rr=[r for r in rows if (r['t'],r['failure'])==key]
        print(*key,len(rr),sum(i['teacher']for i in rr),sum(i['starts']for i in rr),sum(i['pi_gar_180']for i in rr))
    print('coverage',Counter((v['x'],bool(alerts[k]))for k,v in full.items()))
    print('original',[(r['t'],r['seed'],r['start'],r['earliest_native'])for r in rows if r['prefix']=='original'])
    print('outside_185',sum(r['outside185']for r in rows),'prior185',sum(r['previous_185']for r in rows))
    if ctr:
        print('decoded',Counter((r['binary'],r['ik_only'],r['gripper_only'])for r in rows))
    with (root/'recoverwide.csv').open('w',newline='',encoding='utf8')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
if __name__=='__main__':build()
