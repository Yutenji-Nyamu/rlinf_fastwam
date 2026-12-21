"""Same-source targets for conditional endpoint training; trajectories never cross a handoff."""
def guide(answer, known, valid):
    import torch
    if answer.ndim!=3 or answer.shape[-1]!=32 or known.shape!=answer[...,:14].shape:
        raise ValueError("Expected B,T,32 internal commands and a B,T,14 binary mask")
    if known.dtype!=torch.bool or valid.dtype!=torch.bool or valid.shape!=known.shape[:-1]:
        raise ValueError("Invalid mask")
    if (known & ~valid[...,None]).any():
        raise ValueError("A guide cannot cross an episode or handoff boundary")
    return torch.where(known,answer.detach()[...,:14],0.)

def objective(model,state,pad,kv,z,answer,known,valid):
    from visible140 import score
    return score(model,state,pad,kv,z,guide(answer,known,valid),known,answer.detach(),valid)

def test():
    import torch
    torch.manual_seed(141)
    z=torch.randn(3,50,32)
    x=torch.randn_like(z)
    m=torch.zeros(3,50,14,dtype=torch.bool)
    m[0,44,:6]=True
    m[1,10,6]=True
    valid=torch.ones(3,50,dtype=torch.bool)
    valid[1,13:]=False
    goals=guide(x,m,valid)
    assert torch.equal(goals[m],x[...,:14][m]) and not goals[~m].any()
    y=torch.where(m,goals,z[...,:14])
    v=torch.randn_like(y,requires_grad=True)
    a=((y-v)-x[...,:14]).square()[valid].mean()
    b=(v-(y-x[...,:14])).square()[valid].mean()
    assert torch.allclose(a,b)
    a.backward()
    assert (v.grad[m]!=0).all() and not v.grad[~valid].any()
    assert (y-x[...,:14])[m].count_nonzero()==0
    m[1,13,0]=True
    try:guide(x,m,valid)
    except ValueError:pass
    else:raise AssertionError
    print('OK guided cells=7, valid controls=1582, masked padding=518')

if __name__=='__main__':test()
