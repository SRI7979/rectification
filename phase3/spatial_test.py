import torch
from spatial import adjacent_levels, shape_codes

def test_objective():
    torch.manual_seed(311)
    x = torch.randn(11,64)
    q = x.round().clamp(-4,4)
    a = adjacent_levels(x,q,q+4,1,4,8)
    d = torch.randn(64)
    flips = shape_codes(x,q,a,d,16,4)
    shaped = torch.where(flips,a,q)
    u = torch.nn.functional.normalize(d.reshape(4,16),dim=1)
    def cost(y):
        e = (y-x).reshape(-1,4,16)
        return e.square().sum(-1) + 4*(e*u).sum(-1).square()
    assert (flips.reshape(-1,4,16).sum(-1)<=1).all()
    assert (cost(shaped)<=cost(q)+1e-5).all() and flips.any()
    assert not shape_codes(x,q,a,d,16,0).any()
    for i in range(16):
        alternative = q.clone()
        alternative[:,i::16] = a[:,i::16]
        assert (cost(shaped)<=cost(alternative)+1e-5).all()
    assert torch.equal(flips[:1],shape_codes(x[:1],q[:1],a[:1],d,16,4))
    assert torch.equal(flips,shape_codes(x,q,a,-d,16,4))
    assert (a-q).abs().eq(1).all() and a.abs().max()<=4

if __name__ == "__main__":
    test_objective()
    print("spatial rank-one objective, exhaustive one-flip search, legal codes and sender independence passed")
