"""Offline smoke and negative tests with synthetic inputs only."""
from design116 import *
from tempfile import TemporaryDirectory

def must_fail(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError('failed to reject invalid input')

def test():
    y = np.repeat(np.arange(150),100)
    ds, rs = set(), set()
    for e in range(E):
        folds, (a,b) = sample(y,e)
        assert len(set(a)|set(b))==2400
        rs.update(a);rs.update(b)
        union=set(folds[0][0])|set(folds[0][1])
        assert len(union)==2400
        ds.update(union)
        for i,j in folds:
            assert (set(i)|set(j))==union and np.all(np.bincount(y[i])==8)
    assert ds.isdisjoint(rs)
    assert scalars(np.ones((2,1)), np.full((2,1),5))['exchange']==(5.,.2)
    must_fail(lambda: sample(np.arange(150),0))
    rng=np.random.default_rng(321)
    for names in (CORE,FULL):
        K=len(names)
        x=np.zeros((E,12,3,K))
        x[:,:,1,::2]=1
        x[:,:,2,1::2]=1
        w=choices(x,names)
        assert np.all(w[0,:,0,:,:2]==.5)
        assert np.all(w[1,:,1,:,2]==1)
        r=np.zeros((E,2,K,150),np.uint8)
        r[:,0,::2]=1
        r[:,1,1::2]=1
        s, a=effects(w,r)
        assert np.all(a==np.array([1.,-1.,1.])[:,None,None])
        assert np.all(effects(w,r[:,::-1])[1][0]==-1)
        assert np.all(effects(w,r[:,[0,0]])[1][0]==0)
        assert np.all(effects(choices(x*0,names),r)[1]==0)
        tab=intervals(a,np.arange(150),reps=100)
        assert np.allclose(tab,np.array([[100],[-100],[100]]))
        must_fail(lambda: choices(x,names[::-1]))
        must_fail(lambda: choices(x+np.nan,names))
        must_fail(lambda: effects(w,r*2))
        must_fail(lambda: effects(w*0,r))
        x=rng.random(x.shape)
        w=choices(x,names)
        r=rng.integers(2,size=r.shape,dtype=np.uint8)
        s, a=effects(w,r)
        # Independent direct loop for both selected models and both users.
        direct=[]
        for e in range(E):
            for pair in PAIRS[:2]:
                pick=[pair[np.argmax(x[e,:,j,:].mean(0)[list(pair)])] for j in [1,2]]
                direct.append((r[e,0,pick[0]].mean()+r[e,1,pick[1]].mean()
                              -r[e,0,pick[1]].mean()-r[e,1,pick[0]].mean())/2)
        assert abs(a[0].mean()-np.mean(direct))<1e-12
    with TemporaryDirectory() as t:
        fn=Path(t)/'toy.npz'
        te=rng.integers(2,size=(E,2,K,4500),dtype=np.uint8)
        for choices_in in (w[:,:,::-1], w):
            np.savez(fn,x=x,w=choices_in,labels=np.repeat(np.arange(150),30),
                     correct=te,names=np.array(names))
            if choices_in is not w:
                must_fail(lambda: report(fn,Path(t)/'bad'))
        report(fn, Path(t)/'out')
        lines=(Path(t)/'out/contexts.csv').read_text().splitlines()
        assert len(lines)==65
    print('PASS V11.6 synthetic split isolation, ties, direction, nulls, model order, bad inputs, independent loop, locked NPZ and 10000 bootstrap report')

if __name__=='__main__':
    test()

