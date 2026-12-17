"""V11.6 locked reference arithmetic. Requires NumPy only, no dataset reads on import."""
from pathlib import Path
import csv
import sys
import numpy as np

SEED = 1160317
BOOT_SEED = 1160617
E = 24
BUDGETS = (1, 3, 6, 12)
DEV_C = (0.1, 1., 10.)
USER_C = (0.01, 0.1, 1., 10., 100.)
# Restrict the panel before any outcome is available. Do not change encoder order.
CORE = ('simcse_unsup_bert', 'labse', 'contriever', 'gtr_t5_base',
        'simcse_sup_bert', 'mpnet_base')
FULL = CORE + ('minilm_l6', 'minilm_l12', 'bert_base', 'specter')
PAIRS = ((0, 1), (2, 3), (4, 5))

def require(ok, why):
    if not ok:
        raise ValueError(why)

def sample(y, e):
    """Deduplicated official training rows, original order. Use labels 0..149."""
    y = np.asarray(y)
    require(y.ndim == 1 and np.array_equal(np.unique(y), np.arange(150)), 'classes')
    require(0 <= e < E, 'episode')
    fixed = np.random.default_rng([SEED, 0])
    rng = np.random.default_rng([SEED, 1, e])
    D, R = [], []
    for k in range(150):
        ix = fixed.permutation(np.flatnonzero(y == k))
        n = len(ix) // 2
        require(n >= 16, 'too few clean examples')
        D.append(rng.permutation(ix[:n])[:16])
        R.append(rng.permutation(ix[n:])[:16])
    def split(pool):
        shuffled = np.stack([rng.permutation(g) for g in pool])
        return shuffled[:, :8].flatten(), shuffled[:, 8:].flatten()
    return [split(D) for _ in range(12)], split(R)

def scalars(train_a, train_b):
    """Fold-local multipliers for low anchor A, high anchor B, and exchange."""
    def rms(t):
        return np.sqrt(np.mean(np.sum(np.square(np.asarray(t, float)), axis=1)))
    ra, rb = rms(train_a), rms(train_b)
    require(min(ra, rb) > 0 and np.isfinite([ra, rb]).all(), 'scale')
    return dict(native=(1., 1.), both_A=(1., ra/rb), both_B=(rb/ra, 1.),
                exchange=(rb/ra, ra/rb))

def win(s):
    s = np.asarray(s, float)
    require(np.isfinite(s).all(), 'invalid score')
    h = np.isclose(s, s.max(axis=-1, keepdims=True), rtol=0, atol=1e-12)
    return h / h.sum(axis=-1, keepdims=True)

def choices(x, names):
    """All B and shortlists. Shape of return [4 scopes,4 budgets,4 rules,24,K].
    Rules in order C=0.1, C=1, C=10, best-of-three per model.
    """
    names = tuple(names)
    require(names in (CORE, FULL), 'wrong model order or roster')
    K = len(names)
    x = np.asarray(x, float)
    require(x.shape == (E, 12, 3, K) and np.isfinite(x).all()
            and x.min() >= 0 and x.max() <= 1, 'validation matrix')
    pools = (*PAIRS, tuple(range(K)))
    w = np.zeros((4, 4, 4, E, K))
    for j, b in enumerate(BUDGETS):
        val = x[:, :b].mean(1).transpose(1, 0, 2)
        z = np.concatenate((val, val.max(0, keepdims=True)))
        for i, ids in enumerate(pools):
            view = w[i, j]
            view[..., list(ids)] = win(z[..., list(ids)])
    require(np.allclose(w.sum(-1), 1.), 'bad winner weights')
    return w

def effects(w, correct):
    """correct [E,2,K,n_test], user order fixed C1, tuned. Output pp."""
    r = np.asarray(correct)
    require(w.shape[:4] == (4,4,4,E) and w.shape[-1] in (6,10), 'selection shape')
    require(r.ndim == 4 and r.shape[:3] == (E, 2, w.shape[-1]) and r.shape[-1] > 0
            and np.isin(r,[0,1]).all(), 'paired correctness')
    require(np.all(w >= 0) and np.allclose(w.sum(-1),1.), 'weights')
    u = r.mean(-1) * 100.
    score = np.einsum('ibrem,eum->ibru', w, u) / E
    # H minus P under each user. H = C10, P = C1, both at B12.
    d = w[:, -1, 2] - w[:, -1, 1]
    def calc(q):
        return np.einsum('em,eumn->uen', q, r.astype(float, copy=False))
    df, dt = calc(d[:2].mean(0))
    # Primary = average improvement when mapping P->fixed, H->tuned
    # vs the reverse mapping. Equal weights for the two user styles and two pairs.
    main = (dt - df)/2
    return score, np.stack((main, df, dt))

def intervals(arr, labels, reps=10000):
    """Paired resampling of episodes and within-class official test items.
    For the full test set, 150 classes with 30 items each. Handles unbalanced sizes too.
    """
    arr = np.asarray(arr, float)
    labels = np.asarray(labels)
    require(labels.ndim==1 and np.isfinite(arr).all() and arr.shape==(3,E,len(labels)), 'arrays')
    require(np.array_equal(np.unique(labels), np.arange(150)), 'test classes')
    require(reps >= 100 and reps % 100 == 0, 'reps')
    rng = np.random.default_rng(BOOT_SEED)
    groups = [np.flatnonzero(labels==j) for j in range(150)]
    n = len(labels)
    boot = np.empty((reps,3))
    for j in range(0, reps, 100):
        er = rng.multinomial(E, np.full(E, 1/E), 100)
        ix = np.concatenate([rng.choice(g, size=(100,len(g))) for g in groups], axis=1)
        counts = np.bincount((ix + n*np.arange(100)[:,None]).ravel(),
                             minlength=100*n).reshape(100,n)
        tmp = (counts @ arr.reshape(-1,n).T).reshape(100,3,E)
        boot[j:j+100] = 100*np.einsum('be,bke->bk', er, tmp)/(E*n)
    return np.column_stack([arr.mean((1,2))*100,
                             np.percentile(boot,[2.5,97.5,1.25,98.75],axis=0).T])

def report(inp, folder):
    """Run offline after lock and QC, with the unfiltered official test set."""
    with np.load(inp, allow_pickle=False) as z:
        names = tuple(z['names'].tolist())
        w = choices(z['x'], names)
        require(np.array_equal(w, z['w']), 'locked selection mismatch')
        y = z['labels']
        require(y.shape==(4500,) and np.all(np.unique(y,return_counts=True)[1]==30),'test sizes')
        score, arr = effects(w, z['correct'])
        tab = intervals(arr, y)
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=False)
    with (out/'primary.csv').open('w',newline='',encoding='utf-8') as f:
        z = csv.writer(f)
        z.writerow(['contrast','pp','lo95','hi95','lo97.5','hi97.5'])
        for name, row in zip(('matched_minus_swapped','H_minus_P_fixed','H_minus_P_tuned'),tab):
            z.writerow([name,*row])
    with (out/'contexts.csv').open('w',newline='',encoding='utf-8') as f:
        z = csv.writer(f)
        z.writerow(['scope','B','selector','modal_encoder','modal_mass','same_winner',
                    'fixed_acc_pct','tuned_acc_pct'])
        for i, scope in enumerate(('pair1','pair2','S1_pair','panel')):
            for j,b in enumerate(BUDGETS):
                for k,sel in enumerate(('C0.1','P_C1','H_C10','best3')):
                    we = w[i,j,k]
                    prob = we.mean(0)
                    same = (we[::2]*we[1::2]).sum(-1).mean()
                    z.writerow([scope,b,sel,names[prob.argmax()],prob.max(),same,*score[i,j,k]])

if __name__ == '__main__':
    if len(sys.argv)!=3:
        raise SystemExit('python design116.py input.npz NEW_FOLDER')
    report(sys.argv[1],sys.argv[2])

