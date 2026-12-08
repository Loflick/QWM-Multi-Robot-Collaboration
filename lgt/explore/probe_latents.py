# Linear and MLP read of the box position from the latents of a pair file. CPU only.
import sys, torch
torch.manual_seed(0)
def ridge(xtr, ytr, xte, lam=1.0):
    mu, my = xtr.mean(0), ytr.mean(0)
    a = xtr - mu
    w = torch.linalg.solve(a.T @ a + lam * torch.eye(a.shape[1]), a.T @ (ytr - my))
    return (xte - mu) @ w + my
def mlp(xtr, ytr, xte, steps=4000):
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    f = lambda x: (x - mu) / sd
    net = torch.nn.Sequential(torch.nn.Linear(xtr.shape[1], 256), torch.nn.SiLU(), torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 2))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    for i in range(steps):
        idx = torch.randint(0, len(xtr), (512,))
        loss = ((net(f(xtr[idx])) - ytr[idx]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return net(f(xte))
def med(p, y): return (p - y).norm(dim=1).median().item()
for path in sys.argv[1:]:
    d = torch.load(path, map_location='cpu', weights_only=False)
    y = d['box'][:, :2].float()
    print(path.split('/')[-3] if 'explore' in path else 'registered', path.split('/')[-1][:-3])
    for k in ('z_a', 'z_b', 'raw_a', 'raw_b'):
        x = d[k].float()
        r, m = med(ridge(x[:4000], y[:4000], x[4000:]), y[4000:]), med(mlp(x[:4000], y[:4000], x[4000:]), y[4000:])
        print(f'  {k:6s} linear {r:.3f} m   mlp {m:.3f} m')
