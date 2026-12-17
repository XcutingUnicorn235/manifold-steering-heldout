# I09 (today line 1): "found blind, steered blind" gate. Pod side: natural outputs + activations (collect), and steering (steer).
# Pre-registration: (internal notes, not included) section I09. Analysis/discovery is local: i09_analyze.py.
# Tasks/readouts reuse review/today_line1/s06_run.py (wd_en, months: restricted greedy decode over class strings, own hook
# h' = h + U^T (z - U (h - mu)) at the last prompt position of layer L) and review/today_line1/t1_run.py (ages task text,
# readout = argmax over number tokens 0..199). The ages hook here uses the s06 form above (same for all tasks).
# python i09_pod.py collect OUTDIR          -> OUTDIR/nat_{task}.npz  (prompts' natural outputs, true labels, acts at L20/L28)
# python i09_pod.py steer PLAN.npz OUT.npz  -> top-1 output per plan row
import sys, os, time, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s06_run as S  # tasks, load(), hook_fn, decode(), encode()

LAYERS = [20, 28]
VALS = list(range(10, 101))
TPL = "Alice is {e} years old. Bob is {n} years older than Alice. Q: How old is Bob?\nA: Bob is "


def ages_rows():
    return [(TPL.format(e=e, n=n), e + n) for e in range(1, 100) for n in range(1, 11) if 10 <= e + n <= 100]


NUMTOK = None


def numtoks():
    global NUMTOK
    ids = []
    for n in range(0, 200):
        t = S.tok.encode(str(n), add_special_tokens=False); assert len(t) == 1, (n, t); ids.append(t[0])
    NUMTOK = torch.tensor(ids, device="cuda")


def num_readout(P, Z=None, bs=64):
    out = []
    for i in range(0, len(P), bs):
        seqs = P[i:i + bs]; L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), S.tok.pad_token_id); am = torch.zeros_like(ids)
        for j, s in enumerate(seqs): ids[j, L - len(s):] = torch.tensor(s); am[j, L - len(s):] = 1
        if Z is not None:
            S.HOOK.update(on=True, pos=torch.full((len(seqs),), L - 1, device="cuda"), z=Z[i:i + bs].cuda())
        with torch.no_grad():
            lg = S.model(input_ids=ids.cuda(), attention_mask=am.cuda()).logits[:, -1].float()
        S.HOOK["on"] = False
        out.append(lg[:, NUMTOK].argmax(1).cpu())
    return torch.cat(out).numpy()


def acts_of(P):
    acts = {L: [] for L in LAYERS}
    for i in range(0, len(P), 32):
        seqs = P[i:i + 32]; Lm = max(map(len, seqs))
        ids = torch.full((len(seqs), Lm), S.tok.pad_token_id); am = torch.zeros_like(ids)
        for j, s in enumerate(seqs): ids[j, Lm - len(s):] = torch.tensor(s); am[j, Lm - len(s):] = 1
        with torch.no_grad():
            hs = S.model(input_ids=ids.cuda(), attention_mask=am.cuda(), output_hidden_states=True).hidden_states
        for L in LAYERS: acts[L].append(hs[L + 1][:, -1].float().cpu())
    return {L: torch.cat(v).numpy().astype(np.float32) for L, v in acts.items()}


def task_PC(name):
    if name == "ages":
        rows = ages_rows(); P = [S.tok(t).input_ids for t, _ in rows]; return rows, None, P, None
    rows, cls = S.get_task(name); P, C = S.encode(rows, cls); return rows, cls, P, C


def collect(outdir):
    os.makedirs(outdir, exist_ok=True)
    for name in ("wd_en", "months", "ages"):
        rows, cls, P, C = task_PC(name); y = np.array([l for _, l in rows])
        pred = num_readout(P) if name == "ages" else np.array(S.decode(P, C))
        A = acts_of(P)
        np.savez(f"{outdir}/nat_{name}.npz", y=y, pred=pred, **{f"L{L}": A[L] for L in LAYERS})
        print(f"{time.strftime('%H:%M:%S', time.gmtime())} {name}: n {len(rows)} clean acc {float((pred == y).mean()):.3f}", flush=True)


def steer(plan, outfn):
    """plan npz: task (str per row), layer, basis (int per row), base (prompt index), Z (rows x 64); bases: U_b (64 x d), mu_b (d)."""
    pl = np.load(plan, allow_pickle=True)
    task = pl["task"]; layer = pl["layer"]; bid = pl["basis"]; base = pl["base"]; Z = pl["Z"].astype(np.float32)
    top = np.full(len(task), -1, int)
    cache = {}
    for name in sorted(set(task.tolist())):
        cache[name] = task_PC(name)
    keys = sorted(set(zip(task.tolist(), layer.tolist(), bid.tolist())))
    t0 = time.time()
    for k, (name, L, b) in enumerate(keys):
        idx = np.where((task == name) & (layer == L) & (bid == b))[0]
        rows, cls, P, C = cache[name]
        U = torch.tensor(pl[f"U_{b}"].astype(np.float32), device="cuda"); mu = torch.tensor(pl[f"mu_{b}"].astype(np.float32), device="cuda")
        S.HOOK.update(U=U, mu=mu)
        S.HANDLE = S.model.model.layers[int(L)].register_forward_hook(S.hook_fn)
        prompts = [P[i] for i in base[idx]]; Zt = torch.tensor(Z[idx])
        if name == "ages": res = num_readout(prompts, Zt)
        else: res = np.array(S.decode(prompts, C, Z=Zt))
        S.HANDLE.remove()
        top[idx] = res
        if k % 20 == 0: print(f"{time.strftime('%H:%M:%S', time.gmtime())} group {k}/{len(keys)} rows {len(idx)} {time.time() - t0:.0f}s", flush=True)
    np.savez(outfn, top=top)
    print("STEER DONE", len(top), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    S.load(); numtoks()
    if sys.argv[1] == "collect": collect(sys.argv[2])
    elif sys.argv[1] == "steer": steer(sys.argv[2], sys.argv[3])
