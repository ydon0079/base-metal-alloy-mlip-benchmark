"""Fit an ALIGNN comparator on one archived split."""

import argparse
import time
from pathlib import Path

import numpy as np

from metrics import ELEMENTS
from study_data import jsonl, read_json, read_predictions

CUTOFF = 8.0
K = 12
EVAL_ATOMS = 1200


class Graphs:
    """Every structure's graph and line graph as flat arrays on one device."""

    def __init__(self, rows, device):
        import torch
        from alignn.torch_graph_builder import build_pure_torch_graph
        from jarvis.core.atoms import Atoms
        from jarvis.core.specie import get_node_attributes

        self.dev = device
        self.table = torch.tensor(
            np.array([list(get_node_attributes(e, atom_features="cgcnn")) for e in ELEMENTS]),
            dtype=torch.float32,
            device=device,
        )
        z, src, dst, r, ls, ld, nn, ne, nt, ids = [], [], [], [], [], [], [], [], [], []
        t0 = time.time()
        for k, row in enumerate(rows):
            s = row["ini"]
            a = Atoms(
                lattice_mat=s["matrix"], coords=s["abc"], elements=s["species"], cartesian=False
            )
            with torch.no_grad():
                pos = torch.as_tensor(a.cart_coords, dtype=torch.float32, device=device)
                lat = torch.as_tensor(a.lattice_mat, dtype=torch.float32, device=device)
                g, lg = build_pure_torch_graph(
                    a,
                    two_body_cutoff=CUTOFF,
                    max_neighbors=K,
                    positions=pos,
                    lattice=lat,
                    use_matscipy_topology=False,
                )
            z.append(torch.tensor([ELEMENTS.index(e) for e in s["species"]], dtype=torch.int16))
            src.append(g.src.cpu().to(torch.int16))
            dst.append(g.dst.cpu().to(torch.int16))
            r.append(g.edata["r"].float().cpu())
            ls.append(lg.src.cpu().to(torch.int16))
            ld.append(lg.dst.cpu().to(torch.int16))
            nn.append(g.num_nodes)
            ne.append(g.num_edges)
            nt.append(lg.num_edges)
            ids.append(row["id"])
            if k and k % 1000 == 0:
                print(f"  graphs {k}/{len(rows)} in {time.time() - t0:.0f}s", flush=True)
        self.index = {i: k for k, i in enumerate(ids)}

        def cat(parts, dtype):
            return torch.cat(parts).to(device=device, dtype=dtype)

        self.z, self.src, self.dst, self.r = (
            cat(z, torch.int16),
            cat(src, torch.int16),
            cat(dst, torch.int16),
            cat(r, torch.float32),
        )
        self.ls, self.ld = cat(ls, torch.int16), cat(ld, torch.int16)

        def ptr(counts):
            return torch.tensor([0] + list(np.cumsum(counts)), dtype=torch.int64, device=device)

        self.np_, self.ep, self.tp = ptr(nn), ptr(ne), ptr(nt)
        self.n, self.ne, self.nt = (
            torch.tensor(x, dtype=torch.int64, device=device) for x in (nn, ne, nt)
        )
        print(
            f"graphs built: {len(ids)} structures, {int(self.np_[-1])} atoms, {int(self.ep[-1])} edges, {int(self.tp[-1])} triplets, "
            f"{time.time() - t0:.0f}s",
            flush=True,
        )

    def _ranges(self, ptr, cnt, idx):
        """Flat positions of the items that belong to the structures in idx, plus the owner of each item."""
        import torch

        c = cnt[idx]
        owner = torch.repeat_interleave(torch.arange(len(idx), device=self.dev), c)
        start = torch.cumsum(c, 0) - c
        return (
            ptr[idx][owner] + torch.arange(int(c.sum()), device=self.dev) - start[owner],
            owner,
            c,
        )

    def batch(self, idx):
        import torch
        from alignn.torch_graph_builder import TorchGraph

        idx = torch.as_tensor(idx, device=self.dev, dtype=torch.int64)
        nsel, nown, nc = self._ranges(self.np_, self.n, idx)
        esel, eown, ec = self._ranges(self.ep, self.ne, idx)
        tsel, town, tc = self._ranges(self.tp, self.nt, idx)
        noff = (torch.cumsum(nc, 0) - nc)[eown]
        eoff = (torch.cumsum(ec, 0) - ec)[town]
        g = TorchGraph(
            num_nodes=int(nc.sum()),
            src=self.src[esel].long() + noff,
            dst=self.dst[esel].long() + noff,
            ndata={"atom_features": self.table[self.z[nsel].long()]},
            edata={"r": self.r[esel]},
            batch_num_nodes=nc,
            batch_num_edges=ec,
        )
        lg = TorchGraph(
            num_nodes=int(ec.sum()),
            src=self.ls[tsel].long() + eoff,
            dst=self.ld[tsel].long() + eoff,
        )
        return g, lg, None

    def atoms(self, idx):
        import torch

        return self.n[torch.as_tensor(idx, device=self.dev)]


def make_model(device):
    from alignn.models.alignn_atomwise_pure import ALIGNNAtomWisePure, ALIGNNAtomWisePureConfig

    cfg = ALIGNNAtomWisePureConfig(
        name="alignn_atomwise_pure",
        alignn_layers=4,
        gcn_layers=4,
        atom_input_features=92,
        edge_input_features=80,
        triplet_input_features=40,
        embedding_features=64,
        hidden_features=256,
        output_features=1,
        calculate_gradient=False,
        gradwise_weight=0.0,
        energy_mult_natoms=False,
        use_penalty=False,
        use_zbl=False,
    )
    return ALIGNNAtomWisePure(cfg).to(device)


def output(model, g):
    out = model(g)
    out = out["out"] if isinstance(out, dict) else out
    return out.reshape(-1)


def eval_batches(graphs, idx):
    """Batches of at most EVAL_ATOMS atoms, similar sizes together."""
    n = graphs.atoms(idx).cpu().numpy()
    order = np.argsort(n, kind="stable")
    cur, atoms = [], 0
    for k in order:
        if cur and atoms + n[k] > EVAL_ATOMS:
            yield cur
            cur, atoms = [], 0
        cur.append(int(idx[k]))
        atoms += int(n[k])
    if cur:
        yield cur


def predict(model, graphs, idx):
    import torch

    model.eval()
    res = {}
    with torch.no_grad():
        for b in eval_batches(graphs, idx):
            for i, v in zip(b, output(model, graphs.batch(b)).float().cpu().numpy()):
                res[i] = float(v)
    return np.array([res[int(i)] for i in idx])


def train_one(graphs, target, train_idx, test_idx, seed, steps, device, es):
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    val_idx, best = None, (np.inf, None, 0)
    n_labels = len(train_idx)
    if es:
        # all labels are counted in N, so the validation structures come out of the N labels
        perm = np.random.default_rng(1000 + seed).permutation(n_labels)
        nv = max(10, round(0.1 * n_labels))
        val_idx, train_idx = np.array(train_idx)[perm[:nv]], np.array(train_idx)[perm[nv:]]
    n = len(train_idx)
    bs = 16 if n <= 300 else 32
    rng = np.random.default_rng(seed)
    y = target[train_idx]
    mu, sd = float(y.mean()), float(y.std() + 1e-8)
    model = make_model(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=1e-3, total_steps=steps + 1, pct_start=0.3
    )
    ty = torch.tensor((target - mu) / sd, dtype=torch.float32, device=device)
    model.train()
    order, pos = [], 0
    for step in range(steps):
        if pos + bs > len(order):
            order, pos = list(rng.permutation(train_idx)), 0
            if len(order) < bs:
                order = list(rng.permutation(train_idx))[:n]
        b = [int(i) for i in order[pos : pos + bs]]
        pos += bs if len(order) >= bs else len(order)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(
            output(model, graphs.batch(b)), ty[torch.tensor(b, device=device)]
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 and not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}")
        if es and (step % 100 == 99 or step == steps - 1):
            pv = predict(model, graphs, val_idx) * sd + mu
            vm = float(np.abs(pv - target[val_idx]).mean() * 1000)
            model.train()
            if vm < best[0]:
                best = (
                    vm,
                    {k: v.detach().clone() for k, v in model.state_dict().items()},
                    step + 1,
                )
    if es:
        model.load_state_dict(best[1])
    return predict(model, graphs, np.array(test_idx)) * sd + mu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("random", "ord2sqs", "sqs2ord", "low2high", "eq2noneq"))
    parser.add_argument("labels", type=int, choices=(300, 1000))
    parser.add_argument("seed", type=int, choices=range(5))
    parser.add_argument(
        "--orb-relaxed", action="store_true", help="use the 300-label relaxed-geometry protocol"
    )
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.orb_relaxed and args.labels != 300:
        parser.error("The relaxed-geometry comparison uses 300 labels")

    split = read_json(args.data / "cohorts/fixed_splits.json")["splits"][args.split]
    train_ids = split["label_order"][args.seed][: args.labels]
    test_ids = split["test"]
    ids = set(train_ids + test_ids)
    rows = [row for row in jsonl(args.data / "structures/pool.jsonl") if row["id"] in ids]
    if len(rows) != len(ids):
        raise ValueError("The requested split has missing structures")
    if args.orb_relaxed:
        relaxed = read_predictions(args.data, "orb_mpa_f005")
        for row in rows:
            row["ini"].update(relaxed[row["id"]]["rel"])

    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    graphs = Graphs(rows, device)
    target = np.array([row["ef_dft"] for row in rows], dtype=np.float64)
    train = np.array([graphs.index[ident] for ident in train_ids])
    test = np.array([graphs.index[ident] for ident in test_ids])
    predicted = train_one(graphs, target, train, test, args.seed, 3000, device, args.orb_relaxed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        np.savez_compressed(stream, test=np.array(test_ids), y=target[test], pred=predicted)
    print(f"Test MAE: {1000 * np.mean(np.abs(predicted - target[test])):.2f} meV/atom")


if __name__ == "__main__":
    main()
