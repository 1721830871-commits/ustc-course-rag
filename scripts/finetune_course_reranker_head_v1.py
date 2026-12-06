"""Pairwise reranker head learning with an anchored linear projection and synthetic features."""
from collections import defaultdict
import itertools

import numpy as np
import torch

SETTINGS = {"steps": 40, "lr": 0.001, "anchoring": 0.1}


def train_head(rows,x,w,train_ids):
    by_q=defaultdict(list)
    for i in train_ids:
        by_q[rows[i]['qid']].append(i)
    pairs=[(p,n) for group in by_q.values()
           for p,n in itertools.product([i for i in group if rows[i]['grade']==2],
                                        [i for i in group if rows[i]['grade']==0])]
    if not pairs:
        raise ValueError('No same-question labeled positive/negative training pairs')
    differences=x[[p for p,n in pairs]]-x[[n for p,n in pairs]]
    weight=w.clone().requires_grad_(True)
    optimizer=torch.optim.Adam([weight],lr=SETTINGS['lr'])
    losses=[]
    for _ in range(SETTINGS['steps']):
        optimizer.zero_grad()
        loss=torch.nn.functional.softplus(-(differences@weight)).mean()+SETTINGS['anchoring']*(weight-w).square().sum()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return weight.detach(),len(pairs),losses


def metrics(order, grades):
    gains=lambda seq: sum((2**g-1)/np.log2(i+2) for i,g in enumerate(seq[:4]))
    ideal=gains(sorted(grades.values(),reverse=True))
    top=[grades[rid] for rid in order[:4]]
    return dict(direct_at_1=int(top[0]==2),hit_at_4=int(2 in top),ndcg_at_4=gains(top)/ideal if ideal else None)


def main():
    # Each pair belongs to one question. Labels 2 and 0 denote direct and irrelevant evidence.
    rows = [{"qid": qid, "grade": grade} for qid in range(3) for grade in (2, 0)]
    features = torch.tensor([[1., .1], [-1., .1], [.7, 1.], [-.7, 1.], [.8, .2], [-.8, .2]])
    base_weight = torch.zeros(2)
    weight, pairs, losses = train_head(rows, features, base_weight, range(4))
    scores = (features[4:] @ weight).tolist()
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    assert pairs == 2 and losses[-1] < losses[0] and order[0] == 0
    print(f"Two synthetic training queries, {pairs} pairs, {len(losses)} optimizer steps")
    print(f"Pairwise loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    print("Held-out synthetic query:", metrics(order, {0: 2, 1: 0}))


if __name__ == "__main__":
    main()
