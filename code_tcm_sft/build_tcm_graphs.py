# -*- coding: utf-8 -*-
"""Build the TCM-SFT co-occurrence graphs released in data_TCM/, with exactly the
same construction the training script uses (strsm_tcm_sft.py: _count_graph over
prescription sets, binarized; the symptom-herb graph is built from the training
rows only, under both protocols).

Usage:
    cd code_tcm_sft
    python build_tcm_graphs.py main      # ss/hh from train+val (11654 rows), sh from train (8741)
    python build_tcm_graphs.py trainonly # ss/hh from train only (the strictly
                                         # training-only protocol of the sensitivity analysis)

Outputs (int32 0/1, symmetric, zero diagonal):
    main      -> ../data_TCM/{symptom_symptom,herb_herb}_graph_trainval.npy
                 ../data_TCM/symptom_herb_graph_train.npy
    trainonly -> ../data_TCM/{symptom_symptom,herb_herb}_graph_trainonly.npy
"""
import os
import sys

import numpy as np

protocol = sys.argv[1] if len(sys.argv) > 1 else 'main'
assert protocol in ('main', 'trainonly'), protocol

Ns, Nh = 3830, 566
DATA = os.path.join('..', 'data_TCM')


def load_idx(path):
    return [list(map(int, line.strip().split())) if line.strip() else []
            for line in open(path, encoding='utf-8')]


def count_graph(sequences, n_nodes):
    adj = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for seq in sequences:
        idx = np.asarray(sorted({i for i in seq if 0 <= i < n_nodes}), dtype=np.int64)
        if idx.size < 2:
            continue
        adj[np.ix_(idx, idx)] += 1.0
    np.fill_diagonal(adj, 0.0)
    return adj


sym_idx = load_idx(os.path.join(DATA, 'pre_symptoms.txt'))
herb_idx = load_idx(os.path.join(DATA, 'pre_herbs.txt'))
sp = np.load(os.path.join(DATA, 'split_indices.npz'))
train_idx = sorted(set(sp['train_idx'].tolist()))
tv_rows = sorted(set(sp['train_idx'].tolist()) | set(sp['val_idx'].tolist()))
rows = tv_rows if protocol == 'main' else train_idx
print(f'{protocol} protocol: {len(rows)} prescriptions')

ss = (count_graph([sym_idx[r] for r in rows], Ns) > 0).astype(np.int32)
hh = (count_graph([herb_idx[r] for r in rows], Nh) > 0).astype(np.int32)

suffix = 'trainval' if protocol == 'main' else 'trainonly'
if protocol == 'main':
    sh = np.zeros((Ns + Nh, Ns + Nh), dtype=np.int32)
    for row in train_idx:  # the symptom-herb graph uses the training rows only
        s = np.asarray([i for i in sym_idx[row] if 0 <= i < Ns], dtype=np.int64)
        h = np.asarray([i for i in herb_idx[row] if 0 <= i < Nh], dtype=np.int64) + Ns
        if s.size and h.size:
            sh[np.ix_(s, h)] = 1
            sh[np.ix_(h, s)] = 1
    np.save(os.path.join(DATA, 'symptom_herb_graph_train.npy'), sh)
    print(f'sh: shape={sh.shape} nnz={int((sh != 0).sum())} -> ../data_TCM/symptom_herb_graph_train.npy')
else:  # cross-check: the train-only graphs must be subsets of the released trainval ones
    for name, a, main_f in [('ss', ss, 'symptom_symptom_graph_trainval.npy'),
                            ('hh', hh, 'herb_herb_graph_trainval.npy')]:
        main = np.load(os.path.join(DATA, main_f))
        assert not ((a != 0) & (main == 0)).any(), name
for name, a in [('ss', ss), ('hh', hh)]:
    p = os.path.join(DATA, f'{name.replace("ss", "symptom_symptom").replace("hh", "herb_herb")}_graph_{suffix}.npy')
    np.save(p, a)
    print(f'{name}: shape={a.shape} nnz={int((a != 0).sum())} -> {p}')
print('done')
