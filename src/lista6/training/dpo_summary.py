"""Summarize selected DPO checkpoints and their sampled names."""

from collections import Counter

from ..evaluation.analysis import write_rows
from ..generation.sampling import sample_name_batches
from ..model.checkpoints import load_checkpoint


def write_dpo_summary(run, baseline, selected, checkpoint, datasets, groups, count, device):
    rows = [{'variant': 'baseline', 'probability': None, 'train_pair_count': None, **baseline}, *selected]
    if count is not None:
        membership = {name: group for split, dataset in datasets.items()
                      for name, group in zip(dataset.names, groups[split], strict=True)}
        sampled = {}
        for row in rows:
            path = checkpoint if row['step'] == 0 else run / row['variant'] / 'best_model.pt'
            if path not in sampled:
                model, _ = load_checkpoint(path, device)
                names = sample_name_batches(model, count=count, temperature=0.8, top_k=5,
                                           seed=42, device=device)
                groups_count = Counter(membership.get(name, 'unknown') for name in names)
                sampled[path] = {
                    'generated_count': count,
                    'generated_country_only_share': groups_count['country_only'] / count,
                    'generated_unknown_share': groups_count['unknown'] / count,
                    'generated_unique_count': len(set(names)),
                }
            row.update(sampled[path])
    write_rows(run / 'summary.csv', rows[0], rows)
