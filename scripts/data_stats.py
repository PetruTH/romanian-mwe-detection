"""Quick script to check MWE dataset statistics."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import parse_cupt_file, collect_training_mwes

data_dir = os.path.join('data', 'raw', 'sharedtask-data', '1.2', 'RO')

for split in ['train', 'dev', 'test']:
    path = os.path.join(data_dir, f'{split}.cupt')
    sents = parse_cupt_file(path, normalize_diacritics=True)
    total_mwes = sum(len(s['mwe_spans']) for s in sents)
    total_words = sum(len(s['words']) for s in sents)
    print(f'{split}: {len(sents)} sents, {total_words} tokens, {total_mwes} MWEs')

train_sents = parse_cupt_file(os.path.join(data_dir, 'train.cupt'), normalize_diacritics=True)
train_mwes = collect_training_mwes(train_sents)
print(f'\nTraining MWE vocab: {len(train_mwes)} unique canonical forms')

# Check test seen/unseen
test_sents = parse_cupt_file(os.path.join(data_dir, 'test.cupt'), normalize_diacritics=True)
unseen_count = seen_count = 0
for sent in test_sents:
    for span in sent['mwe_spans']:
        canonical = tuple(sorted(span['lemmas']))
        if canonical in train_mwes:
            seen_count += 1
        else:
            unseen_count += 1
print(f'Test:  {seen_count} seen, {unseen_count} unseen (our canonical)')

# Check dev seen/unseen
dev_sents = parse_cupt_file(os.path.join(data_dir, 'dev.cupt'), normalize_diacritics=True)
unseen_dev = seen_dev = 0
for sent in dev_sents:
    for span in sent['mwe_spans']:
        canonical = tuple(sorted(span['lemmas']))
        if canonical in train_mwes:
            seen_dev += 1
        else:
            unseen_dev += 1
print(f'Dev:   {seen_dev} seen, {unseen_dev} unseen (our canonical)')

# Compare with official PARSEME eval canonical form (FrozenCounter from raw LEMMA)
# The official eval uses FrozenCounter which is Counter-based
from collections import Counter

# Re-collect training MWEs using FrozenCounter approach (raw lemmas from cupt, case-sensitive)
train_sents_raw = parse_cupt_file(os.path.join(data_dir, 'train.cupt'), normalize_diacritics=True)
train_mwes_counter = set()
for sent in train_sents_raw:
    for span in sent['mwe_spans']:
        # FrozenCounter equivalent: frozenset of (lemma, count) items
        fc = frozenset(Counter(span['lemmas']).items())
        train_mwes_counter.add(fc)

print(f'\nTraining MWE vocab (FrozenCounter): {len(train_mwes_counter)} unique forms')

# Check test with FrozenCounter
unseen_fc = seen_fc = 0
for sent in test_sents:
    for span in sent['mwe_spans']:
        fc = frozenset(Counter(span['lemmas']).items())
        if fc in train_mwes_counter:
            seen_fc += 1
        else:
            unseen_fc += 1
print(f'Test:  {seen_fc} seen, {unseen_fc} unseen (FrozenCounter)')

# Check if tuple(sorted) and FrozenCounter give same results
print(f'\nCanonical form equivalence check:')
print(f'  sorted tuple vocab size: {len(train_mwes)}')
print(f'  FrozenCounter vocab size: {len(train_mwes_counter)}')

# Find any differences
mismatches = 0
for sent in test_sents:
    for span in sent['mwe_spans']:
        c1 = tuple(sorted(span['lemmas'])) in train_mwes
        c2 = frozenset(Counter(span['lemmas']).items()) in train_mwes_counter
        if c1 != c2:
            mismatches += 1
            print(f'  MISMATCH: lemmas={span["lemmas"]}, sorted_tuple={c1}, frozencounter={c2}')
print(f'  Mismatches: {mismatches}')

# Show sample training MWEs (first 20)
print(f'\nSample training MWEs (first 20):')
for i, mwe in enumerate(sorted(train_mwes)[:20]):
    print(f'  {mwe}')
