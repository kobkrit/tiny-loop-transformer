import numpy as np, pyarrow.parquet as pq
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
D = '../work/data/'
tr = pq.read_table(D + 'ts_train0.parquet')['text'].to_pylist(); va = pq.read_table(D + 'ts_val.parquet')['text'].to_pylist()
tr = [t.strip() for t in tr if t.strip()]; va = [t.strip() for t in va if t.strip()]
seen = set(tr); n0 = len(va); va = [t for t in va if t not in seen]     # drop validation stories that also appear in training
print('train stories', len(tr), 'val', n0, 'val after removing exact copies of training stories', len(va))
tok = Tokenizer(models.BPE()); tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder = decoders.ByteLevel()
tok.train_from_iterator(tr[:100000], trainers.BpeTrainer(vocab_size=4096, special_tokens=['<|end|>'], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
tok.save(D + 'tok.json')
def enc(xs, n=None):
    out = []
    for i in range(0, len(xs), 10000):
        for e in tok.encode_batch(xs[i:i + 10000]): out.append(np.array([0] + e.ids, dtype=np.uint16))
    return np.concatenate(out)
t = enc(tr); v = enc(va); np.save(D + 'train.npy', t); np.save(D + 'val.npy', v); print('tokens', len(t), len(v))
