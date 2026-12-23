#!/usr/bin/env python3
"""A tiny random nemochonk GGUF for tests/mi5_logits_test.c: the shapes and options of Flash (which does not fit this
machine) or of Nano, few layers and experts, a top_k small enough that a short prompt goes through the sparse attention.
The tokenizer is copied from a real file (its first 40 MB are enough).
usage: python3 -I gen_mi5_tiny.py real.gguf out.gguf [flash|nano [mtp.gguf]]   mtp.gguf: a random MTP head for it, too"""
import math, random, struct, sys
from array import array

src, out, kind = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'flash'
flash = kind == 'flash'
random.seed(7)
F32, Q8, BF16, MX = 0, 8, 30, 39

# ---- KV section of the real file: keep the tokenizer's raw bytes
f = open(src, 'rb')
def u(fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize(fmt)))[0]
assert f.read(4) == b'GGUF' and u('I') == 3
u('Q'); n_kv = u('Q'); kvs = []
size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
def skip(t):
    if t == 8: f.seek(u('Q'), 1)
    elif t == 9:
        et, n = u('I'), u('Q')
        if et == 8:
            for _ in range(n): f.seek(u('Q'), 1)
        else: f.seek(size[et] * n, 1)
    else: f.seek(size[t], 1)
vocab = 0
for _ in range(n_kv):
    a = f.tell(); name = f.read(u('Q')).decode(); t = u('I'); p = f.tell(); skip(t); b = f.tell()
    if name == 'nemochonk.vocab_size': f.seek(p); vocab = u('I'); f.seek(b)
    if name.startswith('tokenizer.') and name != 'tokenizer.chat_template' or name == 'nemochonk.vocab_size':
        f.seek(a); kvs.append(f.read(b - a))
assert vocab

def s(x): x = x.encode(); return struct.pack('<Q', len(x)) + x
def kv(k, v):
    k = s(k if k.startswith('general.') else 'nemochonk.' + k)
    if isinstance(v, str): return k + struct.pack('<I', 8) + s(v)
    if isinstance(v, bool): return k + struct.pack('<IB', 7, v)
    if isinstance(v, int): return k + struct.pack('<II', 4, v)
    if isinstance(v, float): return k + struct.pack('<If', 6, v)
    return k + struct.pack('<IIQ', 9, 5, len(v)) + struct.pack('<%di' % len(v), *v)

E, NE, K, D = 512, 64, 10, 256
NH, L, EF, H, IH, FF = (32, 192, 448, 40, 8, 1024) if flash else (16, 128, 384, 24, 4, 768)
#         dense GDP, GDP alone, attention + MoE, GDP + MoE, attention alone, GDP + MoE, dense GDP
attn, moe, dense = [0, 0, 1, 0, 1, 0, 0], [0, 0, 1, 1, 0, 1, 0], [1, 0, 0, 0, 0, 0, 1]
N, mtp = len(attn), sys.argv[4] if len(sys.argv) > 4 else None
kvs = [kv('general.architecture', 'nemochonk'), kv('general.name', 'tiny ' + kind), kv('block_count', N), kv('context_length', 1 << 20),
       kv('embedding_length', E), kv('feed_forward_length', [FF * x for x in dense]), kv('attention.head_count', NH),
       kv('attention.head_count_kv', attn), kv('attention.layer_norm_rms_epsilon', 1e-5), kv('attention.layer_norm_epsilon', 1e-6),
       kv('attention.key_length', D), kv('attention.value_length', D), kv('expert_count', NE), kv('expert_used_count', K),
       kv('expert_shared_count', 1), kv('expert_feed_forward_length', [EF * x for x in moe]), kv('expert_weights_scale', 3.16),
       kv('expert_weights_norm', True), kv('expert_gating_func', 2), kv('moe_latent_size', L), kv('attention.indexer.head_count', IH),
       kv('attention.indexer.key_length', 128), kv('attention.indexer.top_k', 64), kv('ssm.conv_kernel', 4), kv('ssm.group_count', H),
       kv('ssm.state_size', 128), kv('ssm.time_step_rank', H), kv('ssm.inner_size', 64 * H), kv('hyper_connection.count', 3),
       kv('router_bias_space', 'logit' if flash else 'score')] + ([kv('ssm.decay_min', -20.0)] if flash else []) + kvs

def fl(n, mean=0., sd=1.): return array('f', [random.gauss(mean, sd) for _ in range(n)]).tobytes()
def q8(n_in, n, sd):
    b = bytearray(random.randbytes(34 * (n // 32)).replace(b'\x80', b'\x81'))
    e = struct.pack('<e', sd / 73.6)
    b[0::34] = e[:1] * (n // 32); b[1::34] = e[1:] * (n // 32)
    return b
def mx(n, sd):   # random blocks at two neighbouring exponents
    b = bytearray(random.randbytes(17 * (n // 32)))
    e = round(math.log2(sd / 2.7)) + 128
    b[0::17] = bytes(e - (x & 1) for x in b[0::17])
    return b
ts = []
def add(name, ne, typ, sd=None, mean=0.):
    n = math.prod(ne)
    if sd is None: sd = 1 / math.sqrt(ne[0])
    if typ == F32: d = fl(n, mean, sd)
    elif typ == BF16: d = b''.join(struct.pack('<f', random.gauss(mean, sd))[2:] for _ in range(n))
    elif typ == Q8: d = q8(ne[0], n, sd)
    else: d = mx(n, sd)
    ts.append((name + ('' if name.endswith('.bias') else '.weight'), ne, typ, d))
add('token_embd', [E, vocab], Q8, 1.); add('output', [E, vocab], Q8, 3 / math.sqrt(E)); add('output_norm', [E], F32, .1, 1.); add('hc_head_read', [3], F32, .3, .5)
trunk = ts
attn.append(1); moe.append(1); dense.append(0)   # layer N, the MTP head: no hyper-connections
for i in range(N + 1 if mtp else N):
    def a(name, ne, typ, *r): add('blk.%d.%s' % (i, name), ne, typ, *r)
    if i == N:
        ts = []; a('nextn.eh_proj', [2 * E, E], Q8)
        for x in 'nextn.enorm', 'nextn.hnorm', 'nextn.shared_head_norm': a(x, [E], F32, .1, 1.)
    a('attn_norm', [E], F32, .1, 1.)
    def hc(p):
        if i < N: a('hc_%s_read' % p, [3], F32, .3, .5); a('hc_%s_write' % p, [3], F32, .3, .5); a('hc_%s_mix' % p, [3, 3], BF16, .2, .33)
    hc('attn')
    if attn[i]:
        a('attn_q', [E, NH * D], Q8, 3 / math.sqrt(E)); a('attn_k', [E, D], Q8); a('attn_v', [E, D], Q8); a('attn_output', [NH * D, E], Q8)
        a('indexer.attn_q_b', [E, 128 * IH], Q8); a('indexer.attn_k', [E, 128], Q8); a('indexer.proj', [E, IH], BF16)
        a('indexer.q_norm', [E], F32, .1, 1.); a('indexer.q_norm.bias', [E], F32, .1); a('indexer.k_norm', [128], F32, .1, 1.); a('indexer.k_norm.bias', [128], F32, .1)
    else:
        a('attn_q', [E, 128 * H], Q8); a('attn_k', [E, 384 * H], Q8); a('attn_v', [E, 192 * H], Q8); a('attn_output', [64 * H, E], Q8); a('attn_gate', [E, 64 * H], Q8)
        a('ssm_conv1d', [4, H * (128 + 3 * 192)], F32, .5); a('ssm_alpha', [E, H], Q8); a('ssm_beta', [E, 3 * H], Q8)
        # decays from almost none to past the lower bound
        ts.append(('blk.%d.ssm_a.weight' % i, [H], F32, array('f', [-10 ** random.uniform(-4, 1.7) for _ in range(H)]).tobytes()))
        a('ssm_dt.bias', [H], F32); a('ssm_norm', [64 * H], F32, .1, 1.)
    if not (moe[i] or dense[i]): continue
    a('ffn_norm', [E], F32, .1, 1.); hc('ffn')
    if dense[i]: a('ffn_up', [E, FF], Q8, 2 / math.sqrt(E)); a('ffn_down', [FF, E], Q8); continue
    if i < N: a('hc_moe_read', [3], F32, .3, .5)
    a('ffn_pre_exp_norm', [E], F32, .1, 1.); a('ffn_gate_inp', [E, NE], F32, 2 / math.sqrt(E)); a('exp_probs_b.bias', [NE], F32, .1)
    a('ffn_latent_down', [E, L], Q8); a('ffn_latent_up', [L, E], Q8); a('ffn_routed_norm', [L], F32, .1, 1.)
    a('ffn_up_exps', [L, EF, NE], MX, 2 / math.sqrt(L)); a('ffn_down_exps', [EF, L, NE], MX); a('ffn_up_shexp', [E, EF], Q8, 2 / math.sqrt(E)); a('ffn_down_shexp', [EF, E], Q8)

def write(path, ts):
    with open(path, 'wb') as o:
        o.write(b'GGUF' + struct.pack('<IQQ', 3, len(ts), len(kvs)) + b''.join(kvs))
        off = 0
        for name, ne, typ, d in ts:
            o.write(s(name) + struct.pack('<I%dQIQ' % len(ne), len(ne), *ne, typ, off)); off += (len(d) + 31) & ~31
        for *_, d in ts:
            o.write(b'\0' * (-o.tell() % 32)); o.write(d)
        o.write(b'\0' * (-o.tell() % 32))
write(out, trunk)
if mtp: write(mtp, ts)
