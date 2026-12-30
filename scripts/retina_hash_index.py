"""Exact compiled Hamming-radius clustering for 64-bit retinal hashes.

Three interleaved bit blocks guarantee a block at distance <= 1 for a
full-hash distance <= 5. Numba compiles the exhaustive candidate checks.
"""

import time

import numpy as np
from numba import njit, types
from numba.extending import intrinsic


@intrinsic
def popcount64(typing_context, value):
    if value != types.uint64:
        return None
    signature = types.uint64(value)

    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])

    return signature, codegen


@njit(cache=True)
def find_root(parent, x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=True)
def join(parent, sizes, a, b):
    a, b = find_root(parent, a), find_root(parent, b)
    if a == b:
        return 0
    if sizes[a] < sizes[b] or (sizes[a] == sizes[b] and a > b):
        a, b = b, a
    parent[b] = a
    sizes[a] += sizes[b]
    return 1


@njit(cache=True)
def join_repeats(parent, sizes, owners):
    merges = 0
    for i in range(1, len(owners)):
        merges += join(parent, sizes, owners[i - 1], owners[i])
    return merges


@njit(cache=True)
def block_keys(values):
    keys = np.zeros((3, len(values)), dtype=np.uint32)
    for i in range(len(values)):
        for bit in range(64):
            if (values[i] >> np.uint64(bit)) & np.uint64(1):
                keys[bit % 3, i] |= np.uint32(1) << np.uint32(bit // 3)
    return keys


@njit(cache=True)
def compare_chunk(start, end, values, owners, keys, orders, offsets0, offsets1, offsets2, parent, sizes):
    offsets = (offsets0, offsets1, offsets2)
    widths = (22, 21, 21)
    links, merges = 0, 0
    for i in range(start, end):
        for block in range(3):
            key = int(keys[block, i])
            for flip in range(-1, widths[block]):
                probe = key if flip < 0 else key ^ (1 << flip)
                for position in range(offsets[block][probe], offsets[block][probe + 1]):
                    j = orders[block, position]
                    if j >= i or owners[i] == owners[j]:
                        continue
                    # Each pair is visited only at its first qualifying block.
                    already_seen = False
                    for earlier in range(block):
                        difference = int(keys[earlier, i]) ^ int(keys[earlier, j])
                        if (difference & (difference - 1)) == 0:
                            already_seen = True
                            break
                    if already_seen:
                        continue
                    if popcount64(values[i] ^ values[j]) <= 5:
                        links += 1
                        merges += join(parent, sizes, owners[i], owners[j])
    return links, merges


def cluster_fast(variants, uf, progress=True):
    started = time.perf_counter()
    array = np.asarray(variants, dtype=np.uint64)
    if array.ndim != 2 or array.shape[1] != 8:
        raise ValueError("Expected eight hash variants per image.")
    flat = array.ravel()
    order = np.argsort(flat, kind="stable")
    sorted_values = flat[order]
    sorted_owners = (order // 8).astype(np.int64)
    same = sorted_values[1:] == sorted_values[:-1]
    # Adjacent equal values form runs. Joining equal neighbors connects each run.
    repeated = int(same.sum())
    merges = 0
    for position in np.flatnonzero(same):
        a, b = int(sorted_owners[position]), int(sorted_owners[position + 1])
        if uf.union(a, b):
            merges += 1
    parent = np.asarray(uf.parent, dtype=np.int64)
    sizes = np.asarray(uf.size, dtype=np.int64)
    unique = np.concatenate(([True], ~same))
    values = sorted_values[unique]
    owners = sorted_owners[unique]
    keys = block_keys(values)
    orders, offsets = [], []
    for block, width in enumerate((22, 21, 21)):
        orders.append(np.argsort(keys[block], kind="stable"))
        counts = np.bincount(keys[block].astype(np.int64), minlength=1 << width)
        offsets.append(np.concatenate((np.array([0], dtype=np.int64), np.cumsum(counts, dtype=np.int64))))
    orders = np.asarray(orders, dtype=np.int64)
    links = 0
    for start in range(0, len(values), 25000):
        end = min(start + 25000, len(values))
        found, joined = compare_chunk(start, end, values, owners, keys, orders, *offsets, parent, sizes)
        links += found
        merges += joined
        if progress:
            print(f"  searched {end:,}/{len(values):,} unique hashes ({time.perf_counter() - started:.1f}s)", flush=True)
    uf.parent, uf.size = parent.tolist(), sizes.tolist()
    # The Python union calls already updated uf.merges for repeated hashes.
    # Compiled joins are reflected in the parent/size arrays only.
    # Recount the component reduction to avoid double-counting repeated joins.
    roots = int(sum(i == parent[i] for i in range(len(parent))))
    uf.merges = int(len(parent) - roots)
    return {"unique_hash_values": len(values), "repeated_hash_associations": repeated,
            "neighboring_hash_value_pairs": int(links)}
