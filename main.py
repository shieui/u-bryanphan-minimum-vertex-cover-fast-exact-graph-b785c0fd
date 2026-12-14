"""Exact minimum vertex cover sizes for a batch of graphs.

A minimum vertex cover is the complement of a maximum independent
set, and an independent set here is a clique in the complement
graph. Each connected component is solved one of two exact ways,
chosen by its shape:

* leafy or very sparse components go to branch-and-bound over
  vertex bitmasks, where degree-at-most-one vertices are taken at
  once and a greedy clique cover bounds each branch;
* every other component goes to a colouring-bounded maximum-clique
  search (Tomita's MCS) on the complement graph, with candidates
  and colour classes held as bitmasks.

Both start from a greedy independent set as a lower bound.
"""

import os


def greedy_alpha(adj, mask):
    """A large independent set, built smallest-degree first."""
    count = 0
    while mask:
        low_v, low_d = -1, 99
        rest = mask
        while rest:
            bit = rest & -rest
            v = bit.bit_length() - 1
            rest ^= bit
            d = (adj[v] & mask).bit_count()
            if d < low_d:
                low_d, low_v = d, v
        count += 1
        mask &= ~((1 << low_v) | adj[low_v])
    return count


def clique_cover(adj, mask):
    """Partition mask into cliques; an independent set meets each
    clique at most once, so the number of cliques bounds its size."""
    cliques = 0
    while mask:
        cliques += 1
        bit = mask & -mask
        candidates = adj[bit.bit_length() - 1] & mask
        mask &= ~bit
        while candidates:
            bit = candidates & -candidates
            mask &= ~bit
            candidates &= adj[bit.bit_length() - 1]
    return cliques


def alpha_branch(adj, mask):
    """Maximum independent set size inside mask, by branch-and-bound."""
    best = [greedy_alpha(adj, mask)]

    def search(mask, taken):
        while mask:
            low_v = high_v = -1
            low_d, high_d = 99, -1
            rest = mask
            while rest:
                bit = rest & -rest
                v = bit.bit_length() - 1
                rest ^= bit
                d = (adj[v] & mask).bit_count()
                if d < low_d:
                    low_d, low_v = d, v
                if d > high_d:
                    high_d, high_v = d, v
            if low_d == 0:
                taken += 1
                mask &= ~(1 << low_v)
            elif low_d == 1:
                taken += 1
                mask &= ~((1 << low_v) | (adj[low_v] & mask))
            else:
                break
        if not mask:
            if taken > best[0]:
                best[0] = taken
            return
        if taken + mask.bit_count() <= best[0]:
            return
        if taken + clique_cover(adj, mask) <= best[0]:
            return
        v = high_v
        search(mask & ~((1 << v) | adj[v]), taken + 1)
        search(mask & ~(1 << v), taken)

    search(mask, 0)
    return best[0]


def alpha_clique(adj, mask):
    """Maximum independent set size inside mask, as a maximum clique
    of the complement graph with a greedy-colouring bound."""
    complement = [0] * 40
    rest = mask
    while rest:
        bit = rest & -rest
        v = bit.bit_length() - 1
        rest ^= bit
        complement[v] = mask & ~adj[v] & ~bit
    best = [greedy_alpha(adj, mask)]

    def expand(candidates, depth):
        # Greedy colouring of the complement graph: vertices sharing
        # a colour are pairwise adjacent in the original graph, so a
        # clique takes at most one of them and the colour number of
        # a vertex bounds what its branch can still reach.
        order = []
        colours = []
        uncoloured = candidates
        colour = 0
        while uncoloured:
            colour += 1
            available = uncoloured
            while available:
                bit = available & -available
                v = bit.bit_length() - 1
                order.append(v)
                colours.append(colour)
                uncoloured &= ~bit
                available &= ~bit
                available &= ~complement[v]
        remaining = candidates
        for i in range(len(order) - 1, -1, -1):
            if depth + colours[i] <= best[0]:
                return
            v = order[i]
            deeper = remaining & complement[v]
            if deeper:
                expand(deeper, depth + 1)
            elif depth + 1 > best[0]:
                best[0] = depth + 1
            remaining &= ~(1 << v)

    expand(mask, 0)
    return best[0]


def components(adj, mask):
    parts = []
    rest = mask
    while rest:
        seed = rest & -rest
        part = frontier = seed
        while frontier:
            reached = 0
            scan = frontier
            while scan:
                bit = scan & -scan
                scan ^= bit
                reached |= adj[bit.bit_length() - 1] & rest
            reached &= ~part
            part |= reached
            frontier = reached
        parts.append(part)
        rest &= ~part
    return parts


def cover_size(n, adj):
    independent = 0
    for part in components(adj, (1 << n) - 1):
        size = part.bit_count()
        if size == 1:
            independent += 1
            continue
        degree_sum = 0
        leaves = 0
        rest = part
        while rest:
            bit = rest & -rest
            v = bit.bit_length() - 1
            rest ^= bit
            d = (adj[v] & part).bit_count()
            degree_sum += d
            if d <= 1:
                leaves += 1
        if degree_sum < 2.3 * size or leaves * 20 >= 3 * size:
            independent += alpha_branch(adj, part)
        else:
            independent += alpha_clique(adj, part)
    return n - independent


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    answers = []
    i = 1
    for _ in range(nums[0]):
        n, m = nums[i], nums[i + 1]
        i += 2
        adj = [0] * n
        for _ in range(m):
            u, v = nums[i], nums[i + 1]
            i += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        answers.append(str(cover_size(n, adj)))
    return ("\n".join(answers) + "\n").encode()


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        result = solve(fh.read())
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name[:-3] + ".out")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.fchmod(fd, 0o644)
        os.write(fd, result)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
