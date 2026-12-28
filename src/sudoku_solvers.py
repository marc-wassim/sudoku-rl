BOX = [(i // 27) * 3 + (i % 9) // 3 for i in range(81)]


def solve(puzzle, limit=1):
    # depth-first search on the most constrained cell; returns (solutions, nodes)
    grid = [int(v) for v in puzzle]
    rows, cols, boxes, empties = [0] * 9, [0] * 9, [0] * 9, []
    for i, v in enumerate(grid):
        if v:
            bit = 1 << v
            rows[i // 9] |= bit; cols[i % 9] |= bit; boxes[BOX[i]] |= bit
        else:
            empties.append(i)
    found, nodes = [], 0

    def search(todo):
        nonlocal nodes
        if not todo:
            found.append(grid.copy())
            return len(found) >= limit
        best, best_cand, best_n = -1, 0, 10
        for i in todo:
            cand = ~(rows[i // 9] | cols[i % 9] | boxes[BOX[i]]) & 0x3FE
            n = bin(cand).count("1")
            if n < best_n:
                best, best_cand, best_n = i, cand, n
                if n <= 1:
                    break
        if best_n == 0:
            return False
        rest = [i for i in todo if i != best]
        r, c, b = best // 9, best % 9, BOX[best]
        while best_cand:
            bit = best_cand & -best_cand
            best_cand ^= bit
            nodes += 1
            grid[best] = bit.bit_length() - 1
            rows[r] |= bit; cols[c] |= bit; boxes[b] |= bit
            stop = search(rest)
            rows[r] ^= bit; cols[c] ^= bit; boxes[b] ^= bit
            grid[best] = 0
            if stop:
                return True
        return False

    search(empties)
    return found, nodes


def givens_conflict(flat):
    # True when two equal digits share a row, column or box
    g = [int(v) for v in flat]
    for unit in [[r * 9 + c for c in range(9)] for r in range(9)] + \
                [[r * 9 + c for r in range(9)] for c in range(9)] + \
                [[i for i in range(81) if BOX[i] == b] for b in range(9)]:
        seen = [g[i] for i in unit if g[i]]
        if len(seen) != len(set(seen)):
            return True
    return False
