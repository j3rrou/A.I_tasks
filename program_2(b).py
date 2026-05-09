"""
Nairobi Sub-County Map Colouring — Constraint Satisfaction Problem
==================================================================
17 sub-counties coloured with the MINIMUM number of colours such that
no two adjacent sub-counties share the same colour.

Adjacency derived from geographic boundaries (IEBC map data).
Algorithm: Backtracking + MRV + Degree heuristic + LCV + Forward Checking
"""

from collections import defaultdict
import itertools

# ── 1. SUB-COUNTIES ──────────────────────────────────────────
SUBCOUNTIES = [
    'Westlands', 'Dagoretti North', 'Dagoretti South', 'Langata', 'Kibra',
    'Roysambu', 'Kasarani', 'Ruaraka', 'Mathare', 'Starehe',
    'Kamukunji', 'Makadara', 'Embakasi West', 'Embakasi Central',
    'Embakasi North', 'Embakasi East', 'Embakasi South'
]

# ── 2. ADJACENCY (geographic borders) ────────────────────────
# Based on IEBC Nairobi constituency boundary map
ADJACENCIES = [
    # Northwest cluster
    ('Westlands',      'Roysambu'),
    ('Westlands',      'Dagoretti North'),
    ('Westlands',      'Starehe'),
    # Dagoretti cluster
    ('Dagoretti North','Kibra'),
    ('Dagoretti North','Dagoretti South'),
    ('Dagoretti North','Starehe'),
    ('Dagoretti South','Kibra'),
    ('Dagoretti South','Langata'),
    # South cluster
    ('Langata',        'Kibra'),
    ('Langata',        'Embakasi South'),
    ('Langata',        'Embakasi West'),
    # Kibra
    ('Kibra',          'Starehe'),
    ('Kibra',          'Embakasi West'),
    # North cluster
    ('Roysambu',       'Kasarani'),
    ('Roysambu',       'Ruaraka'),
    ('Roysambu',       'Mathare'),
    ('Roysambu',       'Starehe'),
    # Kasarani cluster
    ('Kasarani',       'Ruaraka'),
    ('Kasarani',       'Embakasi North'),
    ('Kasarani',       'Embakasi East'),
    # Ruaraka
    ('Ruaraka',        'Mathare'),
    ('Ruaraka',        'Embakasi North'),
    # Central cluster
    ('Mathare',        'Starehe'),
    ('Mathare',        'Kamukunji'),
    ('Starehe',        'Kamukunji'),
    ('Starehe',        'Makadara'),
    ('Starehe',        'Embakasi West'),
    # East cluster
    ('Kamukunji',      'Makadara'),
    ('Kamukunji',      'Embakasi West'),
    ('Makadara',       'Embakasi West'),
    ('Makadara',       'Embakasi Central'),
    ('Embakasi West',  'Embakasi Central'),
    ('Embakasi West',  'Embakasi South'),
    ('Embakasi Central','Embakasi North'),
    ('Embakasi Central','Embakasi East'),
    ('Embakasi Central','Embakasi South'),
    ('Embakasi North', 'Embakasi East'),
    ('Embakasi East',  'Embakasi South'),
]

# Build neighbour map
neighbours = defaultdict(set)
for a, b in ADJACENCIES:
    neighbours[a].add(b)
    neighbours[b].add(a)

# ── 3. CSP SOLVER ────────────────────────────────────────────
class NairobiCSP:
    def __init__(self, colours):
        self.subcounties = SUBCOUNTIES
        self.colours     = colours
        self.neighbours  = neighbours
        self.calls       = 0

    def is_consistent(self, region, colour, assignment):
        return all(assignment.get(n) != colour for n in self.neighbours[region])

    def get_domains(self, assignment):
        return {r: [c for c in self.colours if self.is_consistent(r, c, assignment)]
                for r in self.subcounties if r not in assignment}

    def mrv(self, domains):
        return min(domains, key=lambda r: (len(domains[r]), -len(self.neighbours[r])))

    def lcv(self, region, domains, assignment):
        def conflicts(colour):
            test = {**assignment, region: colour}
            return sum(1 for n in self.neighbours[region]
                       if n not in assignment
                       for c in self.colours
                       if not self.is_consistent(n, c, test))
        return sorted(domains[region], key=conflicts)

    def forward_check(self, region, colour, domains, assignment):
        new_d = {r: list(d) for r, d in domains.items()}
        for n in self.neighbours[region]:
            if n not in assignment and colour in new_d.get(n, []):
                new_d[n].remove(colour)
                if not new_d[n]:
                    return None
        return new_d

    def backtrack(self, assignment, domains):
        self.calls += 1
        if len(assignment) == len(self.subcounties):
            return assignment
        if not domains:
            return None
        r = self.mrv(domains)
        for colour in self.lcv(r, domains, assignment):
            if self.is_consistent(r, colour, assignment):
                assignment[r] = colour
                remaining = {k: v for k, v in domains.items() if k != r}
                new_d = self.forward_check(r, colour, remaining, assignment)
                if new_d is not None:
                    result = self.backtrack(assignment, new_d)
                    if result:
                        return result
                del assignment[r]
        return None

    def solve(self):
        init = {r: list(self.colours) for r in self.subcounties}
        return self.backtrack({}, init)


# ── 4. FIND MINIMUM CHROMATIC NUMBER ─────────────────────────
print("=" * 60)
print("  NAIROBI SUB-COUNTY MAP COLOURING — CSP")
print("=" * 60)

colour_names_pool = ['Red','Green','Blue','Yellow','Orange','Purple']
solution = None
num_colours = 0

for k in range(2, 7):
    colours = colour_names_pool[:k]
    csp = NairobiCSP(colours)
    sol = csp.solve()
    if sol:
        solution  = sol
        num_colours = k
        total_calls = csp.calls
        print(f"\n  Minimum colours needed : {k}")
        print(f"  Colours used           : {colours}")
        print(f"  Backtrack calls        : {total_calls}")
        break
    else:
        print(f"  {k} colours: no solution found, trying {k+1}...")

# ── 5. DISPLAY SOLUTION ──────────────────────────────────────
if solution:
    print(f"\n  {'Sub-County':<25} {'Colour':<12} {'Neighbours'}")
    print("  " + "-" * 70)
    for sc in SUBCOUNTIES:
        nbrs = ', '.join(sorted(neighbours[sc]))
        print(f"  {sc:<25} {solution[sc]:<12} {nbrs}")

    print("\n  Constraint Verification:")
    print("  " + "-" * 50)
    all_ok = True
    for a, b in ADJACENCIES:
        ok = solution[a] != solution[b]
        if not ok:
            all_ok = False
            print(f"  CONFLICT: {a}({solution[a]}) — {b}({solution[b]})")
    print(f"  All {len(ADJACENCIES)} constraints satisfied: {all_ok}")

    # Colour distribution
    print("\n  Colour distribution:")
    for c in colour_names_pool[:num_colours]:
        regions = [r for r, col in solution.items() if col == c]
        print(f"    {c:<10}: {', '.join(regions)}")
else:
    print("  No solution found!")

print("\n" + "=" * 60)

# Export solution for the visualisation
import json
print("\nSOLUTION_JSON=" + json.dumps(solution))