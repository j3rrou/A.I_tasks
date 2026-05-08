"""
Australia Map Colouring — Constraint Satisfaction Problem
=========================================================
Regions (5 main + 2 territories for completeness):
  WA  - Western Australia
  NT  - Northern Territory
  SA  - South Australia
  QLD - Queensland
  NSW - New South Wales
  VIC - Victoria
  TAS - Tasmania

Colours: Red, Green, Blue
Constraint: No two adjacent regions share the same colour.

Solved using Backtracking Search with:
  - Forward Checking (prune domains early)
  - MRV heuristic (Minimum Remaining Values)
  - Degree heuristic (tie-breaking)
  - LCV heuristic (Least Constraining Value)
"""

from collections import defaultdict

# ── 1. PROBLEM DEFINITION ─────────────────────────────────────
REGIONS = ['WA', 'NT', 'SA', 'QLD', 'NSW', 'VIC', 'TAS']
COLOURS = ['Red', 'Green', 'Blue']

# Adjacency list (undirected)
ADJACENCIES = [
    ('WA',  'NT'),
    ('WA',  'SA'),
    ('NT',  'SA'),
    ('NT',  'QLD'),
    ('SA',  'QLD'),
    ('SA',  'NSW'),
    ('SA',  'VIC'),
    ('QLD', 'NSW'),
    ('NSW', 'VIC'),
    # TAS has no land neighbours
]

# Build neighbour map
neighbours = defaultdict(set)
for a, b in ADJACENCIES:
    neighbours[a].add(b)
    neighbours[b].add(a)

# ── 2. CSP SOLVER ─────────────────────────────────────────────
class AustraliaCSP:
    def __init__(self):
        self.regions    = REGIONS
        self.colours    = COLOURS
        self.neighbours = neighbours
        self.calls      = 0          # track backtrack calls

    def is_consistent(self, region, colour, assignment):
        """Check colour doesn't conflict with any assigned neighbour."""
        for nbr in self.neighbours[region]:
            if nbr in assignment and assignment[nbr] == colour:
                return False
        return True

    def get_domains(self, assignment):
        """Return remaining legal colours for each unassigned region."""
        domains = {}
        for r in self.regions:
            if r not in assignment:
                domains[r] = [c for c in self.colours
                              if self.is_consistent(r, c, assignment)]
        return domains

    def mrv_region(self, domains):
        """
        MRV: pick unassigned region with fewest legal colours.
        Degree heuristic breaks ties (most neighbours).
        """
        return min(domains,
                   key=lambda r: (len(domains[r]),
                                  -len(self.neighbours[r])))

    def lcv_order(self, region, domains, assignment):
        """
        LCV: order colours by how few constraints they impose
        on neighbouring unassigned regions.
        """
        def count_conflicts(colour):
            test = {**assignment, region: colour}
            return sum(
                1
                for nbr in self.neighbours[region]
                if nbr not in assignment
                for c in self.colours
                if not self.is_consistent(nbr, c, test)
            )
        return sorted(domains[region], key=count_conflicts)

    def forward_check(self, region, colour, domains, assignment):
        """
        Remove `colour` from neighbours' domains.
        Returns False if any neighbour's domain becomes empty.
        """
        new_domains = {r: list(d) for r, d in domains.items()}
        for nbr in self.neighbours[region]:
            if nbr not in assignment and colour in new_domains.get(nbr, []):
                new_domains[nbr].remove(colour)
                if not new_domains[nbr]:
                    return None   # domain wipe-out → backtrack
        return new_domains

    def backtrack(self, assignment, domains):
        self.calls += 1

        # All regions assigned → solution found
        if len(assignment) == len(self.regions):
            return assignment

        # Unassigned regions with empty domains → fail
        if not domains:
            return None

        region = self.mrv_region(domains)

        for colour in self.lcv_order(region, domains, assignment):
            if self.is_consistent(region, colour, assignment):
                assignment[region] = colour
                remaining = {r: d for r, d in domains.items() if r != region}
                new_domains = self.forward_check(region, colour, remaining, assignment)

                if new_domains is not None:
                    result = self.backtrack(assignment, new_domains)
                    if result:
                        return result

                del assignment[region]

        return None   # backtrack

    def solve(self):
        initial_domains = {r: list(self.colours) for r in self.regions}
        return self.backtrack({}, initial_domains)


# ── 3. RUN & DISPLAY ──────────────────────────────────────────
if __name__ == '__main__':
    csp      = AustraliaCSP()
    solution = csp.solve()

    SEP = "=" * 52

    print(SEP)
    print("  AUSTRALIA MAP COLOURING — CSP SOLUTION")
    print(SEP)

    if solution:
        print(f"\n  Solution found in {csp.calls} backtrack calls\n")
        print(f"  {'Region':<30} {'Colour'}")
        print("  " + "-" * 38)
        full_names = {
            'WA':  'Western Australia',
            'NT':  'Northern Territory',
            'SA':  'South Australia',
            'QLD': 'Queensland',
            'NSW': 'New South Wales',
            'VIC': 'Victoria',
            'TAS': 'Tasmania',
        }
        for region in REGIONS:
            colour = solution.get(region, 'N/A')
            print(f"  {full_names[region]:<30} {colour}")

        print("\n  Constraint Check:")
        print("  " + "-" * 38)
        all_ok = True
        for a, b in ADJACENCIES:
            ok = solution[a] != solution[b]
            status = "✓ OK" if ok else "✗ CONFLICT"
            if not ok:
                all_ok = False
            print(f"  {a} ({solution[a]:<5}) — {b} ({solution[b]:<5})  {status}")

        print("\n  " + ("All constraints satisfied ✓" if all_ok
                        else "CONSTRAINTS VIOLATED ✗"))
    else:
        print("\n  No solution found.")

    print(SEP)