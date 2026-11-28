"""Propositional Logic (Module 4.1-4.4) and First-Order Logic (Module 4.5-4.9) engines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Set, Tuple, Union

Coord = Tuple[int, int]
Literal = Tuple[str, bool]  # (symbol, is_positive)
Clause = FrozenSet[Literal]


def _sym(kind: str, pos: Coord) -> str:
    return f"{kind}_{pos[0]}_{pos[1]}"


def _negate(lit: Literal) -> Literal:
    return (lit[0], not lit[1])


def _is_tautology(clause: Clause) -> bool:
    return any((s, not p) in clause for (s, p) in clause)


class PropKB:
    """Propositional Logic CNF Knowledge Base with Unit Propagation & Resolution (Module 4.3-4.4)."""

    def __init__(self) -> None:
        self.clauses: Set[Clause] = set()
        self.inference_log: List[str] = []

    def tell(self, clause: Clause) -> None:
        if not _is_tautology(clause):
            self.clauses.add(clause)

    def tell_percept(
        self,
        pos: Coord,
        neighbors: List[Coord],
        tremor: bool,
        gas_odor: bool,
    ) -> None:
        """Encode Mine-Rescue percepts into CNF clauses (Wumpus-World generalization, Module 4.2)."""
        self.tell(frozenset({(_sym("Collapse", pos), False)}))
        self.tell(frozenset({(_sym("Gas", pos), False)}))

        if not tremor:
            for n in neighbors:
                self.tell(frozenset({(_sym("Collapse", n), False)}))
        else:
            self.tell(frozenset({(_sym("Collapse", n), True) for n in neighbors}))

        if not gas_odor:
            for n in neighbors:
                self.tell(frozenset({(_sym("Gas", n), False)}))
        else:
            self.tell(frozenset({(_sym("Gas", n), True) for n in neighbors}))

    def _unit_propagate(self, clauses: Set[Clause]) -> Tuple[Set[Clause], bool]:
        """Simplify clauses via unit propagation; returns (reduced_clauses, found_empty_clause)."""
        working = set(clauses)
        while True:
            units = [next(iter(c)) for c in working if len(c) == 1]
            if not units:
                break
            changed = False
            for lit in units:
                neg = _negate(lit)
                new_working: Set[Clause] = set()
                for c in working:
                    if lit in c and len(c) > 1:
                        changed = True
                        continue
                    if neg in c:
                        reduced = frozenset(x for x in c if x != neg)
                        if not reduced:
                            return working, True
                        new_working.add(reduced)
                        changed = True
                    else:
                        new_working.add(c)
                working = new_working
            if not changed:
                break
        return working, False

    def pl_resolution(self, query_lit: Literal, max_steps: int = 250) -> bool:
        """Prove KB |= query_lit by Resolution Refutation (KB & ~query_lit |- empty)."""
        clauses = set(self.clauses)
        clauses.add(frozenset({_negate(query_lit)}))

        clauses, contradiction = self._unit_propagate(clauses)
        if contradiction:
            return True

        steps = 0
        new: Set[Clause] = set()
        while steps < max_steps:
            clause_list = sorted(clauses, key=len)
            n = len(clause_list)
            for i in range(n):
                for j in range(i + 1, n):
                    ci, cj = clause_list[i], clause_list[j]
                    # Focus resolution on small clauses to keep inference fast
                    if len(ci) > 4 and len(cj) > 4:
                        continue
                    for lit in ci:
                        neg = _negate(lit)
                        if neg in cj:
                            resolvent = (ci - {lit}) | (cj - {neg})
                            if not resolvent:
                                return True
                            if not _is_tautology(resolvent) and resolvent not in clauses:
                                new.add(resolvent)
                            steps += 1
                            if steps >= max_steps:
                                break
                    if steps >= max_steps:
                        break
                if steps >= max_steps:
                    break
            if new.issubset(clauses):
                return False
            clauses |= new
            clauses, contradiction = self._unit_propagate(clauses)
            if contradiction:
                return True
        return False

    def cell_status(self, pos: Coord) -> str:
        """Classify a cell using PL-Resolution: 'safe', 'collapse', 'gas', or 'unknown'."""
        no_collapse = self.pl_resolution((_sym("Collapse", pos), False))
        no_gas = self.pl_resolution((_sym("Gas", pos), False))
        if no_collapse and no_gas:
            return "safe"
        if self.pl_resolution((_sym("Collapse", pos), True)):
            return "collapse"
        if self.pl_resolution((_sym("Gas", pos), True)):
            return "gas"
        return "unknown"

    def summary(self, limit: int = 25) -> List[str]:
        out: List[str] = []
        for c in sorted(self.clauses, key=lambda x: (len(x), sorted(x))):
            parts = [f"{'' if p else '¬'}{s}" for s, p in sorted(c)]
            out.append(" ∨ ".join(parts))
            if len(out) >= limit:
                break
        return out


# ---------------------------------------------------------------------------
# First-Order Logic (Module 4.5 - 4.9): Terms, Unification, Forward/Backward Chaining
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Var:
    name: str
    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Const:
    value: str
    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class Fn:
    name: str
    args: Tuple["Term", ...]
    def __str__(self) -> str:
        return f"{self.name}({', '.join(str(a) for a in self.args)})"


Term = Union[Var, Const, Fn]


@dataclass(frozen=True)
class Atom:
    pred: str
    args: Tuple[Term, ...]
    def __str__(self) -> str:
        return f"{self.pred}({', '.join(str(a) for a in self.args)})"


@dataclass(frozen=True)
class FOLRule:
    premises: Tuple[Atom, ...]
    conclusion: Atom
    def __str__(self) -> str:
        lhs = " ∧ ".join(str(p) for p in self.premises)
        return f"{lhs} ⇒ {self.conclusion}"


Subst = Dict[str, Term]


def _occurs_check(var: Var, x: object, theta: Subst) -> bool:
    if var == x:
        return True
    if isinstance(x, Var) and x.name in theta:
        return _occurs_check(var, theta[x.name], theta)
    if isinstance(x, (Fn, Atom)):
        return any(_occurs_check(var, a, theta) for a in x.args)
    return False


def unify(x: object, y: object, theta: Optional[Subst] = None) -> Optional[Subst]:
    """Robinson's Unification algorithm with occurs check (Module 4.8)."""
    if theta is None:
        theta = {}
    if x == y:
        return theta
    if isinstance(x, Var):
        return _unify_var(x, y, theta)
    if isinstance(y, Var):
        return _unify_var(y, x, theta)
    if isinstance(x, Atom) and isinstance(y, Atom) and x.pred == y.pred and len(x.args) == len(y.args):
        return _unify_seq(x.args, y.args, theta)
    if isinstance(x, Fn) and isinstance(y, Fn) and x.name == y.name and len(x.args) == len(y.args):
        return _unify_seq(x.args, y.args, theta)
    return None


def _unify_var(var: Var, x: object, theta: Subst) -> Optional[Subst]:
    if var.name in theta:
        return unify(theta[var.name], x, theta)
    if isinstance(x, Var) and x.name in theta:
        return unify(var, theta[x.name], theta)
    if _occurs_check(var, x, theta):
        return None
    if isinstance(x, (Var, Const, Fn)):
        new_theta = dict(theta)
        new_theta[var.name] = x
        return new_theta
    return None


def _unify_seq(xs: Tuple[Term, ...], ys: Tuple[Term, ...], theta: Subst) -> Optional[Subst]:
    cur: Optional[Subst] = theta
    for a, b in zip(xs, ys):
        if cur is None:
            return None
        cur = unify(a, b, cur)
    return cur


def subst_term(term: Term, theta: Subst) -> Term:
    if isinstance(term, Var):
        if term.name in theta:
            return subst_term(theta[term.name], theta)
        return term
    if isinstance(term, Fn):
        return Fn(term.name, tuple(subst_term(a, theta) for a in term.args))
    return term


def subst_atom(atom: Atom, theta: Subst) -> Atom:
    return Atom(atom.pred, tuple(subst_term(a, theta) for a in atom.args))


def _standardize_apart(rule: FOLRule, counter: int) -> FOLRule:
    mapping: Dict[str, Term] = {}

    def rename_t(t: Term) -> Term:
        if isinstance(t, Var):
            if t.name not in mapping:
                mapping[t.name] = Var(f"{t.name}_{counter}")
            return mapping[t.name]
        if isinstance(t, Fn):
            return Fn(t.name, tuple(rename_t(a) for a in t.args))
        return t

    def rename_a(a: Atom) -> Atom:
        return Atom(a.pred, tuple(rename_t(x) for x in a.args))

    return FOLRule(tuple(rename_a(p) for p in rule.premises), rename_a(rule.conclusion))


def fol_fc_ask(
    rules: List[FOLRule],
    facts: Set[Atom],
    query: Atom,
    max_rounds: int = 10,
) -> Tuple[List[Subst], List[str]]:
    """Forward Chaining (FOL-FC-Ask, Module 4.8) returning substitutions and derivation trace."""
    known = set(facts)
    trace: List[str] = []

    def match_premises(premises: Tuple[Atom, ...], idx: int, theta: Subst) -> List[Subst]:
        if idx == len(premises):
            return [theta]
        out: List[Subst] = []
        p = subst_atom(premises[idx], theta)
        for fact in known:
            u = unify(p, fact, theta)
            if u is not None:
                out.extend(match_premises(premises, idx + 1, u))
        return out

    for r_idx in range(max_rounds):
        new_facts: Set[Atom] = set()
        for rule in rules:
            for theta in match_premises(rule.premises, 0, {}):
                inferred = subst_atom(rule.conclusion, theta)
                if inferred not in known and inferred not in new_facts:
                    new_facts.add(inferred)
                    trace.append(f"[FC Round {r_idx + 1}] {inferred}  (via {rule})")
        if not new_facts:
            break
        known |= new_facts

    matches: List[Subst] = []
    for fact in known:
        u = unify(query, fact, {})
        if u is not None:
            matches.append(u)
    return matches, trace


def fol_bc_ask(
    rules: List[FOLRule],
    facts: Set[Atom],
    query: Atom,
    max_depth: int = 8,
) -> Tuple[List[Subst], List[str]]:
    """Backward Chaining (FOL-BC-Ask, Module 4.9) returning substitutions and proof trace."""
    trace: List[str] = []
    counter = [0]

    def bc_or(goal: Atom, theta: Subst, depth: int) -> List[Subst]:
        if depth > max_depth:
            return []
        g = subst_atom(goal, theta)
        trace.append(f"{'  ' * depth}Goal: {g}")
        results: List[Subst] = []

        for fact in facts:
            u = unify(g, fact, theta)
            if u is not None:
                trace.append(f"{'  ' * depth}  Matched fact: {fact}")
                results.append(u)

        for rule in rules:
            counter[0] += 1
            std_rule = _standardize_apart(rule, counter[0])
            u = unify(std_rule.conclusion, g, theta)
            if u is not None:
                trace.append(f"{'  ' * depth}  Try rule: {std_rule}")
                results.extend(bc_and(std_rule.premises, u, depth + 1))
        return results

    def bc_and(goals: Tuple[Atom, ...], theta: Subst, depth: int) -> List[Subst]:
        if not goals:
            return [theta]
        first, rest = goals[0], goals[1:]
        out: List[Subst] = []
        for theta1 in bc_or(first, theta, depth):
            out.extend(bc_and(rest, theta1, depth))
        return out

    return bc_or(query, {}, 0), trace


def parse_atom(text: str) -> Atom:
    """Parse 'Pred(arg1, arg2)' where lowercase/capitalized identifiers follow Prolog-like or Var(?x) convention."""
    s = text.strip()
    if "(" not in s or not s.endswith(")"):
        raise ValueError(f"Invalid atom syntax: {text}")
    pred, rest = s.split("(", 1)
    args_str = rest[:-1].strip()
    args: List[Term] = []
    if args_str:
        for tok in args_str.split(","):
            t = tok.strip()
            if t.startswith("?") or (len(t) == 1 and t.islower()):
                args.append(Var(t.lstrip("?")))
            else:
                args.append(Const(t))
    return Atom(pred.strip(), tuple(args))
