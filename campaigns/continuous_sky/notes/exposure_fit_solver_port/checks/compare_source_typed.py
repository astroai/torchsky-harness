"""Source check of the solver move: every top-level item of the prototype's uncertainty.py against torchsky's _uncertainty.py as syntax trees,
after removing what only the type checker sees (cast(T, x) -> x, annotations, @overload stubs, 'assert x is not None') and mapping print -> _silent."""
import ast, sys
A = "/Users/fabbros/src/astroai/torchsky-harness/campaigns/continuous_sky/fieldop_min/fieldop/uncertainty.py"
B = "src/torchsky/map/exposure_fit/_uncertainty.py"

class Strip(ast.NodeTransformer):
    def visit_Call(self, n):
        self.generic_visit(n)
        if isinstance(n.func, ast.Name) and n.func.id == "cast" and len(n.args) == 2:
            return n.args[1]
        return n
    def visit_AnnAssign(self, n):
        self.generic_visit(n)
        return ast.Assign(targets=[n.target], value=n.value, lineno=0) if n.value is not None else None
    def visit_Assert(self, n):
        t = n.test
        if isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.IsNot) and isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value is None:
            return None
        return n
    def visit_FunctionDef(self, n):
        if any(isinstance(d, ast.Name) and d.id == "overload" for d in n.decorator_list):
            return None
        self.generic_visit(n)
        n.returns = None
        for a in n.args.args + n.args.kwonlyargs:
            a.annotation = None
        return n

def defs(path):
    out = {}
    for n in ast.parse(open(path).read()).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out[n.name] = n
        elif isinstance(n, ast.Assign):
            out[ast.unparse(n.targets[0])] = n
    return out

def norm(n):
    n = Strip().visit(n)
    ast.fix_missing_locations(n)
    return ast.dump(ast.parse(ast.unparse(n))).replace("id='print'", "id='_silent'")

da, db = defs(A), defs(B)
diff = [k for k in sorted(set(da) & set(db)) if norm(da[k]) != norm(db[k])]
print("left out of the move:", sorted(set(da) - set(db)))
print("new in torchsky:", sorted(set(db) - set(da)))
print("items identical after removing typing-only edits:", len(set(da) & set(db)) - len(diff), "of", len(set(da) & set(db)))
print("items that differ:", diff)
for k in diff:
    import difflib
    a, b = ast.unparse(Strip().visit(da[k])).replace("print", "_silent").splitlines(), ast.unparse(Strip().visit(db[k])).splitlines()
    d = [l for l in difflib.unified_diff(a, b, lineterm="", n=0) if not l.startswith(("---", "+++", "@@"))]
    print(f"  {k}: {len(d)} changed lines"); [print("     ", l[:170]) for l in d[:14]]
