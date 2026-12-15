/-
Dump the declaration dependency graph of Mathlib (after `import Mathlib`).

  lake build extract && lake env .lake/build/bin/extract OUTDIR

Writes
  OUTDIR/nodes.tsv : id  name  module  kind  aux  capped  startLine startCol endLine endCol
  OUTDIR/edges.tsv : src  dst  weight      (weight = number of occurrences of dst in type+value of src)
Edges are taken from the kernel terms (statement and, for defs/theorems, the body/proof).
If the tree traversal of a term exceeds BUDGET nodes, distinct constants with weight 1 are used
instead and `capped` is set.
-/
import Lean
open Lean

def BUDGET : Nat := 4000000

def collect (roots : Array Expr) : Std.HashMap Name Nat × Bool := Id.run do
  let mut stack := roots
  let mut m : Std.HashMap Name Nat := {}
  let mut visits := 0
  while !stack.isEmpty do
    let e := stack.back!
    stack := stack.pop
    visits := visits + 1
    if visits > BUDGET then
      let mut d : Std.HashMap Name Nat := {}
      for r in roots do
        d := r.foldConsts d fun n acc => acc.insert n 1
      return (d, true)
    match e with
    | .const n _ => m := m.insert n (m.getD n 0 + 1)
    | .app f a => stack := (stack.push f).push a
    | .lam _ t b _ => stack := (stack.push t).push b
    | .forallE _ t b _ => stack := (stack.push t).push b
    | .letE _ t v b _ => stack := ((stack.push t).push v).push b
    | .mdata _ b => stack := stack.push b
    | .proj _ _ b => stack := stack.push b
    | _ => pure ()
  return (m, false)

def kindOf : ConstantInfo → String
  | .axiomInfo _ => "axiom" | .defnInfo _ => "def" | .thmInfo _ => "thm"
  | .opaqueInfo _ => "opaque" | .quotInfo _ => "quot" | .inductInfo _ => "induct"
  | .ctorInfo _ => "ctor" | .recInfo _ => "rec"

def rootsOf : ConstantInfo → Array Expr
  | .defnInfo v => #[v.type, v.value]
  | .thmInfo v => #[v.type, v.value]
  | .opaqueInfo v => #[v.type, v.value]
  | c => #[c.type]

def clean (s : String) : String := s.replace "\t" " " |>.replace "\n" " "

def main (args : List String) : IO Unit := do
  let out := args.headD "mathlib_graph"
  IO.FS.createDirAll out
  initSearchPath (← findSysroot)
  let env ← importModules #[{ module := `Mathlib }] {} (trustLevel := 1024)
  let consts := env.constants.toList.toArray
  IO.eprintln s!"constants: {consts.size}"
  let mut ids : Std.HashMap Name Nat := {}
  for i in [:consts.size] do
    ids := ids.insert consts[i]!.1 i
  let hn ← IO.FS.Handle.mk (System.FilePath.mk out / "nodes.tsv") .write
  let he ← IO.FS.Handle.mk (System.FilePath.mk out / "edges.tsv") .write
  for i in [:consts.size] do
    let (n, c) := consts[i]!
    let modName := match env.getModuleIdxFor? n with
      | some idx => (env.header.moduleNames[idx.toNat]?).getD Name.anonymous
      | none => Name.anonymous
    let aux := n.isInternalDetail || isAuxRecursor env n || isNoConfusion env n
    let (refs, capped) := collect (rootsOf c)
    let rng := match declRangeExt.find? env n with
      | some r => s!"{r.range.pos.line}\t{r.range.pos.column}\t{r.range.endPos.line}\t{r.range.endPos.column}"
      | none => "\t\t\t"
    hn.putStrLn s!"{i}\t{clean n.toString}\t{modName}\t{kindOf c}\t{if aux then 1 else 0}\t{if capped then 1 else 0}\t{rng}"
    for (r, w) in refs.toList do
      if r != n then
        if let some j := ids[r]? then
          he.putStrLn s!"{i}\t{j}\t{w}"
    if i % 50000 == 0 then IO.eprintln s!"{i}/{consts.size}"
  IO.eprintln "done"
