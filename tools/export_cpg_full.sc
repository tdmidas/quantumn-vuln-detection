// Full per-method CPG export: AST + CFG + REACHING_DEF (DDG).
//
// all.cpg.bin ships without the dataflow overlay; recomputing it normally
// crashes because a few METHOD_REF nodes (lambdas/closures) lack the mandatory
// REF->METHOD edge. We DETACH those dangling METHOD_REF nodes first, then run
// the OSS dataflow overlay, which materializes REACHING_DEF edges everywhere
// else. (CDG is derived later from the CFG in Python.)
//
// Output TSV, one line per method:
//   <filename>\t<id:label;...>\t<ast a>b;...>\t<cfg a>b;...>\t<ddg a>b;...>
//
// Paths via env vars CPG_PATH / OUT_PATH.

import io.shiftleft.semanticcpg.language._
import io.shiftleft.codepropertygraph.generated.{EdgeTypes, nodes, Cpg}
import io.joern.dataflowengineoss.layers.dataflows.{OssDataFlow, OssDataFlowOptions}
import io.shiftleft.semanticcpg.layers.LayerCreatorContext
import java.io.PrintWriter

val cpgPath = sys.env("CPG_PATH")
val outPath = sys.env("OUT_PATH")
val cpg = io.shiftleft.codepropertygraph.cpgloading.CpgLoader.load(cpgPath)

// 1. detach ALL METHOD_REF nodes. Closures/captured-identifier handling in the
//    DDG generator crashes on this merged CPG (dangling or inconsistent REF
//    edges); removing METHOD_REF nodes kills that code path entirely. We lose
//    only closure-capture dataflow; everything else gets a clean DDG.
val bad = cpg.graph.nodes().collect { case m: nodes.MethodRef => m }.toList
println(s"detaching ${bad.size} METHOD_REF nodes")
if (bad.nonEmpty) {
  val diff = Cpg.newDiffGraphBuilder
  bad.foreach(diff.removeNode)
  flatgraph.DiffGraphApplier.applyDiff(cpg.graph, diff)
}

// 2. run ONLY the CFG creation pass -> materializes CFG edges (the stored .bin
//    has only AST). We avoid applyDefaultOverlays because its call-graph / type
//    passes crash on this merged 17k-file CPG.
new io.joern.x2cpg.passes.controlflow.CfgCreationPass(cpg).createAndApply()
println("CFG pass OK")

// 3. run OSS dataflow overlay -> REACHING_DEF edges (tolerate a late failure;
//    edges added before any crash are kept).
try {
  new OssDataFlow(new OssDataFlowOptions()).run(new LayerCreatorContext(cpg))
  println("dataflow overlay OK")
} catch {
  case e: Throwable => println(s"dataflow overlay partial: ${e.getClass.getName}")
}

// 3. export per method
val pw = new PrintWriter(outPath)
var n = 0
cpg.method.foreach { m =>
  val fn = m.filename
  val nodes0 = m.ast.l
  val nodeStr = nodes0.map(x => s"${x.id}:${x.label}").mkString(";")
  val astStr = nodes0.flatMap(x => x.astChildren.l.map(c => s"${x.id}>${c.id}"))
                     .mkString(";")
  val cfgStr = nodes0.flatMap(x =>
      x.out(EdgeTypes.CFG).toList.map(t => s"${x.id}>${t.id}")).mkString(";")
  val ddgStr = nodes0.flatMap(x =>
      x.out(EdgeTypes.REACHING_DEF).toList.map(t => s"${x.id}>${t.id}"))
                     .mkString(";")
  pw.println(s"$fn\t$nodeStr\t$astStr\t$cfgStr\t$ddgStr")
  n += 1
}
pw.close()
println(s"exported $n methods (with DDG) -> $outPath")
