"""Run this installed FX version's metadata functions with per-thread tracing state."""
import ast, inspect, threading, types
from pathlib import Path
import torch.fx.traceback as fx

def enable():
    if hasattr(fx,'_loki_tls'):return
    names={'current_meta','current_replay_node','should_preserve_node_meta','_should_preserve_node_meta'}
    class State(threading.local):
        def __init__(self):
            self.current_meta={}
            self.current_replay_node=None
            self.should_preserve_node_meta=False
            self._should_preserve_node_meta=False
    fx._loki_tls=State()
    class Rewrite(ast.NodeTransformer):
        def visit_Name(self,node):
            if node.id in names:
                return ast.copy_location(ast.Attribute(ast.Name('_loki_tls',ast.Load()),node.id,node.ctx),node)
            return node
    tree=ast.parse(Path(fx.__file__).read_text())
    for func in tree.body:
        if not isinstance(func,ast.FunctionDef) or not any(isinstance(n,ast.Name) and n.id in names for n in ast.walk(func)):
            continue
        # Replace the body in place so aliases imported by FX and functorch see the same fix.
        original=inspect.unwrap(getattr(fx,func.name))
        func.decorator_list=[]
        ast.fix_missing_locations(Rewrite().visit(func))
        scope=dict(vars(fx))
        exec(compile(ast.Module([func],type_ignores=[]),fx.__file__,'exec'),scope)
        original.__code__=scope[func.name].__code__
