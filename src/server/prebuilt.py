"""Load an already compiled torch extension without going through ninja (a rebuild takes minutes on this host and must never happen under the GPU lock)."""
import importlib.util, os, torch
def prebuilt(name, so, srcs=()):
    if any(os.path.getmtime(s) > os.path.getmtime(so) for s in srcs): raise RuntimeError(f'{so} is older than its source: rebuild it first')
    spec = importlib.util.spec_from_file_location(name, str(so)); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
