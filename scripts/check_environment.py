"""Print Python version and installed package versions (for PROJECT_HANDOFF.md). ADDED FILE."""
import importlib
import platform
import sys

print("Python", sys.version.split()[0], "|", platform.platform())
for m in ["numpy", "PIL", "matplotlib", "pandas", "yaml", "tqdm", "pytest", "ultralytics", "torch"]:
    try:
        print(f"{m:12s}", getattr(importlib.import_module(m), "__version__", "installed"))
    except ImportError:
        print(f"{m:12s} NOT INSTALLED")
