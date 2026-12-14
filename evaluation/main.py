"""Current V3 evaluator entry point."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_v3 import audit

if __name__ == '__main__':
    sys.exit(audit())
