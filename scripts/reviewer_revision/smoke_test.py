#!/usr/bin/env python3
import os
import subprocess
import sys

root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
raise SystemExit(subprocess.call([sys.executable, "-m", "unittest", "tests.test_reviewer_revision"], cwd=root))
