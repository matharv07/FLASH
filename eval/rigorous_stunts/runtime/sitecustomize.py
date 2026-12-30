"""Only activated in subprocesses explicitly launched by the unified benchmark."""
import os
if os.environ.get('REGROUS_JOB_ROOT'):
 from RegrousBenchmark.evidence import install
 install()
