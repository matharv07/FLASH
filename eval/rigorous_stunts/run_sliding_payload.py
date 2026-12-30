"""Separate sliding-payload suite: 10/15/17.5/20 kg x +/-5/15 cm, hard left/right turns."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from RegrousBenchmark.run_heavy_payload import main

if __name__=='__main__':
    if '--out' not in sys.argv:sys.argv+=['--out','reports/RegrousBenchmark/sliding_payload']
    main(sliding=True)
