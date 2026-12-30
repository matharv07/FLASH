"""mobile_incline terrain challenge."""
from pathlib import Path
import sys
from run_coastal_shingle import main
if __name__=="__main__":
 if "--out" not in sys.argv:sys.argv.extend(["--out",str(Path(__file__).resolve().parents[1]/"reports/RegrousBenchmark/mobile_incline")])
 main("mobile_incline")
