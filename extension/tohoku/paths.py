"""All file and folder locations of the extension, in one place."""
from pathlib import Path

EXT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- inputs (data/)
DATA = EXT / "data"
BATHYMETRY = DATA / "bathymetry"              # ETOPO cache
SOURCE_MODELS = DATA / "source_models"        # USGS finite-fault model, published inversion tables
OBSERVATIONS = DATA / "observations"          # gauge registry and de-tided records

USGS_FSP = SOURCE_MODELS / "usgs_tohoku_complete_inversion.fsp"
GAUGE_REGISTRY = OBSERVATIONS / "gauges.csv"
DART_21418_RAW = OBSERVATIONS / "dart_21418_2011.txt.gz"

# ---------------------------------------------------------------- outputs
TSUNAMI_OUT = EXT / "tsunami" / "output_tsunami"     # deterministic run (solver + ParaView output)
TSUNAMI_FIGURES = EXT / "tsunami" / "figures"
PRIORS_FIGURES = EXT / "priors" / "figures"
MC_RESULTS = EXT / "monte_carlo" / "results"
MC_FIGURES = EXT / "monte_carlo" / "figures"
