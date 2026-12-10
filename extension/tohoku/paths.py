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
MC_FIGURES = EXT / "monte_carlo" / "figures"
PCE_FIGURES = EXT / "pce" / "figures"

# Monte Carlo and PCE runs: one folder per (spatial order, grid resolution), e.g.
#   monte_carlo/MC-RESULTS.ORDER.2.RES.3/mc_samples.bin   pce/PCE-RESULTS.ORDER.1.RES.1/pce_samples.bin
# and their figures in figures/<the same name>/ next to them.


def run_name(method, order, res):
    """'MC-RESULTS.ORDER.<order>.RES.<res>' (method 'MC') or 'PCE-RESULTS...' (method 'PCE')."""
    return f"{method.upper()}-RESULTS.ORDER.{int(order)}.RES.{int(res)}"


def mc_results(order, res):
    return EXT / "monte_carlo" / run_name("MC", order, res)


def pce_results(order, res):
    return EXT / "pce" / run_name("PCE", order, res)


def figures_for(results):
    """Figure folder of a results folder (or file): <method folder>/figures/<results folder name>."""
    results = Path(results)
    if results.is_file() or results.suffix == ".bin":
        results = results.parent
    return results.parent / "figures" / results.name
