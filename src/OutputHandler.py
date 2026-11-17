from pathlib import Path
import numpy as np

def write_to_output(self, times, Qs, Fs, output_format="npz", output_dir=Path("./output")):
    """Write snapshots: Q, F have shape (nsnap, n_vars, ncells); times (nsnap,).

    "npz": one file, output_dir/solution.npz with keys t, Q, F.
    "npy": output_dir/{t,Q,F}.npy.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if output_format == "npz":
        np.savez(output_dir / "solution.npz", t=times, Q=Qs, F=Fs)
    elif output_format == "npy":
        np.save(output_dir / "t.npy", times)
        np.save(output_dir / "Q.npy", Qs)
        np.save(output_dir / "F.npy", Fs)
    else:
        raise ValueError(f"Unknown output format '{output_format}' (use 'npz' or 'npy')")