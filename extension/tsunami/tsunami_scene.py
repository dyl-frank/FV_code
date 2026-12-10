"""ParaView scene for the tsunami run.

Window: pvpython tsunami_scene.py                  (plays once, then stays open to rotate/zoom)
GUI :  paraview --script=tsunami_scene.py          (then press Play)
Batch: pvpython tsunami_scene.py --render          (writes frames to output_tsunami/frames/)
       add --still for just one PNG of the final-time state
Options: --dir RUN_DIR (default output_tsunami), --no-gauges (hide gauge markers and labels),
         --labels main|all|none (default main: DART buoys and the gauges of the deterministic run;
         the coastal gauges are too close together to label them all legibly)
"""
import sys
from pathlib import Path

from paraview.simple import *  # noqa

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(HERE.parent))
from tohoku.paths import TSUNAMI_OUT  # noqa: E402  (pathlib only, safe under pvpython)

RUN = Path(sys.argv[sys.argv.index("--dir") + 1]) if "--dir" in sys.argv else TSUNAMI_OUT
PV = RUN / "paraview"
SHOW_GAUGES = "--no-gauges" not in sys.argv
LABELS = sys.argv[sys.argv.index("--labels") + 1] if "--labels" in sys.argv else "main"
MAIN_LABELS = {"DART21418", "DART21401", "offshore_Sendai", "Fukushima_NPP"}
BATCH = "--render" in sys.argv or "--still" in sys.argv

# ---------------------------------------------------------------- data
terrain = XMLStructuredGridReader(registrationName="terrain", FileName=[str(PV / "terrain.vts")])
surface = PVDReader(registrationName="sea_surface", FileName=str(PV / "sea_surface.pvd"))
scene = GetAnimationScene()
scene.UpdateAnimationUsingDataTimeSteps()
times = surface.TimestepValues
tmax = times[-1] if times else 0

view = GetActiveViewOrCreate("RenderView")
view.OrientationAxesVisibility = 0
view.Background = [0.02, 0.03, 0.07]
view.UseColorPaletteForBackground = 0
view.EnableRenderOnInteraction = 1
view.ViewSize = [1920, 1080]
try:
    view.UseColorPaletteForBackground = 0
    view.BackgroundColorMode = "Single Color"
except Exception:
    pass

# ---------------------------------------------------------------- terrain: topographic colors
td = Show(terrain, view)
ColorBy(td, ("POINTS", "elevation"))
lut_t = GetColorTransferFunction("elevation")
lut_t.RGBPoints = [
    -8000, 0.02, 0.05, 0.30,
    -6000, 0.04, 0.12, 0.45,
    -3500, 0.07, 0.28, 0.60,
    -1000, 0.15, 0.50, 0.72,
    -100, 0.35, 0.72, 0.80,
    0, 0.76, 0.72, 0.52,
    50, 0.30, 0.55, 0.22,
    600, 0.45, 0.42, 0.25,
    1500, 0.55, 0.48, 0.40,
    3000, 0.95, 0.95, 0.95,
]
lut_t.ColorSpace = "RGB"
lut_t.AutomaticRescaleRangeMode = "Never"
td.SetScalarBarVisibility(view, False)
td.Specular = 0.15
# shoreline
shore = Contour(registrationName="shoreline", Input=terrain)
shore.ContourBy = ["POINTS", "elevation"]
shore.Isosurfaces = [0.0]
sd = Show(shore, view)
sd.ColorArrayName = ["POINTS", ""]
sd.AmbientColor = sd.DiffuseColor = [1, 1, 1]
sd.LineWidth = 1.5
sd.Translation = [0, 0, 0.5]

# ---------------------------------------------------------------- sea surface: eta, translucent
ocean_only = Threshold(registrationName="ocean_only", Input=surface)
ocean_only.Scalars = ["POINTS", "ocean"]
try:
    ocean_only.LowerThreshold, ocean_only.UpperThreshold = 0.5, 1.5
    ocean_only.ThresholdMethod = "Between"
except Exception:
    ocean_only.ThresholdRange = [0.5, 1.5]
sf = Show(ocean_only, view)
ColorBy(sf, ("POINTS", "eta"))
lut = GetColorTransferFunction("eta")
lut.RGBPoints = [-3.0, 0.15, 0.35, 1.00,
                 -1.0, 0.20, 0.75, 1.00,
                 -0.15, 0.06, 0.30, 0.50,
                 0.0, 0.03, 0.14, 0.27,
                 0.15, 0.45, 0.35, 0.15,
                 1.0, 1.00, 0.85, 0.30,
                 3.0, 1.00, 0.25, 0.10]
lut.ColorSpace = "RGB"
lut.AutomaticRescaleRangeMode = "Never"
sf.Opacity = 0.82
sf.Specular = 0.9
sf.SpecularPower = 60
sf.Interpolation = "Gouraud"
sf.SetScalarBarVisibility(view, True)
bar = GetScalarBar(lut, view)
bar.Title = "sea surface height  eta  [m]"
bar.ComponentTitle = ""
bar.TitleFontSize = 18
bar.LabelFontSize = 15
bar.WindowLocation = "Any Location"
bar.Position = [0.02, 0.06]
bar.ScalarBarLength = 0.28

# wave-front contour lines (|eta| iso-lines) on the surface
iso = Contour(registrationName="eta_isolines", Input=ocean_only)
iso.ContourBy = ["POINTS", "eta"]
iso.Isosurfaces = [-1.0, -0.3, 0.3, 1.0, 2.0, 4.0]
iso.ComputeScalars = 0
idp = Show(iso, view)
idp.ColorArrayName = ["POINTS", ""]
idp.AmbientColor = idp.DiffuseColor = [1, 1, 1]
idp.Opacity = 0.5
idp.LineWidth = 1.0

# velocity glyphs, thinned out, only where the flow is meaningful (> 0.15 m/s)
thr = Threshold(registrationName="moving_water", Input=ocean_only)
thr.Scalars = ["POINTS", "speed"]
try:
    thr.LowerThreshold, thr.UpperThreshold = 0.15, 1e3
    thr.ThresholdMethod = "Between"
except Exception:
    thr.ThresholdRange = [0.15, 1e3]
gl = Glyph(registrationName="velocity", Input=thr, GlyphType="Arrow")
gl.OrientationArray = ["POINTS", "velocity"]
gl.ScaleArray = ["POINTS", "speed"]
gl.ScaleFactor = 12.0
gl.GlyphMode = "Every Nth Point"
gl.Stride = 90
gd = Show(gl, view)
gd.ColorArrayName = ["POINTS", ""]
gd.AmbientColor = gd.DiffuseColor = [0.95, 0.95, 0.75]
gd.Opacity = 0.55

# ---------------------------------------------------------------- gauges: pole + marker + label
# colour by kind (dark-mode steps of categorical slots 1-3: DART, NOWPHAS, virtual), as in plot_gauges.py
GAUGE_COLORS = {"DART": [0.200, 0.549, 0.929], "NOWPHAS": [0.906, 0.400, 0.141], "virtual": [0.000, 0.659, 0.533]}
if SHOW_GAUGES and (PV / "gauges.vtk").exists():
    poles = LegacyVTKReader(registrationName="gauge_poles", FileNames=[str(PV / "gauge_poles.vtk")])
    pd_ = Show(poles, view)
    pd_.ColorArrayName = ["POINTS", ""]
    pd_.AmbientColor = pd_.DiffuseColor = [0.92, 0.92, 0.92]
    pd_.LineWidth = 3.0
    pd_.Opacity = 0.8
    gauges = LegacyVTKReader(registrationName="gauges", FileNames=[str(PV / "gauges.vtk")])
    marks = Glyph(registrationName="gauge_markers", Input=gauges, GlyphType="Sphere")
    marks.ScaleArray = ["POINTS", "No scale array"]
    marks.ScaleFactor = 22.0
    marks.GlyphMode = "All Points"
    md = Show(marks, view)
    ColorBy(md, ("POINTS", "kind"))
    lut_g = GetColorTransferFunction("kind")
    lut_g.InterpretValuesAsCategories = 1
    lut_g.Annotations = ["0", "DART", "1", "NOWPHAS", "2", "virtual"]
    lut_g.IndexedColors = sum((GAUGE_COLORS[k] for k in ("DART", "NOWPHAS", "virtual")), [])
    md.SetScalarBarVisibility(view, False)
    md.Specular = 0.4
    import csv
    with open(PV / "gauges.csv") as fh:
        for row in csv.DictReader(fh):
            if LABELS == "none" or (LABELS == "main" and row["name"] not in MAIN_LABELS):
                continue
            lab = Text(registrationName=f"label_{row['name']}")
            lab.Text = row["name"].replace("NOWPHAS_", "").replace("offshore_", "off ").replace("_", " ")
            ld = Show(lab, view)
            ld.TextPropMode = "Billboard 3D Text"
            ld.BillboardPosition = [float(row["x"]), float(row["y"]), float(row["z"]) + 16.0]
            ld.FontSize = 15
            ld.Color = [0.94, 0.94, 0.94]                 # text colour; the marker carries the kind
            ld.Bold = 1

# ---------------------------------------------------------------- annotations
txt = AnnotateTimeFilter(surface)
txt.Format = "2011 Tohoku-Oki tsunami   t = {time:.0f} min after rupture"
td2 = Show(txt, view)
td2.FontSize = 26
td2.WindowLocation = "Upper Left Corner"
title = Text(registrationName="title")
title.Text = "Shallow-water finite-volume simulation on ETOPO bathymetry"
tt = Show(title, view)
tt.FontSize = 16
tt.WindowLocation = "Lower Right Corner"
tt.Opacity = 0.7

# ---------------------------------------------------------------- camera: oblique view from the SE
# Placed from the terrain extent, so it fits whatever domain the run used. The direction is the
# original view direction; ZOOM = camera distance / domain width (smaller = closer).
ZOOM = 1.9
terrain.UpdatePipeline()
x0, x1, y0, y1, _, _ = terrain.GetDataInformation().GetBounds()
_d = [270.0, -720.0, 430.0]                                     # focal point -> camera
_n = sum(c * c for c in _d) ** 0.5
_dist = ZOOM * max(x1 - x0, y1 - y0)
view.CameraFocalPoint = [0.5 * (x0 + x1) - 0.03 * (x1 - x0), 0.5 * (y0 + y1) + 0.03 * (y1 - y0), -30.0]
view.CameraPosition = [f + _dist * c / _n for f, c in zip(view.CameraFocalPoint, _d)]
view.CameraViewUp = [0, 0, 1]
view.CameraViewAngle = 28
paraview.simple._DisableFirstRenderCameraReset()               # keep this camera on the first render

RenderAllViews()

# ---------------------------------------------------------------- batch output
if BATCH:
    frames = RUN / "frames"
    frames.mkdir(exist_ok=True)
    if "--still" in sys.argv:
        scene.AnimationTime = tmax * 0.45
        SaveScreenshot(str(frames / "still.png"), view, ImageResolution=[1920, 1080])
    else:
        SaveAnimation(str(frames / "frame.png"), view, ImageResolution=[1920, 1080], FrameRate=15)
    print("wrote", frames)
else:
    scene.PlayMode = "Snap To TimeSteps"
    # Under pvpython the script would exit right after building the scene (window closes);
    # play the animation once and hand control to the interactive window instead.
    if "pvpython" in Path(sys.executable).name:
        scene.AnimationTime = times[0] if times else 0
        scene.Play()
        scene.AnimationTime = tmax
        Render(view)
        print("Window is interactive: drag to rotate, scroll to zoom. Close the window to exit.")
        Interact()
