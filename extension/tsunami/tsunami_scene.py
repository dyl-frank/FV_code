"""ParaView scene for the tsunami run.

Window: pvpython tsunami_scene.py                  (plays once, then stays open to rotate/zoom)
GUI :  paraview --script=tsunami_scene.py          (then press Play)
Batch: pvpython tsunami_scene.py --render          (writes frames to output_tsunami/frames/)
       add --still for just one PNG of the final-time state
"""
import sys
from pathlib import Path

from paraview.simple import *  # noqa

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
PV = HERE / "output_tsunami" / "paraview"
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
view.CameraFocalPoint = [-40, 20, -30]
view.CameraPosition = [230, -700, 400]
view.CameraViewUp = [0, 0, 1]
view.CameraViewAngle = 28

RenderAllViews()

# ---------------------------------------------------------------- batch output
if BATCH:
    frames = HERE / "output_tsunami" / "frames"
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
