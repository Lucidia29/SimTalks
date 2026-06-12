# ParaView scene setup for the screw conveyor case.
# Use: ParaView menu View -> Python Shell -> Run Script -> select this file.
# (Or: pvpython paraview_setup.py from this directory, then save state.)
import os

from paraview.simple import (PVDReader, STLReader, Show, Hide, Render,
                             GetActiveViewOrCreate, ColorBy,
                             GetColorTransferFunction, OpenDataFile,
                             GetAnimationScene)

HERE = os.path.dirname(os.path.abspath(__file__))
view = GetActiveViewOrCreate("RenderView")

# particles: Point Gaussian, colored by |v|
parts = PVDReader(FileName=os.path.join(HERE, "particles.pvd"))
pd = Show(parts, view)
pd.SetRepresentationType("Point Gaussian")
pd.GaussianRadius = 0.00225
ColorBy(pd, ("POINTS", "|v|"))
lut = GetColorTransferFunction("v")
lut.RescaleTransferFunction(0.0, 3.0)
pd.SetScalarBarVisibility(view, True)

# rotating screw geometry
screw = PVDReader(FileName=os.path.join(HERE, "screw_geometry.pvd"))
sd = Show(screw, view)
sd.Opacity = 0.9

# static shell, translucent
shell = OpenDataFile(os.path.join(HERE, "shell.vtp"))
shd = Show(shell, view)
shd.Opacity = 0.15

scene = GetAnimationScene()
scene.UpdateAnimationUsingDataTimeSteps()
view.ResetCamera()
Render()
print("scene ready: press Play to animate 0.25s - 10s")
