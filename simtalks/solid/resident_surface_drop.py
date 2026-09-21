"""Optional conservative face contact on the qualified resident bulk stepper.

Legacy nodal contact runner remains unchanged. Native observations count active
faces. Native nodal forces are stored with the requested physical frames.
"""
import numpy as np
import warp as wp
from . import resident_corotational_drop as old
from .device_surface_contact import DeviceSurfacePlaneContact

class ResidentSurfacePlaneDrop(old.ResidentCorotationalPlaneDrop):
    def __init__(self,solid,*,faces,kappa,point=(0.,0.,0.),normal=(0.,1.,0.),
                 gravity=(0.,0.,0.),dt,steps,frame_interval=0,velocity_precision="float64",time_scheme="central_difference",
                 stream_path=None,chunk_rows=256,
                 output_memory_budget_bytes=old.DEFAULT_OUTPUT_BUDGET,
                 disk_budget_bytes=8*1024**3,_stream_prefix=None):
        self._surface_output=True
        old.ResidentCorotationalStepper._validate_configuration(solid,velocity_precision)
        contact=DeviceSurfacePlaneContact(solid._X_host,faces,kappa=kappa,
                    point=point,normal=normal,device=solid.device)
        # Reuse allocation / ownership / error boundaries of the old runner.
        # Its temporary nodal operator is replaced before any time step.
        super().__init__(solid,point=point,normal=normal,stiffness=1.,
                  gravity=gravity,dt=dt,steps=steps,frame_interval=frame_interval,
                  velocity_precision=velocity_precision,time_scheme=time_scheme,
                  stream_path=stream_path,chunk_rows=chunk_rows,
                  output_memory_budget_bytes=output_memory_budget_bytes,
                  disk_budget_bytes=disk_budget_bytes,_stream_prefix=_stream_prefix)
        self.contact=contact
        self.frame_contact_force=wp.empty(self._frame_capacity*solid.n_node,
                                    dtype=wp.vec3d,device=self.device)

    def extract(self):
        result=super().extract()
        if self._stream is not None:
            return result
        h=result["history"]
        h["active_faces"]=h.pop("active_nodes")
        if self.frame_steps:
            result["frames"]["contact_force"]=self.frame_contact_force.numpy().reshape(
                (len(self.frame_steps),self.solid.n_node,3))
        return result
