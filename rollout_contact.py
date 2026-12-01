"""Evaluation-only PhysX peg/workpiece contact events, never policy inputs."""
import numpy as np

class PegWorkpieceContacts:
    def __init__(self,scene):
        import carb
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
        from pxr import PhysxSchema,PhysicsSchemaTools
        from omni.physx import get_physx_simulation_interface
        from omni.physx.bindings._physx import ContactEventType
        from env_yam import get_current_stage
        self.paths=list(scene.scene.env_prim_paths);self.touched=np.zeros(len(self.paths),dtype=bool)
        self._decode=PhysicsSchemaTools.intToSdfPath
        self._lost=ContactEventType.CONTACT_LOST;self._path_cache={}
        for path in self.paths:
            api=PhysxSchema.PhysxContactReportAPI.Apply(get_current_stage().GetPrimAtPath(path+'/Peg'))
            api.CreateThresholdAttr().Set(0.)
        self.subscription=get_physx_simulation_interface().subscribe_contact_report_events(self._on_contact)
    def _path(self,identifier):
        if identifier not in self._path_cache:self._path_cache[identifier]=str(self._decode(identifier))
        return self._path_cache[identifier]
    def _on_contact(self,headers,data):
        for header in headers:
            if header.type==self._lost:continue
            a,b=self._path(header.collider0),self._path(header.collider1)
            for i,path in enumerate(self.paths):
                if self.touched[i]:continue
                peg=path+'/Peg';workpiece=path+'/Workpiece'
                if ((a==peg or a.startswith(peg+'/')) and (b==workpiece or b.startswith(workpiece+'/'))) or ((b==peg or b.startswith(peg+'/')) and (a==workpiece or a.startswith(workpiece+'/'))):self.touched[i]=True
    def close(self):self.subscription=None
