"""Read-only learned-policy metrics; GT used exclusively for scoring."""
import numpy as np
from scipy.spatial.transform import Rotation
import env_config as cfg
from env_task import peg_geometry,contact_gate_pass

class RolloutMetrics:
    def __init__(self,grid_id,group,hole_top,hole_radius,peg_diameter):
        self.grid_id=grid_id;self.group=group;self.top=np.array(hole_top)
        self.radius=hole_radius;self.diameter=peg_diameter
        self.previous_gap=None;self.workpiece_contact=False;self.lifted=False;self.preinsertion=None;self.insertion=False
        self.row=dict(grid_id=grid_id,group=group,state='running',task_success=False,
            lifted=False,insertion_success=False,preinsertion=None,progress=0.,workpiece_contact=False)
    def update(self,pose,seconds,radial=0.,bottom=0.,workpiece_contact=False):
        pose=np.asarray(pose)
        self.lifted |= bool(pose[2]>=cfg.MIN_LIFTED_PEG_CENTER_Z_M)
        g=peg_geometry(pose[:3],Rotation.from_quat(pose[3:]).apply([0,0,1]),self.top,self.radius,self.diameter)
        gap=float(g['tip'][2]-self.top[2])
        if self.preinsertion is None and self.lifted and self.previous_gap is not None and self.previous_gap>cfg.PREINSERT_TIP_GAP_M>=gap:
            valid=bool(gap>0 and g['axis_xy_error'] is not None)
            self.preinsertion=dict(valid=valid,time_s=float(seconds),tip_gap_m=gap,
                xy_error_m=g['axis_xy_error'] if valid else None,tilt_deg=g['tilt_deg'],
                sampling='first 30Hz descending crossing of nominal 3mm gap after lift; no stability requirement')
        self.previous_gap=gap
        self.insertion |= bool(self.lifted and g['depth']>=cfg.INSERTION_SUCCESS_DEPTH_M and g['geometry_inside'])
        self.workpiece_contact |= bool(workpiece_contact)
        self.row.update(progress=1. if self.row.get('task_success') else (.66 if self.workpiece_contact else (.33 if self.lifted else 0.)),workpiece_contact=self.workpiece_contact,simulation_s=float(seconds),lifted=self.lifted,insertion_success=self.insertion,
            current_axis_xy_error_m=g['axis_xy_error'],current_tilt_deg=g['tilt_deg'],
            current_tip_gap_m=gap,current_depth_m=g['depth'],preinsertion=self.preinsertion,
            geometry_warning=not contact_gate_pass(radial,bottom),geometry_acceptance_policy='warning_only',
            max_radial_violation_m=float(radial),max_bottom_penetration_m=float(bottom))
        return self.row
    def finish(self,success,reason):
        self.row.update(state='completed',task_success=bool(success),reason=reason)
        if success:self.row['progress']=1.
        return self.row

def summarize(rows):
    done=[r for r in rows if r.get('state')=='completed']
    valid=[r['preinsertion']['xy_error_m'] for r in done if (r.get('preinsertion') or {}).get('valid')]
    tilts=[r['preinsertion']['tilt_deg'] for r in done if (r.get('preinsertion') or {}).get('valid')]
    progress=[r['progress'] for r in done if 'progress' in r]
    strict=[r for r in done if isinstance(r.get('strict_success'),(bool,np.bool_))]
    success_rate=sum(bool(r.get('task_success')) for r in done)/len(done) if done else None
    return dict(success_rate=success_rate,strict_success_rate=sum(bool(r['strict_success']) for r in strict)/len(strict) if strict and len(strict)==len(done) else None,strict_successes=sum(bool(r['strict_success']) for r in strict),strict_evaluated=len(strict),progress=float(np.mean(progress)) if progress and len(progress)==len(done) else None,preinsertion_tilt_mean_deg=float(np.mean(tilts)) if tilts else None,
        timeouts=sum('timeout' in str(r.get('reason','')).lower() for r in done),completed=len(done),total=len(rows),task_successes=sum(bool(r.get('task_success')) for r in done),
        geometry_warnings=sum(bool(r.get('geometry_warning')) for r in done),
        lifted=sum(bool(r.get('lifted')) for r in done),insertions=sum(bool(r.get('insertion_success')) for r in done),
        task_success_rate=sum(bool(r.get('task_success')) for r in done)/len(done) if done else None,
        preinsertion_valid=len(valid),preinsertion_missing=len(done)-len(valid),
        preinsertion_xy_mean_m=float(np.mean(valid)) if valid else None)
