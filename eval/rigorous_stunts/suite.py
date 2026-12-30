"""Retained benchmark worlds. One job may expand to multiple native cases."""
from dataclasses import dataclass,asdict
@dataclass(frozen=True)
class Job:
 id:str
 runner:str
 args:tuple=()
 group:str='core'
 note:str='Native criteria; unchanged world.'
 def dictionary(self):return asdict(self)
def jobs():
 result=[]
 def add(id,runner=None,args=(),group='core',note='Native criteria; unchanged world.'):
  result.append(Job(id,runner or 'run_'+id+'.py',tuple(args),group,note))
 for name in ['steep_ramps','horizontal_pushes','standing_pushes','heavy_payload','sliding_payload','ramp_launches','stationary_drops','moving_ledge_drops','slope_stop_restart','slope_braking','sudden_traction_loss','cross_slope','diagonal_ditch','rolling_log','grass_descent','muddy_water','mixed_terrain_journey','earthquake_rubble','concrete_debris_dunes','concrete_debris_dunes_large','single_collapse_pile','agricultural_field','dense_grass','wind_challenge']:
  add(name)
 add('wheel_failures','run_multi_wheel_failure.py',note='Simultaneous 1/2/3/4-wheel outages with hard turns; one selected wheel group per count.')
 for angle in [9,20,25]:add('grass_uphill_'+str(angle),'run_grass_uphill.py',('--angle',str(angle)))
 for shallow in [True,False]:add('mud_ruts_'+('shallow' if shallow else 'deep'),'run_mud_rut_escape.py',('--shallow',) if shallow else ())
 for terrain in ['flat','slope','downhill','mobile_incline']:add('shingle_'+terrain,'run_coastal_shingle.py',('--terrain',terrain))
 add('eroded_hillside','run_eroded_hillside.py',('--speed-mps','6.5'))
 add('stairs_avalanche','run_stairs_avalanche.py')
 add('twisted_ramp',note='Unrestricted robot motion.')
 add('split_ramp',group='constrained',note='Artificial straight-only constraint; not unrestricted locomotion.')
 for angle,rocks in [(32,True),(25,True),(32,False),(25,False)]:
  add(f'mountain_down_{angle}_'+('rocks' if rocks else 'no_rocks'),'run_high_rocky_mountain.py',('--angle-deg',str(angle))+(() if rocks else ('--no-obstacles',)))
 for speed in [3.25,6.5]:
  label=str(speed).replace('.','p')
  add('mountain_up_25_'+label,'run_high_rocky_mountain.py',('--angle-deg','25','--no-obstacles','--uphill','--speed-mps',str(speed)))
  add('railway_smooth_dip_'+label,'run_railway_crossing.py',('--speed-mps',str(speed)),note='Latest smooth 12 cm dip, five rails, dense ballast. Supersedes deep-hole version.')
 for name in ['robot_football','blast_hazard_field']:add(name,group='showcase',note='Illustrative stunt / approximate physics; separate from core pass rate.')
 add('fun_coaster',group='constrained',note='For-fun loop with artificial constraints; separate from core pass rate.')
 return result
REMOVED=['tilting_bridge','tilted_debris','breakaway_floor','iit_kanpur','riverbed','concrete_channel','mixed_terrain_endurance','vertical_hole_railway']

EXPECTED_COUNTS={'steep_ramps':8,'horizontal_pushes':12,'standing_pushes':12,'wheel_failures':4,'heavy_payload':6,'sliding_payload':8,'ramp_launches':12,'stationary_drops':5,'moving_ledge_drops':6,'slope_stop_restart':16,'slope_braking':8,'sudden_traction_loss':24,'cross_slope':4,'diagonal_ditch':4,'dense_grass':3,'wind_challenge':6,'stairs_avalanche':2,'twisted_ramp':3,'split_ramp':3}
def expected_cases(job):return EXPECTED_COUNTS.get(job.id,1)
