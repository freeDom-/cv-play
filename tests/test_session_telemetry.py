from PIL import Image
from cvplay.core import Action,Observation,Outcome,Skill
from cvplay.hybrid import run_hybrid
from cvplay.storage import Recording


class Mixed:
    allowed_keys=("a",)
    def __init__(self):
        self.n=0
    def observe(self):
        return Observation.from_image(Image.new("RGB",(32,32),(200,self.n,0)))
    def act(self,action):
        values=(None,0,-1,1)
        reward=values[self.n]
        self.n+=1
        return Outcome(reward,self.n==4)
    def close(self):
        pass


def test_session_telemetry_separates_rewards_and_visual_effects(tmp_path):
    result=run_hybrid(Mixed(),[Skill(.5,.5,(200,0,0),10,Action("a"))],lambda obs:None,
        seconds=2,interval_ms=10,max_actions=4,max_requests=0,max_age_ms=1000,recording=Recording(tmp_path))
    t=result["session_telemetry"]
    assert t["action_sources"]=={"skill":4}
    assert t["rewards"]==dict(known=3,unknown=1,positive=1,negative=1,zero=1)
    assert t["visual_effects"]==dict(paired=4,changed=4,unchanged=0,causal=False,reward_inferred=False)
    assert t["captures"]["recapture"]==4 and t["captures"]["post_capture"]==4
    assert t["timings_ms"]["dispatch"]["samples"]==4
    assert result["reward"]==0 and not t["game_delivery_verified"]


def test_failed_post_capture_keeps_outcome_but_no_recorded_pair(tmp_path):
    import pytest
    class Broken(Mixed):
        def observe(self):
            if self.n:
                raise RuntimeError("capture failed")
            return super().observe()
    with pytest.raises(RuntimeError,match="capture failed") as err:
        run_hybrid(Broken(),[Skill(.5,.5,(200,0,0),10,Action("a"))],lambda obs:None,
            seconds=1,max_requests=0,max_age_ms=1000,recording=Recording(tmp_path))
    t=err.value._cvplay_live_progress["session_telemetry"]
    assert t["rewards"]["unknown"]==1 and t["action_sources"]=={"skill":1}
    assert t["visual_effects"]["paired"]==0 and t["captures"]["post_capture"]==0
    assert t["timings_ms"]["post_capture"]["samples"]==1
