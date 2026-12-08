import pytest
from PIL import Image
from cvplay.core import Action, Observation, Outcome, Skill
from cvplay.sequences import ControllerCommand, ControllerScope, controller_pulse, run_sequence


class Driver:
    def __init__(self):
        self.events = []
    def set_state(self,buttons,axes):
        self.events.append((buttons,axes))
    def neutral(self):
        self.events.append("neutral")


def test_controller_scope_and_cleanup():
    driver = Driver()
    scope = ControllerScope(("a",),("lx",))
    command = ControllerCommand(("a",),(("lx",.5),))
    assert controller_pulse(driver,scope,command,guard=lambda:None)
    assert driver.events == [(("a",),{"lx":.5}),"neutral"]
    with pytest.raises(ValueError,match="outside scope"):
        controller_pulse(driver,scope,ControllerCommand(("b",)),guard=lambda:None)
    assert len(driver.events)==2


def test_controller_partial_injection_and_cancel():
    driver = Driver()
    def fail(buttons,axes):
        raise RuntimeError("driver error")
    driver.set_state = fail
    with pytest.raises(RuntimeError,match="driver error"):
        controller_pulse(driver,ControllerScope(("a",),()),ControllerCommand(("a",)),guard=lambda:None)
    assert driver.events == ["neutral"]
    driver = Driver()
    checks = iter((False,False,True))
    assert not controller_pulse(driver,ControllerScope(("a",),()),ControllerCommand(("a",)),
                                guard=lambda:None,cancelled=lambda:next(checks))
    assert driver.events[-1]=="neutral"


@pytest.mark.parametrize("kwargs",[{"duration_ms":0},{"axes":(("lx",float("nan")),)},
                                      {"buttons":("a","a")},{"axes":(("lx",.2),("lx",.3))}])
def test_bad_commands(kwargs):
    with pytest.raises(ValueError):
        ControllerCommand(**kwargs)


class Game:
    allowed_keys=("a","b")
    def __init__(self,changing=False):
        self.actions=[]
        self.captures=0
        self.closed=False
        self.changing=changing
    def observe(self):
        self.captures+=1
        color="blue" if self.actions or (self.changing and self.captures%2==0) else "red"
        return Observation.from_image(Image.new("RGB",(4,4),color))
    def act(self,action):
        self.actions.append(action)
        return Outcome(1,len(self.actions)==2)
    def close(self):
        self.closed=True


def test_sequence_requires_new_visual_evidence():
    env=Game()
    a=Skill(.5,.5,(255,0,0),0,Action("a"))
    b=Skill(.5,.5,(0,0,255),0,Action("b"))
    result=run_sequence(env,[a,b],max_age_ms=500)
    assert result["completed"]==2 and result["terminal"] and env.closed
    env=Game()
    result=run_sequence(env,[a,a])
    assert result["completed"]==1 and result["stop"]=="precondition"
    env=Game(changing=True)
    assert run_sequence(env,[a])["completed"]==0 and env.closed


def test_sequence_preflight_and_cancel():
    env=Game()
    with pytest.raises(ValueError,match="allowlist"):
        run_sequence(env,[Skill(.5,.5,(255,0,0),0,Action("c"))])
    assert env.closed and not env.actions
    env=Game()
    assert run_sequence(env,[Skill(.5,.5,(255,0,0),0,Action("a"))],
                        cancelled=lambda:True)["completed"]==0
    assert env.closed and env.captures==0


def test_guard_failure_neutralizes():
    driver=Driver()
    checks=iter((None,RuntimeError("focus lost")))
    def guard():
        error=next(checks)
        if error:
            raise error
    with pytest.raises(RuntimeError,match="focus lost"):
        controller_pulse(driver,ControllerScope(("a",),()),ControllerCommand(("a",)),guard=guard)
    assert driver.events[-1]=="neutral"
