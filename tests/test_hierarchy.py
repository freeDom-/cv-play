import json
from unittest.mock import Mock

import pytest

from cvplay.actions import capabilities_for
from cvplay.core import Action, Skill, Outcome
from cvplay.demo import DemoGame
from cvplay.engine import run_episode
from cvplay.hierarchy import Hierarchy, HierarchyRunner, Subgoal
from cvplay.models import OpenAIModel
from cvplay.plans import Plan, PlanStep, benchmark_plan
from cvplay.policies import PolicyStore
from cvplay.storage import Profile


def catalog():
    return [Skill(.5,.5,color,0,Action(key)) for color,key in zip(DemoGame.colors,("s","d","a"))]


def hierarchy():
    alternatives=tuple(Plan("Branch "+str(i),(PlanStep(skill,"positive_reward"),))
                       for i,skill in enumerate(catalog()))
    return Hierarchy("Finish",tuple(Subgoal("Stage "+str(i),alternatives) for i in range(3)))


def test_hierarchy_resolves_new_alternative_for_each_subgoal(tmp_path):
    profile=Profile(tmp_path)
    plan=hierarchy()
    assert Hierarchy.parse(plan.to_dict())==plan
    for seed in range(3):
        env=DemoGame()
        env.reset(seed)
        result=run_episode(env,profile,None,"goal",plan=plan)
        assert result.terminal and result.reward==3 and result.plan_completed and result.plan_steps==3
        assert result.model_calls==0
        rows=[json.loads(line) for line in (tmp_path/"sessions"/result.session/"events.jsonl").read_text().splitlines()]
        actions=[row for row in rows if row["event"]=="action_request"]
        assert [row["subgoal"] for row in actions]==["Stage 0","Stage 1","Stage 2"]
        assert len({row["alternative"] for row in actions})==3
    report=benchmark_plan(profile,"stages",DemoGame,"goal",plan)
    assert report["meets_reference_gate"]
    assert profile.champion()==(None,[]) and not profile.history()


def test_ambiguous_alternatives_and_failed_postconditions_stop(tmp_path):
    a=Plan("A",(PlanStep(catalog()[0],"positive_reward"),))
    b=Plan("B",a.steps)
    profile=Profile(tmp_path)
    plan=Hierarchy("Ambiguous",(Subgoal("Choice",(a,b)),))
    result=run_episode(DemoGame(),profile,None,"goal",plan=plan)
    assert result.steps==0 and result.plan_stop=="ambiguous subgoal alternatives"
    wrong=Plan("Wrong",(PlanStep(Skill(.5,.5,DemoGame.colors[0],0,Action("a")),"positive_reward"),))
    plan=Hierarchy("Failure",(Subgoal("Choice",(wrong,)),Subgoal("Never",(a,))))
    result=run_episode(DemoGame(),profile,None,"goal",plan=plan)
    assert result.steps==1 and result.plan_steps==0 and not result.plan_completed


def test_scope_preflight_and_pending_integrity(tmp_path):
    class Guarded(DemoGame):
        def observe(self):
            pytest.fail("Unauthorized alternative must not observe")
    good=hierarchy().subgoals[0].alternatives[0]
    bad=Plan("Bad",(PlanStep(Skill(.5,.5,DemoGame.colors[1],0,Action("f12")),"positive_reward"),))
    with pytest.raises(ValueError,match="allowlist"):
        run_episode(Guarded(),Profile(tmp_path),None,"goal",plan=Hierarchy("Scope",(Subgoal("Choice",(good,bad)),)))
    env=DemoGame()
    caps=capabilities_for(env)
    runner=HierarchyRunner(hierarchy(),caps)
    obs=env.observe()
    action=runner.propose(obs,caps)
    with pytest.raises(RuntimeError,match="awaiting"):
        runner.propose(obs,caps)
    with pytest.raises(RuntimeError,match="does not match"):
        runner.advance(obs,Action("a"),obs,Outcome(1),"native")
    outcome=env.act(action)
    runner.advance(obs,action,env.observe(),outcome,"native")
    assert runner.index==runner.subgoal_index==1


def test_model_planner_catalog_only(monkeypatch):
    caps=capabilities_for(DemoGame)
    model=OpenAIModel("http://localhost:1234/v1","test")
    raw={"schema_version":1,"name":"Plan","subgoals":[{"name":"Goal","alternatives":[
        {"name":"Branch","steps":[{"skill_index":0,"expect":"positive_reward"}]}]}]}
    chat=Mock(return_value=raw)
    monkeypatch.setattr(model,"_chat",chat)
    plan=model.plan_hierarchy(DemoGame().observe(),caps,catalog(),"goal")
    assert plan.subgoals[0].alternatives[0].steps[0].skill==catalog()[0]
    for index in (True,-1,3):
        raw["subgoals"][0]["alternatives"][0]["steps"][0]["skill_index"]=index
        with pytest.raises(ValueError,match="catalog skill reference"):
            model.plan_hierarchy(DemoGame().observe(),caps,catalog(),"goal")
    raw["subgoals"][0]["alternatives"][0]["steps"][0]={"skill":catalog()[0].to_dict(),"expect":"positive_reward"}
    with pytest.raises(ValueError,match="catalog skill reference"):
        model.plan_hierarchy(DemoGame().observe(),caps,catalog(),"goal")


def test_hierarchy_budget_and_selection(tmp_path):
    plan=hierarchy()
    with pytest.raises(ValueError,match="budget"):
        Hierarchy("Too large",tuple(Subgoal(str(i),(Plan("Long",(PlanStep(catalog()[0],"positive_reward"),)*16),))
                                   for i in range(3)))
    store=PolicyStore(Profile(tmp_path))
    report=store.select("stages",DemoGame,"goal",plans=(plan,))
    assert report["promoted"]==1 and report["selected"]["kind"]=="hierarchy"
    assert store.play("stages",DemoGame,"goal",seed=2).plan_completed


def test_hierarchy_cli(tmp_path,capsys):
    from cvplay.cli import main
    path=tmp_path/"plan.json"
    path.write_text(json.dumps(hierarchy().to_dict()))
    prefix=["--profile",str(tmp_path/"profile")]
    main(prefix+["hierarchy-play-demo",str(path),"--game","stages","--seed","2"])
    assert json.loads(capsys.readouterr().out)["plan_completed"]
    main(prefix+["policy-select","--game","stages","--hierarchy",str(path)])
    assert json.loads(capsys.readouterr().out)["promoted"]==1


def test_missing_alternative_and_partial_failure_do_not_fall_through(tmp_path):
    profile=Profile(tmp_path)
    absent=Plan("Absent",(PlanStep(catalog()[1],"positive_reward"),))
    plan=Hierarchy("Missing",(Subgoal("Choice",(absent,)),))
    result=run_episode(DemoGame(),profile,None,"goal",plan=plan)
    assert result.steps==0 and result.plan_stop=="no applicable subgoal alternative"
    active=Plan("Active",(PlanStep(catalog()[0],"positive_reward"),
                          PlanStep(catalog()[2],"positive_reward")))
    plan=Hierarchy("Partial",(Subgoal("Choice",(active,absent)),))
    result=run_episode(DemoGame(),profile,None,"goal",plan=plan)
    assert result.steps==1 and result.plan_steps==1 and not result.plan_completed
    assert result.plan_stop=="plan precondition not met"


def test_serialized_hierarchy_size_and_changed_capabilities(monkeypatch):
    from cvplay import hierarchy as mod
    from cvplay.actions import ActionCapabilities
    plan=hierarchy()
    runner=HierarchyRunner(plan,capabilities_for(DemoGame))
    with pytest.raises(ValueError,match="scope changed"):
        runner.propose(DemoGame().observe(),ActionCapabilities(keys=("s",)))
    monkeypatch.setattr(mod,"MAX_SPEC_BYTES",100)
    with pytest.raises(ValueError,match="file size"):
        Hierarchy.parse(plan.to_dict())


def test_full_hierarchy_action_budget_in_policy_selection(tmp_path):
    class LongGame(DemoGame):
        def act(self,action):
            outcome=super().act(action)
            return Outcome(outcome.reward,self.completed==32)
    step=PlanStep(Skill(.5,.5,DemoGame.colors[0],0,Action("s")),"positive_reward")
    # Use a fixed visual state so a long plan doesn't depend on a hidden cycle.
    class StaticGame(LongGame):
        def reset(self,seed):
            super().reset(0)
        def act(self,action):
            self.completed+=1
            return Outcome(1,self.completed==32)
    plan=Hierarchy("Long",tuple(Subgoal(str(i),(Plan("Sixteen",(step,)*16),)) for i in range(2)))
    store=PolicyStore(Profile(tmp_path))
    report=store.select("stages",StaticGame,"goal",plans=(plan,))
    assert report["promoted"]==1
    result=store.play("stages",StaticGame,"goal")
    assert result.steps==32 and result.terminal and result.plan_completed


def test_generation_cli_requires_authorization_and_never_acts(tmp_path,capsys,monkeypatch):
    from cvplay import cli
    profile=Profile(tmp_path)
    profile.promote(catalog(),3,0)
    model=Mock()
    model.plan_hierarchy.return_value=hierarchy()
    monkeypatch.setattr(cli,"configured_model",lambda *a,**kw:model)
    monkeypatch.setattr(DemoGame,"act",lambda *a:pytest.fail("Generation must not execute input"))
    args=["--profile",str(tmp_path),"hierarchy-generate","--game","stages"]
    with pytest.raises(SystemExit):
        cli.main(args)
    model.plan_hierarchy.assert_not_called()
    cli.main(args+["--authorize"])
    assert json.loads(capsys.readouterr().out)==hierarchy().to_dict()
    assert model.plan_hierarchy.call_count==1
    assert model.plan_hierarchy.call_args.args[2]==tuple(catalog())
