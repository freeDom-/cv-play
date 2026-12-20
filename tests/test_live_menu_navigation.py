from unittest.mock import Mock
from PIL import Image,ImageDraw
from cvplay.actions import ActionCapabilities,ExtendedAction
from cvplay.core import Observation,Action,Outcome,Skill
from cvplay.models import OpenAIModel
from cvplay.hybrid import run_hybrid
from cvplay.storage import Recording


class MenuGame:
    action_capabilities=ActionCapabilities((),("click",),("left",))
    allowed_keys=()
    def __init__(self):
        self.actions=[]
    def observe(self):
        image=Image.new("RGB",(100,80),"navy")
        ImageDraw.Draw(image).rectangle((30,30,70,50),fill="green" if not self.actions else "yellow")
        return Observation.from_image(image)
    def act(self,action):
        self.actions.append(action)
        return Outcome()
    def close(self):
        pass


def test_menu_intent_clicks_visible_control_then_abstains(tmp_path,monkeypatch):
    game=MenuGame()
    model=OpenAIModel("http://127.0.0.1:8080/v1","test")
    click={"kind":"click","point":[.5,.5],"button":"left"}
    def chat(obs,context,system,*args):
        assert "menu navigation intent" in system
        assert "opens another local menu" in system
        assert "Play" in context["goal"]
        history=context["recent_evidence"]
        if not history:
            assert obs.pixel(.5,.5)==(0,128,0)
            return {"action":click,"skill":None}
        assert len(history)==1 and history[0]["action"]==click
        assert history[0]["frame_changed"] and history[0]["reward_source"]=="unknown"
        assert not history[0]["causal"]
        return {"action":None,"skill":None}
    monkeypatch.setattr(model,"_chat",chat)
    report=run_hybrid(game,(),lambda obs,history:model.decide_menu(obs,game.action_capabilities,history).action,
                      seconds=2,interval_ms=10,max_age_ms=1000,max_requests=3,recording=Recording(tmp_path),
                      model_history=True,stop_on_abstain=True)
    assert game.actions==[ExtendedAction.parse(click)]
    assert report["stop"]=="model abstained" and report["model_abstentions"]==1
    assert report["reward"] is None


def test_unchanged_catalog_falls_back_to_explicit_reasoner(tmp_path):
    from test_visual_exploration import Static
    game=Static()
    skill=Skill(.5,.5,(50,70,90),0,Action("a"))
    seen=[]
    def decide(obs,history):
        seen.extend(history)
        return Action("s")
    report=run_hybrid(game,[skill],decide,seconds=2,interval_ms=10,max_age_ms=1000,max_requests=1,
                      recording=Recording(tmp_path),model_history=True,fallback_after=2,max_reasoning_age_ms=1000)
    assert game.actions==["a","a","s"]
    assert report["fallback_requests"]==1 and report["reasoning_actions"]==1
    assert len(seen)==2 and all(not row["frame_changed"] for row in seen)


def test_repeated_unchanged_menu_click_refused(tmp_path):
    class Unchanged(MenuGame):
        def observe(self):
            image=Image.new("RGB",(100,80),"navy")
            ImageDraw.Draw(image).rectangle((30,30,70,50),fill="green")
            return Observation.from_image(image)
    game=Unchanged()
    click=ExtendedAction("click",point=(.5,.5),button="left")
    report=run_hybrid(game,(),lambda obs,history:click,seconds=2,interval_ms=10,max_age_ms=1000,
                      max_requests=3,recording=Recording(tmp_path),model_history=True,stop_on_abstain=True)
    assert game.actions==[click]
    assert report["stop"]=="repeated unchanged model action" and report["repeat_refusals"]==1


def test_menu_intent_abstains_from_nonleft_click(monkeypatch):
    model=OpenAIModel("http://127.0.0.1:8080/v1","test")
    caps=ActionCapabilities((),("click",),("left","right"))
    monkeypatch.setattr(model,"_chat",lambda *args,**kwargs:{"action":{"kind":"click","point":[.5,.5],"button":"right"},"skill":None})
    assert model.decide_menu(MenuGame().observe(),caps,[]).action is None


def test_long_menu_budget_preserves_exact_recapture(tmp_path):
    game = MenuGame()
    click = ExtendedAction("click", point=(.5,.5), button="left")
    report = run_hybrid(game, (), lambda obs, history: click, seconds=30,
                        max_requests=1, max_actions=1, model_history=True,
                        stop_on_abstain=True, recording=Recording(tmp_path),
                        request_window_ms=27000, max_reasoning_age_ms=29000,
                        reasoning_join_timeout=29, max_age_ms=500)
    assert game.actions == [click]
    assert report["revalidated"] == {"exact": 1}


def test_animated_menu_abstention_stops_without_another_request(tmp_path):
    class Animated(MenuGame):
        tick = 0
        def observe(self):
            self.tick += 1
            return Observation.from_image(Image.new("RGB",(100,80),(self.tick%255,50,80)))
    game = Animated()
    report = run_hybrid(game, (), lambda obs, history: None, seconds=2,
                        max_requests=3, model_history=True, stop_on_abstain=True,
                        recording=Recording(tmp_path))
    assert report["stop"] == "model abstained"
    assert report["reasoning_requests"] == 1
    assert not game.actions
