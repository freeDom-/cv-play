from html.parser import HTMLParser
from importlib.resources import files
import os
import re
import pytest
from test_app_service import running


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids=[]
        self.pages=[]
        self.nav=[]
        self.assets=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
            if "page" in attrs.get("class","").split():
                self.pages.append(attrs["id"])
        if "data-page" in attrs:
            self.nav.append(attrs["data-page"])
        if tag in ("script","link"):
            self.assets.append(attrs.get("src") or attrs.get("href"))


def test_packaged_ui_structure():
    root=files("cvplay").joinpath("webui")
    parser=Page()
    parser.feed(root.joinpath("index.html").read_text(encoding="utf-8"))
    script=root.joinpath("app.js").read_text(encoding="utf-8")
    assert len(parser.ids)==len(set(parser.ids))
    assert set(parser.pages)==set(parser.nav)=={"library","training","live","knowledge","diagnostics"}
    assert set(re.findall(r'\$\("([a-z0-9-]+)"\)',script))<=set(parser.ids)
    assert set(parser.assets)=={"/assets/app.css","/assets/app.js"}
    assert "innerHTML" not in script
    assert "eval(" not in script


@pytest.mark.skipif(os.environ.get("CVPLAY_BROWSER_TEST")!="1",reason="Explicit browser integration required")
def test_browser_workspace(tmp_path):
    from playwright.sync_api import sync_playwright,expect
    with running(tmp_path) as server, sync_playwright() as pw:
        browser=pw.chromium.launch()
        try:
            page=browser.new_page(viewport={"width":1200,"height":800})
            errors=[]
            page.on("pageerror",lambda error:errors.append(str(error)))
            page.goto(server.origin+"/#token="+server.token)
            expect(page.locator("#connection")).to_have_text("Local session",timeout=10000)
            expect(page.locator("#game option")).not_to_have_count(0)
            assert "#" not in page.url
            page.locator("#label").fill("Browser test")
            page.locator("#game").select_option("stages")
            page.locator("#create-profile button").click()
            expect(page.locator("#profile-title")).to_have_text("Browser test")
            page.locator('nav [data-page="training"]').click()
            expect(page.locator("#training-jobs")).to_have_text("No jobs yet.")
            page.locator("#training-form button").click()
            expect(page.locator("#training-state")).to_contain_text("queued")
            expect(page.locator("#qualification-runs")).to_have_text("No qualification runs yet.")
            page.locator("#qualification-form button").click()
            expect(page.locator("#qualification-state")).to_contain_text("created")
            expect(page.locator("#qualification-holdout")).to_be_disabled()
            expect(page.locator("#active-availability")).not_to_have_text("Checking optional neural runtime.")
            expect(page.locator("#active-form")).to_be_visible()
            expect(page.locator("#research-availability")).not_to_have_text("Checking optional neural runtime.")
            expect(page.locator("#research-form")).to_be_visible()
            expect(page.locator("#conversion-validation-form")).to_be_visible()
            expect(page.locator("#conversion-validation-runs")).to_have_text("No success conversion runs yet.")
            if "Install" in page.locator("#conversion-validation-availability").inner_text():
                expect(page.locator("#conversion-validation-create")).to_be_disabled()
            expect(page.locator("#learning-validation-form")).to_be_visible()
            expect(page.locator("#learning-validation-runs")).to_have_text("No learning validation runs yet.")
            if "Install" in page.locator("#learning-validation-availability").inner_text():
                expect(page.locator("#learning-validation-create")).to_be_disabled()
            expect(page.locator("#transfer-form")).to_be_visible()
            expect(page.locator("#transfer-runs")).to_have_text("No transfer runs yet.")
            if "Install" in page.locator("#transfer-availability").inner_text():
                expect(page.locator("#transfer-create")).to_be_disabled()
            expect(page.locator("#reference-form")).to_be_visible()
            expect(page.locator("#reference-runs")).to_have_text("No reference runs yet.")
            if "Install" in page.locator("#reference-availability").inner_text():
                expect(page.locator("#reference-create")).to_be_disabled()
            expect(page.locator("#research-runs")).to_have_text("No research runs yet.")
            if "Install" in page.locator("#research-availability").inner_text():
                expect(page.locator("#research-create")).to_be_disabled()
            expect(page.locator("#active-runs")).to_have_text("No active learning runs yet.")
            if "Install" in page.locator("#active-availability").inner_text():
                expect(page.locator("#active-create")).to_be_disabled()
            page.locator('nav [data-page="live"]').click()
            page.locator("#live-mode").select_option("explore")
            expect(page.locator("#exploration-options")).to_be_visible()
            expect(page.locator("#live-authorize")).to_have_count(0)
            page.locator("#live-mode").select_option("continuous")
            expect(page.locator("#continuous-options")).to_be_visible()
            expect(page.locator("#live-seconds")).to_have_attribute("max","120")
            page.locator("#live-mode").select_option("preview")
            expect(page.locator("#continuous-options")).to_be_hidden()
            expect(page.locator("#live-seconds")).to_have_attribute("max","30")
            expect(page.locator("#live-capabilities")).to_contain_text("keys")
            page.locator("#live-seconds").fill("10")
            page.locator("#live-start").click()
            expect(page.locator("#live-frame")).to_be_visible(timeout=10000)
            expect(page.locator("#live-stop")).to_be_enabled()
            page.locator("#live-stop").click(trial=True,timeout=3000)
            page.locator("#live-stop").click(timeout=3000)
            expect(page.locator("#live-state")).to_have_text("cancelled · session ended",timeout=10000)
            expect(page.locator("#live-report")).to_contain_text('"state": "cancelled"')
            page.locator('nav [data-page="knowledge"]').click()
            expect(page.locator("#knowledge-summary")).to_contain_text("Champion: None")
            expect(page.locator("#session-list button")).to_have_count(1)
            page.locator("#session-list button").first.click()
            expect(page.locator("#replay-status")).to_contain_text("Complete recording")
            page.locator("#timeline button").filter(has_text="Frame 1").first.click()
            expect(page.locator("#replay-frame")).to_be_visible()
            expect(page.locator("#replay-frame-info")).to_contain_text("checksum verified")
            page.locator("#catalog-editor").fill('[{"x":0.5,"y":0.5,"rgb":[220,40,40],"tolerance":0,"key":"s"}]')
            page.locator("#catalog-form button[type=submit], #catalog-form button:not([type])").first.click()
            expect(page.locator("#catalog-validation")).to_contain_text("operator-candidate")
            page.locator("#catalog-use").click()
            expect(page.locator("#live-mode")).to_have_value("play")
            catalog_text=page.locator("#live-catalog").input_value()
            page.locator("#refresh-live").click()
            expect(page.locator("#refresh-live")).to_be_enabled()
            expect(page.locator("#live-catalog")).to_have_value(catalog_text)
            page.locator("#live-seconds").fill("1")
            page.locator("#live-start").click()
            expect(page.locator("#live-report")).to_contain_text('"reasoning_requests": 0',timeout=10000)
            expect(page.locator("#live-report")).to_contain_text('"local_actions": 1')
            page.set_viewport_size({"width":390,"height":844})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
            page.locator("#live-mode").select_option("preview")
            page.locator("#live-seconds").fill("10")
            page.locator("#live-start").click()
            expect(page.locator("#live-frame")).to_be_visible(timeout=10000)
            page.locator("#live-stop").click(trial=True,timeout=3000)
            page.locator("#live-stop").click(timeout=3000)
            expect(page.locator("#live-state")).to_have_text("cancelled · session ended",timeout=10000)
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
            assert not errors,errors
        finally:
            browser.close()


@pytest.mark.skipif(os.environ.get("CVPLAY_BROWSER_TEST")!="1",reason="Explicit browser integration required")
def test_active_curve_dashboard_rendering(tmp_path):
    from playwright.sync_api import sync_playwright,expect
    ident="a"*32
    summary={a:dict(mean_reward=0,positive_terminals=0,episodes=4) for a in ("guided","uniform","initial","random")}
    metrics={a:dict(collection=dict(actions=12),optimizer_steps=4) for a in ("guided","uniform")}
    report=dict(id=ident,state="ready",completed=1,total=1,error=None,holdout=None,
                holdout_evaluated=False,games={"stages":[dict(stage=1,metrics=metrics,development=summary)]})
    with running(tmp_path) as server,sync_playwright() as pw:
        browser=pw.chromium.launch()
        try:
            page=browser.new_page(viewport={"width":390,"height":844})
            errors=[]
            page.on("pageerror",lambda error:errors.append(str(error)))
            page.route("**/api/v1/active-learning",lambda route:route.fulfill(json={
                "available":True,"runs":[dict(id=ident,state="ready",completed=1,total=1)]}))
            page.route("**/api/v1/active-learning/"+ident,lambda route:route.fulfill(json=report))
            page.goto(server.origin+"/#token="+server.token)
            expect(page.locator("#connection")).to_have_text("Local session",timeout=10000)
            page.locator('nav [data-page="training"]').click()
            page.locator("#active-runs button").click()
            expect(page.locator("#active-state")).to_contain_text("ready")
            expect(page.locator("#active-curves")).to_contain_text("guided: 0 return")
            expect(page.locator("#active-curves")).to_contain_text("development")
            expect(page.locator("#active-holdout")).to_be_enabled()
            expect(page.locator("#active-advance")).to_be_disabled()
            expect(page.locator("#active-cancel")).to_be_disabled()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
            assert not errors,errors
        finally:
            browser.close()


@pytest.mark.skipif(os.environ.get("CVPLAY_BROWSER_TEST")!="1",reason="Explicit browser integration required")
def test_research_dashboard_chart_comparison_and_export(tmp_path):
    import json
    from playwright.sync_api import sync_playwright,expect
    ident,other="b"*32,"c"*32
    summary={a:dict(mean_reward=1 if a=="candidate" else 0,positive_terminals=1,episodes=4)
             for a in ("candidate","plain","initial","random")}
    spec=dict(game="stages",algorithm="double",checkpoints=[2],steps=4,updates=1,
              repetitions=1,evaluation_episodes=4,seed=7,runtime={"cpu":True})
    stage=dict(episode=2,optimizer_steps=2,collected_actions=8,replay_transitions=8,
               development=summary,holdout=summary)
    report=dict(id=ident,state="complete",completed=1,total=1,spec=spec,
                repetitions=[dict(seed=7,stages=[stage])],
                aggregate=[dict(episode=2,mean_delta=1)],holdout_evaluated=True)
    alternate=report|{"id":other,"spec":spec|{"algorithm":"dueling"},
                      "aggregate":[dict(episode=2,mean_delta=0.5)]}
    with running(tmp_path) as server,sync_playwright() as pw:
        browser=pw.chromium.launch()
        try:
            page=browser.new_page(viewport={"width":390,"height":844},accept_downloads=True)
            errors=[]
            page.on("pageerror",lambda error:errors.append(str(error)))
            page.route("**/api/v1/research",lambda route:route.fulfill(json=dict(available=True,runs=[
                dict(id=ident,state="complete",game="stages",algorithm="double",completed=1,total=1),
                dict(id=other,state="complete",game="stages",algorithm="dueling",completed=1,total=1)])))
            page.route("**/api/v1/research/"+ident,lambda route:route.fulfill(json=report))
            page.route("**/api/v1/research/"+other,lambda route:route.fulfill(json=alternate))
            page.goto(server.origin+"/#token="+server.token)
            expect(page.locator("#connection")).to_have_text("Local session",timeout=10000)
            page.locator('nav [data-page="training"]').click()
            page.locator("#research-runs button").filter(has_text="double").click()
            expect(page.locator("#research-chart svg")).to_be_visible()
            expect(page.locator("#research-curves")).to_contain_text("candidate: 1 return")
            expect(page.locator("#research-holdout")).to_be_disabled()
            page.locator("#research-compare").select_option(other)
            expect(page.locator("#research-comparison")).to_contain_text("dueling vs plain Δ 0.5")
            with page.expect_download() as downloaded:
                page.locator("#research-export").click()
            assert json.loads(downloaded.value.path().read_text(encoding="utf-8"))["id"]==ident
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
            assert not errors,errors
        finally:
            browser.close()


@pytest.mark.skipif(os.environ.get("CVPLAY_BROWSER_TEST")!="1",reason="Explicit browser integration required")
def test_phase1_model_and_profile_browser_workflow(tmp_path,monkeypatch):
    from playwright.sync_api import sync_playwright,expect
    from cvplay.models import OpenAIModel
    from cvplay.core import Action,Decision
    monkeypatch.setattr(OpenAIModel,"list_models",lambda self:["mock-model","other"])
    monkeypatch.setattr(OpenAIModel,"check",lambda self,**kwargs:{"vision_probe_passed":True})
    def decide(self,obs,keys,history,goal):
        self.calls+=1
        self.decisions+=1
        assert self.reasoning_fields=={"reasoning_effort":"low"}
        return Decision(Action("s"))
    monkeypatch.setattr(OpenAIModel,"decide",decide)
    with running(tmp_path) as server,sync_playwright() as pw:
        browser=pw.chromium.launch()
        try:
            page=browser.new_page(viewport={"width":1200,"height":800})
            errors=[]
            page.on("pageerror",lambda error:errors.append(str(error)))
            page.on("dialog",lambda dialog:dialog.accept())
            page.goto(server.origin+"/#token="+server.token)
            expect(page.locator("#connection")).to_have_text("Local session",timeout=10000)
            page.locator("#label").fill("Phase 1 test")
            page.locator("#game").select_option("stages")
            page.locator("#create-profile button").click()
            expect(page.locator("#profile-title")).to_have_text("Phase 1 test")
            page.locator("#endpoint").fill("http://127.0.0.1:8080/v1")
            page.locator("#discover-models").click()
            expect(page.locator("#discovered-models")).to_be_enabled()
            page.locator("#discovered-models").select_option("mock-model")
            expect(page.locator("#model")).to_have_value("mock-model")
            page.locator("#reasoning-effort").select_option("low")
            page.locator("#reasoning-backend").select_option("reasoning_effort")
            page.locator("#model-form button[type=submit]").click()
            expect(page.locator("#notice")).to_contain_text("Model settings saved")
            page.locator("#test-model").click()
            expect(page.locator("#model-probe-result")).to_contain_text('"vision_probe_passed": true',timeout=10000)
            page.locator('nav [data-page="live"]').click()
            expect(page.locator("#refresh-live")).to_be_enabled()
            page.locator("#live-mode").select_option("model")
            expect(page.locator("#live-model-summary")).to_contain_text("mock-model")
            page.locator("#live-model-requests").fill("1")
            page.locator("#live-seconds").fill("2")
            expect(page.locator("#live-authorize-model")).to_have_count(0)
            expect(page.locator("#live-start")).to_have_text("Authorize screenshots and start model play")
            expect(page.locator("#live-start-scope")).to_contain_text("mock-model")
            page.locator("#live-start").click()
            expect(page.locator("#live-report")).to_contain_text('"reasoning_actions": 1',timeout=10000)
            expect(page.locator("#live-execution")).to_contain_text("Stop: reasoning budget")
            page.locator('nav [data-page="library"]').click()
            page.locator("#archive-profile").click()
            expect(page.locator("#profile-detail")).to_be_hidden()
            expect(page.locator("#profiles")).to_have_text("No profiles yet. Create one to begin.")
            page.locator("summary").filter(has_text="Removed profiles").click()
            page.locator("#archived-profiles button").click()
            expect(page.locator("#profile-title")).to_have_text("Phase 1 test")
            expect(page.locator("#model")).to_have_value("mock-model")
            assert not errors,errors
        finally:
            browser.close()


@pytest.mark.skipif(os.environ.get("CVPLAY_BROWSER_TEST")!="1",reason="Explicit browser integration required")
def test_phase4_learning_dashboard_and_frozen_evaluation(tmp_path):
    from playwright.sync_api import sync_playwright,expect
    with running(tmp_path) as server,sync_playwright() as pw:
        browser=pw.chromium.launch()
        try:
            page=browser.new_page(viewport={"width":1200,"height":800})
            errors=[]
            page.on("pageerror",lambda error:errors.append(str(error)))
            page.goto(server.origin+"/#token="+server.token)
            expect(page.locator("#connection")).to_have_text("Local session",timeout=10000)
            page.locator("#label").fill("Moving learning")
            page.locator("#game").select_option("moving")
            page.locator("#create-profile button").click()
            expect(page.locator("#profile-title")).to_have_text("Moving learning")
            page.locator('nav [data-page="live"]').click()
            expect(page.locator("#refresh-live")).to_be_enabled()
            page.locator("#live-mode").select_option("learn")
            expect(page.locator("#live-learning-variant")).to_be_visible()
            expect(page.locator("#live-learning-variant")).to_have_value("relative-v1")
            expect(page.locator("#live-authorize-learning")).to_have_count(0)
            expect(page.locator("#live-start")).to_have_text("Authorize persistent learning and start")
            expect(page.locator("#live-start-scope")).to_contain_text("persistent learning")
            page.locator("#live-learning-variant").select_option("mixed-v2")
            page.locator("#live-learning-variant").select_option("relative-v1")
            page.locator("#live-seconds").fill("15")
            page.locator("#live-episodes").fill("4")
            page.locator("#live-actions").fill("64")
            page.locator("#live-start").click()
            expect(page.locator("#live-report")).to_contain_text('"learning_after"',timeout=20000)
            expect(page.locator("#live-learning-progress")).to_contain_text("committed trials")
            page.locator("#live-mode").select_option("evaluate")
            page.locator("#live-holdout-episodes").fill("2")
            page.locator("#live-holdout-steps").fill("16")
            expect(page.locator("#live-authorize-evaluation")).to_have_count(0)
            expect(page.locator("#live-start")).to_have_text("Authorize and start frozen evaluation")
            page.locator("#live-start").click()
            expect(page.locator("#live-report")).to_contain_text('"completed_pairs": 2',timeout=20000)
            expect(page.locator("#live-learning-progress")).to_contain_text("paired episodes")
            page.locator('nav [data-page="knowledge"]').click()
            expect(page.locator("#knowledge-live-learning")).to_contain_text("committed episodes",timeout=10000)
            expect(page.locator("#live-learned-rules-panel")).to_be_visible()
            page.locator("#live-learned-rules button").first.click()
            expect(page.locator("#live-learned-rule-detail")).to_contain_text('"authority": "offline-hypothesis"')
            expect(page.locator("#knowledge-summary")).to_contain_text("Champion: None")
            assert not errors,errors
        finally:
            browser.close()


@pytest.mark.skipif(os.environ.get("CVPLAY_BROWSER_TEST")!="1",reason="Explicit browser integration required")
def test_storage_inventory_and_retention_dashboard(tmp_path):
    from playwright.sync_api import sync_playwright,expect
    with running(tmp_path) as server,sync_playwright() as pw:
        browser=pw.chromium.launch()
        try:
            page=browser.new_page(viewport={"width":390,"height":844})
            errors=[]
            page.on("pageerror",lambda error:errors.append(str(error)))
            page.goto(server.origin+"/#token="+server.token)
            expect(page.locator("#connection")).to_have_text("Local session",timeout=10000)
            page.locator('nav [data-page="diagnostics"]').click()
            page.locator("#refresh-storage").click()
            expect(page.locator("#storage-summary")).to_contain_text("unique file bytes",timeout=10000)
            page.locator("#inspect-retention").click()
            expect(page.locator("#retention-summary")).to_contain_text("no deletion authorized",timeout=10000)
            expect(page.locator("#retention-detail")).to_contain_text('"delete_eligible": []')
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
            assert not errors,errors
        finally:
            browser.close()


@pytest.mark.skipif(os.environ.get("CVPLAY_BROWSER_TEST")!="1",reason="Explicit browser integration required")
def test_linux_native_profile_dashboard_controls(tmp_path,monkeypatch):
    from playwright.sync_api import sync_playwright,expect
    from cvplay import app_live
    # Browser routing test only. Real X11 delivery is exercised separately
    # under an isolated X server; do not inject on a normal desktop.
    monkeypatch.setattr(app_live.LiveDashboard,"native_backends",
                        lambda self:{"windows":False,"linux-x11":True})
    monkeypatch.setattr(app_live.LiveDashboard,"targets",lambda self,environment:[
        dict(xid="42",pid=17,process_start_ticks="9007199254740993",title="Test X11 window")
    ] if environment=="linux-x11" else [])
    with running(tmp_path) as server,sync_playwright() as pw:
        browser=pw.chromium.launch()
        try:
            page=browser.new_page()
            page.goto(server.origin+"/#token="+server.token)
            expect(page.locator("#game option[value='linux-x11']")).to_have_count(1)
            page.locator("#game").select_option("linux-x11")
            page.locator("#label").fill("Native Linux")
            page.locator("#keys").fill("w,a")
            page.locator("#actions").fill("")
            page.locator("#buttons").fill("")
            page.locator("#create-profile button").click()
            expect(page.locator("#profile-title")).to_have_text("Native Linux")
            page.locator('nav [data-page="live"]').click()
            expect(page.locator("#native-status")).to_contain_text("Choose the exact")
            from cvplay.native_readiness import report
            page.route("**/api/v1/live/readiness/linux-x11",
                       lambda route:route.fulfill(status=200,json=report("ready")))
            page.locator("#live-native-check").click()
            expect(page.locator("#live-native-check-status")).to_contain_text("prerequisites passed")
            assert page.locator("#live-authorize").count()==0
            assert page.locator("#live-authorize-model").count()==0
            page.locator("#list-windows").click()
            expect(page.locator("#window option")).to_have_text("Test X11 window · 42")
            page.locator("#live-mode").select_option("explore")
            expect(page.locator("#live-remember-controls")).to_be_visible()
            assert page.locator("#live-mode option[value='learn']").is_disabled()
            page.locator("#live-remember-controls").check()
            captured=[]
            def intercept(route):
                captured.append(route.request.post_data_json)
                route.fulfill(status=400,json={"error":"Test request intercepted"})
            page.route("**/api/v1/live/start",intercept)
            page.locator("#live-start").click()
            expect(page.locator("#notice")).to_contain_text("Test request intercepted")
            assert captured[0]["window"]=={"xid":"42","pid":17,"process_start_ticks":"9007199254740993"}
            assert captured[0]["authorize"] is True
            assert captured[0]["remember_controls"] is True
        finally:
            browser.close()


@pytest.mark.skipif(os.environ.get("CVPLAY_BROWSER_TEST")!="1",reason="Explicit browser integration required")
def test_download_native_retest_summary_without_private_values(tmp_path,monkeypatch):
    import json
    from playwright.sync_api import sync_playwright,expect
    from cvplay import app_live

    monkeypatch.setattr(app_live.LiveDashboard,"native_backends",
                        lambda self:{"windows":False,"linux-x11":True})
    monkeypatch.setattr(app_live.LiveDashboard,"targets",lambda self,environment:[
        dict(xid="42",pid=17,process_start_ticks="9007199254740993",title="PRIVATE_window")
    ] if environment=="linux-x11" else [])
    replies=[
        dict(state="failed",error="PRIVATE_exception",error_detail="PRIVATE_path",failure=dict(
            error_code="model_request",stage="decision",model_error_kind="invalid_json",http_requests=2,
            context={"target_window":{"title":"PRIVATE_window"},"reasoning_config":{"effort":"off"}},
            model_telemetry=dict(
                http_attempts=dict(started=2,completed=2,recent=[
                    dict(kind="http",status=502,elapsed_ms=4,endpoint="PRIVATE_endpoint"),
                    dict(kind="success",status=200,elapsed_ms=12),
                ]),
                recent_completions=[dict(kind="invalid_json",attempts=2,elapsed_ms=16,
                                         raw="PRIVATE_model_reply")]),
            native_dispatch=dict(actions=1,attempted_events=3,accepted_events=3,game_delivery_verified=True),
            preview_jpeg="PRIVATE_pixels")),
        dict(state="failed",failure=dict(
            error_code="stale_or_cancelled",stage="dispatch",dispatch_refusal="capture_age",
            recording_complete=False,model_telemetry=dict(http_attempts=dict(started=0,completed=0,recent=[])))),
        dict(state="failed",failure=dict(
            error_code="stale_or_cancelled",stage="dispatch",dispatch_refusal="proposal_age",
            recording_complete=False,model_telemetry=dict(
                http_attempts=dict(recent=["PRIVATE_corrupt_attempt"]),recent_completions=[]))),
        dict(state="complete",result=dict(actions=3,stop="action budget",native_delivery_verified=True,
            exploration=dict(prior_supported_taps=2),
            control_observations=dict(persistence="committed",commit_eligible=True,matching_prior_sessions=1,
                                      profile_prior_sessions=2,prior_eligible_keys=["PRIVATE_key"],
                                      session_counts={"PRIVATE_key":[2,2]}))),
        dict(state="cancelled",cancel_requested=True,result=dict(
            actions=0,stop="PRIVATE_stop_reason",recording_complete=False)),
        dict(state="complete",result=dict(actions=0,stop="deadline")),
    ]
    submissions=[]
    job_ids=[f"{i+1:032x}" for i in range(len(replies))]
    with running(tmp_path) as server,sync_playwright() as pw:
        browser=pw.chromium.launch()
        try:
            page=browser.new_page(accept_downloads=True)
            errors=[];endpoint_requests=[]
            page.on("pageerror",lambda error:errors.append(str(error)))
            page.on("request",lambda req:endpoint_requests.append(req.url) if "8080" in req.url else None)
            page.goto(server.origin+"/#token="+server.token)
            expect(page.locator("#game option[value='linux-x11']")).to_have_count(1)
            page.locator("#game").select_option("linux-x11")
            page.locator("#label").fill("PRIVATE_profile")
            page.locator("#keys").fill("w,a")
            page.locator("#create-profile button").click()
            expect(page.locator("#profile-title")).to_have_text("PRIVATE_profile")
            page.locator("#endpoint").fill("http://127.0.0.1:8080/v1")
            page.locator("#model").fill("PRIVATE_model")
            page.locator("#model-form button[type=submit]").click()
            expect(page.locator("#notice")).to_contain_text("Model settings saved")
            page.locator('nav [data-page="live"]').click()
            expect(page.locator("#native-status")).to_contain_text("Choose the exact")
            page.locator("#list-windows").click()
            expect(page.locator("#window option")).to_have_count(1)
            export=page.locator("#live-download-retest")
            expect(export).to_be_hidden()
            show_running=True

            def intercept_start(route):
                nonlocal show_running
                show_running=True
                submissions.append(route.request.post_data_json)
                route.fulfill(json={"id":job_ids[len(submissions)-1]})

            def intercept_job(route):
                nonlocal show_running
                mode=submissions[-1]["mode"]
                row=dict(id=job_ids[len(submissions)-1],kind="native-"+mode,progress={},cancellable=True)
                if show_running:
                    show_running=False
                    row.update(state="running")
                else:
                    row.update(replies[len(submissions)-1])
                route.fulfill(json=row)

            page.route("**/api/v1/live/start",intercept_start)
            page.route(re.compile(r"/api/v1/jobs/[0-9a-f]{32}$"),intercept_job)

            def read_summary(state):
                expect(page.locator("#live-state")).to_have_text(state+" · session ended")
                with page.expect_download() as downloaded:
                    export.click()
                download=downloaded.value
                assert download.suggested_filename=="cv-play-native-retest.json"
                raw=download.path().read_text(encoding="utf-8")
                assert not any(token in raw for token in ("PRIVATE_","127.0.0.1","9007199254740993",*job_ids))
                data=json.loads(raw)
                assert data["native_qualified"] is data["game_delivery_verified"] is data["physical_restart_verified"] is False
                return data

            page.locator("#live-mode").select_option("model")
            page.locator("#live-model-intent").select_option("menu")
            page.locator("#live-start").click()
            model=read_summary("failed")
            assert model["backend"]=="linux-x11" and model["mode"]=="model"
            assert model["os_input"]["accepted_events"]==3
            assert model["model"]["error_kind"]=="invalid_json"
            assert model["model"]["attempts_started"]==2
            assert [attempt["status"] for attempt in model["model"]["recent_attempts"]]==[502,200]
            assert model["model"]["recent_completions"][0]["kind"]=="invalid_json"

            page.locator("#live-start").click()
            capture_stale=read_summary("failed")
            assert capture_stale["dispatch_refusal"]=="capture_age"
            assert capture_stale["model"]["recent_attempts"]==[]
            assert capture_stale["model"]["recent_completions"] is None

            page.locator("#live-start").click()
            proposal_stale=read_summary("failed")
            assert proposal_stale["dispatch_refusal"]=="proposal_age"
            assert proposal_stale["model"]["recent_attempts"] is None
            assert proposal_stale["model"]["recent_completions"]==[]

            page.locator("#live-mode").select_option("explore")
            page.locator("#live-remember-controls").check()
            page.locator("#live-start").click()
            explore=read_summary("complete")
            assert "model" not in explore and submissions[3]["remember_controls"] is True
            assert explore["control_memory"]["opt_in"] is True
            assert explore["control_memory"]["matching_prior_sessions"]==1
            assert explore["control_memory"]["observed_tap_keys"]==1
            assert explore["control_memory"]["prior_supported_taps"]==2
            assert explore["control_memory"]["persistence"]=="committed"

            page.locator("#live-start").click()
            cancelled=read_summary("cancelled")
            assert "remember_controls" not in submissions[4]
            assert cancelled["control_memory"]["opt_in"] is False
            assert cancelled["control_memory"]["persistence"] is None
            assert cancelled["recording_complete"] is False and cancelled["stop"] is None
            page.locator("#live-mode").select_option("preview")
            page.locator("#live-start").click()
            expect(page.locator("#live-state")).to_have_text("complete · session ended")
            expect(export).to_be_hidden()

            other=browser.new_page()
            other.on("pageerror",lambda error:errors.append(str(error)))
            other_job="e"*32

            def active_elsewhere(route):
                status=route.fetch().json()
                route.fulfill(json={**status,"active_job":other_job})

            other.route("**/api/v1/status",active_elsewhere)
            other.route("**/api/v1/jobs/"+other_job,lambda route:route.fulfill(json={
                "id":other_job,"kind":"native-model","state":"complete","result":{"actions":0,"stop":"deadline"}}))
            other.goto(server.origin+"/#token="+server.token)
            other.locator('nav [data-page="live"]').click()
            expect(other.locator("#live-state")).to_have_text("complete · session ended")
            expect(other.locator("#live-download-retest")).to_be_hidden()
            assert not endpoint_requests
            assert not errors,errors
        finally:
            browser.close()
