"""Operator-run OpenAI-compatible endpoint qualification using synthetic images only.

No native input, user screenshots, profile writes or provider response text.
"""
import argparse
import json
import os
import time

from PIL import Image, ImageDraw

from cvplay import __version__
from cvplay.actions import ActionCapabilities, ExtendedAction
from cvplay.core import Observation
from cvplay.live_diagnostics import failure
from cvplay.models import OpenAIModel, REASONING_EFFORTS, REASONING_BACKENDS, STRUCTURED_MODES

MAX_REQUESTS = 18
CAPS = ActionCapabilities((), ("click",), ("left",))


def fixture(menu=False):
    image = Image.new("RGB", (320,180), (24,48,80))
    ImageDraw.Draw(image).rectangle((64,64,255,115),fill=(240,216,32))
    if menu:
        # Use Pillow's built-in font enlarged without relying on system fonts.
        label=Image.new("RGB",(48,14),(240,216,32))
        ImageDraw.Draw(label).text((4,1),"START",fill=(0,0,0))
        image.paste(label.resize((96,28),Image.Resampling.NEAREST),(112,76))
    return Observation.from_image(image)


def target_click(decision):
    action=decision.action
    if not isinstance(action,ExtendedAction) or action.kind!="click" or action.button!="left":
        return False
    CAPS.authorize(action)
    x,y=action.point
    return 64<=x*319<=255 and 64<=y*179<=115


def qualify(model, *, authorize=False):
    if authorize is not True:
        raise ValueError("Explicit synthetic endpoint qualification authorization required")
    if (type(model) is not OpenAIModel or model.calls!=0 or not 1<=model.max_calls<=MAX_REQUESTS
            or not 0<=model.retries<=1 or not 0<model.timeout<=15 or not 0<model.deadline<=17):
        raise ValueError("Invalid bounded endpoint qualification model")
    report=dict(schema=1,app_version=__version__,synthetic_only=True,native_input=False,
                game_delivery_verified=False,reasoning_effort=model.reasoning_effort,
                reasoning_backend=model.reasoning_backend,structured_mode=model.structured_json_mode,
                checks={},stages={},passed=False)
    stage="discovery"
    start=time.monotonic()

    def probe(name, call):
        nonlocal stage
        stage=name
        began=time.monotonic()
        before=model.calls
        try:
            return call()
        finally:
            report["stages"][name]=dict(requests=model.calls-before,
                elapsed_ms=round((time.monotonic()-began)*1000,3))

    try:
        ids=probe("discovery",model.list_models)
        report["checks"]["selected_model_listed"]=model.model in ids
        report["discovered_count"]=len(ids)
        if report["checks"]["selected_model_listed"]:
            checked=probe("vision_and_keys",lambda:model.check(include_timings=True,include_action_probe=True))
            for key in ("listed","vision_probe_passed","action_probe_passed"):
                report["checks"][key]=checked.get(key) is True
            pointer=probe("pointer_only",lambda:model.decide_action(fixture(),CAPS,[],
                "Click inside the visible yellow rectangle once. Do not propose a skill."))
            report["checks"]["pointer_target"]=target_click(pointer)
            menu=probe("menu_start",lambda:model.decide_menu(fixture(menu=True),CAPS,[]))
            report["checks"]["menu_target"]=target_click(menu)
            blank=Observation.from_image(Image.new("RGB",(320,180),(24,48,80)))
            abstain=probe("menu_abstain",lambda:model.decide_menu(blank,CAPS,[]))
            report["checks"]["menu_abstained"]=abstain.action is None
            report["passed"]=all(report["checks"].values()) and len(report["checks"])==7
    except Exception as exc:
        # failure() never serializes the provider body, endpoint or credentials.
        report["failure"]=failure(exc,stage=stage)
    finally:
        report["physical_requests"]=model.calls
        report["structured_effective"]=model.structured_json_effective
        telemetry=model.telemetry()
        report["completion"]={k:telemetry[k] for k in ("completion_tokens","reasoning_tokens",
            "completions_with_usage","completions_with_reasoning_usage","structured_fallbacks","token_retries")}
        report["elapsed_seconds"]=round(time.monotonic()-start,3)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint",required=True)
    parser.add_argument("--model",required=True)
    parser.add_argument("--authorize",action="store_true")
    parser.add_argument("--reasoning-effort",choices=REASONING_EFFORTS,default="auto")
    parser.add_argument("--reasoning-backend",choices=REASONING_BACKENDS,default="auto")
    parser.add_argument("--structured-json-mode",choices=STRUCTURED_MODES,default="off")
    parser.add_argument("--timeout",type=int,choices=range(5,16),default=8)
    parser.add_argument("--max-tokens",type=int)
    args=parser.parse_args()
    if not args.authorize:
        parser.error("Explicit authorization required: sends synthetic images to the selected endpoint")
    key=os.environ.get("CV_PLAY_API_KEY","")
    if key and (key in args.endpoint or key in args.model):
        parser.error("Credentials must not be embedded in the endpoint or model")
    try:
        model=OpenAIModel(args.endpoint,args.model,key,timeout=args.timeout,deadline=args.timeout+2,
            retries=1 if args.structured_json_mode=="auto" else 0,max_calls=MAX_REQUESTS,
            reasoning_effort=args.reasoning_effort,reasoning_backend=args.reasoning_backend,
            structured_json_mode=args.structured_json_mode,max_tokens=args.max_tokens)
    except ValueError:
        parser.error("Invalid model configuration")
    result=qualify(model,authorize=True)
    print(json.dumps(result,indent=2))
    return 0 if result["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
