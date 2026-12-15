from copy import deepcopy

import pytest

from cvplay.native_readiness import report
from scripts.check_x11_reports import ACTIONS,COMMON,INPUT,CAPTURE,valid,summarize


def fixture_report(scope):
    row=dict(schema=1,run_id=("a" if scope else "b")*32,platform="linux",
        backend="linux-x11",app_version="0.24.0",build_revision="c"*40,
        input_authorized=scope,expected_managed=True,managed=True,
        fixture_delivery_verified=scope,native_game_delivery_verified=False,
        model_endpoint_verified=False,checks={k:True for k in COMMON|(INPUT if scope else CAPTURE)},
        readiness=report("ready"),status="passed",capture=dict(backend="x11-getimage-root-region",
        geometry=[40,50,360,290],capture_geometry=[120,110,280,230],capture_region=[.25,.25,.75,.75],
        frame_xid="123",quality={"suspect":False}))
    if scope:
        row["dispatch"]={k:dict(completed=True,game_delivery_verified=False,accepted_events=2,
                                 rejected_events=0,attempted_events=2) for k in ACTIONS}
    return row


def test_two_scopes_required_and_no_game_claim():
    capture,input_=fixture_report(False),fixture_report(True)
    assert valid(capture) and valid(input_)
    assert not summarize([capture])["passed"]
    result=summarize([capture,input_])
    assert result["passed"] and not result["same_desktop_verified"]
    assert not result["native_game_delivery_verified"] and not result["model_endpoint_verified"]
    assert not summarize([capture,input_,capture])["passed"]
    for field,value in (("app_version","0.25.0"),("build_revision","d"*40),("managed",False)):
        mixed=deepcopy(input_)
        mixed[field]=value
        if field=="managed":
            mixed["expected_managed"]=False
            mixed["capture"]["frame_xid"]=None
        assert valid(mixed)
        assert not summarize([capture,mixed])["passed"]


@pytest.mark.parametrize("key,value",[("status","failed"),("native_game_delivery_verified",True),
    ("model_endpoint_verified",True),("fixture_delivery_verified",False),("input_authorized",1),
    ("schema",True),("cleanup_failure",{}),("checks",{}),("dispatch",{})])
def test_bad_input_reports_refused(key,value):
    row=fixture_report(True)
    row[key]=value
    assert not valid(row)


def test_missing_receipt_and_bad_admission_refused():
    row=fixture_report(True)
    del row["checks"]["drag_receipt_point"]
    assert not valid(row)
    row=fixture_report(True)
    row["dispatch"]["tap"]["rejected_events"]=1
    assert not valid(row)
    row=fixture_report(False)
    row["dispatch"]={}
    assert not valid(row)


def test_capture_geometry_and_frame_are_required():
    row=fixture_report(False)
    row["capture"]["capture_geometry"][0]+=1
    assert not valid(row)
    row=fixture_report(False)
    row["capture"]["frame_xid"]=None
    assert not valid(row)


def geometry_report(scope):
    from cvplay.x11_geometry import evidence
    row=fixture_report(scope)
    row["schema"]=2
    row["checks"].update(root_containment=True,stable_root_geometry=True)
    capture=row["capture"]
    capture["root_geometry"]=[0,0,1920,1080]
    row["display_geometry"]=evidence(capture["root_geometry"],capture["geometry"],
                                      [(0,0,960,1080),(960,0,1920,1080)])
    return row


def test_geometry_aware_reports_preserve_legacy_without_mixing():
    capture,input_=geometry_report(False),geometry_report(True)
    assert valid(capture) and valid(input_)
    result=summarize([capture,input_])
    assert result["passed"] and not result["physical_monitors_verified"] and not result["dpi_verified"]
    assert result["groups"][0]["root_geometry"]==[0,0,1920,1080]
    assert not summarize([capture,fixture_report(True)])["passed"]
    from cvplay.x11_geometry import evidence
    input_["capture"]["root_geometry"]=[0,0,1600,900]
    input_["display_geometry"]=evidence(input_["capture"]["root_geometry"],
                                        input_["capture"]["geometry"],None)
    assert valid(input_) and not summarize([capture,input_])["passed"]


def test_logical_region_claims_are_checked():
    row=geometry_report(False)
    row["display_geometry"]["containing_regions"]=[]
    assert not valid(row)
    row=geometry_report(False)
    row["display_geometry"]["physical_monitors_verified"]=True
    assert not valid(row)
    row=geometry_report(False)
    row["capture"]["root_geometry"]=[0,0,100,100]
    assert not valid(row)


def test_logical_regions_distinguish_contained_straddling_and_unknown():
    from cvplay.x11_geometry import evidence
    root=(0,0,1920,1080)
    regions=[(0,0,960,1080),(960,0,1920,1080)]
    assert evidence(root,(1000,20,1320,260),regions)["containing_regions"]==[[960,0,1920,1080]]
    assert evidence(root,(800,20,1120,260),regions)["containing_regions"]==[]
    assert evidence(root,(800,20,1120,260),None)["logical_regions"] is None
    with pytest.raises(ValueError):
        evidence(root,(-1,20,319,260),regions)
