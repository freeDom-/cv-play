"""Validate operator-supplied X11 fixture reports, not cryptographic attestations."""
import argparse
import json
from pathlib import Path
import re

from cvplay.x11_geometry import valid_evidence

COMMON={"server_prerequisites","operator_started","fixture_focused","own_process_window",
        "expected_management","nonblank_capture","fixture_pixels","client_geometry",
        "crop_geometry","external_stop_latched"}
ACTIONS={"tap","hold","chord","click","drag","scroll"}
POINTER={"click","drag","scroll"}
INPUT={"stable_client_geometry","keys_released","stopped_input_refused"} | ACTIONS | {
    name+"_os_admitted" for name in ACTIONS} | {
    name+suffix for name in POINTER for suffix in ("_cursor","_receipt_point")}
CAPTURE={"capture_only_input_refused"}


def valid_capture(capture,managed):
    if (type(capture) is not dict or capture.get("backend")!="x11-getimage-root-region" or
            type(capture.get("quality")) is not dict or capture["quality"].get("suspect") is not False):
        return False
    geometry=capture.get("geometry")
    cropped=capture.get("capture_geometry")
    region=capture.get("capture_region")
    if (type(geometry) not in (list,tuple) or len(geometry)!=4 or
            any(type(n) is not int or not 0<=n<=2**31-1 for n in geometry) or
            type(cropped) not in (list,tuple) or len(cropped)!=4 or
            any(type(n) is not int for n in cropped) or
            type(region) not in (list,tuple) or list(region)!=[.25,.25,.75,.75]):
        return False
    x,y,r,b=geometry
    frame=capture.get("frame_xid")
    return (r-x==320 and b-y==240 and tuple(cropped)==(x+80,y+60,x+240,y+180) and
            ((type(frame) is str and re.fullmatch(r"[1-9][0-9]{0,9}",frame) is not None
              and int(frame)<=2**32-1) if managed else frame is None))


def valid(report):
    if type(report) is not dict:
        return False
    run=report.get("run_id")
    version=report.get("app_version")
    revision=report.get("build_revision")
    scope=report.get("input_authorized")
    managed=report.get("managed")
    checks=report.get("checks")
    readiness=report.get("readiness")
    if (type(report.get("schema")) is not int or report["schema"] not in (1,2) or
            report.get("platform")!="linux" or report.get("backend")!="linux-x11" or
            report.get("status")!="passed" or type(run) is not str or
            re.fullmatch(r"[a-f0-9]{32}",run) is None or
            type(version) is not str or re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+",version) is None or
            (revision is not None and (type(revision) is not str or
                                      re.fullmatch(r"[a-f0-9]{7,64}",revision) is None)) or
            type(scope) is not bool or type(managed) is not bool or
            type(report.get("expected_managed")) is not bool or
            (report["expected_managed"] and not managed) or
            report.get("fixture_delivery_verified") is not scope or
            report.get("native_game_delivery_verified") is not False or
            report.get("model_endpoint_verified") is not False or
            type(checks) is not dict or any(v is not True for v in checks.values()) or
            not (COMMON | (INPUT if scope else CAPTURE))<=checks.keys() or
            type(readiness) is not dict or readiness.get("ready") is not True or
            readiness.get("code")!="ready" or readiness.get("backend")!="linux-x11" or
            any(readiness.get(k) is not False for k in ("capture_tested","input_tested",
                                                        "target_verified","input_authorized")) or
            not valid_capture(report.get("capture"),managed) or
            any(k in report for k in ("failure","cleanup_failure"))):
        return False
    if report["schema"]==2:
        capture=report["capture"]
        if (checks.get("root_containment") is not True or checks.get("stable_root_geometry") is not True or
                not valid_evidence(report.get("display_geometry"),capture.get("root_geometry"),capture["geometry"])):
            return False
    elif "display_geometry" in report:
        return False
    if not scope:
        return "dispatch" not in report and not INPUT.intersection(checks)
    dispatch=report.get("dispatch")
    return (type(dispatch) is dict and set(dispatch)==ACTIONS and
            not CAPTURE.intersection(checks) and
            all(type(row) is dict and row.get("completed") is True and
                row.get("game_delivery_verified") is False and
                type(row.get("accepted_events")) is int and row["accepted_events"]>0 and
                type(row.get("rejected_events")) is int and row["rejected_events"]==0 and
                type(row.get("attempted_events")) is int and
                row["attempted_events"]==row["accepted_events"]
                for row in dispatch.values()))


def summarize(reports):
    if not 1<=len(reports)<=48:
        raise ValueError("Expected 1 to 48 reports")
    ids=set()
    groups={}
    rejected=0
    for report in reports:
        if not valid(report) or report["run_id"] in ids:
            rejected+=1
            continue
        ids.add(report["run_id"])
        geometry=report.get("display_geometry")
        # Legacy reports stay readable but cannot complete a geometry-aware pair.
        layout=None if geometry is None else (tuple(geometry["root"]),
            None if geometry["logical_regions"] is None else tuple(tuple(r) for r in geometry["logical_regions"]))
        key=(report["app_version"],report.get("build_revision"),report["managed"],layout)
        groups.setdefault(key,set()).add("input" if report["input_authorized"] else "capture")
    rows=[dict(app_version=version,build_revision=revision,managed=managed,
               root_geometry=list(layout[0]) if layout is not None else None,
               logical_regions=[list(r) for r in layout[1]] if layout is not None and layout[1] is not None else None,
               scopes=sorted(scopes),missing=sorted({"capture","input"}-scopes))
          for (version,revision,managed,layout),scopes in sorted(groups.items(),key=lambda entry:str(entry[0]))]
    # This is report completeness only. Reports do not prove the same
    # machine, monitor or display configuration was used.
    return dict(schema=1,passed=not rejected and len(rows)==1 and not rows[0]["missing"],
                rejected_reports=rejected,valid_reports=len(ids),groups=rows,
                same_desktop_verified=False,physical_monitors_verified=False,dpi_verified=False,native_game_delivery_verified=False,
                model_endpoint_verified=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports",type=Path,nargs="+")
    args=parser.parse_args()
    if not 1<=len(args.reports)<=48:
        parser.error("Expected 1 to 48 reports")
    reports=[]
    for path in args.reports:
        try:
            with path.open("rb") as handle:
                raw=handle.read(256*1024+1)
            reports.append(json.loads(raw) if len(raw)<=256*1024 else None)
        except (OSError,ValueError,UnicodeError,RecursionError):
            reports.append(None)
    result=summarize(reports)
    print(json.dumps(result,indent=2))
    return 0 if result["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
