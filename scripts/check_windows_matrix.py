"""Check a bounded collection of supervised native Windows fixture reports.

Reports are operator-supplied evidence, not cryptographic attestations.
No game input, model requests, or native execution occurs in this checker.
"""
import argparse
import json
from pathlib import Path
import re

COMMON = {"own_process_window","nonblank_capture","client_geometry","fixture_pixels",
          "monitor_containment","requested_dpi","requested_monitor",
          "keyboard_only_client_geometry","keyboard_only_nonblank","external_stop_latched"}
CAPTURE = {"capture_only_input_refused","uniform_preview_flagged"}
INPUT = {"move","drag_end","keys_released","fixture_geometry_changed","geometry_change_refused",
         "pointer_only_click","pointer_only_click_cursor","pointer_only_drag","pointer_only_drag_cursor",
         "stopped_input_refused"} | {n for a in ("tap","hold","chord","click","scroll","drag")
                                    for n in (a,a+"_os_admitted")}


def check_matrix(reports):
    if not 1<=len(reports)<=48:
        raise ValueError("Expected 1 to 48 reports")
    required={(dpi, monitor, scope) for dpi in (96,120,144)
              for monitor in ("primary","secondary") for scope in ("capture","input")}
    valid=set()
    ids=set()
    versions=set()
    builds=set()
    rejected=0
    for report in reports:
        if type(report) is not dict:
            rejected+=1
            continue
        run_id=report.get("run_id")
        if type(run_id) is not str or not re.fullmatch(r"[a-f0-9]{32}",run_id) or run_id in ids:
            rejected+=1
            continue
        ids.add(run_id)
        scope=report.get("input_authorized")
        monitor=report.get("monitor")
        checks=report.get("checks")
        dpi=report.get("window_dpi")
        version=report.get("app_version")
        build=report.get("windows_build")
        if (report.get("schema")!=3 or report.get("platform")!="win32" or report.get("status")!="passed"
                or type(scope) is not bool or report.get("fixture_delivery_verified") is not scope
                or type(monitor) is not dict or type(monitor.get("primary")) is not bool
                or monitor.get("contains_client") is not True or type(dpi) is not int
                or dpi not in (96,120,144) or type(checks) is not dict
                or any(v is not True for v in checks.values()) or type(version) is not str
                or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+",version) or type(build) is not int or build<=0
                or any(k in report for k in ("failure","cleanup_failure","dpi_cleanup_failed"))):
            rejected+=1
            continue
        monitor_name="primary" if monitor["primary"] else "secondary"
        expected=COMMON | (INPUT if scope else CAPTURE)
        if (not expected<=checks.keys() or report.get("expected_dpi")!=dpi
                or report.get("expected_monitor")!=monitor_name):
            rejected+=1
            continue
        if scope:
            dispatch=report.get("dispatch")
            names=("tap","hold","chord","click","scroll","drag","pointer_only_click","pointer_only_drag")
            if type(dispatch) is not dict or set(dispatch)!=set(names):
                rejected+=1
                continue
            if any(type(dispatch[n]) is not dict or dispatch[n].get("completed") is not True
                   or type(dispatch[n].get("accepted_events")) is not int
                   or dispatch[n]["accepted_events"]<=0 or dispatch[n].get("rejected_events")!=0
                   or (n.startswith("pointer_only") and dispatch[n]["accepted_events"]!=2) for n in names):
                rejected+=1
                continue
        elif "dispatch" in report:
            rejected+=1
            continue
        versions.add(version)
        builds.add(build)
        valid.add((dpi,monitor_name,"input" if scope else "capture"))
    missing=required-valid
    def rows(cells):
        return [dict(dpi=d,monitor=m,scope=s) for d,m,s in sorted(cells)]
    return dict(schema=1,passed=not missing and not rejected and len(versions)==len(builds)==1,
                qualified_cells=len(valid),required_cells=len(required),rejected_reports=rejected,
                missing=rows(missing),valid=rows(valid),versions=sorted(versions),windows_builds=sorted(builds),
                native_game_delivery_verified=False,model_endpoint_verified=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports",nargs="+",type=Path)
    args=parser.parse_args()
    if not 1<=len(args.reports)<=48:
        parser.error("Expected 1 to 48 reports")
    reports=[]
    for path in args.reports:
        with path.open("rb") as handle:
            raw=handle.read(256*1024+1)
        if len(raw)>256*1024:
            parser.error("Report exceeds size limit")
        try:
            reports.append(json.loads(raw))
        except (ValueError,UnicodeError):
            reports.append(None)
    result=check_matrix(reports)
    print(json.dumps(result,indent=2))
    return 0 if result["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
