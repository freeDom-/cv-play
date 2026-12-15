"""Validate operator-supplied X11 fixture reports, not cryptographic attestations."""
import argparse
import json
from pathlib import Path
import re

COMMON={"server_prerequisites","operator_started","fixture_focused","own_process_window",
        "expected_management","nonblank_capture","fixture_pixels","client_geometry",
        "crop_geometry","external_stop_latched"}
ACTIONS={"tap","hold","chord","click","drag","scroll"}
POINTER={"click","drag","scroll"}
INPUT={"stable_client_geometry","keys_released","stopped_input_refused"} | ACTIONS | {
    name+"_os_admitted" for name in ACTIONS} | {
    name+suffix for name in POINTER for suffix in ("_cursor","_receipt_point")}
CAPTURE={"capture_only_input_refused"}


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
    if (type(report.get("schema")) is not int or report["schema"]!=1 or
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
            any(k in report for k in ("failure","cleanup_failure"))):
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
        key=(report["app_version"],report.get("build_revision"),report["managed"])
        groups.setdefault(key,set()).add("input" if report["input_authorized"] else "capture")
    rows=[dict(app_version=version,build_revision=revision,managed=managed,
               scopes=sorted(scopes),missing=sorted({"capture","input"}-scopes))
          for (version,revision,managed),scopes in sorted(groups.items(),key=lambda entry:str(entry[0]))]
    # This is report completeness only. Reports do not prove the same
    # machine, monitor or display configuration was used.
    return dict(schema=1,passed=not rejected and len(rows)==1 and not rows[0]["missing"],
                rejected_reports=rejected,valid_reports=len(ids),groups=rows,
                same_desktop_verified=False,native_game_delivery_verified=False,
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
