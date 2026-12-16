"""Interactive metadata-only Wayland portal qualification; no capture or input.

The operator controls the real portal dialog. Do not automate its approval
or treat this report as independent proof of compositor/window identity.
"""
import argparse
import json
import sys

from .wayland_consent import run as consent
from .wayland_readiness import check as readiness


def _safe(row):
    return (type(row) is dict and type(row.get("schema")) is int and row["schema"]==1
            and all(row.get(key) is False for key in
                    ("capture_tested","input_authorized","target_verified","backend_registered")))


def _closed(row):
    return _safe(row) and row.get("cleanup_confirmed") is True and row.get("session_active") is False


def _denial(row):
    return (_closed(row) and row.get("status")=="refused" and row.get("code")=="denied"
            and row.get("stream") is None
            and type(row.get("portal_version")) is int and 3<=row["portal_version"]<=2**32-1)


def _window(row):
    if not (_closed(row) and row.get("status")=="negotiated" and row.get("code")=="metadata_only"):
        return False
    version=row.get("portal_version")
    stream=row.get("stream")
    if type(version) is not int or not 3<=version<=2**32-1 or type(stream) is not dict:
        return False
    if set(stream)!={"source_type","logical_size","serial_present"} or stream["source_type"]!="window":
        return False
    size=stream["logical_size"]
    if size is not None and (type(size) is not list or len(size)!=2 or
            not all(type(n) is int and 0<n<=2**31-1 for n in size)):
        return False
    return type(stream["serial_present"]) is bool and (version<6 or stream["serial_present"])


def qualify(*,authorize=False,seconds=30,probe=readiness,handshake=consent,confirm=input):
    """Run two separate operator-directed sessions; stop on first failure."""
    report=dict(schema=1,status="refused",code="authorization",
                window_advertised=False,denial_confirmed=False,window_metadata_confirmed=False,
                operator_interaction_required=True,capture_tested=False,input_authorized=False,
                target_verified=False,backend_registered=False)
    if authorize is not True:
        return report
    if type(seconds) is not int or not 1<=seconds<=60:
        raise ValueError("Invalid qualification budget")
    try:
        # Capability query may activate the real portal; never open capture.
        capabilities=probe()
        if (type(capabilities) is not dict or
                type(capabilities.get("advertised")) is not dict or
                capabilities["advertised"].get("window_capture") is not True):
            report["code"]="window_capture_unavailable"
            return report
        report["window_advertised"]=True
        if confirm("First dialog: DENY or Cancel window sharing. Type DENY to begin: ")!="DENY":
            report["code"]="operator_cancelled"
            return report
        denied=handshake(authorize=True,seconds=seconds)
        if not _denial(denied):
            report["code"]="denial_not_confirmed"
            return report
        report["denial_confirmed"]=True
        if confirm("Second dialog: select ONLY a disposable test window. Type WINDOW to begin: ")!="WINDOW":
            report["code"]="operator_cancelled"
            return report
        selected=handshake(authorize=True,seconds=seconds)
        if not _window(selected):
            report["code"]="window_metadata_not_confirmed"
            return report
        report.update(status="qualified",code="metadata_only",window_metadata_confirmed=True)
        return report
    except (KeyboardInterrupt,EOFError):
        report["code"]="operator_cancelled"
        return report
    except Exception:
        report["code"]="qualification_failure"
        return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorize",action="store_true",required=True)
    parser.add_argument("--seconds",type=int,choices=range(1,61),default=30,metavar="1..60")
    args=parser.parse_args()
    # Do not accept piped approval or noninteractive CI as consent evidence.
    if not sys.stdin.isatty():
        parser.error("An interactive terminal and real portal dialog are required")

    def confirm(prompt):
        print(prompt,file=sys.stderr,flush=True)
        return input()

    report=qualify(authorize=args.authorize,seconds=args.seconds,confirm=confirm)
    print(json.dumps(report,indent=2))
    return 0 if report["status"]=="qualified" else 1


if __name__=="__main__":
    raise SystemExit(main())
