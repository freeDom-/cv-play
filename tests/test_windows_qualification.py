import runpy
from pathlib import Path


def test_ordered_native_delivery():
    check = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "qualify_windows.py"))["ordered_events"]
    a = ("key_down", "a")
    b = ("key_down", "s")
    c = ("key_up", "s")
    d = ("key_up", "a")
    assert check([a, b, c, d], [a, b, c, d])
    assert not check([a, b, d, c], [a, b, c, d])
    assert not check([a], [a, a])
    assert check([], [])


def test_exact_fixture_receipt_rejects_unexpected_events():
    check=runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts"/"qualify_windows.py"))["exact_events"]
    expected=[("key_down","a"),("key_up","a")]
    assert check(expected,expected)
    assert not check([expected[0],("key_down","b"),expected[1]],expected)
    assert not check(expected[::-1],expected)


def matrix_fixture():
    namespace=runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts"/"check_windows_matrix.py"))
    reports=[]
    for dpi in (96,120,144):
        for monitor in ("primary","secondary"):
            for scope in (False,True):
                checks=namespace["COMMON"] | (namespace["INPUT"] if scope else namespace["CAPTURE"])
                row=dict(schema=3,run_id=f"{len(reports):032x}",platform="win32",status="passed",
                         input_authorized=scope,fixture_delivery_verified=scope,window_dpi=dpi,
                         expected_dpi=dpi,expected_monitor=monitor,app_version="0.20.0",windows_build=26100,
                         monitor=dict(primary=monitor=="primary",contains_client=True),
                         checks=dict.fromkeys(checks,True))
                if scope:
                    row["dispatch"]={n:dict(completed=True,accepted_events=2,rejected_events=0)
                        for n in ("tap","hold","chord","click","scroll","drag","pointer_only_click","pointer_only_drag")}
                reports.append(row)
    return namespace["check_matrix"],reports


def test_native_matrix_requires_all_distinct_cells():
    check,reports=matrix_fixture()
    result=check(reports)
    assert result["passed"] and result["qualified_cells"]==12
    assert not result["native_game_delivery_verified"] and not result["model_endpoint_verified"]
    partial=check(reports[:-1])
    assert not partial["passed"] and partial["qualified_cells"]==11
    duplicate=check(reports+[reports[0]])
    assert not duplicate["passed"] and duplicate["rejected_reports"]==1


def test_native_matrix_rejects_mismatched_metadata_or_dispatch():
    check,reports=matrix_fixture()
    reports[0]["expected_dpi"]=120
    reports[1]["dispatch"]["tap"]["rejected_events"]=1
    reports[2]["checks"]["external_stop_latched"]=False
    reports[3]["app_version"]="0.19.0"
    result=check(reports)
    assert not result["passed"] and result["rejected_reports"]==3
    assert len(result["versions"])==2
