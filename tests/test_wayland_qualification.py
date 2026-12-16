from unittest.mock import Mock

import pytest

from cvplay.wayland_qualification import qualify


def row(*,selected=False,**changes):
    report=dict(schema=1,status="negotiated" if selected else "refused",
                code="metadata_only" if selected else "denied",
                stream=dict(source_type="window",logical_size=[320,240],serial_present=True) if selected else None,
                session_active=False,cleanup_confirmed=True,capture_tested=False,
                input_authorized=False,target_verified=False,backend_registered=False,portal_version=6)
    return report|changes


def exercise(answers=("DENY","WINDOW"),results=None,advertised=True,authorize=True):
    probe=Mock(return_value={"advertised":{"window_capture":advertised}})
    handshake=Mock(side_effect=[row(),row(selected=True)] if results is None else results)
    confirm=Mock(side_effect=answers)
    result=qualify(authorize=authorize,seconds=12,probe=probe,handshake=handshake,confirm=confirm)
    return result,probe,handshake,confirm


def test_separate_interactive_sessions():
    result,probe,handshake,confirm=exercise()
    assert result==dict(schema=1,status="qualified",code="metadata_only",
                        window_advertised=True,denial_confirmed=True,window_metadata_confirmed=True,
                        operator_interaction_required=True,capture_tested=False,input_authorized=False,
                        target_verified=False,backend_registered=False)
    assert handshake.call_count==confirm.call_count==2
    assert all(c.kwargs==dict(authorize=True,seconds=12) for c in handshake.call_args_list)


@pytest.mark.parametrize("authorized,advertised,answers,count,code",[
    (False,True,(),0,"authorization"),(True,False,(),0,"window_capture_unavailable"),
    (True,True,("no",),0,"operator_cancelled"),(True,True,("DENY","no"),1,"operator_cancelled")])
def test_preconditions(authorized,advertised,answers,count,code):
    result,probe,handshake,_=exercise(answers,advertised=advertised,authorize=authorized)
    assert result["status"]=="refused" and result["code"]==code
    assert handshake.call_count==count
    if not authorized:
        probe.assert_not_called()


@pytest.mark.parametrize("denied",[
    row(code="timeout"),row(code="portal_failure"),row(cleanup_confirmed=False),
    row(session_active=None),row(selected=True),row(input_authorized=True),row(schema=2),
    row(schema=True),row(portal_version=None),row(portal_version=2)])
def test_bad_denial_does_not_open_second_session(denied):
    result,_,handshake,_=exercise(results=[denied])
    assert result["code"]=="denial_not_confirmed" and not result["denial_confirmed"]
    assert handshake.call_count==1


@pytest.mark.parametrize("selected",[
    row(selected=True,cleanup_confirmed=False),row(selected=True,session_active=True),
    row(selected=True,capture_tested=True),row(selected=True,portal_version=2),
    row(selected=True,stream={"source_type":"monitor","logical_size":[320,240],"serial_present":True}),
    row(selected=True,stream={"source_type":"window","logical_size":[320,240],"serial_present":False}),
    row(selected=True,stream={"source_type":"window","logical_size":[True,240],"serial_present":True}),
    row(selected=True,stream={"source_type":"window","logical_size":[320,240],"serial_present":True,"node":123}),
])
def test_invalid_metadata_never_qualifies(selected):
    result,_,_,_=exercise(results=[row(),selected])
    assert result["status"]=="refused" and result["code"]=="window_metadata_not_confirmed"
    assert result["denial_confirmed"] and not result["window_metadata_confirmed"]


def test_no_raw_portal_details_in_report():
    result,_,_,_=exercise(results=[row(raw="secret"),row(selected=True,node=123,raw="secret")])
    assert result["status"]=="qualified"
    assert "secret" not in repr(result) and "123" not in repr(result)


def test_interrupted_prompt():
    result,_,handshake,_=exercise(answers=[EOFError()])
    assert result["code"]=="operator_cancelled"
    handshake.assert_not_called()
