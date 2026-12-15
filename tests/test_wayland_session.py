import asyncio
import json

import pytest

from cvplay.wayland_session import negotiate


class FakePortal:
    sender=":1.42"

    def __init__(self, *, alter=None, block=None, cleanup_failure=False):
        self.revoked=asyncio.Event()
        self.calls=[]
        self.session=None
        self.alter=alter
        self.block=block
        self.cleanup_failure=cleanup_failure
        self.entered=asyncio.Event()

    async def arm_session(self,path):
        self.session=path
        self.calls.append(("arm",path))

    async def request(self,method,args,expected):
        self.calls.append((method,args,expected))
        if self.block==method:
            self.entered.set()
            await asyncio.Event().wait()
        results={"session_handle":self.session} if method=="CreateSession" else {}
        if method=="Start":
            results={"streams":[(7,{"source_type":2,"size":(640,480),"pipewire-serial":123})]}
        reply=(expected,expected,0,results)
        return self.alter(self,method,reply) if self.alter else reply

    async def close_request(self,path):
        self.calls.append(("close_request",path))

    async def close_session(self,path):
        self.calls.append(("close_session",path))
        if self.cleanup_failure:
            raise OSError("private transport detail")

    async def disconnect(self):
        self.calls.append(("disconnect",))


def run(**kwargs):
    async def scenario():
        portal=FakePortal(**kwargs.pop("fake",{}))
        row=await negotiate(portal,**kwargs)
        return portal,row
    return asyncio.run(scenario())


def test_no_implicit_authority_or_unsupported_version():
    for opts in (dict(authorize=False,version=6),dict(authorize=1,version=6),
                 dict(authorize=True,version=2),dict(authorize=True,version=True)):
        portal,row=run(**opts)
        assert not portal.calls
        assert row["status"]=="refused" and not row["input_authorized"]


def test_single_window_handshake_is_not_capture_and_always_closes():
    portal,row=run(authorize=True,version=6)
    assert row["status"]=="negotiated" and row["cleanup_confirmed"]
    assert row["stream"]==dict(source_type="window",logical_size=[640,480],serial_present=True)
    for name in ("session_active","capture_tested","input_authorized","target_verified","backend_registered"):
        assert row[name] is False
    assert [c[0] for c in portal.calls]==[
        "arm","CreateSession","SelectSources","Start","close_session","disconnect"]
    _,create,path=portal.calls[1]
    _,select,path2=portal.calls[2]
    _,start,path3=portal.calls[3]
    assert len({path,path2,path3})==3
    assert portal.session.endswith("/"+create[0]["session_handle_token"])
    assert select[0]==portal.session and start[:2]==(portal.session,"")
    assert select[1]==dict(types=2,multiple=False,persist_mode=0,
                           handle_token=path2.rsplit("/",1)[1])
    assert portal.calls[-2]==("close_session",portal.session)
    assert portal.session not in json.dumps(row)


def test_version_three_omits_newer_options():
    portal,row=run(authorize=True,version=3)
    assert row["status"]=="negotiated"
    assert "persist_mode" not in portal.calls[2][1][1]


@pytest.mark.parametrize("kind,code",[
    ("wrong_reply","request_correlation"),("wrong_signal","request_correlation"),
    ("wrong_session","session_correlation"),("denied","denied"),
    ("failed","portal_failure"),("monitor","source_type"),
    ("missing_type","source_type"),("multiple","stream_count"),
    ("empty","stream_count"),("invalid_size","stream_metadata"),
    ("missing_serial","stream_identity"),("bool_serial","stream_identity"),
    ("restore","unexpected_grant"),("devices","unexpected_grant"),
    ("revoked","revoked"),
])
def test_bad_response_refused_and_cleaned(kind,code):
    def alter(portal,method,reply):
        path,signal,status,results=reply
        if kind=="wrong_session" and method=="CreateSession":
            return path,signal,status,{"session_handle":"/foreign"}
        if method!="Start":
            return reply
        if kind=="wrong_reply":
            path="/foreign"
        elif kind=="wrong_signal":
            signal="/foreign"
        elif kind=="denied":
            status=1
        elif kind=="failed":
            status=2
        elif kind=="monitor":
            results["streams"][0][1]["source_type"]=1
        elif kind=="missing_type":
            del results["streams"][0][1]["source_type"]
        elif kind=="multiple":
            results["streams"]*=2
        elif kind=="empty":
            results["streams"]=[]
        elif kind=="invalid_size":
            results["streams"][0][1]["size"]=(0,480)
        elif kind=="missing_serial":
            del results["streams"][0][1]["pipewire-serial"]
        elif kind=="bool_serial":
            results["streams"][0][1]["pipewire-serial"]=True
        elif kind=="restore":
            results["restore_token"]="private"
        elif kind=="devices":
            results["devices"]=3
        elif kind=="revoked":
            portal.revoked.set()
        return path,signal,status,results
    portal,row=run(authorize=True,version=6,fake={"alter":alter})
    assert row["code"]==code and row["status"]=="refused"
    assert row["stream"] is None and row["cleanup_confirmed"]
    assert portal.calls[-2:]==[("close_session",portal.session),("disconnect",)]
    assert all(c[1]!="/foreign" for c in portal.calls if c[0].startswith("close"))
    assert "private" not in json.dumps(row)
    if kind in ("wrong_reply","wrong_signal","revoked"):
        assert portal.calls[-3][0]=="close_request"


@pytest.mark.parametrize("reason",["cancelled","revoked","task_cancelled"])
def test_pending_request_interruption(reason):
    async def scenario():
        portal=FakePortal(block="Start")
        stop=asyncio.Event()
        task=asyncio.create_task(negotiate(portal,authorize=True,version=6,stop=stop))
        await asyncio.wait_for(portal.entered.wait(),timeout=1)
        if reason=="cancelled":
            stop.set()
        elif reason=="revoked":
            portal.revoked.set()
        else:
            task.cancel()
        if reason=="task_cancelled":
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            row=await asyncio.wait_for(task,timeout=1)
            assert row["code"]==reason and row["cleanup_confirmed"]
        assert [c[0] for c in portal.calls[-3:]]==[
            "close_request","close_session","disconnect"]
    asyncio.run(scenario())


def test_deadline_and_cleanup_failure():
    portal,row=run(authorize=True,version=6,seconds=.05,fake={"block":"Start"})
    assert row["code"]=="timeout" and row["cleanup_confirmed"]
    assert portal.calls[-3][0]=="close_request"
    portal,row=run(authorize=True,version=6,fake={"cleanup_failure":True})
    assert row["code"]=="cleanup_failure" and row["status"]=="refused"
    assert not row["cleanup_confirmed"] and row["session_active"] is None
    assert row["stream"] is None
    assert portal.calls[-1]==("disconnect",)
    assert "private" not in json.dumps(row)
