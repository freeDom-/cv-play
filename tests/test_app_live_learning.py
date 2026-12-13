from test_app_service import running,request
from test_app_training import call,wait


def test_learning_dashboard_authorization_persistence_and_holdout(tmp_path):
    with running(tmp_path) as server:
        profile=call(server,"POST","profiles",{"label":"Moving","game":"moving","capabilities":None})
        ident=profile["id"]
        body={"profile":ident,"mode":"learn","seconds":15,"window":None,"authorize":True,
              "catalog":[],"episodes":4,"actions":64,"authorize_learning":True}
        initial=call(server,"GET","profiles/"+ident+"/knowledge")
        assert initial["live_learning"]["trials"]==0 and initial["champion"] is None
        assert request(server,"POST","/api/v1/live/start",body|{"authorize_learning":False})[0]==400
        premature={"profile":ident,"mode":"evaluate","seconds":10,"window":None,"authorize":True,
                   "catalog":[],"episodes":1,"steps":16,"authorize_evaluation":True}
        assert request(server,"POST","/api/v1/live/start",premature)[0]==400
        job=call(server,"POST","live/start",body)
        row=wait(server,job["id"])
        assert row["state"]=="complete",row
        before=call(server,"GET","profiles/"+ident+"/knowledge")
        assert before["live_learning"]["trials"]>0 and before["champion"] is None
        assert before["live_learning_rules"] and all(r["authority"]=="offline-hypothesis" for r in before["live_learning_rules"])
        evaluate={"profile":ident,"mode":"evaluate","seconds":10,"window":None,"authorize":True,
                  "catalog":[],"episodes":2,"steps":16,"authorize_evaluation":True}
        assert request(server,"POST","/api/v1/live/start",evaluate|{"authorize_evaluation":False})[0]==400
        job=call(server,"POST","live/start",evaluate)
        row=wait(server,job["id"])
        assert row["state"]=="complete",row
        assert row["result"]["completed_pairs"]==2
        after=call(server,"GET","profiles/"+ident+"/knowledge")
        assert after["live_learning"]==before["live_learning"] and after["champion"] is None
        assert after["live_learning_rules"]==before["live_learning_rules"]
        native=call(server,"POST","profiles",{"label":"Native","game":"windows",
            "capabilities":{"keys":[],"extended":["click"],"buttons":["left"]}})
        assert request(server,"POST","/api/v1/live/start",body|{"profile":native["id"]})[0]==400


def test_mixed_variant_dashboard_isolated_and_explicit(tmp_path):
    with running(tmp_path) as server:
        profile=call(server,"POST","profiles",{"label":"Mixed","game":"anchors","capabilities":None})
        ident=profile["id"]
        body={"profile":ident,"mode":"learn","seconds":15,"window":None,"authorize":True,
              "catalog":[],"episodes":2,"actions":16,"authorize_learning":True,"learning_variant":"mixed-v2"}
        assert request(server,"POST","/api/v1/live/start",body|{"learning_variant":"invalid"})[0]==400
        preview={"profile":ident,"mode":"preview","seconds":1,"window":None,"authorize":True,"catalog":[],"learning_variant":"mixed-v2"}
        assert request(server,"POST","/api/v1/live/start",preview)[0]==400
        row=wait(server,call(server,"POST","live/start",body)["id"])
        assert row["state"]=="complete",row
        assert row["result"]["learning_variant"]=="mixed-v2"
        before=call(server,"GET","profiles/"+ident+"/knowledge")
        assert before["live_learning"]["trials"]==0 and before["mixed_live_learning"]["trials"]>0
        evaluation={"profile":ident,"mode":"evaluate","seconds":10,"window":None,"authorize":True,
                    "catalog":[],"episodes":1,"steps":8,"authorize_evaluation":True}
        assert request(server,"POST","/api/v1/live/start",evaluation)[0]==400
        row=wait(server,call(server,"POST","live/start",evaluation|{"learning_variant":"mixed-v2"})["id"])
        assert row["state"]=="complete",row
        assert row["result"]["learning_variant"]=="mixed-v2"
        after=call(server,"GET","profiles/"+ident+"/knowledge")
        assert after["mixed_live_learning"]==before["mixed_live_learning"]
        assert after["mixed_live_learning_rules"]==before["mixed_live_learning_rules"]
        assert after["champion"] is None
        native=call(server,"POST","profiles",{"label":"Native mixed refusal","game":"windows",
            "capabilities":{"keys":["a"],"extended":["hold","click"],"buttons":["left"]}})
        assert request(server,"POST","/api/v1/live/start",body|{"profile":native["id"]})[0]==400
        assert request(server,"POST","/api/v1/live/start",evaluation|{"profile":native["id"],"learning_variant":"mixed-v2"})[0]==400
