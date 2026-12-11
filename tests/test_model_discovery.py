import json
import pytest
from cvplay.models import OpenAIModel, ModelRequestError
from test_app_service import running, request
from test_app_training import call


def test_model_list_metadata_only(monkeypatch):
    model=OpenAIModel("http://127.0.0.1:8080/v1","discovery","secret",max_calls=1)
    def respond(req):
        assert req.get_method()=="GET" and req.data is None
        assert req.full_url=="http://127.0.0.1:8080/v1/models"
        assert req.get_header("Authorization")=="Bearer secret"
        return json.dumps({"data":[{"id":"b"},{"id":"a"},{"id":"b"},{"id":"secret"},
                                   {"id":"bad\nname"},{"id":7}]}).encode()
    monkeypatch.setattr(model,"_request",respond)
    assert model.list_models()==["a","b"]
    monkeypatch.setattr(model,"_request",lambda req:b'{"data":false}')
    with pytest.raises(ModelRequestError,match="Invalid model listing"):
        model.list_models()


def test_dashboard_discovery_requires_explicit_authorization(tmp_path,monkeypatch):
    monkeypatch.setenv("CV_PLAY_API_KEY","test-key")
    calls=[]
    def listing(model):
        calls.append(model.url)
        assert model.max_calls==1 and model.retries==0
        return ["one","two"]
    monkeypatch.setattr(OpenAIModel,"list_models",listing)
    with running(tmp_path) as server:
        profile=call(server,"POST","profiles",{"label":"Demo","game":"stages","capabilities":None})
        path="profiles/"+profile["id"]+"/models"
        body={"endpoint":"http://127.0.0.1:8080/v1","authorize":True}
        assert request(server,"POST","/api/v1/"+path,body|{"authorize":False})[0]==400
        assert request(server,"POST","/api/v1/"+path,body|{"endpoint":"http://example.test/v1"})[0]==400
        assert not calls
        assert call(server,"POST",path,body)=={"models":["one","two"]}
        assert calls==["http://127.0.0.1:8080/v1/chat/completions"]
        assert call(server,"GET","profiles/"+profile["id"])["model"] is None
