import pytest
from PIL import Image,ImageDraw
from cvplay.actions import ActionCapabilities
from cvplay.core import Action,Observation
from cvplay.mixed_live_context import CausalContext,validate_context


def frame(color,location=None):
    im=Image.new("RGB",(320,240),color)
    if location:
        x,y=location
        ImageDraw.Draw(im).rectangle((x,y,x+39,y+39),fill=(240,216,32))
    return Observation.from_image(im)


def test_context_distinguishes_uniform_backgrounds_and_is_canonical():
    context=CausalContext()
    a=context.describe(frame((48,64,96)))
    b=context.describe(frame((64,96,48)))
    assert a!=b
    assert validate_context(a)["regions"]==[]
    with pytest.raises(ValueError):
        validate_context(a+" ")


def test_context_history_is_session_local_and_nonpositive_does_not_advance():
    caps=ActionCapabilities(("a",))
    ctx=CausalContext()
    obs=frame((48,64,96))
    initial=ctx.describe(obs)
    ctx.advance(Action("a"),-1,caps)
    assert ctx.describe(obs)==initial
    ctx.advance(Action("a"),1,caps)
    assert validate_context(ctx.describe(obs))["previous_positive"]=="tap"
    assert CausalContext().describe(obs)==initial
    with pytest.raises(ValueError):
        ctx.advance(Action("b"),1,caps)
    with pytest.raises(ValueError):
        ctx.advance(Action("a"),float("nan"),caps)


def test_context_is_not_an_absolute_pointer_coordinate():
    ctx=CausalContext()
    a=ctx.describe(frame((48,64,96),(20,30)))
    b=ctx.describe(frame((48,64,96),(200,140)))
    assert a==b
