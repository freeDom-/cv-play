"""Profile-scoped non-secret endpoint settings; explicit options take precedence."""
import os
import re

from .models import OpenAIModel

# Old profiles remain valid without rewriting their database. New keys are
# optional, but unknown fields (including arbitrary payload overrides) are not.
MODEL_OPTION_DEFAULTS = dict(structured_json_mode=None, reasoning_effort="auto",
                             reasoning_backend="auto", max_tokens=None,
                             max_retry_tokens=None, adaptive_tokens=True)
BASE_FIELDS = {"endpoint","model","key_env","timeout","deadline","retries","structured_json"}
MODEL_OPTIONS = ("timeout","deadline","retries","structured_json",*MODEL_OPTION_DEFAULTS)


def _overrides(config, args):
    config = dict(config)
    legacy = getattr(args,"structured_json",None)
    mode = getattr(args,"structured_json_mode",None)
    if legacy is not None and mode is not None:
        raise ValueError("Use either --structured-json/--no-structured-json or --structured-json-mode")
    for key in MODEL_OPTIONS:
        value = getattr(args,key,None)
        if value is not None:
            config[key] = value
    if legacy is not None:
        config["structured_json_mode"] = None
    elif mode is not None:
        config["structured_json"] = mode != "off"
    return config


def register_model(profile, args):
    config = dict(endpoint=args.endpoint, model=args.model, key_env=args.key_env,
                  timeout=120, deadline=300, retries=2, structured_json=False, **MODEL_OPTION_DEFAULTS)
    config = _overrides(config,args)
    _build(config, 1)
    profile.set_setting("model_config", config)
    return config


def _build(config, max_calls, *, read_key=True):
    if (not isinstance(config,dict) or not BASE_FIELDS <= set(config) or
            set(config) - BASE_FIELDS - set(MODEL_OPTION_DEFAULTS)):
        raise ValueError("Invalid stored model configuration")
    config = {**MODEL_OPTION_DEFAULTS, **config}
    if not isinstance(config["key_env"],str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", config["key_env"]):
        raise ValueError("Invalid credential environment variable name")
    if not isinstance(config["endpoint"],str) or not isinstance(config["model"],str):
        raise ValueError("Invalid stored model configuration")
    key = os.environ.get(config["key_env"], "") if read_key else ""
    if key and (key in config["endpoint"] or key in config["model"]):
        raise ValueError("Credentials must not be embedded in the endpoint or model")
    return OpenAIModel(config["endpoint"], config["model"], key,
                       max_calls=max_calls, **{name:config[name] for name in MODEL_OPTIONS})


def configured_model(profile, args, *, max_calls):
    if bool(args.endpoint) != bool(args.model):
        raise ValueError("--endpoint and --model must be supplied together")
    if args.endpoint:
        config = dict(endpoint=args.endpoint, model=args.model, key_env="CV_PLAY_API_KEY",
                      timeout=30 if getattr(args,"command",None) in ("live","perceive") else 120,
                      deadline=35 if getattr(args,"command",None) == "live" else
                               60 if getattr(args,"command",None) == "perceive" else 300,
                      retries=2, structured_json=False, **MODEL_OPTION_DEFAULTS)
    else:
        config = profile.setting("model_config") if profile is not None else None
        if not config:
            raise ValueError("Provide --endpoint and --model or register a profile model")
    config = _overrides(config,args)
    if getattr(args,"command",None) == "live":
        config["deadline"] = min(config["deadline"], 35)
        config["timeout"] = min(config["timeout"], config["deadline"])
    return _build(config, max_calls)
