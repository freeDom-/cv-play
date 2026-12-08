"""Profile-scoped non-secret endpoint settings; explicit options take precedence."""
import os
import re

from .models import OpenAIModel


def register_model(profile, args):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", args.key_env):
        raise ValueError("Invalid credential environment variable name")
    config = dict(endpoint=args.endpoint, model=args.model, key_env=args.key_env,
                  timeout=args.timeout if args.timeout is not None else 120,
                  deadline=args.deadline if args.deadline is not None else 300,
                  retries=args.retries if args.retries is not None else 2,
                  structured_json=bool(args.structured_json))
    _build(config, 1)
    profile.set_setting("model_config", config)
    return config


def _build(config, max_calls):
    return OpenAIModel(config["endpoint"], config["model"], os.environ.get(config["key_env"], ""),
                       timeout=config["timeout"], max_calls=max_calls, retries=config["retries"],
                       deadline=config["deadline"], structured_json=config["structured_json"])


def configured_model(profile, args, *, max_calls):
    if bool(args.endpoint) != bool(args.model):
        raise ValueError("--endpoint and --model must be supplied together")
    if args.endpoint:
        config = dict(endpoint=args.endpoint, model=args.model, key_env="CV_PLAY_API_KEY",
                      timeout=120, deadline=300, retries=2, structured_json=False)
    else:
        config = profile.setting("model_config")
        if not config:
            raise ValueError("Provide --endpoint and --model or register a profile model")
    for key in ("timeout", "deadline", "retries", "structured_json"):
        value = getattr(args, key, None)
        if value is not None:
            config[key] = value
    return _build(config, max_calls)
