"""Optional pixel-only neural policy; the existing engine owns input authority.

No executable model deserialization. Training and evaluation stay explicitly
separate. Positive-action fitting is a supervised warm start, not DQN.
"""
from io import BytesIO
import math

from PIL import Image
import torch
from torch import nn

from .actions import ActionCapabilities
from .core import Action, Decision, MAX_FRAME_BYTES

ENCODER = "rgb24-conv-v1"
MAX_KEYS = 32
MAX_BATCH = 32


def validate_keys(keys):
    if not isinstance(keys, (tuple,list)) or not 1 <= len(keys) <= MAX_KEYS:
        raise ValueError("Invalid neural action space")
    return ActionCapabilities(tuple(keys)).keys


def validate_seed(seed):
    if type(seed) is not int or not 0 <= seed <= 10**9:
        raise ValueError("Invalid neural seed")
    return seed


def resolve_device(device):
    if device not in ("cpu","cuda"):
        raise ValueError("Neural device must be cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation")
    return torch.device(device)


def encode_png(png):
    if not isinstance(png,bytes) or not 1 <= len(png) <= MAX_FRAME_BYTES:
        raise ValueError("Invalid neural observation bytes")
    try:
        with Image.open(BytesIO(png)) as image:
            if image.format != "PNG" or image.mode != "RGB" or not 1 <= image.width <= 1280 or not 1 <= image.height <= 960:
                raise ValueError("Invalid neural observation format")
            resized = image.resize((24,24),Image.Resampling.BILINEAR)
            pixels = torch.tensor(list(resized.get_flattened_data() if hasattr(resized,"get_flattened_data") else resized.getdata()),dtype=torch.float32,device="cpu")
    except (OSError,Image.DecompressionBombError) as exc:
        raise ValueError("Invalid neural PNG") from exc
    return pixels.reshape(24,24,3).permute(2,0,1).contiguous().div_(255)


class VisualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(3,8,3,stride=2,padding=1,device="cpu",dtype=torch.float32),nn.ReLU(),
                                    nn.Conv2d(8,16,3,stride=2,padding=1,device="cpu",dtype=torch.float32),nn.ReLU(),
                                    nn.Flatten(),nn.Linear(16*6*6,32,device="cpu",dtype=torch.float32),nn.ReLU())

    def forward(self, frames):
        return self.layers(frames)


class VisualPolicy(nn.Module):
    def __init__(self, actions):
        super().__init__()
        self.encoder = VisualEncoder()
        self.head = nn.Linear(32,actions,device="cpu",dtype=torch.float32)

    def forward(self, frames):
        return self.head(self.encoder(frames))


class NeuralPolicy:
    def __init__(self, keys, seed, *, device="cpu"):
        self.keys = validate_keys(keys)
        self.seed = validate_seed(seed)
        self.device = resolve_device(device)
        # Seed CPU initialization locally without perturbing caller CPU/CUDA RNGs.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.network = VisualPolicy(len(self.keys))
        self.network.to(self.device).eval()

    def logits(self, frames):
        return self.network(frames.to(self.device))

    def decide(self, obs, allowed_keys, history, goal):
        if tuple(allowed_keys) != self.keys:
            raise ValueError("Neural policy action scope differs")
        with torch.inference_mode():
            scores = self.logits(encode_png(obs.png).unsqueeze(0))
            if not torch.isfinite(scores).all().item():
                raise ValueError("Nonfinite neural output")
            index = scores.argmax(dim=1).item()
        return Decision(Action(self.keys[index]),"Frozen visual neural policy")

    def decide_action(self, obs, capabilities, history, goal):
        if capabilities != ActionCapabilities(self.keys):
            raise ValueError("Neural v1 supports exact key-only capabilities")
        return self.decide(obs,capabilities.keys,history,goal)

    def observe_outcome(self, obs, action, outcome, reward_source):
        # No implicit updates during gameplay. Later trainers use explicit replay.
        return None

    observe_action_outcome = observe_outcome

    def fit_actions(self, examples, *, epochs=30, learning_rate=.003):
        if not isinstance(examples,(list,tuple)) or not 1<=len(examples)<=MAX_BATCH:
            raise ValueError("Invalid neural training batch")
        if type(epochs) is not int or not 1<=epochs<=100:
            raise ValueError("Invalid neural epoch count")
        if type(learning_rate) not in (int,float) or not 0<learning_rate<=.01:
            raise ValueError("Invalid neural learning rate")
        frames, labels = [], []
        for png,key in examples:
            if key not in self.keys:
                raise ValueError("Training action outside neural scope")
            frames.append(encode_png(png))
            labels.append(self.keys.index(key))
        x = torch.stack(frames).to(self.device)
        y = torch.tensor(labels,dtype=torch.long,device=self.device)
        optimizer = torch.optim.Adam(self.network.parameters(),lr=learning_rate)
        self.network.train()
        losses = []
        try:
            for _ in range(epochs):
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(self.network(x),y)
                if not torch.isfinite(loss).item():
                    raise ValueError("Nonfinite neural loss")
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(),1.0,error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach().item()))
        finally:
            self.network.eval()
        with torch.inference_mode():
            accuracy = float((self.network(x).argmax(1)==y).float().mean().item())
        return dict(examples=len(examples),epochs=epochs,initial_loss=losses[0],
                    final_loss=losses[-1],training_accuracy=accuracy)

    def export_state(self):
        return export_parameters(self.network)

    def restore_state(self,state):
        restore_parameters(self.network,state,self.device)


def export_parameters(network):
    state={}
    for name,value in network.state_dict().items():
        values=value.detach().cpu().reshape(-1).tolist()
        if any(not math.isfinite(v) for v in values):
            raise ValueError("Nonfinite neural parameters")
        state[name]=values
    return state


def restore_parameters(network,state,device):
    expected=network.state_dict()
    if not isinstance(state,dict) or set(state)!=set(expected):
        raise ValueError("Neural checkpoint parameter names differ")
    tensors={}
    for name,template in expected.items():
        raw=state[name]
        if (not isinstance(raw,list) or len(raw)!=template.numel() or
                any(type(v) not in (int,float) or not -1e6<=v<=1e6 for v in raw)):
            raise ValueError("Invalid neural checkpoint tensor")
        tensors[name]=torch.tensor(raw,dtype=template.dtype,device=device).reshape(template.shape)
    network.load_state_dict(tensors,strict=True)
    network.eval()
