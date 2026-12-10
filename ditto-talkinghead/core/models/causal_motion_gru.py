import torch
from torch import nn


LIP_MOTION_INDICES = tuple(202 + 3 * point + axis
                           for point in (6, 12, 14, 17, 19, 20) for axis in range(3))


class MotionReadout(nn.Module):
    """Decode the GRU state into a full motion vector and its alignment state."""

    def __init__(self, hidden_size, motion_dim, *, refine_mouth, linear_mouth):
        super().__init__()
        if refine_mouth and linear_mouth:
            raise ValueError("Choose one mouth readout")
        self.linear_mouth = linear_mouth
        lip_count = len(LIP_MOTION_INDICES)
        # A linear-mouth checkpoint appends the original lip rows for alignment.
        self.projection = nn.Linear(hidden_size, motion_dim + (lip_count if linear_mouth else 0))
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        self.mouth = None
        if refine_mouth or linear_mouth:
            self.register_buffer("lip_indices", torch.tensor(LIP_MOTION_INDICES), persistent=False)
        if refine_mouth:
            self.mouth = nn.Sequential(nn.Linear(hidden_size + lip_count, 64), nn.SiLU(),
                                       nn.Linear(64, lip_count))
            nn.init.zeros_(self.mouth[-1].weight)
            nn.init.zeros_(self.mouth[-1].bias)

    def mouth_residual(self, hidden, lips):
        features = torch.cat((hidden, lips * 50), dim=-1)
        return 0.012 * torch.tanh(self.mouth(features))

    def forward(self, motion, hidden, *, refine_mouth=True):
        projected = self.projection(hidden)
        if self.linear_mouth:
            refined, alignment_lips = projected.split((motion.shape[-1], len(LIP_MOTION_INDICES)), dim=-1)
            output = motion + refined
            base_lips = motion.index_select(-1, self.lip_indices) + alignment_lips
            base = output.index_copy(-1, self.lip_indices, base_lips)
            return (output if refine_mouth else base), base
        base = motion + projected
        if not refine_mouth or self.mouth is None:
            return base, base
        lips = base.index_select(-1, self.lip_indices)
        residual = self.mouth_residual(hidden, lips)
        return base.index_add(-1, self.lip_indices, residual), base


class CausalMotionGRU(nn.Module):
    """Align a complete Ditto window and refine its new motion frames."""

    def __init__(self, motion_dim=265, hidden_size=128, *, window_frames=80, hop_frames=10,
                 refine_mouth=False, linear_mouth=False):
        super().__init__()
        if motion_dim != 265 or not 0 < hop_frames < window_frames:
            raise ValueError("Expected a 265-dimensional Ditto window with a nonempty overlap")
        self.window_frames = window_frames
        self.hop_frames = hop_frames
        self.overlap_projection = nn.Sequential(nn.Linear(2 * motion_dim + 6, 64), nn.SiLU())
        self.register_buffer("angle_bins", torch.arange(66) * 3 - 97.5, persistent=False)
        self.gru = nn.GRU(motion_dim + 64, hidden_size, batch_first=True)
        self.readout = MotionReadout(
            hidden_size, motion_dim, refine_mouth=refine_mouth, linear_mouth=linear_mouth,
        )

    def _overlap_context(self, overlap, history):
        # The prefix starts with padding until all historical timestamps have been emitted.
        if history is None:
            return overlap.new_zeros((overlap.shape[0], self.overlap_projection[0].out_features))
        overlap = overlap[:, -history.shape[1]:]
        difference = history - overlap
        history_pose = history[..., 1:199].unflatten(-1, (3, 66)).softmax(-1)
        overlap_pose = overlap[..., 1:199].unflatten(-1, (3, 66)).softmax(-1)
        angle_difference = ((history_pose - overlap_pose) * self.angle_bins).sum(-1) / 10
        recent = slice(-self.hop_frames, None)
        return self.overlap_projection(torch.cat((
            difference.mean(dim=1),
            difference[:, recent].mean(dim=1),
            angle_difference.mean(dim=1),
            angle_difference[:, recent].mean(dim=1),
        ), dim=-1))

    def _predict_window(self, motion, state, *, valid_frames, refine_mouth):
        if motion.shape[1] != self.window_frames:
            raise ValueError("Expected a complete current DiT motion window")
        if valid_frames is not None and not 0 < valid_frames <= self.hop_frames:
            raise ValueError("Invalid number of new frames in the DiT window")
        recurrent, history = (None, None) if state is None else state
        overlap_frames = self.window_frames - self.hop_frames
        context = self._overlap_context(motion[:, :overlap_frames], history)
        end = self.window_frames if valid_frames is None else overlap_frames + valid_frames
        new_motion = motion[:, overlap_frames:end]
        context = context[:, None].expand(-1, new_motion.shape[1], -1)
        hidden, recurrent = self.gru(torch.cat((new_motion, context), dim=-1), recurrent)
        output, base = self.readout(new_motion, hidden, refine_mouth=refine_mouth)
        # Alignment uses the base trajectory, independent of the mouth correction.
        emitted = base.detach()
        if history is not None:
            emitted = torch.cat((history, emitted), dim=1)
        return output, (recurrent, emitted[:, -overlap_frames:]), hidden

    def predict_base(self, motion, state=None, *, valid_frames=None):
        return self._predict_window(motion, state, valid_frames=valid_frames, refine_mouth=False)

    def forward(self, motion, state=None, *, valid_frames=None):
        output, state, _ = self._predict_window(
            motion, state, valid_frames=valid_frames, refine_mouth=True,
        )
        return output, state

    @staticmethod
    def checkpoint_parameters(checkpoint):
        """Expose pre-readout checkpoints under the integrated parameter names."""
        parameters = checkpoint["model"]
        if "correction.weight" not in parameters:
            return parameters

        def readout_name(name):
            if name.startswith("correction."):
                return "readout.projection." + name.removeprefix("correction.")
            if name.startswith("mouth_head."):
                return "readout.mouth." + name.removeprefix("mouth_head.")
            return name

        return {readout_name(name): parameter for name, parameter in parameters.items()}

    @classmethod
    def load_checkpoint(cls, path, motion_dim):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not checkpoint.get("window_frames") or not checkpoint.get("hop_frames"):
            raise ValueError("Expected a full-window Ditto motion GRU checkpoint")
        model = cls(
            motion_dim, checkpoint["hidden_size"],
            window_frames=checkpoint["window_frames"], hop_frames=checkpoint["hop_frames"],
            refine_mouth=checkpoint.get("refine_mouth", False),
            linear_mouth=checkpoint.get("linear_mouth", False),
        )
        model.load_state_dict(cls.checkpoint_parameters(checkpoint))
        return model.eval()
