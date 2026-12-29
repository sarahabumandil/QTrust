import torch
import torch.nn as nn


class SumFusion(nn.Module):
    def __init__(self, input_dim=512, output_dim=100):
        super(SumFusion, self).__init__()
        self.fc_x = nn.Linear(input_dim, output_dim)
        self.fc_y = nn.Linear(input_dim, output_dim)

    def forward(self, x, y):
        output = self.fc_x(x) + self.fc_y(y)
        return x, y, output


class SumFusion_AUXI(nn.Module):
    def __init__(self, input_dim=512, output_dim=100):
        super(SumFusion_AUXI, self).__init__()
        self.fc_x = nn.Linear(input_dim, output_dim)
        self.fc_y = nn.Linear(input_dim, output_dim)

    def forward(self, x, y):
        outx = self.fc_x(x)
        outy = self.fc_y(y)
        output = self.fc_x(x) + self.fc_y(y)
        return outx, outy, output


class ConcatFusion(nn.Module):
    def __init__(self, input_dim=1024, output_dim=100):
        super(ConcatFusion, self).__init__()
        self.fc_out = nn.Linear(input_dim, output_dim)

    def forward(self, x, y):
        output = torch.cat((x, y), dim=1)

        output = self.fc_out(output)
        return x, y, output


class ConcatFusion_AUXI(nn.Module):
    def __init__(self, input_dim=1024, output_dim=100):
        super(ConcatFusion_AUXI, self).__init__()
        self.fc_out = nn.Linear(input_dim, output_dim)

    def forward(self, x, y):
        output = torch.cat((x, y), dim=1)

        output = self.fc_out(output)
        x_out = self.fc_out(torch.cat((x, torch.zeros_like(y)), dim=1))
        y_out = self.fc_out(torch.cat((torch.zeros_like(x), y), dim=1))
        return x_out, y_out, output


class ShareWeightFusion_AUXI(nn.Module):
    def __init__(self, input_dim=512, output_dim=100):
        super(ShareWeightFusion_AUXI, self).__init__()
        self.fc_out = nn.Linear(input_dim, output_dim)

    def forward(self, x, y):

        x_out = self.fc_out(x)
        y_out = self.fc_out(y)
        output = x_out + y_out
        return x_out, y_out, output


class ConcatFusion_Swin(nn.Module):
    def __init__(self, input_dim=768 * 2, output_dim=100):
        super(ConcatFusion_Swin, self).__init__()
        self.fc_out = nn.Linear(input_dim, output_dim)

    def forward(self, x, y):
        output = torch.cat((x, y), dim=1)

        output = self.fc_out(output)
        return x, y, output


class FiLM(nn.Module):
    """
    FiLM: Visual Reasoning with a General Conditioning Layer,
    https://arxiv.org/pdf/1709.07871.pdf.
    """

    def __init__(self, input_dim=512, dim=512, output_dim=100, x_film=True):
        super(FiLM, self).__init__()

        self.fc = nn.Linear(512 * 512, 512)
        self.fc_out = nn.Linear(dim, output_dim)

        self.x_film = x_film

    def forward(self, x, y):
        # if self.x_film:
        #     film = x
        #     to_be_film = y
        # else:
        #     film = y
        #     to_be_film = x
        #
        # gamma, beta = torch.split(self.fc(film), self.dim, 1)
        #
        # output = gamma * to_be_film + beta
        x = torch.unsqueeze(x, dim=2)
        y = torch.unsqueeze(y, dim=1)
        z = torch.bmm(x, y)
        # print(z.shape)
        z = z.view(z.shape[0], -1)
        output = self.fc(z)
        output = self.fc_out(output)

        return x, y, output


class FiLM_AUXI(nn.Module):
    """
    FiLM: Visual Reasoning with a General Conditioning Layer,
    https://arxiv.org/pdf/1709.07871.pdf.
    """

    def __init__(self, input_dim=512, dim=512, output_dim=100, x_film=True):
        super(FiLM_AUXI, self).__init__()

        self.fc = nn.Linear(512 * 512, 512)
        self.fc_out = nn.Linear(dim, output_dim)

        self.x_film = x_film

    def forward(self, x, y):
        # if self.x_film:
        #     film = x
        #     to_be_film = y
        # else:
        #     film = y
        #     to_be_film = x
        #
        # gamma, beta = torch.split(self.fc(film), self.dim, 1)
        #
        # output = gamma * to_be_film + beta
        x = torch.unsqueeze(x, dim=2)
        y = torch.unsqueeze(y, dim=1)
        z = torch.bmm(x, y)
        # print(z.shape)
        z = z.view(z.shape[0], -1)
        output = self.fc(z)
        output = self.fc_out(output)

        z_x = torch.bmm(x, x.transpose(2, 1))
        z_x = z_x.view(z_x.shape[0], -1)
        z_x = self.fc(z_x)
        z_x = self.fc_out(z_x)

        z_y = torch.bmm(y.transpose(2, 1), y)
        z_y = z_y.view(z_y.shape[0], -1)
        z_y = self.fc(z_y)
        z_y = self.fc_out(z_y)

        return z_x, z_y, output


class GatedFusion(nn.Module):
    """
    Efficient Large-Scale Multi-Modal Classification,
    https://arxiv.org/pdf/1802.02892.pdf.
    """

    def __init__(self, input_dim=512, dim=512, output_dim=100, x_gate=True):
        super(GatedFusion, self).__init__()

        self.fc_x = nn.Linear(input_dim, dim)
        self.fc_y = nn.Linear(input_dim, dim)
        self.fc_out = nn.Linear(dim, output_dim)

        self.x_gate = x_gate  # whether to choose the x to obtain the gate

        self.sigmoid = nn.Sigmoid()

    def forward(self, x, y):

        out_x = self.fc_x(x)
        out_y = self.fc_y(y)

        if self.x_gate:
            gate = self.sigmoid(out_x)
            output = self.fc_out(torch.mul(gate, out_y))
        else:
            gate = self.sigmoid(out_y)
            output = self.fc_out(torch.mul(out_x, gate))

        return out_x, out_y, output


class GatedFusion_AUXI(nn.Module):
    """
    Efficient Large-Scale Multi-Modal Classification,
    https://arxiv.org/pdf/1802.02892.pdf.
    """

    def __init__(self, input_dim=512, dim=512, output_dim=100, x_gate=True):
        super(GatedFusion_AUXI, self).__init__()

        self.fc_x = nn.Linear(input_dim, dim)
        self.fc_y = nn.Linear(input_dim, dim)
        self.fc_out = nn.Linear(dim, output_dim)

        self.x_gate = x_gate  # whether to choose the x to obtain the gate

        self.sigmoid = nn.Sigmoid()

    def forward(self, x, y):

        out_x = self.fc_x(x)
        out_y = self.fc_y(y)

        if self.x_gate:
            gate = self.sigmoid(out_x)
            output = self.fc_out(torch.mul(gate, out_y))
        else:
            gate = self.sigmoid(out_y)
            output = self.fc_out(torch.mul(out_x, gate))

        gate_x = self.sigmoid(out_x)
        out_x = self.fc_out(torch.mul(gate_x, out_x))
        gate_y = self.sigmoid(out_y)
        out_y = self.fc_out(torch.mul(gate_y, out_y))
        return out_x, out_y, output


class CrossAttentionFusion(nn.Module):
    """
    Bi-directional cross-attention (A->V and V->A) with residual + LayerNorm.

    Inputs are [B, D] (pooled) or [B, N, D] (tokens). With pooled inputs each
    side has a single key, so every attention weight is 1 and the block reduces
    to x_enh = LN(x + linear(y)). Pass tokens to get real attention.
    """

    def __init__(self, input_dim=512, output_dim=6, num_heads=8, dropout=0.1):
        super(CrossAttentionFusion, self).__init__()
        self.attn_a2v = nn.MultiheadAttention(input_dim, num_heads, dropout=dropout, batch_first=True)
        self.attn_v2a = nn.MultiheadAttention(input_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_a = nn.LayerNorm(input_dim)
        self.norm_v = nn.LayerNorm(input_dim)
        self.fc_out = nn.Linear(input_dim * 2, output_dim)

    @staticmethod
    def _as_tokens(z):
        return z.unsqueeze(1) if z.dim() == 2 else z

    def forward(self, x, y):
        x, y = self._as_tokens(x), self._as_tokens(y)
        a_att, _ = self.attn_a2v(query=x, key=y, value=y, need_weights=False)
        v_att, _ = self.attn_v2a(query=y, key=x, value=x, need_weights=False)
        x_enhanced = self.norm_a(x + a_att).mean(dim=1)
        y_enhanced = self.norm_v(y + v_att).mean(dim=1)

        output = self.fc_out(torch.cat((x_enhanced, y_enhanced), dim=1))
        return x_enhanced, y_enhanced, output


class CrossAttentionFusion_AUXI(CrossAttentionFusion):
    """
    ARL variant: returns (audio_logits, visual_logits, fused_logits).

    A unimodal path skips cross-attention (there is no other modality to attend
    to) and zeroes the other half of the classifier input, which equals slicing
    fc_out.weight as ConcatFusion_AUXI does implicitly. Zeroing one input of
    forward() instead would leak the present modality into the "missing" half,
    because the zero queries still attend to its keys/values.
    """

    def forward(self, x, y):
        _, _, output = super(CrossAttentionFusion_AUXI, self).forward(x, y)

        x_uni = self.norm_a(self._as_tokens(x)).mean(dim=1)
        y_uni = self.norm_v(self._as_tokens(y)).mean(dim=1)
        x_out = self.fc_out(torch.cat((x_uni, torch.zeros_like(y_uni)), dim=1))
        y_out = self.fc_out(torch.cat((torch.zeros_like(x_uni), y_uni), dim=1))
        return x_out, y_out, output
