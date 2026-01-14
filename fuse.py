import torch
import torch.nn as nn
import math
import torch.nn.functional as F
import numpy as np
from einops import rearrange


class CMFF(nn.Module):
    def __init__(self, hsi_in, hsi_out, rgb_in, rgb_out, num_spectrum):
        super(CMFF, self).__init__()
        self.hsi_fusion = HsiReWeight(inp=hsi_in, oup=hsi_out, spectrum=num_spectrum)
        self.rgb_fusion = RgbReWeight(inp=rgb_in, oup=rgb_out, spectrum=num_spectrum)

    def forward(self, f_hsi, f_rgb):
        hsi_fused = self.hsi_fusion(f_hsi, f_rgb)
        rgb_fused = self.rgb_fusion(f_hsi, f_rgb)
        return hsi_fused, rgb_fused


class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        # self.relu = nn.ReLU6(inplace=inplace)
        self.relu = nn.GELU()

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class HsiReWeight(nn.Module):
    def __init__(self, inp, oup, spectrum, reduction=32):
        super(HsiReWeight, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = h_swish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

        self.conv_h1 = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self.conv_w1 = nn.Conv2d(mip, inp, kernel_size=1, stride=1, padding=0)
        self. conv_2d = nn.Conv2d(inp, oup * spectrum, kernel_size=1, stride=1, padding=0)

    def forward(self, f_hsi, f_rgb):   # f_rgb:[b,c1,h,w]   f_hsi:[b,c2,s,h,w]
        ### calculate weights ###
        b, c, h, w = f_rgb.size()
        x_h = self.pool_h(f_rgb)  # [b,c1,h,1]
        x_w = self.pool_w(f_rgb).permute(0, 1, 3, 2)  # [b,c1,1,w] -> [b,c1,w,1]

        y = torch.cat([x_h, x_w], dim=2)   # [b,c1,h+w,1]
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()   # [b,c2,h,1]
        a_w = self.conv_w(x_w).sigmoid()   # [b,c2,1,w]

        W_h = a_h.unsqueeze(2)   # [b,c2,1,h,1]
        W_w = a_w.unsqueeze(2)   # [b,c2,1,1,w]

        ### re-weight ###
        f_hsi = f_hsi * W_w * W_h   # [b,c2,s,h,w]

        a_h = self.conv_h1(x_h).sigmoid()  # [b,c1,h,1]
        a_w = self.conv_w1(x_w).sigmoid()  # [b,c1,1,w]
        f_rgb = f_rgb * a_w * a_h   # [b,c1,h,w]
        f_rgb = self.conv_2d(f_rgb)   # [b,c2*s,h,w]
        b,c,s,h,w = f_hsi.shape
        f_rgb = f_rgb.view(b,c,s,h,w)

        f_hsi = f_hsi + f_rgb

        return f_hsi


class RgbReWeight(nn.Module):
    def __init__(self, inp, oup, spectrum, reduction=32):
        super(RgbReWeight, self).__init__()
        self.pool_s = nn.AdaptiveAvgPool3d((None, 1, 1))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv3d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm3d(mip)
        self.act = h_swish()

        self.conv_s = nn.Conv3d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_s1 = nn.Conv3d(mip, inp, kernel_size=1, stride=1, padding=0)

        self.conv3d = nn.Conv3d(oup, 1, kernel_size=1, stride=1)
        self.conv2d = nn.Conv2d(spectrum, oup, kernel_size=1, stride=1)

        self.last = nn.Sequential(nn.Conv2d(oup * spectrum, oup, kernel_size=1, stride=1),
                                  nn.BatchNorm2d(oup),
                                  nn.LeakyReLU(negative_slope=0.1, inplace=True),)

        self.hsi_convert = nn.Sequential(nn.Conv2d(inp * spectrum, oup, kernel_size=1, stride=1),
                                  nn.BatchNorm2d(oup),
                                  nn.LeakyReLU(negative_slope=0.1, inplace=True),)

    def forward(self, f_hsi, f_rgb):   # f_rgb:[b,c1,h,w]   f_hsi:[b,c2,s,h,w]
        ### calculate weights ###
        x_s = self.pool_s(f_hsi)   # [b,c2,s,1,1]

        x_s = self.act(self.bn1(self.conv1(x_s)))   # [b,c2,s,1,1]

        W_s = self.conv_s(x_s).sigmoid()   # [b,c1,s,1,1]

        ### re-weight ###
        f_rgb = f_rgb.unsqueeze(2)   # [b,c1,1,h,w]
        f_rgb = f_rgb * W_s   # [b,c,s,h,w]

        ### reshape ###
        f_rgb = self.conv3d(f_rgb).squeeze(1)   # [b,s,h,w]
        f_rgb = self.conv2d(f_rgb)   # [b,c1,h,w]

        W_s = self.conv_s1(x_s).sigmoid()
        f_hsi = f_hsi * W_s   # [b,c2,s,h,w]
        b,c,s,h,w = f_hsi.shape
        f_hsi = f_hsi.view(b, c*s, h, w)
        f_hsi = self.hsi_convert(f_hsi)

        f_rgb = f_rgb + f_hsi

        return f_rgb


class JAP2(nn.Module):   # Joint Auxiliary Prediction Module
    def __init__(self, hsi_din, rgb_din, hsi_sin, rgb_sin, num_classes=2, final_sigmoid=True, reduction=8, embed_c=128):
        super(JAP2, self).__init__()
        self.hsi_query_conv = nn.Conv2d(hsi_din, embed_c, 1)
        self.hsi_key_conv = nn.Conv2d(hsi_din, embed_c, 1)
        self.hsi_val_conv = nn.Conv2d(hsi_din, hsi_din, 1)
        self.hsi_gamma = nn.Parameter(torch.zeros(1))

        self.rgb_query_conv = nn.Conv2d(rgb_din, embed_c, 1)
        self.rgb_key_conv = nn.Conv2d(rgb_din, embed_c, 1)
        self.rgb_val_conv = nn.Conv2d(rgb_din, rgb_din, 1)
        self.rgb_gamma = nn.Parameter(torch.zeros(1))

        self.rgb_query_conv1x1 = nn.Conv2d(rgb_din, embed_c // 4, 1, 1, 0)
        self.rgb_query_conv3x3 = nn.Conv2d(rgb_din, embed_c // 4, 3, 1, 1)
        self.rgb_query_conv5x5 = nn.Conv2d(rgb_din, embed_c // 4, 5, 1, 2)
        self.rgb_query_conv7x7 = nn.Conv2d(rgb_din, embed_c // 4, 7, 1, 3)
        self.rgb_key_conv1x1 = nn.Conv2d(rgb_din, embed_c // 4, 1, 1, 0)
        self.rgb_key_conv3x3 = nn.Conv2d(rgb_din, embed_c // 4, 3, 1, 1)
        self.rgb_key_conv5x5 = nn.Conv2d(rgb_din, embed_c // 4, 5, 1, 2)
        self.rgb_key_conv7x7 = nn.Conv2d(rgb_din, embed_c // 4, 7, 1, 3)

        self.hsi_query_conv1x1 = nn.Conv2d(hsi_din, embed_c // 4, 1, 1, 0)
        self.hsi_query_conv3x3 = nn.Conv2d(hsi_din, embed_c // 4, 3, 1, 1)
        self.hsi_query_conv5x5 = nn.Conv2d(hsi_din, embed_c // 4, 5, 1, 2)
        self.hsi_query_conv7x7 = nn.Conv2d(hsi_din, embed_c // 4, 7, 1, 3)
        self.hsi_key_conv1x1 = nn.Conv2d(hsi_din, embed_c // 4, 1, 1, 0)
        self.hsi_key_conv3x3 = nn.Conv2d(hsi_din, embed_c // 4, 3, 1, 1)
        self.hsi_key_conv5x5 = nn.Conv2d(hsi_din, embed_c // 4, 5, 1, 2)
        self.hsi_key_conv7x7 = nn.Conv2d(hsi_din, embed_c // 4, 7, 1, 3)

        self.final_conv = nn.Conv2d(hsi_din, num_classes, 1, 1)
        self.hsi_final_conv = nn.Conv2d(hsi_din, num_classes, 1, 1)
        self.rgb_final_conv = nn.Conv2d(rgb_din, num_classes, 1, 1)

        self.up = nn.UpsamplingBilinear2d(scale_factor=8)
        self.dr = DetailRefine(rgb_sin, rgb_sin)
        self.hsi_conv1x1 = nn.Conv3d(hsi_sin, rgb_sin, 1)
        self.shallow_conv = nn.Conv2d(rgb_sin, num_classes, 1, 1)

        if final_sigmoid:
            self.final_activation = nn.Sigmoid()
        else:
            self.final_activation = nn.Softmax(dim=1)

    def forward(self, s_hsi, s_rgb, d_hsi, d_rgb):
        b, c, s, h, w = d_hsi.shape
        d_hsi = d_hsi.view(b, -1, h, w)

        b, c, h, w = d_hsi.shape
        hsi_v = self.hsi_val_conv(d_hsi).view(b, -1, h * w)  # B x C x N

        rgb_q1 = self.rgb_key_conv1x1(d_rgb).view(b, -1, h * w)     # B x C' x N
        rgb_q3 = self.rgb_key_conv3x3(d_rgb).view(b, -1, h * w)     # B x C' x N
        rgb_q5 = self.rgb_key_conv5x5(d_rgb).view(b, -1, h * w)     # B x C' x N
        rgb_q7 = self.rgb_key_conv7x7(d_rgb).view(b, -1, h * w)     # B x C' x N
        rgb_q = torch.cat((rgb_q1, rgb_q3, rgb_q5, rgb_q7), dim=1).permute(0, 2, 1)     # B x N x C
        # rgb_q = torch.cat((rgb_q1, rgb_q1, rgb_q1, rgb_q1), dim=1).permute(0, 2, 1)     # B x N x C

        rgb_k1 = self.rgb_key_conv1x1(d_rgb).view(b, -1, h * w)   # B x C' x N
        rgb_k3 = self.rgb_key_conv3x3(d_rgb).view(b, -1, h * w)   # B x C' x N
        rgb_k5 = self.rgb_key_conv5x5(d_rgb).view(b, -1, h * w)   # B x C' x N
        rgb_k7 = self.rgb_key_conv7x7(d_rgb).view(b, -1, h * w)   # B x C' x N
        rgb_k = torch.cat((rgb_k1, rgb_k3, rgb_k5, rgb_k7), dim=1)   # B x C x N
        # rgb_k = torch.cat((rgb_k1, rgb_k1, rgb_k1, rgb_k1), dim=1)   # B x C x N

        hsi_att = torch.softmax(torch.bmm(rgb_q, rgb_k), dim=-1)   # B x N x N
        hsi_att = torch.bmm(hsi_v, hsi_att.permute(0, 2, 1))   # B x C x N
        att = hsi_att.view(b, c, h, w) * self.hsi_gamma + d_hsi

        up = self.up(att)
        deep = self.final_conv(up)

        s_rgb = self.dr(s_rgb)
        s_hsi = self.hsi_conv1x1(s_hsi)
        spec_avg = torch.mean(s_hsi, dim=2)
        spec_max, _ = torch.max(s_hsi, dim=2)
        s_hsi = spec_avg + spec_max
        shallow = s_rgb + s_hsi
        shallow = self.shallow_conv(shallow)

        p = shallow * deep + shallow
        p = self.final_activation(p)
        return p


class SobelConv(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=3, padding=1, stride=1, dilation=1):
        super(SobelConv, self).__init__()
        if kernel_size == 3:
            sobel_filter = np.array([[1, 0, -1],
                                     [2, 0, -2],
                                     [1, 0, -1]])
        elif kernel_size == 5:
            sobel_filter = np.array([[5, 4, 0, -4, -5],
                                     [8, 10, 0, -10, -8],
                                     [10, 20, 0, -20, -10],
                                     [8, 10, 0, -10, -8],
                                     [5, 4, 0, -4, -5]])

        self.convx = nn.Conv2d(in_dim, out_dim, kernel_size=kernel_size, padding=padding, stride=stride,
                               dilation=dilation, groups=in_dim, bias=False)
        self.convy = nn.Conv2d(in_dim, out_dim, kernel_size=kernel_size, padding=padding, stride=stride,
                               dilation=dilation, groups=in_dim, bias=False)
        self.convx.weight.data.copy_(torch.from_numpy(sobel_filter))
        self.convy.weight.data.copy_(torch.from_numpy(sobel_filter.T))

    def forward(self, x):
        sobelx = self.convx(x)
        sobely = self.convy(x)
        x = torch.abs(sobelx) + torch.abs(sobely)
        return x


class DetailRefine(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(DetailRefine, self).__init__()
        self.conv1x1 = nn.Conv2d(in_channel, out_channel, 1)
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

        self.sobel1 = SobelConv(out_channel, out_channel, kernel_size=3, padding=1)
        self.sobel2 = SobelConv(out_channel, out_channel, kernel_size=5, padding=2)

        self.branch1 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, kernel_size=(1, 3), padding=(0, 1)),
            nn.Conv2d(out_channel, out_channel, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(out_channel),
            nn.Conv2d(out_channel, out_channel, 3, padding=3, dilation=3)
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, kernel_size=(1, 5), padding=(0, 2)),
            nn.Conv2d(out_channel, out_channel, kernel_size=(5, 1), padding=(2, 0)),
            nn.BatchNorm2d(out_channel),
            nn.Conv2d(out_channel, out_channel, 3, padding=5, dilation=5)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(out_channel, out_channel, kernel_size=(1, 7), padding=(0, 3)),
            nn.Conv2d(out_channel, out_channel, kernel_size=(7, 1), padding=(3, 0)),
            nn.BatchNorm2d(out_channel),
            nn.Conv2d(out_channel, out_channel, 3, padding=7, dilation=7)
        )

    def forward(self, x):
        # x = self.conv1x1(x)
        identity = x

        s1 = self.sobel1(x)
        s2 = self.sobel2(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x = (x1 + x2 + x3) * (s1 + s2)
        x = self.relu(x + identity)

        return x


class SpectralAttention(nn.Module):  # TGRS-2020 https://ieeexplore.ieee.org/document/8909379
    def __init__(self, inp, oup, spectrum, reduction=32):
        super(SpectralAttention, self).__init__()
        mip = max(16, (inp * spectrum) // reduction)
        scale = 16 // (16 // spectrum)
        self.conv1 = nn.Conv2d(inp * spectrum, mip, 1, 1)
        self.conv2 = nn.Conv2d(inp * spectrum, mip, 1, 1)
        self.conv3 = nn.Conv2d(inp * spectrum, mip, 1, 1)
        self.bn = nn.BatchNorm2d(mip)
        self.act = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=scale)
        self.up = nn.UpsamplingBilinear2d(scale_factor=scale)
        self.conv_out = nn.Conv2d(mip, oup * spectrum, 1, 1)

    def forward(self, f_hsi, f_rgb):  # f_rgb:[b,c1,h,w]   f_hsi:[b,c2,s,h,w]
        _, c, s, _, _ = f_hsi.size()
        f_hsi = rearrange(f_hsi, 'b c s h w -> b (c s) h w')

        f_hsi1 = self.act(self.bn(self.conv1(f_hsi)))
        f_hsi2 = self.act(self.bn(self.conv2(f_hsi)))
        f_hsi3 = self.act(self.bn(self.conv3(f_hsi)))
        f_hsi1 = self.maxpool(f_hsi1)
        f_hsi2 = self.maxpool(f_hsi2)
        f_hsi3 = self.maxpool(f_hsi3)
        _, _, h, w = f_hsi1.size()

        f_hsi1 = rearrange(f_hsi1, 'b c h w -> b (h w) c')
        f_hsi2 = rearrange(f_hsi2, 'b c h w -> b c (h w)')
        f_hsi3 = rearrange(f_hsi3, 'b c h w -> b c (h w)')
        f_mul = torch.softmax(torch.bmm(f_hsi1, f_hsi2), dim=-1)
        f_att = torch.bmm(f_hsi3, f_mul.permute(0, 2, 1))
        f_att = rearrange(f_att, 'b c (h w) -> b c h w', h=h, w=w)

        f_att = self.up(f_att)
        f_att = self.conv_out(f_att)
        f_out = f_hsi + f_att
        f_out = rearrange(f_out, 'b (c s) h w -> b c s h w', c=c, s=s)

        return f_out


class F_Attention(nn.Module):  # TCSVT-2024 https://ieeexplore.ieee.org/document/10163477
    def __init__(self, inp, oup, spectrum, reduction=64):
        super(F_Attention, self).__init__()
        mip = max(8, (inp * spectrum) // reduction)
        self.pooling = nn.AdaptiveAvgPool3d((None, 1, 1))
        self.fc1 = nn.Conv2d(inp * spectrum, mip, 1, 1)
        self.fc2 = nn.Conv2d(mip, oup * spectrum, 1, 1)
        self.conv1x1_in = nn.Conv2d(inp * spectrum, mip, 1, 1)
        self.conv3x3 = nn.Conv2d(mip, mip, 3, 1, 1)
        self.conv1x1_out = nn.Conv2d(mip, oup * spectrum, 1, 1)
        self.bn = nn.BatchNorm2d(mip)
        self.act = nn.ReLU(inplace=True)

    def forward(self, f_hsi, f_rgb):  # f_rgb:[b,c1,h,w]   f_hsi:[b,c2,s,h,w]
        _, c, s, _, _ = f_hsi.size()
        f_reshape = rearrange(f_hsi, 'b c s h w -> b (c s) h w')

        f_pooling = self.pooling(f_reshape)  # [b,c2*s,1,1]
        f_pooling = self.act(self.bn(self.fc1(f_pooling)))
        f_pooling = self.fc2(f_pooling)
        f_pooling = f_reshape * f_pooling

        f_conv = self.act(self.bn(self.conv1x1_in(f_reshape)))
        f_conv = self.act(self.bn(self.conv3x3(f_conv)))
        f_conv = self.conv1x1_out(f_conv)
        f_conv = f_reshape * f_conv

        f_out = f_pooling + f_conv
        f_out = rearrange(f_out, 'b (c s) h w -> b c s h w', c=c, s=s)
        return f_out


class MSCA(nn.Module):
    # Multi-Scale Convolutional Attention
    # NeurIPS 2022, https://proceedings.neurips.cc/paper_files/paper/2022/file/08050f40fff41616ccfc3080e60a301a-Paper-Conference.pdf
    def __init__(self, inp, oup, spectrum, reduction=32):
        super(MSCA, self).__init__()
        mip = max(8, (inp * spectrum) // reduction)
        self.conv5x5 = nn.Conv2d(inp * spectrum, mip, 5, 1, 2)
        self.branch1 = nn.Sequential(
            nn.Conv2d(mip, mip, kernel_size=(1, 5), padding=(0, 2)),
            nn.Conv2d(mip, mip, kernel_size=(5, 1), padding=(2, 0))
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(mip, mip, kernel_size=(1, 7), padding=(0, 3)),
            nn.Conv2d(mip, mip, kernel_size=(7, 1), padding=(3, 0))
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(mip, mip, kernel_size=(1, 9), padding=(0, 4)),
            nn.Conv2d(mip, mip, kernel_size=(9, 1), padding=(4, 0))
        )
        self.conv1x1 = nn.Conv2d(mip, oup * spectrum, 1, 1)
        self.bn = nn.BatchNorm2d(mip)
        self.act = nn.ReLU(inplace=True)

    def forward(self, f_hsi, f_rgb):  # f_rgb:[b,c1,h,w]   f_hsi:[b,c2,s,h,w]
        _, c, s, _, _ = f_hsi.size()
        f_reshape = rearrange(f_hsi, 'b c s h w -> b (c s) h w')

        f_d = self.act(self.bn(self.conv5x5(f_reshape)))
        f1 = self.act(self.bn(self.branch1(f_d)))
        f2 = self.act(self.bn(self.branch2(f_d)))
        f3 = self.act(self.bn(self.branch3(f_d)))
        f_conv = f_d + f1 + f2 + f3
        f_conv = self.conv1x1(f_conv)

        f_out = f_conv * f_reshape
        f_out = rearrange(f_out, 'b (c s) h w -> b c s h w', c=c, s=s)
        return f_out
