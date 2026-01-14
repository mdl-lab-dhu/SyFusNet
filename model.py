import torch.nn as nn
from fuse import CMFF, JAP2
from buildingblocks import DoubleConv, create_encoders, create_decoders
from layers import unetConv2, unetUp


class MyModel(nn.Module):
    def __init__(self, hsi_in_channels, rgb_in_channels, num_spectrum, num_classes, final_sigmoid=True,
                 hsi_filters=[16, 32, 64, 128], num_levels=4, basic_module=DoubleConv, hsi_conv_kernel=3,
                 hsi_conv_padding=1, layer_order='gcl', num_groups=4, hsi_pool_kernel=2,
                 rgb_filters=[64, 128, 256, 256], is_deconv=True, is_batchnorm=True):
        super(MyModel, self).__init__()
        ### hsi branch ###
        if isinstance(hsi_filters, int):
            hsi_filters = [hsi_filters * 2 ** k for k in range(num_levels)]

        self.hsi_encoders = create_encoders(hsi_in_channels, hsi_filters, basic_module, hsi_conv_kernel,
                                            hsi_conv_padding, layer_order, num_groups, hsi_pool_kernel)

        self.hsi_decoders = create_decoders(hsi_filters, basic_module, hsi_conv_kernel, hsi_conv_padding,
                                            layer_order, num_groups, upsample=True)

        self.hsi_final_conv = nn.Conv3d(hsi_filters[0], num_classes, 1)

        ### rgb branch ###
        self.num_layers = len(rgb_filters) - 1
        self.maxpool = nn.MaxPool2d(kernel_size=2)
        self.center = unetConv2(rgb_filters[2], rgb_filters[3], is_batchnorm)
        self.rgb_final_conv = nn.Conv2d(rgb_filters[0], num_classes, 1)

        for i in range(0, self.num_layers):   # encoders
            in_dim = rgb_filters[i-1] if i>0 else rgb_in_channels
            out_dim = rgb_filters[i]
            enc = unetConv2(in_dim, out_dim, is_batchnorm)
            setattr(self, 'rgb_enc%d' % i, enc)

        for i in range(self.num_layers, 0, -1):   # decoders
            dec = unetUp(rgb_filters[i], rgb_filters[i-1], is_deconv)
            setattr(self, 'rgb_dec%d' % i, dec)

        ### final activation ###
        if final_sigmoid:
            self.final_activation = nn.Sigmoid()
        else:
            self.final_activation = nn.Softmax(dim=1)

        ### cross-modality feature fusion ###
        self.cmff = CMFF(hsi_in=rgb_filters[3], hsi_out=hsi_filters[3],   # the 4th layer
                         rgb_in=hsi_filters[3], rgb_out=rgb_filters[3],
                         num_spectrum=num_spectrum // (2 * num_levels))

        for i in range(0, self.num_layers):  # layer 1~3
            cmff = CMFF(hsi_in=rgb_filters[i], hsi_out=hsi_filters[i],
                        rgb_in=hsi_filters[i], rgb_out=rgb_filters[i],
                        num_spectrum=num_spectrum // pow(2, i))
            setattr(self, 'cmff%d' % i, cmff)

        ### multi-modal decision ###
        self.awmf = JAP2(hsi_din=hsi_filters[3] * (num_spectrum // 8),
                         rgb_din=rgb_filters[3],
                         hsi_sin=hsi_filters[0],
                         rgb_sin=rgb_filters[0],
                         num_classes=num_classes,
                         final_sigmoid=final_sigmoid)

    def forward(self, hsi, rgb):
        runtime_list = []
        f_rgb, f_hsi = [], []
        for i in range(0, self.num_layers):
            rgb_enc = getattr(self, 'rgb_enc%d' % i)
            hsi_enc = self.hsi_encoders[i]
            cmff = getattr(self, 'cmff%d' % i)

            rgb = rgb_enc(rgb)

            if i > 0:
                rgb = self.maxpool(rgb)

            hsi = hsi_enc(hsi)

            fhsi, frgb = cmff(hsi, rgb)
            f_hsi.append(fhsi)
            f_rgb.append(frgb)

        rgb = self.center(rgb)
        rgb = self.maxpool(rgb)
        hsi = self.hsi_encoders[self.num_layers](hsi)

        fhsi, frgb = self.cmff(hsi, rgb)
        m1 = rgb = rgb + frgb
        m2 = hsi = hsi + fhsi

        hsi_decoders = list(reversed([dec for dec in self.hsi_decoders]))
        for i in range(self.num_layers, 0, -1):
            rgb_dec = getattr(self, 'rgb_dec%d' % i)
            hsi_dec = hsi_decoders[i-1]

            rgb = rgb_dec(rgb, f_rgb[i-1])
            hsi = hsi_dec(f_hsi[i-1], hsi)

        p1 = rgb
        rgb = self.rgb_final_conv(rgb)
        rgb = self.final_activation(rgb)

        p2 = hsi
        hsi = self.hsi_final_conv(hsi)
        hsi = hsi.mean(2)
        hsi = self.final_activation(hsi)

        p = self.awmf(p2, p1, m2, m1)

        return hsi, rgb, p


